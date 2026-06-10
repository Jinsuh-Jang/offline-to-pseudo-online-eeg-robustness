from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.augmentation import (
    AmplitudeScale,
    AugmentedDataLoader,
    BandstopFilter,
    ChannelsDropout,
    ChannelsReref,
    ChannelsShuffle,
    FTSurrogate,
    FrequencyShift,
    GaussianNoise,
    MaskEncoding,
    Mixup,
    SegmentationReconstruction,
    SignFlip,
    SmoothTimeMask,
    TimeReverse,
)
from braindecode.util import set_random_seeds
from skorch.callbacks import Callback, EarlyStopping, EpochScoring
from skorch.dataset import unpack_data
from skorch.helper import predefined_split
from skorch.utils import to_device
from torch.utils.data import DataLoader, TensorDataset

from .configs import ModelSpec, TrainConfig
from .data import split_train_valid, to_braindecode_dataset
from .models import build_model
from .normalization import normalize_split


class EarlyStoppingWithMinEpochs(EarlyStopping):
    # 최소 epoch 이전 early stopping 방지
    def __init__(self, min_epochs: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = min_epochs

    def on_epoch_end(self, net, **kwargs):
        if len(net.history) < self.min_epochs:
            return
        super().on_epoch_end(net, **kwargs)


class TrainLossEval(Callback):
    # Learning curve용 train loss 재계산
    def on_epoch_end(self, net, dataset_train=None, **kwargs):
        if dataset_train is None:
            return
        iterator = net.get_iterator(dataset_train, training=False)
        total_loss = 0.0
        total_n = 0
        for batch in iterator:
            x_batch, y_batch = unpack_data(batch)
            y_batch = to_device(y_batch, net.device)
            y_pred = net.evaluation_step(batch, training=False)
            loss = net.get_loss(y_pred, y_batch, X=x_batch, training=False)
            batch_n = int(len(y_batch))
            total_loss += float(loss.item()) * batch_n
            total_n += batch_n
        if total_n:
            net.history.record("train_loss_eval", total_loss / total_n)


@dataclass
class FitResult:
    # subject/task 단위 학습 결과
    train_candidate_n: int
    train_n: int
    valid_n: int
    test_n: int
    seed: int
    test_acc: float
    test_loss: float
    best_epoch: int
    best_val_loss: float
    best_val_acc: float | None
    epochs_ran: int
    history: list[dict]
    model_state_dict: dict | None = None


# random seed 일괄 고정
def set_all_seeds(seed: int, cuda: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_random_seeds(seed=seed, cuda=cuda)
    if cuda:
        torch.cuda.manual_seed_all(seed)


# skorch history를 JSON 저장용 list로 정리
def history_rows(clf: EEGClassifier) -> list[dict]:
    rows: list[dict] = []
    for row in clf.history:
        valid_acc = row.get("valid_acc_explicit", row.get("valid_acc"))
        train_loss = row.get("train_loss_eval", row.get("train_loss", np.nan))
        rows.append(
            {
                "epoch": int(row["epoch"]),
                "train_loss": float(train_loss),
                "valid_loss": float(row.get("valid_loss", np.nan)),
                "valid_acc": float(valid_acc) if valid_acc is not None else None,
            }
        )
    return rows


# validation loss 최소 epoch 선택
def best_from_history(history: list[dict], min_epochs: int) -> tuple[int, float, float | None]:
    selectable = [row for row in history if int(row["epoch"]) >= min_epochs]
    best = min(selectable, key=lambda row: float(row["valid_loss"]))
    return int(best["epoch"]), float(best["valid_loss"]), best.get("valid_acc")


# Held-out test set 직접 평가
def evaluate_with_logits(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[float, float]:
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            loss = criterion(logits, batch_y)
            total_loss += float(loss.item()) * int(batch_x.shape[0])
            preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    return total_loss / len(dataset), float((y_pred == y_true).mean())


# optimizer 이름을 PyTorch class로 변환
def optimizer_class(name: str) -> type[torch.optim.Optimizer]:
    normalized = name.strip().lower()
    if normalized == "adam":
        return torch.optim.Adam
    if normalized == "adamw":
        return torch.optim.AdamW
    raise ValueError(f"Unsupported optimizer: {name}. Use Adam or AdamW.")


# Braindecode augmentation transform 생성
def build_augmentation(name: str, sfreq: int, seed: int):
    normalized = name.strip().lower()
    if normalized in {"none", "off", ""}:
        return None
    if normalized == "gaussiannoise":
        return GaussianNoise(probability=0.5, std=0.05, random_state=seed)
    if normalized == "amplitudescale":
        return AmplitudeScale(probability=0.5, interval=(0.8, 1.25), random_state=seed)
    if normalized == "channelsdropout":
        return ChannelsDropout(probability=0.5, p_drop=0.1, random_state=seed)
    if normalized == "channelsshuffle":
        return ChannelsShuffle(probability=0.5, p_shuffle=0.1, random_state=seed)
    if normalized == "channelsreref":
        return ChannelsReref(probability=0.5, random_state=seed)
    if normalized == "smoothtimemask":
        return SmoothTimeMask(probability=0.5, mask_len_samples=100, random_state=seed)
    if normalized == "frequencyshift":
        return FrequencyShift(probability=0.5, sfreq=sfreq, max_delta_freq=1.0, random_state=seed)
    if normalized == "ftsurrogate":
        return FTSurrogate(probability=0.5, phase_noise_magnitude=0.5, random_state=seed)
    if normalized == "bandstopfilter":
        return BandstopFilter(probability=0.5, sfreq=sfreq, bandwidth=1.0, random_state=seed)
    if normalized == "timereverse":
        return TimeReverse(probability=0.5, random_state=seed)
    if normalized == "signflip":
        return SignFlip(probability=0.5, random_state=seed)
    if normalized == "mixup":
        return Mixup(alpha=0.2, random_state=seed)
    if normalized == "segmentationreconstruction":
        return SegmentationReconstruction(probability=0.5, n_segments=4, random_state=seed)
    if normalized == "maskencoding":
        return MaskEncoding(probability=0.5, max_mask_ratio=0.1, n_segments=4, random_state=seed)
    raise ValueError(f"Unsupported augmentation: {name}")


# 단일 subject/task 학습 및 평가
def fit_and_evaluate(
    x_train_all: np.ndarray,
    y_train_all: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    channels: list[str],
    sfreq: int,
    model_spec: ModelSpec,
    config: TrainConfig,
    seed: int,
) -> FitResult:
    device = "cuda" if config.device == "auto" and torch.cuda.is_available() else config.device
    if device == "auto":
        device = "cpu"
    set_all_seeds(seed, cuda=(device == "cuda"))

    x_train, y_train, x_valid, y_valid = split_train_valid(
        x_train_all,
        y_train_all,
        config.val_ratio,
        seed,
    )
    x_train, x_valid, x_test = normalize_split(
        x_train,
        x_valid,
        x_test,
        mode=config.normalization,
    )

    ds_train = to_braindecode_dataset(x_train, y_train, channels, sfreq)
    ds_valid = to_braindecode_dataset(x_valid, y_valid, channels, sfreq)

    model = build_model(
        model_spec,
        n_chans=x_train.shape[1],
        n_outputs=int(np.max(y_train_all)) + 1,
        n_times=x_train.shape[2],
        sfreq=sfreq,
    )

    early_stop = EarlyStoppingWithMinEpochs(
        min_epochs=config.min_epochs,
        monitor="valid_loss",
        patience=config.patience,
        lower_is_better=True,
        load_best=True,
    )
    valid_acc = EpochScoring(
        scoring="accuracy",
        on_train=False,
        name="valid_acc_explicit",
        lower_is_better=False,
    )
    callbacks = [
        ("valid_acc_explicit", valid_acc),
        ("early_stopping", early_stop),
    ]
    if config.record_train_loss_eval:
        callbacks.insert(1, ("train_loss_eval", TrainLossEval()))

    augmentation = build_augmentation(config.augmentation, sfreq=sfreq, seed=seed)
    classifier_kwargs = {}
    if augmentation is not None:
        # Augmentation은 train iterator에만 적용
        classifier_kwargs.update(
            {
                "iterator_train": AugmentedDataLoader,
                "iterator_train__transforms": augmentation,
                "iterator_train__device": device,
            }
        )

    clf = EEGClassifier(
        model,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=optimizer_class(config.optimizer),
        optimizer__lr=config.lr,
        optimizer__weight_decay=config.weight_decay,
        train_split=predefined_split(ds_valid),
        batch_size=config.batch_size,
        iterator_train__drop_last=False,
        max_epochs=config.max_epochs,
        device=device,
        classes=sorted(np.unique(y_train_all).tolist()),
        callbacks=callbacks,
        verbose=0,
        **classifier_kwargs,
    )
    clf.fit(ds_train, y=None, epochs=config.max_epochs)

    # Held-out test는 augmentation 없이 raw x_test로 평가
    test_loss, test_acc = evaluate_with_logits(
        clf.module_,
        x_test,
        y_test,
        batch_size=config.batch_size,
        device=device,
    )
    hist = history_rows(clf)
    best_epoch, best_loss, best_acc = best_from_history(hist, config.min_epochs)
    state_dict = {key: value.detach().cpu() for key, value in clf.module_.state_dict().items()}
    return FitResult(
        train_candidate_n=int(len(y_train_all)),
        train_n=int(len(y_train)),
        valid_n=int(len(y_valid)),
        test_n=int(len(y_test)),
        seed=int(seed),
        test_acc=test_acc,
        test_loss=test_loss,
        best_epoch=best_epoch,
        best_val_loss=best_loss,
        best_val_acc=best_acc,
        epochs_ran=len(hist),
        history=hist,
        model_state_dict=state_dict,
    )
