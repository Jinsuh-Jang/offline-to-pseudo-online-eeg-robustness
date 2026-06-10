from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


# checkpoint 기반 held-out test 재평가
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on its held-out split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit("PyTorch is required. Install dependencies with: pip install -e .") from exc

    from eeg_benchmark.configs import TrainConfig, get_model_spec, get_split_spec
    from eeg_benchmark.data import make_pseudo_online_split, split_train_valid
    from eeg_benchmark.models import build_model
    from eeg_benchmark.normalization import normalize_split
    from eeg_benchmark.trainer import evaluate_with_logits

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    # checkpoint에는 모델 구조와 split 재현에 필요한 최소 정보가 함께 들어 있다.
    model_name = checkpoint["model"]
    split_name = checkpoint["split"]
    subject = checkpoint["subject"]
    task = checkpoint["task"]
    seed = int(checkpoint["seed"])
    normalization = checkpoint.get("normalization", "train_zscore")
    val_ratio = float(checkpoint.get("val_ratio", 0.10))

    data_root = args.data_root or TrainConfig().data_root
    batch_size = args.batch_size or 32
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    model_spec = get_model_spec(model_name)
    model_spec = replace(model_spec, kwargs=checkpoint.get("model_kwargs", {}))
    split_spec = get_split_spec(split_name)

    # 학습 당시와 같은 subject/split/task 데이터를 다시 만들고, train 기준 정규화를 재적용한다.
    x_train_all, y_train_all, x_test, y_test, channels, sfreq = make_pseudo_online_split(
        data_root,
        subject,
        split_spec,
        task,
    )
    x_train, y_train, x_valid, y_valid = split_train_valid(
        x_train_all,
        y_train_all,
        val_ratio=val_ratio,
        seed=seed,
    )
    _, _, x_test = normalize_split(x_train, x_valid, x_test, normalization)

    # 저장된 state_dict를 같은 Braindecode 모델 구조에 적재한 뒤 raw-logit 기준 loss를 계산한다.
    model = build_model(
        model_spec,
        n_chans=int(checkpoint["n_chans"]),
        n_outputs=int(checkpoint["n_outputs"]),
        n_times=int(checkpoint["n_times"]),
        sfreq=int(checkpoint["sfreq"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    test_loss, test_acc = evaluate_with_logits(model, x_test, y_test, batch_size=batch_size, device=device)
    print(f"checkpoint: {args.checkpoint}")
    print(f"model: {model_name}")
    print(f"split: {split_name}")
    print(f"subject: {subject}")
    print(f"task: {task}")
    print(f"test_acc: {test_acc:.4f}")
    print(f"test_loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()
