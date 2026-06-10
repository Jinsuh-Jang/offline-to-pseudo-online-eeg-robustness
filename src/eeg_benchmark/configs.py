from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "preprocessed"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "runs"

DEFAULT_SUBJECTS = [
    "LYS",
    "KSU",
    "CHR",
    "LJY",
    "LHT",
    "CSI",
    "JJH",
    "YYD",
    "LJH",
    "CEY",
    "MJW",
    "PJH",
    "YDJ",
    "LHAN",
]

BINARY_TASKS = {
    "MA_vs_MS": ("MA", "MS"),
    "MA_vs_WA": ("MA", "WA"),
    "WA_vs_MS": ("WA", "MS"),
}
TASKS = dict(BINARY_TASKS)

MODEL_SPECS = [
    ("EEGSimpleConv", "EEGSimpleConv", None),
    ("EEGConvolutionNet", "EEGSimpleConv", None),
    ("IFNet", "IFNet", None),
    ("FBCNet", "FBCNet", None),
    ("FBLightConvNet", "FBLightConvNet", None),
    ("FBLightConvNet18band", "FBLightConvNet", 18),
    ("FBMSNet", "FBMSNet", None),
    ("MSVTNet", "MSVTNet", None),
    ("EEGNeX", "EEGNeX", None),
    ("SCCNet", "SCCNet", None),
    ("AttentionBaseNet", "AttentionBaseNet", None),
    ("EEGInceptionMI", "EEGInceptionMI", None),
    ("SincShallowNet", "SincShallowNet", None),
    ("ShallowFBCSPNet", "ShallowFBCSPNet", None),
    ("EEGTCNet", "EEGTCNet", None),
    ("EEGInceptionERP", "EEGInceptionERP", None),
    ("EEGITNet", "EEGITNet", None),
    ("Deep4Net", "Deep4Net", None),
    ("TIDNet", "TIDNet", None),
    ("CTNet", "CTNet", None),
    ("ATCNet", "ATCNet", None),
    ("EEGMiner", "EEGMiner", None),
    ("SyncNet", "SyncNet", None),
    ("SPARCNet", "SPARCNet", None),
]

SPLITS = {
    "Split0": {"train_days": (1,), "train_sessions": {1, 2, 3}, "test_day": 1, "test_sessions": {4, 5}},
    "Split1": {"train_days": (2,), "train_sessions": {1, 2, 3}, "test_day": 2, "test_sessions": {4, 5}},
    "Split2": {"train_days": (2,), "train_sessions": {1, 2, 3}, "test_day": 3, "test_sessions": {4, 5}},
    "Split3": {"train_days": (3,), "train_sessions": {1, 2, 3}, "test_day": 3, "test_sessions": {6, 7}},
    "Split4": {"train_days": (3, 2), "train_sessions": {1, 2, 3}, "test_day": 3, "test_sessions": {8, 9}},
}


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    braindecode_name: str
    n_bands: int | None = None
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SplitSpec:
    name: str
    train_days: tuple[int, ...]
    train_sessions: set[int]
    test_day: int
    test_sessions: set[int]


@dataclass
class TrainConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    subjects: list[str] | None = None
    max_epochs: int = 500
    patience: int = 100
    min_epochs: int = 1
    val_ratio: float = 0.10
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "Adam"
    seed: int = 42
    seed_task_stride: int = 4
    normalization: str = "train_zscore"  # train_zscore, trial_ema, none
    augmentation: str = "none"
    record_train_loss_eval: bool = True
    device: str = "auto"
    log_every: int = 50
    save_checkpoints: bool = False


def get_model_spec(display_name: str) -> ModelSpec:
    for display, model_name, n_bands in MODEL_SPECS:
        if display == display_name:
            return ModelSpec(display, model_name, n_bands)
    raise ValueError(f"Unknown model: {display_name}")


def get_split_spec(split_name: str) -> SplitSpec:
    if split_name not in SPLITS:
        raise ValueError(f"Unknown split: {split_name}")
    raw = SPLITS[split_name]
    return SplitSpec(name=split_name, **raw)
