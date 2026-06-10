from __future__ import annotations

import numpy as np
from braindecode.preprocessing import exponential_moving_standardize


# Train 통계 기반 channel-wise z-score
def train_zscore(
    x_train: np.ndarray,
    *arrays: np.ndarray,
) -> tuple[np.ndarray, ...]:
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = x_train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return tuple(((x - mean) / std).astype(np.float32) for x in arrays)


# Trial 단위 exponential moving standardization
def trial_ema(x: np.ndarray, factor_new: float = 0.001, eps: float = 1e-4) -> np.ndarray:
    out = x.astype(np.float32).copy()
    for idx in range(out.shape[0]):
        out[idx] = exponential_moving_standardize(out[idx], factor_new=factor_new, eps=eps)
    return out


# 선택한 normalization mode 적용
def normalize_split(
    x_train: np.ndarray,
    x_valid: np.ndarray,
    x_test: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode == "train_zscore":
        return train_zscore(x_train, x_train, x_valid, x_test)
    if mode == "trial_ema":
        return trial_ema(x_train), trial_ema(x_valid), trial_ema(x_test)
    if mode == "none":
        return x_train.astype(np.float32), x_valid.astype(np.float32), x_test.astype(np.float32)
    raise ValueError(f"Unknown normalization mode: {mode}")
