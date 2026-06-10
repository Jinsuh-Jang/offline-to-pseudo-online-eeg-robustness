from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from braindecode.datasets import create_from_X_y
from sklearn.model_selection import StratifiedKFold, train_test_split

from .configs import DEFAULT_SUBJECTS, TASKS, SplitSpec, TrainConfig


@dataclass
class DayData:
    # 하루 단위 전처리 EEG trial 묶음
    x: np.ndarray
    labels: np.ndarray
    sessions: np.ndarray
    channels: list[str]
    sfreq: int


@dataclass
class TaskArrays:
    # 특정 분류 task에 필요한 trial 배열
    x: np.ndarray
    y: np.ndarray
    sessions: np.ndarray
    label_names: tuple[str, ...]
    channels: list[str]
    sfreq: int


# 실험 대상 피험자 목록
def subjects(config: TrainConfig) -> list[str]:
    return config.subjects or DEFAULT_SUBJECTS


# 하루치 npz 로드 및 MA/MS/WA trial 필터링
def load_day(data_root: Path, subject: str, day: int) -> DayData | None:
    path = data_root / subject / f"{day}Day" / "day_epochs.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        labels = data["label_names"].astype(str)
        keep = np.isin(labels, ["MA", "MS", "WA"])
        return DayData(
            x=data["epochs"][keep].astype(np.float32),
            labels=labels[keep],
            sessions=data["session_ids"][keep].astype(np.int16),
            channels=data["channels"].astype(str).tolist(),
            sfreq=int(data["target_fs"]),
        )


# task 이름을 모델 입력 x/y 배열로 변환
def make_task_arrays(day_data: DayData, task_name: str) -> TaskArrays:
    task_labels = TASKS[task_name]
    label_to_idx = {label: idx for idx, label in enumerate(task_labels)}
    mask = np.isin(day_data.labels, task_labels)
    x = day_data.x[mask]
    label_names = day_data.labels[mask]
    y = np.asarray([label_to_idx[label] for label in label_names], dtype=np.int64)
    return TaskArrays(
        x=x,
        y=y,
        sessions=day_data.sessions[mask],
        label_names=task_labels,
        channels=day_data.channels,
        sfreq=day_data.sfreq,
    )


# 지정 session에 해당하는 trial만 선택
def filter_sessions(arrays: TaskArrays, session_ids: set[int]) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(arrays.sessions, sorted(session_ids))
    return arrays.x[mask], arrays.y[mask]


# 여러 train day를 하나의 학습 후보 데이터로 결합
def combine_train_days(
    data_root: Path,
    subject: str,
    split: SplitSpec,
    task_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    channels: list[str] | None = None
    sfreq: int | None = None
    for day in split.train_days:
        day_data = load_day(data_root, subject, day)
        if day_data is None:
            return np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), [], 0
        arrays = make_task_arrays(day_data, task_name)
        x_day, y_day = filter_sessions(arrays, split.train_sessions)
        if x_day.size:
            x_parts.append(x_day)
            y_parts.append(y_day)
            channels = arrays.channels
            sfreq = arrays.sfreq
    if not x_parts or channels is None or sfreq is None:
        return np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), [], 0
    return np.concatenate(x_parts), np.concatenate(y_parts), channels, sfreq


# 시간 순서를 반영한 pseudo-online train/test split 구성
def make_pseudo_online_split(
    data_root: Path,
    subject: str,
    split: SplitSpec,
    task_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], int]:
    x_train_all, y_train_all, channels, sfreq = combine_train_days(data_root, subject, split, task_name)
    test_day = load_day(data_root, subject, split.test_day)
    if test_day is None:
        return x_train_all, y_train_all, np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), channels, sfreq
    test_arrays = make_task_arrays(test_day, task_name)
    x_test, y_test = filter_sessions(test_arrays, split.test_sessions)
    if not channels:
        channels = test_arrays.channels
        sfreq = test_arrays.sfreq
    return x_train_all, y_train_all, x_test, y_test, channels, sfreq


# train 후보 trial에서 validation set 분리
def split_train_valid(
    x: np.ndarray,
    y: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_idx, valid_idx = train_test_split(
        idx,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=y,
    )
    return x[train_idx], y[train_idx], x[valid_idx], y[valid_idx]


# Day1 session 1~5 전체를 사용하는 offline 10-fold CV 입력 구성
def day1_cv_folds(
    data_root: Path,
    subject: str,
    task_name: str,
    seed: int,
    n_splits: int = 10,
) -> tuple[TaskArrays, StratifiedKFold]:
    day_data = load_day(data_root, subject, 1)
    if day_data is None:
        raise FileNotFoundError(f"Missing Day1 data for {subject}")
    arrays = make_task_arrays(day_data, task_name)
    mask = np.isin(arrays.sessions, [1, 2, 3, 4, 5])
    arrays = TaskArrays(
        x=arrays.x[mask],
        y=arrays.y[mask],
        sessions=arrays.sessions[mask],
        label_names=arrays.label_names,
        channels=arrays.channels,
        sfreq=arrays.sfreq,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return arrays, cv


# numpy trial 배열을 Braindecode Dataset으로 변환
def to_braindecode_dataset(x: np.ndarray, y: np.ndarray, channels: list[str], sfreq: int):
    x_trials = [x[idx] for idx in range(x.shape[0])]
    with mne.use_log_level("ERROR"):
        return create_from_X_y(
            x_trials,
            y,
            sfreq=sfreq,
            ch_names=channels,
            drop_last_window=False,
            window_size_samples=None,
            window_stride_samples=None,
        )
