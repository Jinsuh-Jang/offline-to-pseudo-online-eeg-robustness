from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# 짧은 파일명용 timestamp
def timestamp() -> str:
    return datetime.now().strftime("%m%d_%H%M")


# timestamp 포함 결과 파일 경로 생성
def result_path(output_root: Path, model_display: str, stem: str) -> Path:
    out_dir = output_root / model_display
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{stem}_{timestamp()}.json"


# 같은 stem의 최신 결과 파일 탐색
def latest_result_path(output_root: Path, model_display: str, stem: str) -> Path | None:
    out_dir = output_root / model_display
    files = sorted(out_dir.glob(f"{stem}_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


# 기존 결과 이어쓰기 또는 새 파일 생성
def result_path_for_run(
    output_root: Path,
    model_display: str,
    stem: str,
    append_existing: bool,
) -> tuple[Path, list[dict]]:
    if append_existing:
        latest = latest_result_path(output_root, model_display, stem)
        if latest is not None:
            return latest, load_result_rows(latest)
    return result_path(output_root, model_display, stem), []


# JSON 결과 저장
def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# 기존 JSON에서 결과 row 로드
def load_result_rows(path: Path) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = payload.get("results", [])
    return rows if isinstance(rows, list) else []


# 처리 완료 row 기준 평균 성능 계산
def summarize_results(rows: list[dict]) -> dict:
    processed = [row for row in rows if row.get("status") == "processed"]
    accs = [float(row["test_acc"]) for row in processed]
    losses = [float(row["test_loss"]) for row in processed]
    epochs = [float(row["best_epoch"]) for row in processed]
    return {
        "num_processed": len(processed),
        "num_skipped": len(rows) - len(processed),
        "overall_test_acc": float(np.mean(accs)) if accs else None,
        "overall_test_loss": float(np.mean(losses)) if losses else None,
        "mean_best_epoch": float(np.mean(epochs)) if epochs else None,
    }


# subject/task 중복 판정 key
def subject_task_key(row: dict) -> tuple[str, str]:
    return str(row.get("subject", "")), str(row.get("task", ""))


# 완료 또는 skip 처리된 subject/task 목록
def completed_subject_task_keys(rows: list[dict]) -> set[tuple[str, str]]:
    return {subject_task_key(row) for row in rows if row.get("status") in {"processed", "skipped"}}


# subject/task row 갱신 또는 추가
def upsert_subject_task(rows: list[dict], new_row: dict) -> None:
    key = subject_task_key(new_row)
    for idx, row in enumerate(rows):
        if subject_task_key(row) == key:
            rows[idx] = new_row
            return
    rows.append(new_row)


# Learning curve PNG 저장
def save_learning_curve(history: list[dict], out_dir: Path, name: str, best_epoch: int) -> str:
    curve_dir = out_dir / "learning_curve"
    curve_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    valid_loss = [float(row["valid_loss"]) for row in history]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(epochs, train_loss, label="Train loss", linewidth=1.2)
    ax.plot(epochs, valid_loss, label="Validation loss", linewidth=1.4)
    ax.axvline(best_epoch, color="#c84d4d", linestyle="--", linewidth=1.0, label=f"Best epoch {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(name)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = curve_dir / f"{name}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)
