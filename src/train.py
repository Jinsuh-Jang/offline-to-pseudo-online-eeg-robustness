from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


# config 값을 리스트로 통일
def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


# YAML 값을 CLI flag로 변환
def add_flag(command: list[str], flag: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value:
            command.append(flag)
        return
    if isinstance(value, list):
        if value:
            command.append(flag)
            command.extend(str(item) for item in value)
        return
    command.extend([flag, str(value)])


# 내부 학습 명령 실행
def run_command(command: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    print("[command]", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


# pseudo-online split 학습 명령 구성
def build_split_command(config: dict, model: str, split: str) -> list[str]:
    command = [sys.executable, "-m", "eeg_benchmark.run_split", "--model", model, "--split", split]
    add_flag(command, "--data-root", config.get("data_root"))
    add_flag(command, "--output-root", config.get("output_root"))
    add_flag(command, "--subjects", config.get("subjects"))
    add_flag(command, "--tasks", config.get("tasks"))
    add_flag(command, "--model-kwargs", config.get("model_kwargs"))
    add_flag(command, "--normalization", config.get("normalization"))
    add_flag(command, "--augmentation", config.get("augmentation"))
    add_flag(command, "--max-epochs", config.get("max_epochs"))
    add_flag(command, "--patience", config.get("patience"))
    add_flag(command, "--min-epochs", config.get("min_epochs"))
    add_flag(command, "--val-ratio", config.get("val_ratio"))
    add_flag(command, "--batch-size", config.get("batch_size"))
    add_flag(command, "--lr", config.get("lr"))
    add_flag(command, "--weight-decay", config.get("weight_decay"))
    add_flag(command, "--optimizer", config.get("optimizer"))
    add_flag(command, "--seed", config.get("seed"))
    add_flag(command, "--seed-task-stride", config.get("seed_task_stride"))
    add_flag(command, "--plot-curves", config.get("plot_curves"))
    add_flag(command, "--save-checkpoints", config.get("save_checkpoints"))
    add_flag(command, "--append-existing", config.get("append_existing"))
    if not config.get("record_train_loss_eval", True):
        command.append("--no-train-loss-eval")
    return command


# Day1 offline CV 학습 명령 구성
def build_day1_cv_command(config: dict, model: str) -> list[str]:
    command = [sys.executable, "-m", "eeg_benchmark.run_day1_cv", "--model", model]
    add_flag(command, "--data-root", config.get("data_root"))
    add_flag(command, "--output-root", config.get("output_root"))
    add_flag(command, "--subjects", config.get("subjects"))
    add_flag(command, "--tasks", config.get("tasks"))
    add_flag(command, "--model-kwargs", config.get("model_kwargs"))
    add_flag(command, "--normalization", config.get("normalization"))
    add_flag(command, "--augmentation", config.get("augmentation"))
    add_flag(command, "--max-epochs", config.get("max_epochs"))
    add_flag(command, "--patience", config.get("patience"))
    add_flag(command, "--min-epochs", config.get("min_epochs"))
    add_flag(command, "--val-ratio", config.get("val_ratio"))
    add_flag(command, "--batch-size", config.get("batch_size"))
    add_flag(command, "--lr", config.get("lr"))
    add_flag(command, "--weight-decay", config.get("weight_decay"))
    add_flag(command, "--optimizer", config.get("optimizer"))
    add_flag(command, "--seed", config.get("seed"))
    add_flag(command, "--seed-task-stride", config.get("seed_task_stride"))
    add_flag(command, "--plot-curves", config.get("plot_curves"))
    add_flag(command, "--append-existing", config.get("append_existing"))
    if not config.get("record_train_loss_eval", True):
        command.append("--no-train-loss-eval")
    return command


# YAML config 기반 학습 진입점
def main() -> None:
    parser = argparse.ArgumentParser(description="Train EEG mental task models from a YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise SystemExit("PyYAML is required. Install dependencies with: pip install -e .") from exc

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    protocol = config.get("protocol", "split")
    models = as_list(config.get("model") or config.get("models"))
    if not models:
        raise ValueError("Config must define 'model' or 'models'.")

    if protocol == "day1_cv":
        for model in models:
            run_command(build_day1_cv_command(config, model))
        return

    if protocol != "split":
        raise ValueError("protocol must be either 'split' or 'day1_cv'.")

    splits = as_list(config.get("split") or config.get("splits"))
    if not splits:
        raise ValueError("Split training config must define 'split' or 'splits'.")
    for model in models:
        for split in splits:
            run_command(build_split_command(config, model, split))


if __name__ == "__main__":
    main()
