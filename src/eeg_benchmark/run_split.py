from __future__ import annotations

import argparse
import ast
import json
import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .configs import TASKS, TrainConfig, get_model_spec, get_split_spec
from .data import make_pseudo_online_split, subjects
from .models import model_options_text
from .reports import (
    completed_subject_task_keys,
    result_path_for_run,
    save_learning_curve,
    summarize_results,
    write_json,
)
from .trainer import fit_and_evaluate


# model kwargs 문자열 파싱
def parse_model_kwargs(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            quoted_keys = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', text)
            value = json.loads(quoted_keys)
    if not isinstance(value, dict):
        raise ValueError("--model-kwargs must decode to a dict/object.")
    return value


# pseudo-online split CLI 옵션
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pseudo-online split with Braindecode EEGClassifier.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--tasks", nargs="*", default=None, choices=list(TASKS.keys()))
    parser.add_argument("--model-kwargs", default=None, help="JSON object with Braindecode model kwargs.")
    parser.add_argument("--show-model-options", action="store_true", help="Print selected model signature and exit.")
    parser.add_argument("--normalization", default="train_zscore", choices=["train_zscore", "trial_ema", "none"])
    parser.add_argument(
        "--augmentation",
        default="none",
        choices=[
            "none",
            "GaussianNoise",
            "AmplitudeScale",
            "ChannelsDropout",
            "ChannelsShuffle",
            "ChannelsReref",
            "SmoothTimeMask",
            "FrequencyShift",
            "FTSurrogate",
            "BandstopFilter",
            "TimeReverse",
            "SignFlip",
            "Mixup",
            "SegmentationReconstruction",
            "MaskEncoding",
        ],
    )
    parser.add_argument("--no-train-loss-eval", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", default="Adam", choices=["Adam", "AdamW"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed-task-stride",
        type=int,
        default=4,
        help="Subject seed stride used to create deterministic subject/task seeds.",
    )
    parser.add_argument("--plot-curves", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--only-binary", action="store_true")
    parser.add_argument("--append-existing", action="store_true")
    return parser.parse_args()


# 반복 warning 숨김
def suppress_noisy_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message="Creating the filter banks equally divided.*",
        category=UserWarning,
    )


# split 단위 subject/task 순회 실행
def main() -> None:
    suppress_noisy_warnings()
    args = parse_args()
    config = TrainConfig(
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_epochs=args.min_epochs,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        seed=args.seed,
        seed_task_stride=args.seed_task_stride,
        normalization=args.normalization,
        augmentation=args.augmentation,
        record_train_loss_eval=not args.no_train_loss_eval,
        save_checkpoints=args.save_checkpoints,
    )
    if args.data_root is not None:
        config.data_root = args.data_root.resolve()
    if args.output_root is not None:
        config.output_root = args.output_root.resolve()
    if args.subjects:
        config.subjects = args.subjects
    model_spec = get_model_spec(args.model)
    if args.show_model_options:
        print(model_options_text(model_spec))
        return
    if args.model_kwargs:
        model_spec = replace(model_spec, kwargs=parse_model_kwargs(args.model_kwargs))
    # binary task만 쓰는 연구 흐름에서는 --only-binary로 multiclass를 제외할 수 있다.
    split_spec = get_split_spec(args.split)
    selected_tasks = set(args.tasks) if args.tasks else None
    task_items = [
        (k, v)
        for k, v in TASKS.items()
        if (selected_tasks is None or k in selected_tasks) and (not args.only_binary or len(v) == 2)
    ]

    kwargs_suffix = ""
    if model_spec.kwargs:
        safe = "_".join(f"{key}-{value}" for key, value in sorted(model_spec.kwargs.items()))
        safe = safe.replace(" ", "").replace(":", "-").replace("\\", "").replace("/", "")
        kwargs_suffix = f"_{safe}"
    aug_suffix = "" if args.augmentation == "none" else f"_aug-{args.augmentation}"
    stem = f"{split_spec.name}_{model_spec.display_name}_hybrid{kwargs_suffix}{aug_suffix}"
    out_path, rows = result_path_for_run(
        config.output_root,
        model_spec.display_name,
        stem,
        append_existing=args.append_existing,
    )
    completed = completed_subject_task_keys(rows)
    out_dir = out_path.parent
    for subject_idx, subject in enumerate(subjects(config)):
        for task_idx, (task_name, task_labels) in enumerate(task_items):
            seed = config.seed + subject_idx * config.seed_task_stride + task_idx
            key = (subject, task_name)
            if key in completed:
                print(f"[skip-existing] {split_spec.name} {model_spec.display_name} {subject} {task_name}", flush=True)
                continue
            print(
                f"[run] {split_spec.name} {model_spec.display_name} {subject} {task_name} "
                f"seed={seed} aug={args.augmentation}",
                flush=True,
            )
            x_train, y_train, x_test, y_test, channels, sfreq = make_pseudo_online_split(
                config.data_root,
                subject,
                split_spec,
                task_name,
            )
            # 피험자별로 특정 class가 빠진 경우는 평균을 오염시키지 않도록 skip으로 기록한다.
            if x_train.size == 0 or x_test.size == 0 or len(np.unique(y_train)) < len(task_labels) or len(np.unique(y_test)) < len(task_labels):
                rows.append({"status": "skipped", "subject": subject, "task": task_name, "reason": "missing classes or samples"})
                completed.add(key)
                write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
                continue
            fit = fit_and_evaluate(x_train, y_train, x_test, y_test, channels, sfreq, model_spec, config, seed)
            curve_path = None
            if args.plot_curves:
                curve_path = save_learning_curve(fit.history, out_dir, f"{split_spec.name}_{subject}_{task_name}", fit.best_epoch)
            checkpoint_path = None
            if args.save_checkpoints:
                # checkpoint에는 모델 재구성에 필요한 shape, split, normalization 정보를 함께 저장한다.
                checkpoint_dir = out_dir / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint_path = checkpoint_dir / f"{split_spec.name}_{model_spec.display_name}_{subject}_{task_name}.pt"
                torch.save(
                    {
                        "model_state_dict": fit.model_state_dict,
                        "model": model_spec.display_name,
                        "braindecode_model": model_spec.braindecode_name,
                        "model_kwargs": model_spec.kwargs,
                        "n_bands": model_spec.n_bands,
                        "split": split_spec.name,
                        "subject": subject,
                        "task": task_name,
                        "labels": list(task_labels),
                        "channels": channels,
                        "sfreq": int(sfreq),
                        "n_chans": int(x_train.shape[1]),
                        "n_times": int(x_train.shape[2]),
                        "n_outputs": int(len(task_labels)),
                        "normalization": args.normalization,
                        "augmentation": args.augmentation,
                        "val_ratio": args.val_ratio,
                        "seed": fit.seed,
                        "best_epoch": fit.best_epoch,
                        "test_acc": fit.test_acc,
                        "test_loss": fit.test_loss,
                    },
                    checkpoint_path,
                )
            rows.append(
                {
                    "status": "processed",
                    "subject": subject,
                    "task": task_name,
                    "labels": list(task_labels),
                    "seed": fit.seed,
                    "train_candidate_n": fit.train_candidate_n,
                    "train_n": fit.train_n,
                    "valid_n": fit.valid_n,
                    "test_n": fit.test_n,
                    "test_acc": fit.test_acc,
                    "test_loss": fit.test_loss,
                    "best_epoch": fit.best_epoch,
                    "best_val_loss": fit.best_val_loss,
                    "best_val_acc": fit.best_val_acc,
                    "epochs_ran": fit.epochs_ran,
                    "learning_curve": curve_path,
                    "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
                    "history": fit.history,
                }
            )
            completed.add(key)
            write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
            print(
                f"[done-task] {split_spec.name} {model_spec.display_name} {subject} {task_name} "
                f"epoch={fit.best_epoch} acc={fit.test_acc:.4f} loss={fit.test_loss:.4f} "
                f"epochs_ran={fit.epochs_ran}",
                flush=True,
            )
    write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
