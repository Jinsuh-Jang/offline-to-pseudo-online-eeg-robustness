from __future__ import annotations

import argparse
import ast
import json
import re
import warnings
from dataclasses import replace
from pathlib import Path

from .configs import TASKS, TrainConfig, get_model_spec
from .data import day1_cv_folds, subjects
from .models import model_options_text
from .reports import result_path_for_run, save_learning_curve, summarize_results, upsert_subject_task, write_json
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


# Day1 offline CV CLI 옵션
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Day1 offline stratified 10-fold CV.")
    parser.add_argument("--model", required=True)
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


# Day1 전체 trial 기반 stratified 10-fold CV 실행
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
    stem = f"Day1CV_{model_spec.display_name}_hybrid{kwargs_suffix}{aug_suffix}"
    out_path, rows = result_path_for_run(
        config.output_root,
        model_spec.display_name,
        stem,
        append_existing=args.append_existing,
    )
    out_dir = out_path.parent

    for subject_idx, subject in enumerate(subjects(config)):
        for task_idx, (task_name, task_labels) in enumerate(task_items):
            seed = config.seed + subject_idx * config.seed_task_stride + task_idx
            print(
                f"[run] Day1CV {model_spec.display_name} {subject} {task_name} "
                f"seed={seed} aug={args.augmentation}",
                flush=True,
            )
            existing_row = next((row for row in rows if row.get("subject") == subject and row.get("task") == task_name), None)
            existing_folds = existing_row.get("folds", []) if existing_row else []
            completed_folds = {int(row["fold"]) for row in existing_folds if "fold" in row}
            # 긴 CV 실험은 중간 종료가 잦을 수 있으므로 fold 단위로 재개 가능하게 한다.
            if len(completed_folds) >= 10 and existing_row and existing_row.get("status") == "processed":
                print(f"[skip-existing] Day1CV {model_spec.display_name} {subject} {task_name}", flush=True)
                continue
            try:
                arrays, cv = day1_cv_folds(config.data_root, subject, task_name, seed)
            except FileNotFoundError as exc:
                upsert_subject_task(rows, {"status": "skipped", "subject": subject, "task": task_name, "reason": str(exc)})
                write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
                continue
            fold_rows = list(existing_folds)
            for fold_idx, (train_valid_idx, test_idx) in enumerate(cv.split(arrays.x, arrays.y), start=1):
                if fold_idx in completed_folds:
                    print(f"  [skip-existing-fold] {subject} {task_name} fold={fold_idx}/10", flush=True)
                    continue
                fold_seed = seed * 100 + fold_idx
                print(
                    f"  [fold] {subject} {task_name} fold={fold_idx}/10 "
                    f"train_valid={len(train_valid_idx)} test={len(test_idx)}",
                    flush=True,
                )
                fit = fit_and_evaluate(
                    arrays.x[train_valid_idx],
                    arrays.y[train_valid_idx],
                    arrays.x[test_idx],
                    arrays.y[test_idx],
                    arrays.channels,
                    arrays.sfreq,
                    model_spec,
                    config,
                    fold_seed,
                )
                curve_path = None
                if args.plot_curves:
                    curve_path = save_learning_curve(
                        fit.history,
                        out_dir,
                        f"Day1CV_{subject}_{task_name}_fold{fold_idx:02d}",
                        fit.best_epoch,
                    )
                # fold 하나가 끝날 때마다 JSON을 갱신해 블루스크린/강제종료 이후에도 이어갈 수 있다.
                fold_rows.append(
                    {
                        "fold": fold_idx,
                        "seed": fit.seed,
                        "train_valid_n": int(len(train_valid_idx)),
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
                        "history": fit.history,
                    }
                )
                print(
                    f"  [done-fold] {subject} {task_name} fold={fold_idx}/10 "
                    f"epoch={fit.best_epoch} acc={fit.test_acc:.4f} loss={fit.test_loss:.4f} "
                    f"epochs_ran={fit.epochs_ran}",
                    flush=True,
                )
                partial_row = {
                    "status": "partial" if len(fold_rows) < 10 else "processed",
                    "subject": subject,
                    "task": task_name,
                    "labels": list(task_labels),
                    "completed_folds": len(fold_rows),
                    "test_acc": sum(row["test_acc"] for row in fold_rows) / len(fold_rows),
                    "test_loss": sum(row["test_loss"] for row in fold_rows) / len(fold_rows),
                    "best_epoch": sum(row["best_epoch"] for row in fold_rows) / len(fold_rows),
                    "folds": fold_rows,
                }
                upsert_subject_task(rows, partial_row)
                write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
            if fold_rows:
                upsert_subject_task(
                    rows,
                    {
                        "status": "processed" if len(fold_rows) >= 10 else "partial",
                        "subject": subject,
                        "task": task_name,
                        "labels": list(task_labels),
                        "completed_folds": len(fold_rows),
                        "test_acc": sum(row["test_acc"] for row in fold_rows) / len(fold_rows),
                        "test_loss": sum(row["test_loss"] for row in fold_rows) / len(fold_rows),
                        "best_epoch": sum(row["best_epoch"] for row in fold_rows) / len(fold_rows),
                        "folds": fold_rows,
                    },
                )
            write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
    write_json(out_path, {"config": {**vars(args), "resolved_model_kwargs": model_spec.kwargs}, "results": rows, "summary": summarize_results(rows)})
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
