from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = ROOT / "results" / "model_benchmark"
REPORT_DIR = ROOT / "report_tables"
PLOT_DIR = BENCHMARK_ROOT / "accuracy_barplots"
DATE_TAG = "260527"


@dataclass(frozen=True)
class ModelMetrics:
    model: str
    day1cv_acc: float
    split0_acc: float
    split1_acc: float
    split14_mean_acc: float


def latest_json(model_dir: Path, prefix: str) -> Path | None:
    files = sorted(model_dir.glob(f"{prefix}*.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def read_summary_acc(path: Path) -> float | None:
    data = json.loads(path.read_text(encoding="utf-8"))
    overall = data.get("summary", {}).get("binary_overall") or data.get("summary", {}).get("overall")
    if not overall:
        return None
    acc = overall.get("mean_heldout_test_acc")
    return None if acc is None else float(acc)


def collect_metrics() -> list[ModelMetrics]:
    rows: list[ModelMetrics] = []
    for model_dir in sorted(p for p in BENCHMARK_ROOT.iterdir() if p.is_dir()):
        model = model_dir.name
        if model.startswith("accuracy_"):
            continue

        day1cv_file = latest_json(model_dir, "Day1CV_")
        split0_file = latest_json(model_dir, "Split0_")
        split1_file = latest_json(model_dir, "Split1_")
        if day1cv_file is None or split0_file is None or split1_file is None:
            continue

        day1cv_acc = read_summary_acc(day1cv_file)
        split0_acc = read_summary_acc(split0_file)
        split1_acc = read_summary_acc(split1_file)
        if day1cv_acc is None or split0_acc is None or split1_acc is None:
            continue

        split_accs = []
        for split in ("Split1_", "Split2_", "Split3_", "Split4_"):
            split_file = latest_json(model_dir, split)
            if split_file is None:
                break
            acc = read_summary_acc(split_file)
            if acc is None:
                break
            split_accs.append(acc)
        if len(split_accs) != 4:
            continue

        rows.append(
            ModelMetrics(
                model=model,
                day1cv_acc=day1cv_acc,
                split0_acc=split0_acc,
                split1_acc=split1_acc,
                split14_mean_acc=sum(split_accs) / len(split_accs),
            )
        )
    return rows


def write_drop_table(rows: list[ModelMetrics], split_name: str, out_path: Path) -> None:
    split_attr = "split0_acc" if split_name == "Split0" else "split1_acc"
    fieldnames = [
        "model",
        "rank_by_split1_4_mean",
        "split1_4_mean_acc",
        "day1cv_acc",
        f"{split_name.lower()}_acc",
        "drop_pp_cv_minus_split",
        "change_pp_split_minus_cv",
        "retention_ratio_split_over_cv",
    ]
    ranked = sorted(rows, key=lambda r: r.split14_mean_acc, reverse=True)
    rank_map = {r.model: i + 1 for i, r in enumerate(ranked)}
    table_rows = []
    for r in sorted(rows, key=lambda r: getattr(r, split_attr) - r.day1cv_acc, reverse=True):
        split_acc = getattr(r, split_attr)
        table_rows.append(
            {
                "model": r.model,
                "rank_by_split1_4_mean": rank_map[r.model],
                "split1_4_mean_acc": f"{r.split14_mean_acc:.4f}",
                "day1cv_acc": f"{r.day1cv_acc:.4f}",
                f"{split_name.lower()}_acc": f"{split_acc:.4f}",
                "drop_pp_cv_minus_split": f"{(r.day1cv_acc - split_acc) * 100:.2f}",
                "change_pp_split_minus_cv": f"{(split_acc - r.day1cv_acc) * 100:.2f}",
                "retention_ratio_split_over_cv": f"{split_acc / r.day1cv_acc:.4f}",
            }
        )

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)


def top10_without_outliers(rows: list[ModelMetrics]) -> list[ModelMetrics]:
    excluded = {"SPARCNet", "AttentionBaseNet"}
    filtered = [r for r in rows if r.model not in excluded]
    return sorted(filtered, key=lambda r: r.split14_mean_acc, reverse=True)[:10]


def plot_top10_split(rows: list[ModelMetrics], split_name: str, out_base: Path) -> None:
    top10 = top10_without_outliers(rows)
    split_getter = (lambda r: r.split0_acc) if split_name == "Split0" else (lambda r: r.split1_acc)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 22,
            "axes.labelsize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    colors = [
        "#4F5DA8",
        "#5C83B1",
        "#7BC6D1",
        "#35A8BE",
        "#258F9E",
        "#7B6FBB",
        "#6097A7",
        "#93C9B7",
        "#446B8F",
        "#2A6F7F",
    ]

    for i, r in enumerate(top10):
        x = (split_getter(r) - r.day1cv_acc) * 100
        y = split_getter(r) * 100
        label_offset = (8, 7)
        label_va = "baseline"
        label_ha = "left"
        if split_name == "Split1" and r.model in {"FBLightConvNet", "FBLightConvNet18band"}:
            label_offset = (-8, -9)
            label_va = "top"
            label_ha = "left"
        ax.scatter(
            x,
            y,
            s=190,
            color=colors[i % len(colors)],
            edgecolor="#202020",
            linewidth=0.9,
            zorder=3,
        )
        ax.annotate(
            r.model,
            (x, y),
            xytext=label_offset,
            textcoords="offset points",
            fontsize=12,
            weight="semibold" if i < 3 else "normal",
            ha=label_ha,
            va=label_va,
        )
    ax.axvline(0, color="#333333", linewidth=1.1)
    ax.grid(axis="both", color="#D8D8D8", linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_title(f"Day1 Offline CV to {split_name}", fontweight="bold", pad=16)
    ax.set_xlabel("Accuracy change vs Day1 10-fold CV (percentage points)\nright = smaller decrease")
    ax.set_ylabel(f"{split_name} Accuracy (%)")
    ax.set_xlim(-10.0, 0.0)
    ax.set_ylim(75.0, 87.0)
    ax.set_xticks([-10, -8, -6, -4, -2, 0])
    ax.set_yticks([75, 77, 79, 81, 83, 85, 87])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")

    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def write_top10_table(rows: list[ModelMetrics], out_path: Path) -> None:
    top10 = sorted(rows, key=lambda r: r.split14_mean_acc, reverse=True)[:10]
    fieldnames = [
        "rank_by_split1_4_mean",
        "model",
        "split1_4_mean_acc",
        "day1cv_acc",
        "split0_acc",
        "split0_change_pp",
        "split1_acc",
        "split1_change_pp",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(top10, start=1):
            writer.writerow(
                {
                    "rank_by_split1_4_mean": i,
                    "model": r.model,
                    "split1_4_mean_acc": f"{r.split14_mean_acc:.4f}",
                    "day1cv_acc": f"{r.day1cv_acc:.4f}",
                    "split0_acc": f"{r.split0_acc:.4f}",
                    "split0_change_pp": f"{(r.split0_acc - r.day1cv_acc) * 100:.2f}",
                    "split1_acc": f"{r.split1_acc:.4f}",
                    "split1_change_pp": f"{(r.split1_acc - r.day1cv_acc) * 100:.2f}",
                }
            )


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)

    rows = collect_metrics()
    write_drop_table(rows, "Split0", REPORT_DIR / f"day1cv_vs_split0_accuracy_drop_{DATE_TAG}.csv")
    write_drop_table(rows, "Split1", REPORT_DIR / f"day1cv_vs_split1_accuracy_drop_{DATE_TAG}.csv")
    write_top10_table(rows, REPORT_DIR / f"top10_day1cv_split0_split1_drop_{DATE_TAG}.csv")
    plot_top10_split(rows, "Split0", PLOT_DIR / f"00_top10_cv_drop_split0_{DATE_TAG}")
    plot_top10_split(rows, "Split1", PLOT_DIR / f"00_top10_cv_drop_split1_{DATE_TAG}")

    print(f"models_with_cv_split0_split1={len(rows)}")
    print("top10:")
    for i, r in enumerate(sorted(rows, key=lambda r: r.split14_mean_acc, reverse=True)[:10], start=1):
        print(
            f"{i:02d} {r.model:20s} split1-4={r.split14_mean_acc:.4f} "
            f"cv={r.day1cv_acc:.4f} split0={r.split0_acc:.4f} split1={r.split1_acc:.4f}"
        )


if __name__ == "__main__":
    main()
