from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "report_tables" / "split1_augmentation_sweep_trialema_adamw_b64_260527.csv"
OUT_DIR = ROOT / "training_runs" / "augmentation_sweep_split1_trialema_adamw_b64" / "augmentation_barplots"
DATE_TAG = "260527"


def read_rows() -> dict[str, list[dict[str, str]]]:
    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            by_model[row["model"]].append(row)
    return by_model


def pretty_aug(name: str) -> str:
    labels = {
        "none": "No aug.",
        "FrequencyShift": "Freq shift",
        "MaskEncoding": "Mask enc.",
        "SmoothTimeMask": "Time mask",
        "GaussianNoise": "Gauss noise",
        "SignFlip": "Sign flip",
        "BandstopFilter": "Bandstop",
        "FTSurrogate": "FT surrogate",
        "TimeReverse": "Time reverse",
        "SegmentationReconstruction": "Seg recon.",
        "ChannelsShuffle": "Ch shuffle",
        "ChannelsDropout": "Ch dropout",
        "ChannelsReref": "Ch reref",
    }
    return labels.get(name, name)


def plot_model(model: str, rows: list[dict[str, str]]) -> None:
    baseline_row = next((r for r in rows if r["augmentation"] == "none"), None)
    if baseline_row is None:
        raise ValueError(f"{model}: missing none baseline")

    baseline = float(baseline_row["test_acc"]) * 100
    sorted_rows = sorted(rows, key=lambda r: float(r["test_acc"]), reverse=True)

    names = [pretty_aug(r["augmentation"]) for r in sorted_rows]
    accs = [float(r["test_acc"]) * 100 for r in sorted_rows]
    deltas = [acc - baseline for acc in accs]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 24,
            "axes.labelsize": 16,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 12,
        }
    )

    fig, ax = plt.subplots(figsize=(16, 8))
    x = list(range(len(sorted_rows)))
    y_min, y_max = 75.0, 88.0
    width = 0.68

    base_color = "#2F6EA3"
    gain_color = "#88D8F2"
    loss_color = "#5D86AD"
    edge_color = "#1F2A35"

    for i, (acc, delta, row) in enumerate(zip(accs, deltas, sorted_rows)):
        aug = row["augmentation"]
        if aug == "none":
            ax.bar(i, acc - y_min, bottom=y_min, width=width, color=base_color, edgecolor=edge_color, linewidth=0.7)
        elif delta > 0:
            ax.bar(i, baseline - y_min, bottom=y_min, width=width, color=base_color, edgecolor=edge_color, linewidth=0.7)
            ax.bar(i, delta, bottom=baseline, width=width, color=gain_color, edgecolor=edge_color, linewidth=0.7)
        else:
            ax.bar(i, acc - y_min, bottom=y_min, width=width, color=loss_color, edgecolor=edge_color, linewidth=0.7)

        delta_text = f"{delta:+.2f} %p" if aug != "none" else "baseline"
        delta_color = "#1D6F8F" if delta > 0 else ("#4C4C4C" if aug == "none" else "#7A3D3D")
        ax.text(i, y_min - 0.62, delta_text, ha="center", va="top", fontsize=10.2, color=delta_color, clip_on=False)
        ax.text(i, y_min - 1.28, names[i], ha="center", va="top", fontsize=10.2, color="#202020", clip_on=False)

    title = "FBLightConvNet (18 band)" if model == "FBLightConvNet" else model
    ax.set_title(f"{title} - Split1 Augmentation Sweep", fontweight="bold", pad=18)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(x))
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#D7D7D7", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")

    ax.text(
        0.01,
        0.98,
        f"No augmentation baseline: {baseline:.2f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color="#333333",
    )

    fig.subplots_adjust(bottom=0.28, top=0.88, left=0.07, right=0.99)
    safe_model = "FBLightConvNet18band" if model == "FBLightConvNet" else model
    out_base = OUT_DIR / f"{safe_model}_split1_augmentation_barplot_{DATE_TAG}"
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for model, rows in read_rows().items():
        plot_model(model, rows)
        print(f"saved {model}")


if __name__ == "__main__":
    main()
