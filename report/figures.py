"""Regenerate the report figures from the published numeric tables."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK, TEAL = "#163448", "#007973"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def weight_map():
    with (RESULTS / "weights.csv").open(encoding="utf-8") as stream:
        grid = {(float(r["share"]), float(r["interaction"])): float(r["macro_f1"]) * 100
                for r in csv.DictReader(stream)}
    shares = sorted({p[0] for p in grid})
    products = sorted({p[1] for p in grid}, reverse=True)
    z = np.array([[grid[s, p] for s in shares] for p in products])
    fig, ax = plt.subplots(figsize=(6.6, 2.45), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("scores", ["#f1f6fa", "#9fd5d4", "#005854"])
    ax.imshow(z, cmap=cmap, aspect="auto")
    ax.set(xticks=range(len(shares)), xticklabels=shares,
           yticks=range(len(products)), yticklabels=products,
           xlabel="Text share in the additive kernel", ylabel="Interaction weight")
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(z):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                weight="bold" if value == z.max() else "normal",
                color="white" if value > 66.9 else INK)
    fig.savefig(HERE / "weights.png", dpi=300)
    plt.close(fig)


def intervals():
    val = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))["validation"]
    models = val["matched"]
    labels = {"text": "Text only", "image": "Image only", "early": "Early fusion",
              "late": "Late fusion", "interaction": "Initial interaction"}
    fig, ax = plt.subplots(figsize=(6.6, 2.5), layout="constrained")
    ax.axvline(0, color=INK, lw=1, ls="--")
    for i, name in enumerate(labels):
        delta = 100 * (models["blend"]["macro_f1"] - models[name]["macro_f1"])
        lo, hi = np.array(val["paired_vs_matched"][name]["macro_f1_delta_ci95"]) * 100
        color = TEAL if lo > 0 else "#526882"
        ax.plot([lo, hi], [i, i], lw=2.5, color=color, solid_capstyle="round")
        ax.plot(delta, i, "o", ms=7, color=color, mec="white")
        ax.text(12.7, i, f"{delta:+.2f}" if abs(delta) >= 0.005 else "0.00",
                va="center", color=color, weight="bold")
    ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), ylim=(4.5, -0.5),
           xlim=(-4, 15.4), xticks=range(-4, 13, 2),
           xlabel="Macro-F1 difference in percentage points (95% interval)")
    ax.grid(axis="x", color="#d7e2e8", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    fig.savefig(HERE / "intervals.png", dpi=300)
    plt.close(fig)


def neutral_deltas():
    """Keep training-only calibration separate from post-hoc validation."""
    study = json.loads((RESULTS / "neutral.json").read_text(encoding="utf-8"))
    study.update(json.loads((RESULTS / "context.json").read_text(encoding="utf-8")))
    ref = study["reference"]
    labels = {"offset_only": "Offset only", "late_gate": "Late gate", "context": "Text signal"}
    fig, ax = plt.subplots(figsize=(6.8, 2.10), layout="constrained")
    ax.axvline(0, color=INK, lw=1, ls="--")
    for i, key in enumerate(labels):
        item = study[key]
        oof = 100 * (item["training_oof"]["neutral_f1"] - ref["training_oof"]["neutral_f1"])
        diff = 100 * (item["validation"]["classes"]["neutral"]["f1"]
                      - ref["validation"]["classes"]["neutral"]["f1"])
        lo, hi = np.array(item["vs_reference"]["neutral_f1_delta_ci95"]) * 100
        ax.plot(oof, i - .13, marker="D", color="#AD5827", ms=5,
                label="Training (out of fold)" if i == 0 else None)
        ax.plot([lo, hi], [i + .13] * 2, lw=2.5, color=TEAL, solid_capstyle="round")
        ax.plot(diff, i + .13, marker="o", color=TEAL, ms=7, mec="white",
                label="Validation (95% interval)" if i == 0 else None)
        ax.text(12.4, i + .13, f"{diff:+.2f}", va="center", color=TEAL, weight="bold")
    ax.set(yticks=range(3), yticklabels=list(labels.values()), ylim=(2.6, -.55),
           xlim=(-8, 15.3), xticks=range(-8, 13, 2),
           xlabel="Change in neutral F1 vs. reference (percentage points)")
    ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2,
              fontsize=9, frameon=False, handlelength=1)
    ax.grid(axis="x", color="#d7e2e8", lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    fig.savefig(HERE / "neutral.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    weight_map()
    intervals()
    neutral_deltas()
