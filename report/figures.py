"""Regenerate the two figures in the report from the published numeric tables."""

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


if __name__ == "__main__":
    weight_map()
    intervals()
