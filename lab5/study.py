"""Reproduce follow-up experiments without changing the submitted predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import DEFAULT_ROOT, audit, load_posts, make_split
from .encode import FEATURES, load_features
from .fusion import TEXT_SHARE, interaction_scores, kernels, quality, ridge, scores, select
from .neutral import calibrate, decision_scores, evaluate, out_of_fold
from .run import paired, write_table


def read_design(output, posts, test):
    """Recover both sets of parameters from the original training-only searches."""
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if metrics["data"] != audit(posts, test):
        raise ValueError("Split differs from metrics.json. Re-run python -m lab5.run")
    with (output / "cv.csv").open(encoding="utf-8", newline="") as stream:
        cv = [{k: (v if k == "model" else float(v)) for k, v in row.items()}
              for row in csv.DictReader(stream)]
    return metrics, select(cv, ["image"])


def compare(targets, groups, reference, alternative):
    """Positive differences favor the reference model."""
    result = paired(targets, alternative, reference, groups)
    lo, hi = result["macro_f1_delta_ci95"]
    metrics = quality(targets, alternative)
    delta = quality(targets, reference)["macro_f1"] - metrics["macro_f1"]
    return dict(correct=int((alternative == targets).sum()), **metrics,
                fixed=result["fixed"], broken=result["broken"], delta=delta,
                ci_low=lo, ci_high=hi)


def controls(matrices, labels, targets, groups, config, image_config):
    s, rho = config["share"], config["interaction"]
    params = config["alpha"], config["power"]
    main = interaction_scores(matrices, labels, config)
    branches = scores(matrices, labels, params, ["text", "image"])
    late = s * branches["text"] + (1 - s) * branches["image"]
    image = ridge(matrices["image"], labels, image_config["alpha"], image_config["power"])

    def variant(share, interaction):
        settings = dict(config, share=share, interaction=interaction)
        return interaction_scores(matrices, labels, settings)

    rows = []
    for name, share, weight, raw in [
        ("reference", s, rho, main),
        ("no_interaction", s, 0, variant(s, 0)),
        ("weak_interaction", s, 0.25, variant(s, 0.25)),
        ("original_share", TEXT_SHARE, rho, variant(TEXT_SHARE, rho)),
        ("late_same_share", s, None, late),
        ("image_tuned", None, None, image),
    ]:
        rows.append(dict(model=name, share=share, interaction=weight,
                         **compare(targets, groups, main.argmax(1), raw.argmax(1))))
    return rows


@threadpool_limits.wrap(limits=2, user_api="blas")
def study(data, cache, output):
    posts, test = load_posts(data)
    metrics, image_config = read_design(output, posts, test)
    features = load_features(posts + test, cache)
    y, groups, train, valid = make_split(posts)
    config = metrics["selected_cv"]
    training_raw = out_of_fold(posts, features, y, groups, train, config)
    grid, choices = calibrate(y[train], *training_raw)
    if not np.isclose(choices["reference"]["macro_f1"], config["macro_f1"]):
        raise ValueError("The OOF baseline differs from the original search")
    matrices = kernels(posts, features, train, valid)
    rows = controls(matrices, y[train], y[valid], groups[valid], config, image_config)
    original = metrics["validation"]["matched"]["blend"]
    if any(not np.isclose(rows[0][key], original[key]) for key in ("accuracy", "macro_f1")):
        raise ValueError("Reference metrics changed. Check data and feature cache.")
    raw = decision_scores(matrices, y[train], config)
    results = evaluate(y[valid], groups[valid], *raw, choices)
    write_table(output / "controls.csv", rows)
    write_table(output / "neutral_cv.csv", grid)
    (output / "neutral.json").write_text(json.dumps(results, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['model']:20} {row['correct']:4}  Macro-F1 {row['macro_f1']:.4f}")
    for name, item in results.items():
        m = item["validation"]
        print(f"{name:20} neutral F1 {m['classes']['neutral']['f1']:.4f}  "
              f"accuracy {m['accuracy']:.4f}  Macro-F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    study(args.data, args.features, args.output)
