"""Tune, validate, refit on the labeled posts and export ordered predictions."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from .data import LABELS, SEED, DEFAULT_ROOT, audit, load_posts, make_split
from .encode import FEATURES, load_features
from .fusion import VARIANTS, kernels, predict_blend, quality, refine, scores, select, tune


def detailed(y, pred):
    labels = np.arange(len(LABELS))
    precision, recall, f1, count = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0
    )
    return {
        **quality(y, pred),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "classes": {
            name: dict(precision=float(precision[i]), recall=float(recall[i]),
                       f1=float(f1[i]), support=int(count[i]))
            for i, name in enumerate(LABELS)
        },
    }


def paired(y, baseline, chosen, groups, repeats=2000, include_neutral=False):
    """Paired percentile intervals by drawing duplicate groups, not individual posts."""
    changed = (chosen == y).astype(int) - (baseline == y).astype(int)
    _, group = np.unique(groups, return_inverse=True)
    n = group.max() + 1
    counts = np.zeros((n, 2, 3, 3), dtype=int)
    for i, pred in enumerate((baseline, chosen)):
        np.add.at(counts[:, i], (group, y, pred), 1)
    rng = np.random.default_rng(SEED)
    samples, neutral_samples = [], []
    for start in range(0, repeats, 100):
        draw = rng.integers(n, size=(min(repeats - start, 100), n))
        cm = counts[draw].sum(axis=1)
        denom = cm.sum(axis=-1) + cm.sum(axis=-2)
        f1 = 2 * cm.diagonal(axis1=-2, axis2=-1) / np.maximum(denom, 1)
        macro = f1.mean(-1)
        samples.extend(macro[:, 1] - macro[:, 0])
        if include_neutral:
            neutral_f1 = f1[:, :, LABELS.index("neutral")]
            neutral_samples.extend(neutral_f1[:, 1] - neutral_f1[:, 0])
    result = {
        "fixed": int((changed == 1).sum()),
        "broken": int((changed == -1).sum()),
        "macro_f1_delta_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }
    if include_neutral:
        result["neutral_f1_delta_ci95"] = np.quantile(neutral_samples, [0.025, 0.975]).tolist()
    return result


def validate(posts, features, y, groups, train, valid, grid, config):
    matrices = kernels(posts, features, train, valid)
    main = predict_blend(matrices, y[train], config)
    same = scores(matrices, y[train], (config["alpha"], config["power"]))
    tuned = {}
    for name in VARIANTS:
        row = select(grid, [name])
        raw = scores(matrices, y[train], (row["alpha"], row["power"]), [name])
        tuned[name] = detailed(y[valid], raw[name].argmax(1))
    majority = np.full(len(valid), np.bincount(y[train]).argmax())
    targets = y[valid]
    predictions = {name: s.argmax(1) for name, s in same.items()}
    predictions["blend"] = main
    return {
        "majority": quality(targets, majority),
        "matched": {name: detailed(targets, pred) for name, pred in predictions.items()},
        "individually_tuned": tuned,
        "paired_vs_matched": {
            name: paired(targets, predictions[name], main, groups[valid])
            for name in ("text", "image", "early", "late", "interaction")
        },
    }


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_predictions(path, test, predictions):
    if len(test) != len(predictions) or any(p.tag != "null" for p in test):
        raise ValueError("Expected one prediction per unlabeled post")
    if any(i not in range(len(LABELS)) for i in predictions):
        raise ValueError("Predictions must be valid class indices")
    rows = [dict(guid=p.guid, tag=LABELS[i]) for p, i in zip(test, predictions, strict=True)]
    write_table(path, rows)
    with path.open(encoding="utf-8", newline="") as f:
        if list(csv.DictReader(f)) != rows:
            raise RuntimeError("Failed to verify exported predictions")
    return dict(Counter(row["tag"] for row in rows))


@threadpool_limits.wrap(limits=2, user_api="blas")
def experiment(data, cache, output):
    labeled, test = load_posts(data)
    posts = labeled + test
    features = load_features(posts, cache)
    y, groups, train, valid = make_split(labeled)
    grid = tune(labeled, features, y, groups, train)
    weights = refine(labeled, features, y, groups, train, select(grid, ["interaction"]))
    config = select(weights, ["blend"])
    print("Selected on inner folds", config, flush=True)
    metrics = {
        "labels": LABELS,
        "data": audit(labeled, test),
        "selected_cv": config,
        "validation": validate(labeled, features, y, groups, train, valid, grid, config),
    }
    for name, m in metrics["validation"]["matched"].items():
        print(f"{name:12} accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f}",
              flush=True)
    matrices = kernels(posts, features, np.arange(len(y)), np.arange(len(y), len(posts)))
    predicted = predict_blend(matrices, y, config)
    output.mkdir(parents=True, exist_ok=True)
    metrics["test_prediction_counts"] = export_predictions(
        output / "test_with_label.txt", test, predicted
    )
    write_table(output / "cv.csv", grid)
    write_table(output / "weights.csv", weights)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Saved", output, metrics["test_prediction_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    experiment(args.data, args.features, args.output)
