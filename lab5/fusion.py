"""Weighted kernel ridge classifiers and grouped, training-only model selection."""

from itertools import product

import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .data import LABELS, SEED


GRID = tuple(product((0.1, 1.0, 10.0), (0.0, 0.5, 1.0)))
FUSIONS = ("early", "late", "interaction")
VARIANTS = ("semantic", "text", "image", "crop") + FUSIONS
TEXT_SHARE = 0.65
BLENDS = tuple(product((0.10, 0.25, 0.45, 0.65, 0.85), (0.0, 0.25, 0.5, 0.75)))


def blend(text, image, share, interaction):
    """Combine two additive kernels and an implicit outer product."""
    if not 0 <= share <= 1 or not 0 <= interaction <= 1:
        raise ValueError("Mixture weights must be in [0, 1]")
    additive = share * text + (1 - share) * image
    return (1 - interaction) * additive + interaction * (text * image)


def kernels(posts, features, fit, query):
    """Rows are [fit, query]. Columns are always training examples only."""
    indices = np.concatenate((fit, query))
    n = len(fit)

    def cosine(x):
        x = normalize(x - x[:n].mean(axis=0))
        return x @ x[:n].T

    pooled = cosine(features["roberta"][indices])
    prob = features["sentiment"][indices]
    semantic = 0.8 * pooled + 0.2 * (prob @ prob[:n].T)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True,
        token_pattern=r"(?u)#?\b\w+\b", dtype=np.float32,
    )
    vectorizer.fit([posts[i].text for i in fit])
    words = vectorizer.transform([posts[i].text for i in indices])
    lexical = (words @ words[:n].T).toarray()
    text = 0.6 * semantic + 0.4 * lexical

    center = normalize(features["center"][indices])
    full = normalize(features["full"][indices])
    image = cosine(center + full)
    return {
        "semantic": semantic,
        "text": text,
        "image": image,
        "crop": TEXT_SHARE * text + (1 - TEXT_SHARE) * cosine(center),
        "early": blend(text, image, TEXT_SHARE, 0.0),
        "interaction": blend(text, image, TEXT_SHARE, 0.25),
    }


def ridge(kernel, labels, alpha, power):
    """Solve for three one-vs-rest targets. The constant kernel adds a bias."""
    n = len(labels)
    k = len(LABELS)
    counts = np.bincount(labels, minlength=k)
    if np.any(counts == 0):
        raise ValueError("Training fold must contain all sentiment classes")
    weights = (n / (k * counts[labels])) ** power
    regularized = np.array(kernel[:n], dtype=np.float64, order="F", copy=True)
    regularized += 1
    regularized.flat[::n + 1] += alpha / weights
    coefficients = solve(regularized, np.eye(k)[labels], assume_a="pos", overwrite_a=True)
    return kernel[n:] @ coefficients + coefficients.sum(axis=0)


def scores(matrices, labels, params, variants=VARIANTS):
    required = set(variants)
    if "late" in required:
        required.update(("text", "image"))
    result = {name: ridge(kernel, labels, *params) for name, kernel in matrices.items()
              if name in required}
    if "late" in required:
        result["late"] = TEXT_SHARE * result["text"] + (1 - TEXT_SHARE) * result["image"]
    return result


def quality(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=range(len(LABELS)),
                                   average="macro", zero_division=0)),
    }


@threadpool_limits.wrap(limits=2, user_api="blas")
def tune(posts, features, y, groups, train, grid=GRID):
    """Pool out-of-fold predictions. The outer validation IDs never enter this loop."""
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    predictions = {(name, params): np.full(len(train), -1, dtype=int)
                   for name in VARIANTS for params in grid}
    for fold, (a, b) in enumerate(splitter.split(train, y[train], groups[train]), 1):
        print(f"Inner fold {fold}/4", flush=True)
        fit, query = train[a], train[b]
        matrices = kernels(posts, features, fit, query)
        for params in grid:
            for name, s in scores(matrices, y[fit], params).items():
                predictions[name, params][b] = s.argmax(1)
        del matrices
    rows = []
    for (name, (alpha, power)), pred in predictions.items():
        if (pred < 0).any():
            raise RuntimeError("Incomplete cross-validation predictions")
        rows.append(dict(model=name, alpha=alpha, power=power, **quality(y[train], pred)))
    return rows


def select(rows, names=FUSIONS):
    return max((r for r in rows if r["model"] in names),
               key=lambda r: (r["macro_f1"], r["accuracy"]))


def interaction_scores(matrices, labels, config):
    kernel = blend(matrices["text"], matrices["image"],
                   config["share"], config["interaction"])
    return ridge(kernel, labels, config["alpha"], config["power"])


def predict_blend(matrices, labels, config):
    return interaction_scores(matrices, labels, config).argmax(1)


@threadpool_limits.wrap(limits=2, user_api="blas")
def refine(posts, features, y, groups, train, initial, grid=BLENDS):
    """Fix the interaction model's regularization and re-use the same inner folds."""
    configs = [dict(model="blend", alpha=initial["alpha"], power=initial["power"],
                    share=share, interaction=interaction) for share, interaction in grid]
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    predictions = np.full((len(configs), len(train)), -1, dtype=int)
    for fold, (a, b) in enumerate(splitter.split(train, y[train], groups[train]), 1):
        print(f"Weight search {fold}/4", flush=True)
        fit = train[a]
        matrices = kernels(posts, features, fit, train[b])
        for i, config in enumerate(configs):
            predictions[i, b] = predict_blend(matrices, y[fit], config)
        del matrices
    return [dict(**config, **quality(y[train], pred))
            for config, pred in zip(configs, predictions, strict=True)]
