"""Study a neutral-vs-polar decision separately from the sign of the emotion."""

from itertools import product

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import LABELS, SEED
from .fusion import interaction_scores, kernels, scores
from .run import detailed, paired


NEUTRAL = LABELS.index("neutral")
MIXES = (0., 0.25, 0.5, 0.75, 1.)
OFFSETS = tuple(i / 100 for i in range(-8, 9, 2))
MAX_ACCURACY_LOSS = 0.01


def decision_scores(matrices, labels, config):
    params = config["alpha"], config["power"]
    interaction = interaction_scores(matrices, labels, config)
    late = scores(matrices, labels, params, ["late"])["late"]
    return interaction, late


def gate(interaction, late, mix, offset):
    """Blend the two neutral margins. Only the interaction model decides polarity."""
    if not 0 <= mix <= 1:
        raise ValueError("mix must lie in [0, 1]")
    polar = np.delete(np.arange(len(LABELS)), NEUTRAL)
    best = polar[interaction[:, polar].argmax(1)]

    def margin(raw):
        return raw[:, NEUTRAL] - raw[:, polar].max(axis=1)

    gap = (1 - mix) * margin(interaction) + mix * margin(late) + offset
    # Break exact ties by class order, matching argmax for the unmodified model.
    return np.where((gap > 0) | ((gap == 0) & (best > NEUTRAL)), NEUTRAL, best)


def out_of_fold(posts, features, y, groups, train, config):
    """Every score comes from a classifier that excluded the post's whole group."""
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    raw = np.full((2, len(train), len(LABELS)), np.nan)
    for fold, (a, b) in enumerate(folds.split(train, y[train], groups[train]), 1):
        print(f"Neutral calibration {fold}/4", flush=True)
        fit = train[a]
        matrices = kernels(posts, features, fit, train[b])
        raw[0, b], raw[1, b] = decision_scores(matrices, y[fit], config)
        del matrices
    if not np.isfinite(raw).all():
        raise ValueError("Incomplete or invalid calibration scores")
    return raw[0], raw[1]


def calibrate(y, interaction, late):
    """Select by pooled OOF neutral F1 under an accuracy loss budget."""
    minimum = (y == interaction.argmax(1)).mean() - MAX_ACCURACY_LOSS
    grid = []
    for mix, offset in product(MIXES, OFFSETS):
        pred = gate(interaction, late, mix, offset)
        report = detailed(y, pred)
        neutral = report["classes"]["neutral"]
        grid.append(dict(mix=mix, offset=offset, accuracy=report["accuracy"],
                         macro_f1=report["macro_f1"], neutral_f1=neutral["f1"],
                         precision=neutral["precision"], recall=neutral["recall"],
                         eligible=bool(report["accuracy"] >= minimum - 1e-12)))

    def choose(candidates):
        return max((r for r in candidates if r["eligible"]),
                   key=lambda r: (r["neutral_f1"], r["macro_f1"], r["accuracy"]))

    def fixed(mix):
        return next(r for r in grid if r["mix"] == mix and r["offset"] == 0)

    selections = {
        "reference": fixed(0.),
        "offset_only": choose(r for r in grid if r["mix"] == 0),
        "late_gate": fixed(1.),
        "calibrated": choose(grid),
    }
    return grid, selections


def evaluate(y, groups, interaction, late, selections):
    original = interaction.argmax(1)
    neutral = y == NEUTRAL
    results = {}
    for name, choice in selections.items():
        proposed = gate(interaction, late, choice["mix"], choice["offset"])
        baseline_hits = original == NEUTRAL
        new_hits = proposed == NEUTRAL
        results[name] = {
            "training_oof": choice,
            "validation": detailed(y, proposed),
            "vs_reference": {
                **paired(y, original, proposed, groups, include_neutral=True),
                "neutral_recovered": int((neutral & ~baseline_hits & new_hits).sum()),
                "neutral_lost": int((neutral & baseline_hits & ~new_hits).sum()),
                "false_neutral": int((~neutral & new_hits).sum()),
            },
        }
    return results
