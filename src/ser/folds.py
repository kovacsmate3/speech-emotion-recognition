"""Speaker-independent folds shared by both models.

These are the actor folds of the submitted notebook. They came from
scikit-learn's StratifiedGroupKFold: 5 folds over the 24 actors (shuffled,
seed 42) for testing, then a 4-way split of the remaining actors (seed 42)
whose first part became the BiLSTM's validation actors for early stopping.
scikit-learn 1.8 changed how that class shuffles, so the folds are written
out here rather than recomputed. ``sklearn_folds`` recomputes them, and a
test checks the two agree when scikit-learn 1.7 or older is installed.

Every actor recorded the same mix of emotions (4 neutral clips and 8 of each
other emotion), so the stratification has no effect on these folds.

``results/splits.csv`` holds one row per (fold, actor) with role ``train``,
``val`` or ``test``. Both models read that file, so they are scored on
exactly the same test actors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ("train", "val", "test")
ALL_ACTORS = tuple(range(1, 25))
TEST_ACTORS = {
    1: (1, 6, 11, 17, 21),
    2: (2, 7, 12, 18, 22),
    3: (3, 8, 13, 19, 23),
    4: (4, 9, 14, 16, 24),
    5: (5, 10, 15, 20),
}
VAL_ACTORS = {
    1: (3, 8, 13, 16, 22),
    2: (3, 8, 13, 16, 21),
    3: (2, 7, 12, 16, 21),
    4: (2, 7, 12, 17, 21),
    5: (1, 6, 12, 16, 21),
}


def make_splits(test_actors=TEST_ACTORS, val_actors=VAL_ACTORS) -> pd.DataFrame:
    """One row per (fold, actor) with that actor's role in that fold."""
    rows = []
    for fold in sorted(test_actors):
        for actor in ALL_ACTORS:
            if actor in test_actors[fold]:
                role = "test"
            elif actor in val_actors[fold]:
                role = "val"
            else:
                role = "train"
            rows.append({"fold": fold, "actor_id": actor, "role": role})
    splits = pd.DataFrame(rows)
    check_splits(splits, ALL_ACTORS)
    return splits


def sklearn_folds(meta: pd.DataFrame, n_folds: int = 5, n_inner: int = 4, seed: int = 42):
    """Recompute the folds the way the notebook did. Returns (test actors, val actors).

    ``meta`` has one row per clip, ordered by actor and file name, with
    ``actor_id`` and ``emotion`` columns.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    actors = meta["actor_id"].to_numpy()
    labels = meta["emotion"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    test, val = {}, {}
    for fold, (rest, held_out) in enumerate(outer.split(np.zeros(len(meta)), labels, actors), 1):
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        _, val_part = next(inner.split(rest, labels[rest], groups=actors[rest]))
        test[fold] = tuple(sorted(int(a) for a in set(actors[held_out])))
        val[fold] = tuple(sorted(int(a) for a in set(actors[rest][val_part])))
    return test, val


def check_splits(splits: pd.DataFrame, all_actors=ALL_ACTORS) -> None:
    """Raise AssertionError if any actor could leak between train, val and test."""
    all_actors = set(int(a) for a in all_actors)
    assert set(splits["role"]) <= set(ROLES), "unknown role"
    tested = []
    for fold in sorted(splits["fold"].unique()):
        part = splits[splits["fold"] == fold]
        assert not part["actor_id"].duplicated().any(), f"fold {fold}: an actor has two roles"
        assert set(part["actor_id"]) == all_actors, f"fold {fold}: actors missing"
        by_role = {r: set(part.loc[part["role"] == r, "actor_id"]) for r in ROLES}
        assert by_role["test"] and by_role["train"], f"fold {fold}: empty train or test"
        assert not by_role["train"] & by_role["test"], f"fold {fold}: train/test overlap"
        assert not by_role["val"] & by_role["test"], f"fold {fold}: val/test overlap"
        assert not by_role["train"] & by_role["val"], f"fold {fold}: train/val overlap"
        tested += sorted(by_role["test"])
    assert sorted(tested) == sorted(all_actors), "each actor must be tested exactly once"


def actors_with_role(splits: pd.DataFrame, fold: int, roles) -> set[int]:
    if isinstance(roles, str):
        roles = [roles]
    rows = splits[(splits["fold"] == fold) & splits["role"].isin(roles)]
    return set(rows["actor_id"].astype(int))


def clip_mask(meta: pd.DataFrame, splits: pd.DataFrame, fold: int, roles) -> np.ndarray:
    """Boolean mask over clips whose actor has one of ``roles`` in ``fold``."""
    return meta["actor_id"].isin(actors_with_role(splits, fold, roles)).to_numpy()


def save_splits(splits: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)


def load_splits(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
