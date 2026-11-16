"""The actor folds: no actor may appear on two sides of a split."""

from itertools import product
from pathlib import Path

import pandas as pd
import pytest
import sklearn

from ser.folds import (ALL_ACTORS, TEST_ACTORS, VAL_ACTORS, check_splits, clip_mask, load_splits,
                       make_splits, sklearn_folds)
from ser.ravdess import EMOTIONS, metadata_table

ROOT = Path(__file__).resolve().parents[1]


def ravdess_names():
    """The 1,440 file names of the RAVDESS speech set, without the audio."""
    names = []
    for actor, emotion, intensity, statement, repetition in product(
            range(1, 25), EMOTIONS, ("01", "02"), ("01", "02"), ("01", "02")):
        if emotion == "01" and intensity == "02":
            continue
        names.append(f"03-01-{emotion}-{intensity}-{statement}-{repetition}-{actor:02d}.wav")
    return sorted(names, key=lambda n: (int(n[-6:-4]), n))


@pytest.fixture(scope="module")
def meta():
    table = metadata_table(ravdess_names())
    assert len(table) == 1440
    return table


@pytest.fixture(scope="module")
def splits():
    return make_splits()


def test_every_actor_is_tested_exactly_once(splits):
    tested = splits.loc[splits["role"] == "test", "actor_id"]
    assert sorted(tested) == list(ALL_ACTORS)


def test_roles_are_disjoint_in_every_fold(splits):
    for fold, part in splits.groupby("fold"):
        roles = {r: set(part.loc[part["role"] == r, "actor_id"]) for r in ("train", "val", "test")}
        assert not roles["train"] & roles["test"]
        assert not roles["val"] & roles["test"]
        assert not roles["train"] & roles["val"]
        assert roles["train"] | roles["val"] | roles["test"] == set(ALL_ACTORS)


def test_clip_masks_never_share_an_actor(meta, splits):
    for fold in sorted(splits["fold"].unique()):
        train = set(meta.loc[clip_mask(meta, splits, fold, ["train", "val"]), "actor_id"])
        test = set(meta.loc[clip_mask(meta, splits, fold, "test"), "actor_id"])
        assert train and test and not train & test
        assert len(train | test) == 24


def test_fold_sizes(splits):
    sizes = splits[splits["role"] == "test"].groupby("fold").size()
    assert list(sizes) == [5, 5, 5, 5, 4]
    assert splits[splits["role"] == "val"].groupby("fold").size().eq(5).all()


def test_committed_splits_file_is_leak_free_and_matches_code(splits):
    path = ROOT / "results" / "splits.csv"
    if not path.exists():
        pytest.skip("results/splits.csv not generated yet")
    committed = load_splits(path)
    check_splits(committed)
    pd.testing.assert_frame_equal(committed, splits)


@pytest.mark.skipif(tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8),
                    reason="scikit-learn 1.8 changed StratifiedGroupKFold shuffling")
def test_fixed_folds_are_the_notebooks_stratified_group_kfold(meta):
    test, val = sklearn_folds(meta)
    assert test == TEST_ACTORS and val == VAL_ACTORS


def test_sklearn_folds_are_leak_free_with_any_version(meta):
    """Whatever scikit-learn does, the recomputed folds must still keep actors apart."""
    test, val = sklearn_folds(meta)
    check_splits(make_splits(test, val))


@pytest.mark.parametrize("change", ["overlap", "missing", "tested_twice"])
def test_check_splits_catches_leaks(splits, change):
    broken = splits.copy()
    if change == "overlap":
        # list a fold-1 test actor a second time, as a training actor
        actor = TEST_ACTORS[1][0]
        broken = pd.concat([broken, pd.DataFrame([{"fold": 1, "actor_id": actor, "role": "train"}])],
                           ignore_index=True)
    elif change == "missing":
        broken = broken.drop(index=broken.index[0])
    else:
        # fold 2 tests a fold-1 test actor instead of one of its own
        a, b = TEST_ACTORS[1][0], TEST_ACTORS[2][0]
        broken.loc[(broken["fold"] == 2) & (broken["actor_id"] == b), "role"] = "train"
        broken.loc[(broken["fold"] == 2) & (broken["actor_id"] == a), "role"] = "test"
    with pytest.raises(AssertionError):
        check_splits(broken)


@pytest.mark.parametrize("model", ["svm", "svm_train_actors_only", "bilstm", "bilstm_150_epochs"])
def test_saved_predictions_only_cover_test_actors(model):
    """Every prediction in results/ is for an actor the model did not train on."""
    pred_path = ROOT / "results" / model / "predictions.csv"
    split_path = ROOT / "results" / "splits.csv"
    if not pred_path.exists() or not split_path.exists():
        pytest.skip(f"results for {model} not generated yet")
    preds = pd.read_csv(pred_path)
    roles = load_splits(split_path)
    merged = preds.merge(roles, on=["fold", "actor_id"], how="left")
    assert merged["role"].eq("test").all()
    # every clip is predicted once per seed, and each actor's clips sit in one fold
    per_seed = preds.groupby("seed")["file_name"]
    assert per_seed.nunique().eq(1440).all() and per_seed.size().eq(1440).all()
    assert preds.groupby("actor_id")["fold"].nunique().eq(1).all()
