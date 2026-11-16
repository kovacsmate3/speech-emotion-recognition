"""Score a model on the shared actor folds in results/splits.csv.

    python scripts/run_cv.py svm
    python scripts/run_cv.py bilstm [--seeds 42 43 44] [--device auto|cuda|cpu]
    python scripts/run_cv.py svm --train-roles train --name svm_train_actors_only
    python scripts/run_cv.py bilstm --max-epochs 150 --name bilstm_150_epochs

For every fold the model is fitted on the training actors and scored on the
test actors, which it never sees. The SVM trains on the "train" and "val"
actors by default, because it has no early stopping; the BiLSTM trains on
"train" and uses "val" to decide when to stop. Outputs go to results/<name>/.
"""

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ser import features
from ser.folds import actors_with_role, check_splits, clip_mask, load_splits
from ser.metrics import score
from ser.ravdess import CLASS_NAMES, metadata_table


def load_data(feature_dir):
    functionals = features.load_functionals(feature_dir)
    functionals = functionals.sort_values("file_name", kind="stable")
    meta = metadata_table(functionals["file_name"])
    order = np.lexsort((meta["file_name"].to_numpy(), meta["actor_id"].to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    functionals = functionals.iloc[order].reset_index(drop=True)
    assert (functionals["file_name"].to_numpy() == meta["file_name"].to_numpy()).all()
    y = meta["emotion"].map({c: i for i, c in enumerate(CLASS_NAMES)}).to_numpy()
    return meta, functionals, y


def assert_no_leak(meta, splits, fold, train_roles, train_mask, test_mask, val_mask=None):
    train_actors = set(meta.loc[train_mask, "actor_id"])
    test_actors = set(meta.loc[test_mask, "actor_id"])
    assert test_actors == actors_with_role(splits, fold, "test")
    assert train_actors == actors_with_role(splits, fold, train_roles)
    assert not train_actors & test_actors, f"fold {fold}: actor in train and test"
    if val_mask is not None:
        val_actors = set(meta.loc[val_mask, "actor_id"])
        assert not val_actors & (train_actors | test_actors), f"fold {fold}: val actor overlap"


def run_svm(meta, functionals, y, splits, args):
    from ser.svm import build_svm

    X = functionals.drop(columns="file_name").fillna(0.0).to_numpy(dtype=np.float32)
    scores, preds, info = [], [], {"features": "eGeMAPSv02 functionals", "n_features": X.shape[1]}
    for fold in sorted(splits["fold"].unique()):
        train = clip_mask(meta, splits, fold, args.train_roles)
        test = clip_mask(meta, splits, fold, "test")
        assert_no_leak(meta, splits, fold, args.train_roles, train, test)
        model = build_svm(seed=42).fit(X[train], y[train])
        pred = model.predict(X[test])
        scores.append({"fold": fold, "seed": 42, **_sizes(meta, train, test), **score(y[test], pred)})
        preds.append(_pred_rows(meta, y, test, pred, fold, 42))
        print(f"fold {fold}: " + ", ".join(f"{k} {v:.4f}" for k, v in score(y[test], pred).items()))
    from ser.svm import SVM_PARAMS
    info["svm_params"] = SVM_PARAMS
    return scores, preds, None, info


def run_bilstm(meta, functionals, y, splits, args):
    import torch

    from ser.bilstm import BiLSTMConfig, make_deterministic, pick_device, train_and_predict

    make_deterministic()
    device = pick_device(args.device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    llds = features.load_llds(args.features)
    seqs = [llds[name] for name in meta["file_name"]]
    cfg = BiLSTMConfig()
    if args.max_epochs:
        cfg = replace(cfg, max_epochs=args.max_epochs)
    scores, preds, logs = [], [], []
    for fold in sorted(splits["fold"].unique()):
        train = clip_mask(meta, splits, fold, "train")
        val = clip_mask(meta, splits, fold, "val")
        test = clip_mask(meta, splits, fold, "test")
        assert_no_leak(meta, splits, fold, "train", train, test, val)
        part = lambda mask: ([seqs[i] for i in np.flatnonzero(mask)], y[mask])
        for seed in args.seeds:
            start = time.time()
            pred, history = train_and_predict(part(train), part(val), part(test),
                                              len(CLASS_NAMES), cfg, seed, device)
            s = score(y[test], pred)
            scores.append({"fold": fold, "seed": seed, **_sizes(meta, train, test), **s,
                           "epochs_run": len(history), "best_epoch": history[-1]["best_epoch"]})
            preds.append(_pred_rows(meta, y, test, pred, fold, seed))
            logs.append(pd.DataFrame(history).assign(fold=fold, seed=seed))
            print(f"fold {fold} seed {seed}: " + ", ".join(f"{k} {v:.4f}" for k, v in s.items())
                  + f" | best epoch {history[-1]['best_epoch']}/{len(history)}"
                  + f" | {time.time() - start:.0f}s", flush=True)
    info = {"features": "eGeMAPSv02 LLDs", "n_features": int(seqs[0].shape[1]),
            "config": cfg.as_dict(), "device": device.type,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    log = pd.concat(logs, ignore_index=True)
    log = log[["fold", "seed", "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc",
               "best_epoch"]]
    return scores, preds, log, info


def _sizes(meta, train, test):
    return {"n_train_actors": meta.loc[train, "actor_id"].nunique(),
            "n_train_clips": int(train.sum()), "n_test_clips": int(test.sum())}


def _pred_rows(meta, y, mask, pred, fold, seed):
    rows = meta.loc[mask, ["file_name", "actor_id"]].copy()
    rows.insert(0, "seed", seed)
    rows.insert(0, "fold", fold)
    rows["true"] = [CLASS_NAMES[i] for i in y[mask]]
    rows["pred"] = [CLASS_NAMES[i] for i in pred]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=["svm", "bilstm"])
    parser.add_argument("--name", help="output folder under results/ (default: model name)")
    parser.add_argument("--features", default="data/features")
    parser.add_argument("--splits", default="results/splits.csv")
    parser.add_argument("--train-roles", nargs="+", default=["train", "val"],
                        help="SVM only: actor roles to train on")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44],
                        help="BiLSTM only: one training run per seed and fold")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-epochs", type=int,
                        help="BiLSTM only: raise or lower the epoch cap (default 40)")
    parser.add_argument("--folds", nargs="+", type=int, help="run only these folds (for checks)")
    parser.add_argument("--results-dir", default="results", help="where results/<name>/ goes")
    args = parser.parse_args()

    meta, functionals, y = load_data(args.features)
    splits = load_splits(args.splits)
    check_splits(splits, all_actors=sorted(meta["actor_id"].unique()))
    if args.folds:
        splits = splits[splits["fold"].isin(args.folds)]

    started = time.time()
    runner = run_svm if args.model == "svm" else run_bilstm
    scores, preds, log, info = runner(meta, functionals, y, splits, args)

    out = Path(args.results_dir) / (args.name or args.model)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(out / "fold_scores.csv", index=False, float_format="%.6f")
    pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    if log is not None:
        log.to_csv(out / "training_log.csv", index=False, float_format="%.6f")
    import sklearn

    info.update({
        "model": args.model,
        "train_roles": args.train_roles if args.model == "svm" else ["train"],
        "early_stopping_roles": ["val"] if args.model == "bilstm" else [],
        "seeds": args.seeds if args.model == "bilstm" else [42],
        "splits_file": args.splits,
        "n_clips": len(meta),
        "classes": CLASS_NAMES,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "run_date": date.today().isoformat(),
        "wall_seconds": round(time.time() - started, 1),
    })
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")

    if info.get("device") == "cuda" and sys.platform == "win32":
        # On Windows (torch 2.14.1+cu126), python.exe aborts with status 0xC0000409 (shown as
        # 127 in Git Bash) while the CUDA libraries unload after this model has trained on the
        # GPU. By then every file above is written and closed; os._exit does not avoid it.
        # Ending the process directly skips the unload hooks, so a finished run reports success.
        import ctypes
        from ctypes import wintypes

        sys.stdout.flush()
        sys.stderr.flush()
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)


if __name__ == "__main__":
    main()
