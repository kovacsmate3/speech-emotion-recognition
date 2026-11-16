"""eGeMAPSv02 features from openSMILE.

Two views of each clip:

* functionals: 88 statistics per clip, the SVM's input;
* low-level descriptors (LLDs): 25 values per 10 ms frame, the BiLSTM's input.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FEATURE_SET = "eGeMAPSv02"


def _smile(level: str):
    import opensmile

    return opensmile.Smile(
        feature_set=getattr(opensmile.FeatureSet, FEATURE_SET),
        feature_level=getattr(opensmile.FeatureLevel, level),
    )


def _extract_one(path: Path):
    functionals = _smile("Functionals").process_file(str(path)).reset_index(drop=True)
    llds = _smile("LowLevelDescriptors").process_file(str(path)).reset_index(drop=True)
    row = {"file_name": path.name, **functionals.iloc[0].to_dict()}
    frames = np.nan_to_num(llds.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return row, frames, list(llds.columns)


def extract(paths, n_jobs: int = 4):
    """Return (functionals table, {file name: LLD frames}, LLD column names)."""
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(_extract_one)(Path(p)) for p in paths
    )
    functionals = pd.DataFrame([r[0] for r in results])
    llds = {r[0]["file_name"]: r[1] for r in results}
    return functionals, llds, results[0][2]


def save(out_dir: str | Path, functionals: pd.DataFrame, llds: dict, lld_columns) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    functionals.to_csv(out_dir / "functionals.csv", index=False)
    np.savez_compressed(out_dir / "llds.npz", **llds)
    (out_dir / "lld_columns.txt").write_text("\n".join(lld_columns) + "\n", encoding="utf-8")


def load_functionals(feature_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(feature_dir) / "functionals.csv")


def load_llds(feature_dir: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(feature_dir) / "llds.npz") as data:
        return {name: data[name] for name in data.files}
