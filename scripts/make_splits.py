"""Write the actor folds both models use to results/splits.csv.

    python scripts/make_splits.py [--out results/splits.csv]

The folds are fixed in src/ser/folds.py; see the note there on where they
come from.
"""

import argparse

from ser.folds import make_splits, save_splits

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", default="results/splits.csv")
args = parser.parse_args()

splits = make_splits()
save_splits(splits, args.out)
for fold, part in splits.groupby("fold"):
    roles = {r: sorted(part.loc[part["role"] == r, "actor_id"]) for r in ("train", "val", "test")}
    print(f"fold {fold}: test {roles['test']}, val {roles['val']}, train {len(roles['train'])} actors")
