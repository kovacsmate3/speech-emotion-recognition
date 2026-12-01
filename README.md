# Speech emotion recognition on RAVDESS

Two speech emotion classifiers compared on the RAVDESS speech recordings
(1,440 clips, 24 actors, 8 emotions):

- an **SVM** on eGeMAPS functionals (88 statistics per clip, from openSMILE);
- a **BiLSTM with attention pooling** on eGeMAPS frame features (25 values per
  10 ms frame).

Both are scored with 5-fold cross-validation over actors. In every fold the
test actors are never seen in training, and both models use the same folds.

This started as my solo assignment for the Affective Computing course at ELTE
(spring 2026). The submitted notebook scored the SVM with 5-fold
cross-validation but the BiLSTM on a single split, so the two scores could not
be compared. This repository scores both on the same five folds.

## Results

| Model | Actors trained on, per fold | Accuracy (%) | Balanced accuracy (%) | Macro F1 (%) |
|---|---|---|---|---|
| SVM on functionals | 19–20 | 48.7 ± 2.1 | 47.8 ± 1.8 | 47.3 ± 2.5 |
| SVM on functionals | 14–15 | 45.8 ± 4.2 | 45.5 ± 3.7 | 45.0 ± 3.4 |
| BiLSTM on frame features, 40 epochs | 14–15, plus 5 for early stopping | 44.1 ± 3.0 | 43.9 ± 3.0 | 41.3 ± 3.7 |
| BiLSTM on frame features, up to 150 epochs | 14–15, plus 5 for early stopping | 44.3 ± 3.1 | 44.0 ± 3.1 | 41.7 ± 3.9 |

Scores are on test actors only: mean ± standard deviation over the 5 folds.
Each BiLSTM fold score is the mean of three training runs (seeds 42, 43, 44).
With 8 classes, guessing gives 12.5 % balanced accuracy. All numbers come from
[`results/summary.md`](results/summary.md), which `scripts/report.py` writes
from the per-fold scores and per-clip predictions in `results/`.

What the numbers show:

- Trained on every actor outside the test fold, the SVM scores higher than the
  BiLSTM on all five folds, by 4.7 ± 2.9 points of accuracy on average.
- Part of that lead is training data. The BiLSTM sets 5 actors aside to decide
  when to stop, so it learns from 14–15 actors. Trained on the same 14–15
  actors, the SVM is ahead on only 2 of the 5 folds, and the average gap
  (1.7 ± 6.2 points) is smaller than the spread between folds.
- Longer training does not help the BiLSTM. With the cap raised from 40 to 150
  epochs, none of the 15 runs reached the cap (best epochs 26 to 67), and
  accuracy moved from 44.1 % to 44.3 %.
- The BiLSTM rarely recognises sad speech (F1 12.1 %, against 34.5 % for the
  SVM). It labels 28 % of sad clips as calm and 9 % as sad.
- The submitted notebook's single BiLSTM split is fold 1 here, which is the
  BiLSTM's weakest fold (38.8 % accuracy).

![Scores per fold for every model](figures/fold_scores.png)

![F1 per emotion](figures/per_class_f1.png)

| SVM, 19–20 training actors | BiLSTM, 40 epochs |
|---|---|
| ![SVM confusion matrix](figures/confusion_svm.png) | ![BiLSTM confusion matrix](figures/confusion_bilstm.png) |

## How the evaluation works

The 24 actors are split into 5 folds of 4 or 5 actors
([`results/splits.csv`](results/splits.csv)). Each fold is the test set once.
Inside each fold, 5 of the remaining actors are set aside as validation actors.

| Fold | Test actors | Validation actors |
|---|---|---|
| 1 | 1, 6, 11, 17, 21 | 3, 8, 13, 16, 22 |
| 2 | 2, 7, 12, 18, 22 | 3, 8, 13, 16, 21 |
| 3 | 3, 8, 13, 19, 23 | 2, 7, 12, 16, 21 |
| 4 | 4, 9, 14, 16, 24 | 2, 7, 12, 17, 21 |
| 5 | 5, 10, 15, 20 | 1, 6, 12, 16, 21 |

- The **BiLSTM** trains on the training actors and uses the validation actors
  only to decide when to stop: training ends after 10 epochs without a lower
  validation loss, and the weights from the best epoch are kept.
- The **SVM** has no early stopping, so by default it trains on the training
  and validation actors together. The second row of the results table trains
  it on the training actors only, to match the BiLSTM.
- Feature scaling is fitted only on the actors a model trains on, never on
  test actors.
- These are the folds the submitted notebook used for the SVM; its BiLSTM split
  was fold 1. The folds are written out in [`src/ser/folds.py`](src/ser/folds.py)
  because scikit-learn 1.8 changed how `StratifiedGroupKFold` shuffles. A test
  checks them against scikit-learn 1.7.
- Model settings are the ones from the submitted notebook. Nothing was tuned
  for this repository apart from the BiLSTM's epoch cap in the last row.

The tests in [`tests/`](tests) check the file-name parsing, that no actor is on
two sides of any split, and that every saved prediction is for an actor the
model did not train on.

## Running it

Python 3.10 or newer. With an NVIDIA GPU, install the CUDA build of PyTorch
first (see [pytorch.org](https://pytorch.org/get-started/locally/)). Without
one, the BiLSTM runs on the CPU and takes longer.

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"

python scripts/download_ravdess.py      # 208 MB from Zenodo, MD5-checked, into data/
python scripts/extract_features.py      # openSMILE eGeMAPSv02, a few minutes
python scripts/make_splits.py           # results/splits.csv
python scripts/run_cv.py svm
python scripts/run_cv.py svm --train-roles train --name svm_train_actors_only
python scripts/run_cv.py bilstm                                          # 5 folds x 3 seeds
python scripts/run_cv.py bilstm --max-epochs 150 --name bilstm_150_epochs
python scripts/report.py                # results/summary.md and figures/
pytest
```

On a laptop RTX 3060 the two BiLSTM commands took 82 and 115 minutes
(`wall_seconds` in each `run_info.json`). The results here were produced with
Python 3.12, PyTorch 2.14.1 (CUDA 12.6), scikit-learn 1.9.1 and openSMILE 2.6.0.
`results/<model>/run_info.json` records each run's settings and library
versions, apart from openSMILE's. On the same GPU and library versions the
BiLSTM runs repeat exactly. Other hardware may give slightly different BiLSTM
numbers.

## Layout

```
src/ser/      ravdess.py (file names), download.py, features.py, folds.py,
              svm.py, bilstm.py, metrics.py
scripts/      the steps above, one script each
results/      splits, per-fold scores, per-clip predictions, training logs, summary
figures/      the plots above
tests/        pytest
```

## Limitations

- RAVDESS is small and acted: 24 actors saying two sentences. With 4 or 5 test
  actors per fold, scores vary by several points from fold to fold, so
  differences of a point or two between models mean little.
- The model settings come from the coursework and were not tuned with a nested
  search, for either model.

## Data and licences

RAVDESS is not included. `scripts/download_ravdess.py` fetches
`Audio_Speech_Actors_01-24.zip` from the official
[Zenodo record](https://zenodo.org/records/1188976) and checks its MD5. The
dataset is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):

> Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of
> Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and
> vocal expressions in North American English. PLoS ONE 13(5): e0196391.
> https://doi.org/10.1371/journal.pone.0196391

The files in `results/` and `figures/` are derived from RAVDESS and are shared
under the same licence, CC BY-NC-SA 4.0. The code is under the MIT licence
(see [`LICENSE`](LICENSE)).
