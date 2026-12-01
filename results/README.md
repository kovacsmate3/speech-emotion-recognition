# results/

Everything here is written by the scripts in `scripts/`; nothing is edited by hand.

| File | Written by | Contents |
|---|---|---|
| `splits.csv` | `make_splits.py` | role (train, val, test) of each actor in each fold |
| `<model>/fold_scores.csv` | `run_cv.py` | accuracy, balanced accuracy and macro F1 per fold (and seed) |
| `<model>/predictions.csv` | `run_cv.py` | true and predicted emotion for every test clip |
| `<model>/run_info.json` | `run_cv.py` | settings, library versions, device |
| `bilstm*/training_log.csv` | `run_cv.py` | loss and accuracy per epoch for every BiLSTM run |
| `summary.csv`, `summary.md` | `report.py` | mean ± std over folds, per-fold tables; `summary.md` also has the confusion matrices |
| `per_class_f1.csv` | `report.py` | F1 per emotion, mean ± std over folds |
| `svm_minus_bilstm.csv` | `report.py` | per-fold score difference between the two models |

Model names: `svm` is trained on the training and validation actors of each
fold, `svm_train_actors_only` on the training actors only, `bilstm` on the
training actors with early stopping on the validation actors (at most 40
epochs), and `bilstm_150_epochs` the same with at most 150 epochs.

These files are derived from RAVDESS (Livingstone & Russo, 2018,
https://doi.org/10.5281/zenodo.1188976) and are shared under the same licence,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The code
in this repository is MIT-licensed (see `LICENSE`).
