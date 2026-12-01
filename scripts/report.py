"""Summarise results/ into tables and figures.

    python scripts/report.py

Reads results/<model>/fold_scores.csv and predictions.csv and writes
results/summary.csv, results/per_class_f1.csv, results/svm_minus_bilstm.csv,
results/summary.md and the PNG files in figures/. Every number in the README
comes from these files.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from ser.metrics import METRICS, summarise
from ser.ravdess import CLASS_NAMES

RESULTS = Path("results")
FIGURES = Path("figures")
MODELS = {
    "svm": "SVM on functionals",
    "svm_train_actors_only": "SVM, BiLSTM's training actors only",
    "bilstm": "BiLSTM on frame features",
    "bilstm_150_epochs": "BiLSTM, up to 150 epochs",
}
# Axis labels name what differs: training actors for the SVM, the epoch cap for the BiLSTM.
SHORT = {
    "svm": "SVM\n19-20 actors",
    "svm_train_actors_only": "SVM\n14-15 actors",
    "bilstm": "BiLSTM\n40 epochs",
    "bilstm_150_epochs": "BiLSTM\n150 epochs",
}
PLOTTED = ("svm", "bilstm", "bilstm_150_epochs")
FOLD_PLOT = ("svm", "svm_train_actors_only", "bilstm", "bilstm_150_epochs")
METRIC_NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
                "macro_f1": "Macro F1"}

# Reference palette (dataviz skill): categorical slots 1-3, blue sequential ramp, text inks.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# The SVM trained on fewer actors is a lighter step of the SVM's blue: same model, less data.
SERIES = {"svm": "#2a78d6", "svm_train_actors_only": "#86b6ef", "bilstm": "#eb6834",
          "bilstm_150_epochs": "#1baf7a"}
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(model):
    folder = RESULTS / model
    return pd.read_csv(folder / "fold_scores.csv"), pd.read_csv(folder / "predictions.csv")


def per_fold(scores):
    """One row per fold; a model run with several seeds is averaged over them first."""
    return scores.groupby("fold", as_index=False)[list(METRICS)].mean()


def per_class_f1(preds):
    rows = []
    for (fold, seed), part in preds.groupby(["fold", "seed"]):
        f1 = f1_score(part["true"], part["pred"], labels=CLASS_NAMES, average=None, zero_division=0)
        rows += [{"fold": fold, "seed": seed, "emotion": c, "f1": v} for c, v in zip(CLASS_NAMES, f1)]
    table = pd.DataFrame(rows).groupby(["fold", "emotion"], as_index=False)["f1"].mean()
    return table.groupby("emotion")["f1"].agg(mean="mean", std=lambda s: s.std(ddof=1))


def pct(x):
    return f"{100 * x:.1f}"


def confusion(preds):
    """For each true emotion, the share of its clips given each label, pooled over folds and seeds."""
    return confusion_matrix(preds["true"], preds["pred"], labels=CLASS_NAMES, normalize="true")


def whole_pct(x):
    return f"{100 * x:.0f}"


def fig_confusion(preds, model, n_seeds):
    cm = confusion(preds)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, whole_pct(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > 0.45 else INK)
    ax.set_xticks(range(8), CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(8), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    runs = f", {n_seeds} seeds" if n_seeds > 1 else ""
    ax.set_title(f"{MODELS[model]}: % of each true class\n"
                 f"test predictions pooled over 5 actor folds{runs}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / f"confusion_{model}.png", dpi=150)
    plt.close(fig)


def fig_per_class(f1_tables, models):
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    x = np.arange(len(CLASS_NAMES))
    gap = 0.02
    width = (0.8 - gap * (len(models) - 1)) / len(models)
    for k, model in enumerate(models):
        offset = (k - (len(models) - 1) / 2) * (width + gap)
        t = f1_tables[model].loc[CLASS_NAMES]
        ax.bar(x + offset, 100 * t["mean"], width, color=SERIES[model], zorder=2,
               label=SHORT[model].replace("\n", ", "))
        ax.errorbar(x + offset, 100 * t["mean"], yerr=100 * t["std"], fmt="none", ecolor=INK_2,
                    elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylim(0, 100)
    ax.set_ylabel("F1 (%, mean over folds)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right", ncols=len(models))
    ax.set_title("F1 per emotion on test actors (error bars: 1 std across 5 folds)")
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_f1.png", dpi=150)
    plt.close(fig)


def fig_folds(folds, models):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    xs = np.arange(len(models))
    for ax, metric in zip(axes, METRICS):
        values = 100 * np.array([folds[m].set_index("fold")[metric].to_numpy() for m in models])
        for fold_values in values.T:
            ax.plot(xs, fold_values, color=GRID, linewidth=1.5, zorder=1)
        for x, m in zip(xs, models):
            ax.scatter(np.full(values.shape[1], x), values[x], s=36, color=SERIES[m], zorder=2,
                       edgecolors=SURFACE, linewidths=1.5)
        ax.set_xticks(xs, [SHORT[m] for m in models], fontsize=8.5)
        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_title(METRIC_NAMES[metric], fontsize=10)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.tick_params(length=0)
    axes[0].set_ylabel("% on the fold's test actors")
    fig.suptitle("Same 5 actor folds for every model (one grey line per fold)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "fold_scores.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    available = [m for m in MODELS if (RESULTS / m / "fold_scores.csv").exists()]
    scores = {m: load(m)[0] for m in available}
    preds = {m: load(m)[1] for m in available}
    folds = {m: per_fold(scores[m]) for m in available}
    bilstms = [m for m in ("bilstm", "bilstm_150_epochs") if m in available]

    rows = []
    for m in available:
        summary = summarise(folds[m]).set_index("metric")
        for metric in METRICS:
            row = {"model": m, "metric": metric, "mean": summary.loc[metric, "mean"],
                   "std": summary.loc[metric, "std"], "n_folds": int(summary.loc[metric, "n_folds"]),
                   "n_seeds": scores[m]["seed"].nunique()}
            row.update({f"fold_{f}": v for f, v in zip(folds[m]["fold"], folds[m][metric])})
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6f")

    f1_tables = {m: per_class_f1(preds[m]) for m in available}
    pd.concat(f1_tables, names=["model"]).to_csv(RESULTS / "per_class_f1.csv", float_format="%.6f")

    lines = ["# Results", "",
             "Generated by `scripts/report.py`; do not edit by hand. Scores are on test actors",
             "only, as mean ± sample standard deviation (ddof=1) over the 5 actor folds in",
             "`results/splits.csv`. Each fold has 4 or 5 test actors (240 or 300 clips). For a",
             "model trained with several seeds, each fold's score is the mean over its seeds.", "",
             "| Model | " + " | ".join(METRIC_NAMES[m] + " (%)" for m in METRICS) + " | Seeds |",
             "|---|" + "---|" * (len(METRICS) + 1)]
    for m in available:
        part = summary[summary["model"] == m].set_index("metric")
        cells = [f"{pct(part.loc[x, 'mean'])} ± {pct(part.loc[x, 'std'])}" for x in METRICS]
        lines.append(f"| {MODELS[m]} | " + " | ".join(cells) + f" | {part['n_seeds'].iloc[0]} |")

    fold_ids = list(folds[available[0]]["fold"])
    lines += ["", "## Per fold (%)", "",
              "| Model | Metric | " + " | ".join(f"Fold {f}" for f in fold_ids) + " |",
              "|---|---|" + "---|" * len(fold_ids)]
    for m in available:
        for metric in METRICS:
            lines.append(f"| {MODELS[m]} | {METRIC_NAMES[metric]} | "
                         + " | ".join(pct(v) for v in folds[m][metric]) + " |")

    svms = [m for m in ("svm", "svm_train_actors_only") if m in available]
    if svms and bilstms:
        diffs = []
        lines += ["", "## SVM minus BiLSTM, fold by fold", "",
                  "Positive means the SVM scored higher on that fold's test actors.", "",
                  "| SVM run | BiLSTM run | Metric | Mean difference (points) | Std | "
                  "Folds where the SVM is higher |",
                  "|---|---|---|---|---|---|"]
        for s in svms:
            for b in bilstms:
                diff = (folds[s].set_index("fold")[list(METRICS)]
                        - folds[b].set_index("fold")[list(METRICS)])
                diffs.append(diff.assign(svm_run=s, bilstm_run=b).reset_index())
                for metric in METRICS:
                    d = diff[metric]
                    lines.append(f"| {MODELS[s]} | {MODELS[b]} | {METRIC_NAMES[metric]} | "
                                 f"{pct(d.mean())} | {pct(d.std(ddof=1))} | "
                                 f"{int((d > 0).sum())} of {len(d)} |")
        pd.concat(diffs, ignore_index=True)[["svm_run", "bilstm_run", "fold", *METRICS]].to_csv(
            RESULTS / "svm_minus_bilstm.csv", index=False, float_format="%.6f")

    for b in bilstms:
        s = scores[b]
        spread = s.groupby("fold")[list(METRICS)].std(ddof=1).mean()
        config = json.loads((RESULTS / b / "run_info.json").read_text(encoding="utf-8"))["config"]
        cap, patience = config["max_epochs"], config["early_stopping_patience"]
        at_cap = int((s["epochs_run"] == cap).sum())
        lines += ["", f"## {MODELS[b]}: seeds and early stopping", "",
                  f"Seeds {', '.join(str(x) for x in sorted(s['seed'].unique()))}. Mean over folds of the "
                  "standard deviation across seeds within a fold, in points: "
                  + ", ".join(f"{METRIC_NAMES[m].lower().replace('f1', 'F1')} {pct(spread[m])}"
                              for m in METRICS) + ".", "",
                  f"Epoch cap {cap}; training stops early after {patience} epochs without a lower "
                  f"validation loss. Best epoch (lowest validation loss) ranged from "
                  f"{int(s['best_epoch'].min())} to {int(s['best_epoch'].max())}, median "
                  f"{s['best_epoch'].median():g}. {at_cap} of {len(s)} runs reached the cap before "
                  "early stopping triggered."]

    lines += ["", "## F1 per emotion (mean ± std over folds, %)", "",
              "| Emotion | " + " | ".join(MODELS[m] for m in available) + " |",
              "|---|" + "---|" * len(available)]
    for c in CLASS_NAMES:
        lines.append(f"| {c} | " + " | ".join(
            f"{pct(f1_tables[m].loc[c, 'mean'])} ± {pct(f1_tables[m].loc[c, 'std'])}" for m in available) + " |")

    lines += ["", "## Confusion matrices (% of each true emotion)", "",
              "Test predictions pooled over the 5 actor folds, and over the seeds for a model",
              "trained with several, rounded to whole percent as in",
              "`figures/confusion_<model>.png`. Rows are the true emotion."]
    for m in PLOTTED:
        if m in available:
            cm = confusion(preds[m])
            lines += ["", f"### {MODELS[m]}", "",
                      "| True | " + " | ".join(CLASS_NAMES) + " |",
                      "|---|" + "---|" * len(CLASS_NAMES)]
            lines += [f"| {c} | " + " | ".join(whole_pct(v) for v in cm[i]) + " |"
                      for i, c in enumerate(CLASS_NAMES)]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for m in PLOTTED:
        if m in available:
            fig_confusion(preds[m], m, scores[m]["seed"].nunique())
    plotted = [m for m in PLOTTED if m in available]
    if len(plotted) > 1:
        fig_per_class(f1_tables, plotted)
        fig_folds(folds, [m for m in FOLD_PLOT if m in available])
    print(f"wrote {RESULTS / 'summary.md'}, {RESULTS / 'summary.csv'} and figures in {FIGURES}/")


if __name__ == "__main__":
    main()
