"""Figures 1-8. Each PNG gets a sidecar JSON with its source data and checksum.

All figures are drawn from this repository's own results; none is copied from the paper.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve

from .config import Config
from .data import EXPECTED_FEATURES
from .models import DISPLAY_NAMES

# Colour-blind safe (Okabe-Ito).
COLOURS = {"row_level": "#0072B2", "speaker_aware": "#D55E00", "smote_before_split": "#999999"}
LABELS = {"row_level": "A: row-level", "speaker_aware": "B: speaker-aware",
          "smote_before_split": "leaky: SMOTE first"}


def _save(config: Config, figure, name: str, meta: dict, data) -> None:
    target = config.path("figures", name)
    figure.savefig(target, dpi=config.dpi, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    sidecar = {"figure": name, **meta,
               "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "source_data": data}
    target.with_suffix(".json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")


def _meta(filters: str, seed, protocol) -> dict:
    return {"filters": filters, "seed": seed, "protocol": protocol}


def correlation_matrix(config: Config, df: pd.DataFrame) -> None:
    corr = df[EXPECTED_FEATURES].corr()
    figure, axis = plt.subplots(figsize=(10, 8.5))
    image = axis.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = range(len(EXPECTED_FEATURES))
    axis.set_xticks(ticks, EXPECTED_FEATURES, rotation=90, fontsize=7)
    axis.set_yticks(ticks, EXPECTED_FEATURES, fontsize=7)
    figure.colorbar(image, ax=axis, shrink=0.8, label="Pearson r")
    axis.set_title("Predictor correlation matrix (all 195 recordings, descriptive only)")
    _save(config, figure, "figure_01_correlation_matrix.png",
          _meta("all rows, 22 predictors", None, "descriptive"), corr.round(4).to_dict())


def workflow(config: Config) -> None:
    figure, axis = plt.subplots(figsize=(11, 4.6))
    axis.set_xlim(0, 11)
    axis.set_ylim(0, 4.6)
    axis.axis("off")

    def box(x, y, text, colour="#E8F1F8", width=1.85):
        axis.add_patch(FancyBboxPatch((x, y), width, 0.8, boxstyle="round,pad=0.04",
                                      facecolor=colour, edgecolor="#333333"))
        axis.text(x + width / 2, y + 0.4, text, ha="center", va="center", fontsize=8)

    def arrow(start, end):
        axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#333333"})

    top = ["UCI Parkinsons\n195 recordings", "Validate schema,\nchecksum, manifest",
           "Split\nrow-level (A) or\nby speaker (B)"]
    for index, text in enumerate(top):
        box(0.1 + index * 2.3, 3.5, text)
    fit = ["Correlation filter\n|r| > 0.85", "RFE\n(random forest)", "Min-Max\nscaling",
           "SMOTE", "Fit model\n(ten classifiers)"]
    for index, text in enumerate(fit):
        box(0.1 + index * 2.2, 1.9, text, "#FDF0E1")
    for index in range(2):
        arrow((1.99 + index * 2.3, 3.9), (2.36 + index * 2.3, 3.9))
    for index in range(4):
        arrow((1.99 + index * 2.2, 2.3), (2.26 + index * 2.2, 2.3))
    arrow((5.6, 3.45), (1.0, 2.75))
    box(2.6, 0.3, "Held-out test rows\n(transform only, no SMOTE)", width=2.4)
    box(6.6, 0.3, "Metrics, ROC,\nconfusion matrices")
    arrow((9.7, 1.85), (8.4, 1.15))
    arrow((5.05, 0.7), (6.55, 0.7))
    axis.text(5.5, 1.5, "Shaded steps are fitted on training rows only, inside every CV fold",
              ha="center", fontsize=8, style="italic")
    _save(config, figure, "figure_02_workflow.png", _meta("schematic", None, "all"),
          {"training_only_steps": [text.replace("\n", " ") for text in fit]})


def _grouped_bars(axis, table: pd.DataFrame, metric: str, protocols: list[str]) -> None:
    models = list(DISPLAY_NAMES)
    width = 0.8 / len(protocols)
    for offset, protocol in enumerate(protocols):
        block = table[table.protocol == protocol].groupby("model")[metric].agg(["mean", "std"])
        block = block.reindex(models)
        positions = np.arange(len(models)) + offset * width - 0.4 + width / 2
        axis.bar(positions, block["mean"] * 100, width, yerr=block["std"].fillna(0) * 100,
                 color=COLOURS[protocol], label=LABELS[protocol], capsize=2)
    axis.set_xticks(np.arange(len(models)), [DISPLAY_NAMES[m] for m in models], rotation=35,
                    ha="right", fontsize=8)
    axis.set_ylim(0, 105)
    axis.set_ylabel("%")


def comparison_figures(config: Config, test: pd.DataFrame, seeds: list[int]) -> None:
    table = test[test.feature_set == "selected"]
    protocols = list(dict.fromkeys(table.protocol))
    meta = _meta("selected features, held-out test, bars = mean, whiskers = SD over seeds",
                 seeds, protocols)
    columns = ["protocol", "seed", "model", "accuracy", "roc_auc", "f1"]
    data = table[columns].to_dict("records")

    figure, axis = plt.subplots(figsize=(10, 4.5))
    _grouped_bars(axis, table, "roc_auc", protocols)
    axis.set_title("Held-out ROC-AUC, selected features")
    axis.legend(fontsize=8, loc="lower left")
    _save(config, figure, "figure_03_auc_comparison.png", meta, data)

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for axis, metric, title in zip(axes, ("accuracy", "roc_auc", "f1"),
                                   ("Accuracy", "ROC-AUC", "F1-score"), strict=True):
        _grouped_bars(axis, table, metric, protocols)
        axis.set_title(title)
    axes[0].legend(fontsize=8, loc="lower left")
    _save(config, figure, "figure_04_metric_comparison.png", meta, data)


def roc_curves(config: Config, scores: pd.DataFrame) -> None:
    subset = scores[scores.feature_set == "selected"]
    seed = int(subset.seed.iloc[0])
    subset = subset[subset.seed == seed]
    figure, axes = plt.subplots(2, 5, figsize=(17, 7), sharex=True, sharey=True)
    data = []
    for axis, model in zip(axes.flat, DISPLAY_NAMES, strict=True):
        for protocol, block in subset[subset.model == model].groupby("protocol", sort=False):
            fpr, tpr, _ = roc_curve(block.y_true, block.score)
            auc = roc_auc_score(block.y_true, block.score)
            axis.plot(fpr, tpr, color=COLOURS[protocol], label=f"{LABELS[protocol]} {auc:.2f}")
            data.append({"model": model, "protocol": protocol, "auc": round(float(auc), 4),
                         "fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()})
        axis.plot([0, 1], [0, 1], "--", color="#bbbbbb", linewidth=0.8)
        axis.set_title(DISPLAY_NAMES[model], fontsize=9)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7, loc="lower right", title="AUC", title_fontsize=7)
    figure.supxlabel("False positive rate")
    figure.supylabel("True positive rate")
    figure.suptitle(f"Held-out ROC curves, selected features, seed {seed}")
    figure.tight_layout()
    _save(config, figure, "figure_05_roc_curves.png",
          _meta("selected features, first seed", seed, list(dict.fromkeys(subset.protocol))), data)


def confusion_matrices(config: Config, test: pd.DataFrame) -> None:
    subset = test[test.feature_set == "selected"]
    seed = int(subset.seed.iloc[0])
    protocols = [p for p in ("speaker_aware", "row_level") if p in set(subset.protocol)]
    protocol = protocols[0] if protocols else subset.protocol.iloc[0]
    subset = subset[(subset.seed == seed) & (subset.protocol == protocol)].set_index("model")
    figure, axes = plt.subplots(2, 5, figsize=(14, 6))
    data = []
    for axis, model in zip(axes.flat, DISPLAY_NAMES, strict=True):
        axis.set_title(DISPLAY_NAMES[model], fontsize=9)
        if model not in subset.index:
            axis.axis("off")
            continue
        row = subset.loc[model]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        axis.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            colour = "white" if value > matrix.max() / 2 else "black"
            axis.text(j, i, str(value), ha="center", va="center", color=colour)
        axis.set_xticks([0, 1], ["healthy", "PD"], fontsize=8)
        axis.set_yticks([0, 1], ["healthy", "PD"], fontsize=8)
        data.append({"model": model, "matrix": matrix.tolist()})
    figure.supxlabel("Predicted")
    figure.supylabel("True")
    figure.suptitle(f"Held-out confusion matrices, {LABELS[protocol]}, seed {seed}")
    figure.tight_layout()
    _save(config, figure, "figure_06_confusion_matrices.png",
          _meta("selected features, first seed", seed, protocol), data)


def feature_selection(config: Config, selected: pd.DataFrame, seeds: list[int]) -> None:
    subset = selected[(selected.feature_set == "selected") & (selected.model == selected.model.iloc[0])]
    protocols = list(dict.fromkeys(subset.protocol))
    counts = (subset.groupby(["feature", "protocol"]).size().unstack(fill_value=0)
              .reindex(index=EXPECTED_FEATURES, columns=protocols, fill_value=0))
    share = counts / subset.groupby("protocol").seed.nunique().reindex(protocols)
    figure, axis = plt.subplots(figsize=(6, 8))
    image = axis.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(protocols)), [LABELS[p] for p in protocols], rotation=20, ha="right")
    axis.set_yticks(range(len(EXPECTED_FEATURES)), EXPECTED_FEATURES, fontsize=8)
    for (i, j), value in np.ndenumerate(counts.to_numpy()):
        axis.text(j, i, str(value), ha="center", va="center", fontsize=7,
                  color="white" if share.iat[i, j] > 0.5 else "black")
    figure.colorbar(image, ax=axis, shrink=0.6, label="share of seeds retained")
    axis.set_title("Features kept by correlation filter + RFE\n(number of seeds)")
    _save(config, figure, "figure_07_feature_selection.png",
          _meta("same selector for all models", seeds, protocols), counts.to_dict())


def score_distribution(config: Config, scores: pd.DataFrame, seeds: list[int]) -> None:
    subset = scores[(scores.feature_set == "selected") & (scores.model == "lightgbm")]
    if subset.empty:
        subset = scores[(scores.feature_set == "selected") & (scores.model == scores.model.iloc[0])]
    model = subset.model.iloc[0]
    protocols = list(dict.fromkeys(subset.protocol))
    figure, axes = plt.subplots(1, len(protocols), figsize=(4 * len(protocols), 3.4),
                                sharey=True, squeeze=False)
    bins = np.linspace(0, 1, 21)
    data = {}
    for axis, protocol in zip(axes[0], protocols, strict=True):
        block = subset[subset.protocol == protocol]
        for value, label, colour in ((0, "healthy", "#009E73"), (1, "PD", "#CC79A7")):
            values = block[block.y_true == value].score
            axis.hist(values, bins=bins, alpha=0.65, color=colour, label=label, density=True)
            data[f"{protocol}_{label}"] = values.round(4).tolist()
        axis.set_title(LABELS[protocol], fontsize=9)
        axis.set_xlabel("predicted score for PD")
    axes[0][0].set_ylabel("density")
    axes[0][0].legend(fontsize=8)
    figure.suptitle(f"Additional analysis: {DISPLAY_NAMES[model]} test scores pooled over seeds",
                    y=1.04)
    _save(config, figure, "figure_08_score_distribution.png",
          _meta(f"{model}, selected features", seeds, protocols), data)


def write_figures(config: Config, df: pd.DataFrame) -> None:
    tables = {name: config.root / "tables" / file for name, file in (
        ("test", "table_08_held_out_test_metrics.csv"),
        ("selected", "table_06_selected_features.csv"))}
    scores_path = config.root / "artifacts" / "predictions" / "test_scores.csv"
    missing = [str(p) for p in (*tables.values(), scores_path) if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Run `run-all` first; missing results: {missing}")
    test = pd.read_csv(tables["test"])
    selected = pd.read_csv(tables["selected"])
    scores = pd.read_csv(scores_path)
    seeds = sorted(int(s) for s in test.seed.unique())
    correlation_matrix(config, df)
    workflow(config)
    comparison_figures(config, test, seeds)
    roc_curves(config, scores)
    confusion_matrices(config, test)
    feature_selection(config, selected, seeds)
    score_distribution(config, scores, seeds)
