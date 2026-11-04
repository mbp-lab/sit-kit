from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from sit_kit.classification.data import DEFAULT_MULTICLASS_CLASSES, DEFAULT_TARGET_LABELS
from sit_kit.visualizations.common import save_figure


def plot_multilabel_roc_pr(
    frame: pd.DataFrame,
    *,
    figures_dir: Path,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
) -> dict[str, Path]:
    """Plot multilabel ROC and PR curves in paper-ready multi-panel figures."""

    roc_fig, roc_axes = plt.subplots(2, 2, figsize=(10, 8))
    pr_fig, pr_axes = plt.subplots(2, 2, figsize=(10, 8))
    roc_axes_flat = roc_axes.ravel()
    pr_axes_flat = pr_axes.ravel()

    for index, label in enumerate(target_labels):
        roc_ax = roc_axes_flat[index]
        pr_ax = pr_axes_flat[index]
        y_true = frame[f"{label}_true"].to_numpy(dtype=int)
        y_prob = frame[f"{label}_prob"].to_numpy(dtype=float)

        if len(np.unique(y_true)) < 2:
            _annotate_unavailable_axis(roc_ax, f"{label} ROC unavailable")
            _annotate_unavailable_axis(pr_ax, f"{label} PR unavailable")
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)

        roc_ax.plot(fpr, tpr, linewidth=2.0)
        roc_ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.0)
        roc_ax.set_title(f"{label} ROC")
        roc_ax.set_xlabel("False Positive Rate")
        roc_ax.set_ylabel("True Positive Rate")
        roc_ax.grid(alpha=0.2)

        pr_ax.plot(recall, precision, linewidth=2.0)
        pr_ax.set_title(f"{label} PR")
        pr_ax.set_xlabel("Recall")
        pr_ax.set_ylabel("Precision")
        pr_ax.grid(alpha=0.2)

    _hide_extra_axes(roc_axes_flat, len(target_labels))
    _hide_extra_axes(pr_axes_flat, len(target_labels))
    roc_path = figures_dir / "multilabel_roc_curves.png"
    pr_path = figures_dir / "multilabel_pr_curves.png"
    save_figure(roc_fig, roc_path)
    save_figure(pr_fig, pr_path)
    return {"roc": roc_path, "pr": pr_path}


def plot_probability_distributions(
    frame: pd.DataFrame,
    *,
    figures_dir: Path,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
) -> Path:
    """Plot predicted probability histograms for positives and negatives per label."""

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes_flat = axes.ravel()
    bins = np.linspace(0.0, 1.0, 16)

    for index, label in enumerate(target_labels):
        ax = axes_flat[index]
        y_true = frame[f"{label}_true"].to_numpy(dtype=int)
        y_prob = frame[f"{label}_prob"].to_numpy(dtype=float)
        positives = y_prob[y_true == 1]
        negatives = y_prob[y_true == 0]

        if len(negatives) > 0:
            ax.hist(negatives, bins=bins, alpha=0.5, label="True negative", density=True)
        if len(positives) > 0:
            ax.hist(positives, bins=bins, alpha=0.5, label="True positive", density=True)
        ax.set_title(f"{label} probability distribution")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)

    _hide_extra_axes(axes_flat, len(target_labels))
    path = figures_dir / "multilabel_probability_histograms.png"
    save_figure(fig, path)
    return path


def plot_calibration_curves(
    frame: pd.DataFrame,
    *,
    figures_dir: Path,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
) -> Path:
    """Plot reliability curves per multilabel target when feasible."""

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes_flat = axes.ravel()
    for index, label in enumerate(target_labels):
        ax = axes_flat[index]
        y_true = frame[f"{label}_true"].to_numpy(dtype=int)
        y_prob = frame[f"{label}_prob"].to_numpy(dtype=float)

        if len(np.unique(y_true)) < 2 or len(y_true) < 10:
            _annotate_unavailable_axis(ax, f"{label} calibration unavailable")
            continue

        bins = int(np.clip(len(y_true) // 20, 4, 10))
        try:
            frac_pos, mean_pred = calibration_curve(
                y_true,
                y_prob,
                n_bins=bins,
                strategy="quantile",
            )
        except ValueError:
            _annotate_unavailable_axis(ax, f"{label} calibration unavailable")
            continue

        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.5)
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.0)
        ax.set_title(f"{label} calibration")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
        ax.grid(alpha=0.2)

    _hide_extra_axes(axes_flat, len(target_labels))
    path = figures_dir / "multilabel_calibration_curves.png"
    save_figure(fig, path)
    return path


def plot_multilabel_metric_bars(
    per_label_metrics: pd.DataFrame,
    *,
    figures_dir: Path,
) -> dict[str, Path]:
    """Plot bar charts of key multilabel per-label metrics."""

    label_metrics = per_label_metrics.loc[per_label_metrics["row_type"] == "label"].copy()
    labels = label_metrics["label"].tolist()
    x = np.arange(len(labels), dtype=float)
    width = 0.35

    fig_auc, ax_auc = plt.subplots(figsize=(8, 4.8))
    ax_auc.bar(x - width / 2.0, label_metrics["auroc"].fillna(0.0), width=width, label="AUROC")
    ax_auc.bar(x + width / 2.0, label_metrics["auprc"].fillna(0.0), width=width, label="AUPRC")
    ax_auc.set_xticks(x)
    ax_auc.set_xticklabels(labels)
    ax_auc.set_ylim(0.0, 1.0)
    ax_auc.set_ylabel("Score")
    ax_auc.set_title("Per-label AUROC and AUPRC")
    ax_auc.legend(frameon=False)
    ax_auc.grid(alpha=0.2)

    fig_prf, ax_prf = plt.subplots(figsize=(8, 4.8))
    offsets = np.array([-width, 0.0, width])
    for offset, column, title in zip(
        offsets,
        ["precision", "recall", "f1"],
        ["Precision", "Recall", "F1"],
        strict=False,
    ):
        ax_prf.bar(x + offset, label_metrics[column].fillna(0.0), width=width, label=title)
    ax_prf.set_xticks(x)
    ax_prf.set_xticklabels(labels)
    ax_prf.set_ylim(0.0, 1.0)
    ax_prf.set_ylabel("Score")
    ax_prf.set_title("Per-label precision, recall, and F1 at threshold 0.5")
    ax_prf.legend(frameon=False)
    ax_prf.grid(alpha=0.2)

    auc_path = figures_dir / "multilabel_auroc_auprc_bars.png"
    prf_path = figures_dir / "multilabel_precision_recall_f1_bars.png"
    save_figure(fig_auc, auc_path)
    save_figure(fig_prf, prf_path)
    return {"auc": auc_path, "prf": prf_path}


def plot_multiclass_confusion_matrices(
    confusion_matrix_df: pd.DataFrame,
    *,
    figures_dir: Path,
) -> dict[str, Path]:
    """Plot raw and normalized confusion matrices for clean multiclass analysis."""

    raw_matrix = confusion_matrix_df.drop(columns=["true_label"]).to_numpy(dtype=float)
    labels = confusion_matrix_df["true_label"].astype(str).tolist()
    normalized_matrix = raw_matrix.copy()
    row_sums = normalized_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    normalized_matrix = normalized_matrix / row_sums

    raw_fig = _plot_heatmap(
        raw_matrix,
        labels=labels,
        title="Clean multiclass confusion matrix",
        value_format=".0f",
        colorbar_label="Count",
    )
    norm_fig = _plot_heatmap(
        normalized_matrix,
        labels=labels,
        title="Clean multiclass normalized confusion matrix",
        value_format=".2f",
        colorbar_label="Row-normalized proportion",
    )

    raw_path = figures_dir / "multiclass_confusion_matrix_raw.png"
    norm_path = figures_dir / "multiclass_confusion_matrix_normalized.png"
    save_figure(raw_fig, raw_path)
    save_figure(norm_fig, norm_path)
    return {"raw": raw_path, "normalized": norm_path}


def plot_multiclass_ovr_roc_pr(
    frame: pd.DataFrame,
    *,
    figures_dir: Path,
    class_labels: Sequence[str] = DEFAULT_MULTICLASS_CLASSES,
    target_col: str = "multiclass_target",
    prob_prefix: str = "multiclass_prob_",
) -> dict[str, Path]:
    """Plot one-vs-rest ROC and PR curves for each clean multiclass class."""

    roc_fig, roc_axes = plt.subplots(2, 3, figsize=(12, 8))
    pr_fig, pr_axes = plt.subplots(2, 3, figsize=(12, 8))
    roc_axes_flat = roc_axes.ravel()
    pr_axes_flat = pr_axes.ravel()

    for index, label in enumerate(class_labels):
        roc_ax = roc_axes_flat[index]
        pr_ax = pr_axes_flat[index]
        y_true = (frame[target_col].astype(str) == label).astype(int).to_numpy()
        y_prob = frame[f"{prob_prefix}{label}"].to_numpy(dtype=float)

        if len(np.unique(y_true)) < 2:
            _annotate_unavailable_axis(roc_ax, f"{label} ROC unavailable")
            _annotate_unavailable_axis(pr_ax, f"{label} PR unavailable")
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)

        roc_ax.plot(fpr, tpr, linewidth=2.0)
        roc_ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.0)
        roc_ax.set_title(f"{label} one-vs-rest ROC")
        roc_ax.set_xlabel("False Positive Rate")
        roc_ax.set_ylabel("True Positive Rate")
        roc_ax.grid(alpha=0.2)

        pr_ax.plot(recall, precision, linewidth=2.0)
        pr_ax.set_title(f"{label} one-vs-rest PR")
        pr_ax.set_xlabel("Recall")
        pr_ax.set_ylabel("Precision")
        pr_ax.grid(alpha=0.2)

    _hide_extra_axes(roc_axes_flat, len(class_labels))
    _hide_extra_axes(pr_axes_flat, len(class_labels))
    roc_path = figures_dir / "multiclass_ovr_roc_curves.png"
    pr_path = figures_dir / "multiclass_ovr_pr_curves.png"
    save_figure(roc_fig, roc_path)
    save_figure(pr_fig, pr_path)
    return {"roc": roc_path, "pr": pr_path}


def plot_multiclass_class_distribution(
    frame: pd.DataFrame,
    *,
    figures_dir: Path,
    target_col: str = "multiclass_target",
) -> Path:
    """Plot the clean multiclass class distribution."""

    counts = frame[target_col].astype(str).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(counts.index.tolist(), counts.values.astype(float))
    ax.set_title("Clean multiclass class distribution")
    ax.set_ylabel("Participants")
    ax.grid(alpha=0.2, axis="y")
    path = figures_dir / "multiclass_class_distribution.png"
    save_figure(fig, path)
    return path


def plot_regime_comparison_summary(
    summary_table: pd.DataFrame,
    *,
    figures_dir: Path,
) -> Path:
    """Plot grouped bar charts comparing full-training and clear-training by subgroup."""

    metrics = [
        "macro_f1",
        "micro_f1",
        "macro_auprc",
        "macro_auroc",
        "subset_accuracy",
        "hamming_loss",
    ]
    regimes = list(dict.fromkeys(summary_table["training_regime"].tolist()))
    subgroups = list(dict.fromkeys(summary_table["subgroup"].tolist()))

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.ravel()
    x = np.arange(len(subgroups), dtype=float)
    width = 0.35 if len(regimes) <= 2 else max(0.2, 0.7 / max(len(regimes), 1))
    offsets = np.linspace(
        -(len(regimes) - 1) / 2.0,
        (len(regimes) - 1) / 2.0,
        len(regimes),
    ) * width

    for ax, metric in zip(axes_flat, metrics, strict=False):
        for offset, regime in zip(offsets, regimes, strict=False):
            series = (
                summary_table.loc[summary_table["training_regime"] == regime]
                .set_index("subgroup")
                .reindex(subgroups)[metric]
                .fillna(0.0)
            )
            ax.bar(x + offset, series.to_numpy(dtype=float), width=width, label=regime)
        ax.set_xticks(x)
        ax.set_xticklabels(subgroups, rotation=20, ha="right")
        ax.set_title(metric.replace("_", " ").title())
        ax.grid(alpha=0.2, axis="y")
        if metric != "hamming_loss":
            ax.set_ylim(0.0, 1.0)
    axes_flat[0].legend(frameon=False)

    path = figures_dir / "regime_comparison_summary.png"
    save_figure(fig, path)
    return path


def plot_regime_per_label_comparison(
    per_label_table: pd.DataFrame,
    *,
    figures_dir: Path,
) -> Path:
    """Plot grouped bar charts comparing training regimes across labels."""

    metrics = ["auroc", "auprc", "f1"]
    regimes = list(dict.fromkeys(per_label_table["training_regime"].tolist()))
    labels = list(dict.fromkeys(per_label_table["label"].tolist()))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    x = np.arange(len(labels), dtype=float)
    width = 0.35 if len(regimes) <= 2 else max(0.2, 0.7 / max(len(regimes), 1))
    offsets = np.linspace(
        -(len(regimes) - 1) / 2.0,
        (len(regimes) - 1) / 2.0,
        len(regimes),
    ) * width

    for ax, metric in zip(axes, metrics, strict=False):
        for offset, regime in zip(offsets, regimes, strict=False):
            series = (
                per_label_table.loc[per_label_table["training_regime"] == regime]
                .set_index("label")
                .reindex(labels)[metric]
                .fillna(0.0)
            )
            ax.bar(x + offset, series.to_numpy(dtype=float), width=width, label=regime)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(metric.upper())
        ax.grid(alpha=0.2, axis="y")
    axes[0].legend(frameon=False)

    path = figures_dir / "regime_comparison_per_label.png"
    save_figure(fig, path)
    return path


def plot_ablation_overall_metrics(
    overall_table: pd.DataFrame,
    *,
    figures_dir: Path,
) -> Path:
    """Plot key overall multilabel metrics across modality ablations."""

    plot_df = overall_table.loc[overall_table["row_type"] == "aggregate"].copy()
    ablations = plot_df["ablation"].astype(str).tolist()
    x = np.arange(len(ablations), dtype=float)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - width, plot_df["macro_auroc"].fillna(0.0), width=width, label="Macro AUROC")
    ax.bar(x, plot_df["macro_auprc"].fillna(0.0), width=width, label="Macro AUPRC")
    ax.bar(x + width, plot_df["macro_f1"].fillna(0.0), width=width, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(ablations, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Overall multilabel metrics by modality ablation")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, axis="y")

    path = figures_dir / "ablation_overall_metrics.png"
    save_figure(fig, path)
    return path


def plot_ablation_per_label_auprc(
    per_label_table: pd.DataFrame,
    *,
    figures_dir: Path,
) -> Path:
    """Plot per-label AUPRC across modality ablations."""

    plot_df = per_label_table.loc[per_label_table["row_type"] == "label"].copy()
    ablations = list(dict.fromkeys(plot_df["ablation"].astype(str).tolist()))
    labels = list(dict.fromkeys(plot_df["label"].astype(str).tolist()))
    x = np.arange(len(ablations), dtype=float)
    width = 0.18 if len(labels) >= 4 else 0.22
    offsets = np.linspace(
        -(len(labels) - 1) / 2.0,
        (len(labels) - 1) / 2.0,
        len(labels),
    ) * width

    fig, ax = plt.subplots(figsize=(12, 4.8))
    for offset, label in zip(offsets, labels, strict=False):
        series = (
            plot_df.loc[plot_df["label"] == label]
            .set_index("ablation")
            .reindex(ablations)["auprc"]
            .fillna(0.0)
        )
        ax.bar(x + offset, series.to_numpy(dtype=float), width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(ablations, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("AUPRC")
    ax.set_title("Per-label AUPRC by modality ablation")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, axis="y")

    path = figures_dir / "ablation_per_label_auprc.png"
    save_figure(fig, path)
    return path


def plot_asd_ablation_metrics(
    per_label_table: pd.DataFrame,
    *,
    figures_dir: Path,
) -> Path:
    """Plot ASD-specific AUROC, AUPRC, and F1 across modality ablations."""

    plot_df = per_label_table.loc[
        (per_label_table["row_type"] == "label") & (per_label_table["label"] == "ASD")
    ].copy()
    ablations = plot_df["ablation"].astype(str).tolist()
    x = np.arange(len(ablations), dtype=float)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - width, plot_df["auroc"].fillna(0.0), width=width, label="AUROC")
    ax.bar(x, plot_df["auprc"].fillna(0.0), width=width, label="AUPRC")
    ax.bar(x + width, plot_df["f1"].fillna(0.0), width=width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(ablations, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("ASD metrics by modality ablation")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, axis="y")

    path = figures_dir / "ablation_asd_metrics.png"
    save_figure(fig, path)
    return path


def plot_multilabel_threshold_curves(
    threshold_table: pd.DataFrame,
    *,
    operating_points: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    """Plot threshold trade-offs for each multilabel target."""

    figure_paths: dict[str, Path] = {}
    labels = list(dict.fromkeys(threshold_table["label"].astype(str).tolist()))
    for label in labels:
        label_thresholds = threshold_table.loc[threshold_table["label"] == label].reset_index(drop=True)
        label_operating_points = operating_points.loc[operating_points["label"] == label].reset_index(drop=True)
        figure_paths.update(
            _plot_single_label_threshold_curves(
                label_thresholds,
                operating_points=label_operating_points,
                figures_dir=figures_dir,
                label=label,
            )
        )
    return figure_paths


def plot_asd_threshold_curves(
    threshold_table: pd.DataFrame,
    *,
    operating_points: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    """Backward-compatible ASD-only threshold plotting wrapper."""

    asd_thresholds = threshold_table.loc[threshold_table["label"] == "ASD"].reset_index(drop=True)
    asd_operating_points = operating_points.loc[operating_points["label"] == "ASD"].reset_index(drop=True)
    return _plot_single_label_threshold_curves(
        asd_thresholds,
        operating_points=asd_operating_points,
        figures_dir=figures_dir,
        label="ASD",
    )


def _plot_single_label_threshold_curves(
    threshold_table: pd.DataFrame,
    *,
    operating_points: pd.DataFrame,
    figures_dir: Path,
    label: str,
) -> dict[str, Path]:
    subgroup_order = ["full_sample", "clean_control", "clear_case", "comorbid_case"]
    figure_paths: dict[str, Path] = {}
    label_slug = str(label).strip().lower()

    prf_fig, prf_axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, subgroup_name in zip(prf_axes.ravel(), subgroup_order, strict=False):
        subgroup_df = threshold_table.loc[threshold_table["subgroup"] == subgroup_name].copy()
        if subgroup_df.empty:
            _annotate_unavailable_axis(ax, f"{subgroup_name} unavailable")
            continue
        subgroup_df = subgroup_df.sort_values("threshold")
        ax.plot(subgroup_df["threshold"], subgroup_df["precision"], label="Precision", linewidth=2.0)
        ax.plot(subgroup_df["threshold"], subgroup_df["recall"], label="Recall", linewidth=2.0)
        ax.plot(subgroup_df["threshold"], subgroup_df["f1"], label="F1", linewidth=2.0)
        _mark_operating_points(ax, operating_points, subgroup_name=subgroup_name)
        ax.set_title(subgroup_name.replace("_", " ").title())
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.2)
    prf_axes.ravel()[0].legend(frameon=False)
    prf_path = figures_dir / f"{label_slug}_threshold_precision_recall_f1.png"
    save_figure(prf_fig, prf_path)
    figure_paths[f"{label_slug}_threshold_precision_recall_f1"] = prf_path

    spec_fig, spec_axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, subgroup_name in zip(spec_axes.ravel(), subgroup_order, strict=False):
        subgroup_df = threshold_table.loc[threshold_table["subgroup"] == subgroup_name].copy()
        if subgroup_df.empty:
            _annotate_unavailable_axis(ax, f"{subgroup_name} unavailable")
            continue
        subgroup_df = subgroup_df.sort_values("threshold")
        ax.plot(subgroup_df["threshold"], subgroup_df["specificity"], label="Specificity", linewidth=2.0)
        ax.plot(subgroup_df["threshold"], subgroup_df["npv"], label="NPV", linewidth=2.0)
        _mark_operating_points(ax, operating_points, subgroup_name=subgroup_name)
        ax.set_title(subgroup_name.replace("_", " ").title())
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.2)
    spec_axes.ravel()[0].legend(frameon=False)
    spec_path = figures_dir / f"{label_slug}_threshold_specificity_npv.png"
    save_figure(spec_fig, spec_path)
    figure_paths[f"{label_slug}_threshold_specificity_npv"] = spec_path

    control_df = threshold_table.loc[threshold_table["subgroup"] == "clean_control"].copy().sort_values("threshold")
    control_fig, control_ax = plt.subplots(figsize=(8, 4.8))
    if control_df.empty:
        _annotate_unavailable_axis(control_ax, "clean control unavailable")
    else:
        control_ax.plot(
            control_df["threshold"],
            control_df["false_positive_rate"],
            linewidth=2.0,
            label="Clean-control false-positive rate",
        )
        _mark_operating_points(control_ax, operating_points, subgroup_name="clean_control")
        control_ax.set_ylim(0.0, 1.0)
        control_ax.set_xlabel("Threshold")
        control_ax.set_ylabel("False Positive Rate")
        control_ax.set_title(f"Clean-control {label} false-positive rate")
        control_ax.grid(alpha=0.2)
    control_path = figures_dir / f"{label_slug}_threshold_clean_control_fpr.png"
    save_figure(control_fig, control_path)
    figure_paths[f"{label_slug}_threshold_clean_control_fpr"] = control_path

    sensitivity_fig, sensitivity_ax = plt.subplots(figsize=(8, 4.8))
    sensitivity_groups = ["full_sample", "clear_case", "comorbid_case"]
    for subgroup_name in sensitivity_groups:
        subgroup_df = threshold_table.loc[threshold_table["subgroup"] == subgroup_name].copy().sort_values("threshold")
        if subgroup_df.empty:
            continue
        sensitivity_ax.plot(
            subgroup_df["threshold"],
            subgroup_df["recall"],
            linewidth=2.0,
            label=subgroup_name.replace("_", " ").title(),
        )
    _mark_operating_points(sensitivity_ax, operating_points, subgroup_name="full_sample")
    sensitivity_ax.set_ylim(0.0, 1.0)
    sensitivity_ax.set_xlabel("Threshold")
    sensitivity_ax.set_ylabel("Sensitivity")
    sensitivity_ax.set_title(f"{label} sensitivity across thresholds")
    sensitivity_ax.legend(frameon=False)
    sensitivity_ax.grid(alpha=0.2)
    sensitivity_path = figures_dir / f"{label_slug}_threshold_sensitivity.png"
    save_figure(sensitivity_fig, sensitivity_path)
    figure_paths[f"{label_slug}_threshold_sensitivity"] = sensitivity_path

    return figure_paths


def _plot_heatmap(
    matrix: np.ndarray,
    *,
    labels: Sequence[str],
    title: str,
    value_format: str,
    colorbar_label: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(
                col_index,
                row_index,
                format(matrix[row_index, col_index], value_format),
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.set_ylabel(colorbar_label, rotation=90, va="bottom")
    return fig


def _annotate_unavailable_axis(ax: plt.Axes, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def _hide_extra_axes(axes: Sequence[plt.Axes], used_count: int) -> None:
    for axis in axes[used_count:]:
        axis.set_visible(False)


def _mark_operating_points(
    ax: plt.Axes,
    operating_points: pd.DataFrame,
    *,
    subgroup_name: str,
) -> None:
    markers = {
        "threshold_0.50": ("0.5", "grey"),
        "best_f1": ("best F1", "tab:green"),
        "recall_ge_0.80": ("recall>=0.80", "tab:orange"),
        "recall_ge_0.90": ("recall>=0.90", "tab:red"),
    }
    subset = operating_points.loc[operating_points["subgroup"] == subgroup_name]
    for operating_point, (label, color) in markers.items():
        row = subset.loc[subset["operating_point"] == operating_point]
        if row.empty or pd.isna(row.iloc[0]["threshold"]):
            continue
        ax.axvline(
            float(row.iloc[0]["threshold"]),
            linestyle="--",
            linewidth=1.0,
            color=color,
            alpha=0.7,
            label=label,
        )
