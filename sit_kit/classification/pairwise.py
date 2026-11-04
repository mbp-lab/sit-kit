from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from sit_kit.classification.data import (
    DEFAULT_DATASET_COLUMN,
    DEFAULT_ID_COLUMN,
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    metadata_columns_for_outputs,
)
from sit_kit.classification.metrics import compute_per_label_binary_metrics
from sit_kit.classification.thresholding import (
    DEFAULT_INNER_SPLIT_MODE,
    DEFAULT_MIN_RECALL,
    DEFAULT_MIN_SPECIFICITY,
    DEFAULT_THRESHOLD_VALUES,
    ensure_helper_columns,
    summarize_threshold_folds,
)
from sit_kit.classification.xgb_loocv import run_binary_loocv

DEFAULT_PAIRWISE_COMPARISON_LABELS: tuple[str, ...] = ("CON", "ADHD", "MDD", "SAD")
DEFAULT_PAIRWISE_ANALYSIS_MODES: tuple[str, ...] = ("clean", "realistic")
PAIRWISE_TARGET_COLUMN = "pairwise_target"


@dataclass(frozen=True)
class PairwiseBinaryResult:
    """Bundle of outputs for one pairwise binary diagnosis experiment."""

    subset: pd.DataFrame
    oof_predictions: pd.DataFrame
    metrics: pd.DataFrame
    confusion_matrix: pd.DataFrame
    roc_curve: pd.DataFrame
    pr_curve: pd.DataFrame
    feature_importance_summary: pd.DataFrame
    threshold_folds: pd.DataFrame
    threshold_summary: pd.DataFrame
    pair_name: str
    analysis_mode: str
    positive_label: str
    negative_label: str


def build_pairwise_subset(
    frame: pd.DataFrame,
    *,
    comparison_label: str,
    analysis_mode: str = "clean",
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    target_col: str = PAIRWISE_TARGET_COLUMN,
) -> tuple[pd.DataFrame, str, str]:
    """Build the requested pairwise subset for ASD vs one comparison diagnosis."""

    normalized_comparison = _normalize_comparison_label(comparison_label)
    normalized_mode = _normalize_analysis_mode(analysis_mode)
    working = ensure_helper_columns(
        frame,
        target_labels=target_labels,
        other_label=other_label,
    )

    if normalized_mode == "clean":
        positive_mask = (
            working["is_clear_case"].astype(bool)
            & (working["ASD"] == 1)
            & (working[other_label] == 0)
        )
        if normalized_comparison == "CON":
            negative_mask = working["is_clean_control"].astype(bool)
        else:
            negative_mask = (
                working["is_clear_case"].astype(bool)
                & (working[normalized_comparison] == 1)
                & (working[other_label] == 0)
            )
    else:
        if normalized_comparison == "CON":
            positive_mask = working["ASD"].astype(int) == 1
            negative_mask = working["is_clean_control"].astype(bool)
        else:
            positive_mask = (working["ASD"].astype(int) == 1) & (working[normalized_comparison].astype(int) == 0)
            negative_mask = (working[normalized_comparison].astype(int) == 1) & (working["ASD"].astype(int) == 0)

    selection_mask = positive_mask | negative_mask
    subset = working.loc[selection_mask].copy()
    subset[target_col] = positive_mask.loc[selection_mask].astype(int).to_numpy(dtype=int)
    subset = subset.reset_index(drop=True)

    positive_label = "ASD"
    negative_label = normalized_comparison
    subset["pair_name"] = f"{positive_label}_vs_{negative_label}"
    subset["pairwise_mode"] = normalized_mode
    subset["pairwise_positive_label"] = positive_label
    subset["pairwise_negative_label"] = negative_label
    subset[target_col] = subset[target_col].astype(int)
    return subset, positive_label, negative_label


def run_pairwise_binary_loocv(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    comparison_label: str,
    analysis_mode: str = "clean",
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    threshold: float = 0.5,
    threshold_mode: str = "fixed",
    threshold_objective: str = "f1",
    threshold_values: Sequence[float] = DEFAULT_THRESHOLD_VALUES,
    min_specificity: float = DEFAULT_MIN_SPECIFICITY,
    min_recall: float = DEFAULT_MIN_RECALL,
    inner_split_mode: str = DEFAULT_INNER_SPLIT_MODE,
    inner_validation_fraction: float = 0.2,
    base_params: Optional[Mapping[str, object]] = None,
    random_state: int = 42,
    n_jobs: int = 1,
    scale: bool = False,
    show_progress: bool = True,
    logger=None,
) -> PairwiseBinaryResult:
    """Run one pairwise binary diagnosis experiment with LOOCV."""

    subset, positive_label, negative_label = build_pairwise_subset(
        frame,
        comparison_label=comparison_label,
        analysis_mode=analysis_mode,
        target_labels=target_labels,
        other_label=other_label,
        target_col=PAIRWISE_TARGET_COLUMN,
    )
    metadata_cols = metadata_columns_for_outputs(
        subset,
        id_col=id_col,
        dataset_col=dataset_col,
        other_label=other_label,
        extra_columns=[
            PAIRWISE_TARGET_COLUMN,
            "pair_name",
            "pairwise_mode",
            "pairwise_positive_label",
            "pairwise_negative_label",
            "gender",
            "sex",
            "age",
        ],
    )
    binary_result = run_binary_loocv(
        subset,
        feature_cols=feature_cols,
        target_col=PAIRWISE_TARGET_COLUMN,
        positive_label=positive_label,
        negative_label=negative_label,
        id_col=id_col,
        dataset_col=dataset_col,
        metadata_cols=metadata_cols,
        threshold=threshold,
        threshold_mode=threshold_mode,
        threshold_objective=threshold_objective,
        threshold_values=threshold_values,
        min_specificity=min_specificity,
        min_recall=min_recall,
        inner_split_mode=inner_split_mode,
        inner_validation_fraction=inner_validation_fraction,
        base_params=base_params,
        random_state=random_state,
        n_jobs=n_jobs,
        scale=scale,
        show_progress=show_progress,
        logger=logger,
    )

    evaluation = evaluate_pairwise_predictions(
        binary_result.oof_predictions,
        positive_label=positive_label,
        negative_label=negative_label,
    )
    pair_name = f"{positive_label}_vs_{negative_label}"
    metrics = evaluation["metrics"].copy()
    metrics.insert(0, "pair_name", pair_name)
    metrics.insert(1, "analysis_mode", analysis_mode)
    confusion_df = evaluation["confusion_matrix"].copy()
    confusion_df.insert(0, "pair_name", pair_name)
    confusion_df.insert(1, "analysis_mode", analysis_mode)
    roc_df = evaluation["roc_curve"].copy()
    if not roc_df.empty:
        roc_df.insert(0, "pair_name", pair_name)
        roc_df.insert(1, "analysis_mode", analysis_mode)
    pr_df = evaluation["pr_curve"].copy()
    if not pr_df.empty:
        pr_df.insert(0, "pair_name", pair_name)
        pr_df.insert(1, "analysis_mode", analysis_mode)

    threshold_folds = binary_result.threshold_folds.copy()
    if not threshold_folds.empty:
        threshold_folds.insert(0, "pair_name", pair_name)
        threshold_folds.insert(1, "analysis_mode", analysis_mode)
    threshold_summary = summarize_threshold_folds(binary_result.threshold_folds)
    if not threshold_summary.empty:
        threshold_summary.insert(0, "pair_name", pair_name)
        threshold_summary.insert(1, "analysis_mode", analysis_mode)

    importance_summary = summarize_feature_importances(binary_result.feature_importances)
    if not importance_summary.empty:
        importance_summary.insert(0, "pair_name", pair_name)
        importance_summary.insert(1, "analysis_mode", analysis_mode)

    return PairwiseBinaryResult(
        subset=subset,
        oof_predictions=binary_result.oof_predictions,
        metrics=metrics,
        confusion_matrix=confusion_df,
        roc_curve=roc_df,
        pr_curve=pr_df,
        feature_importance_summary=importance_summary,
        threshold_folds=threshold_folds,
        threshold_summary=threshold_summary,
        pair_name=pair_name,
        analysis_mode=analysis_mode,
        positive_label=positive_label,
        negative_label=negative_label,
    )


def evaluate_pairwise_predictions(
    frame: pd.DataFrame,
    *,
    positive_label: str,
    negative_label: str,
) -> dict[str, pd.DataFrame]:
    """Evaluate binary pairwise OOF predictions."""

    if frame.empty:
        empty_metrics = pd.DataFrame(
            [
                {
                    "row_type": "overall",
                    "positive_label": positive_label,
                    "negative_label": negative_label,
                    "n_samples": 0,
                    "support_positive": 0,
                    "support_negative": 0,
                    "precision": np.nan,
                    "recall": np.nan,
                    "specificity": np.nan,
                    "npv": np.nan,
                    "f1": np.nan,
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "auroc": np.nan,
                    "auprc": np.nan,
                }
            ]
        )
        empty_confusion = pd.DataFrame(
            {
                "true_label": [positive_label, negative_label],
                f"pred_{positive_label}": [0, 0],
                f"pred_{negative_label}": [0, 0],
            }
        )
        return {
            "metrics": empty_metrics,
            "confusion_matrix": empty_confusion,
            "roc_curve": pd.DataFrame(),
            "pr_curve": pd.DataFrame(),
        }

    y_true = frame["binary_true"].to_numpy(dtype=int)
    y_pred = frame["binary_pred"].to_numpy(dtype=int)
    y_prob = frame["binary_prob"].to_numpy(dtype=float)
    metrics_row = compute_per_label_binary_metrics(
        label=positive_label,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        subgroup_name="full_sample",
        row_type="overall",
    )
    metrics_df = pd.DataFrame(
        [
            {
                "row_type": "overall",
                "positive_label": positive_label,
                "negative_label": negative_label,
                **metrics_row,
            }
        ]
    )

    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    confusion_df = pd.DataFrame(
        {
            "true_label": [positive_label, negative_label],
            f"pred_{positive_label}": [int(cm[0, 0]), int(cm[1, 0])],
            f"pred_{negative_label}": [int(cm[0, 1]), int(cm[1, 1])],
        }
    )

    roc_df = pd.DataFrame()
    pr_df = pd.DataFrame()
    if len(np.unique(y_true)) > 1:
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        roc_df = pd.DataFrame(
            {
                "curve_type": "roc",
                "x": fpr,
                "y": tpr,
                "threshold": roc_thresholds,
            }
        )
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
        pr_df = pd.DataFrame(
            {
                "curve_type": "pr",
                "x": recall,
                "y": precision,
                "threshold": np.concatenate([pr_thresholds, [np.nan]]),
            }
        )

    return {
        "metrics": metrics_df,
        "confusion_matrix": confusion_df,
        "roc_curve": roc_df,
        "pr_curve": pr_df,
    }


def summarize_feature_importances(feature_importances: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level binary feature importances into a summary table."""

    if feature_importances.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "importance_mean",
                "importance_std",
                "importance_median",
                "n_folds",
            ]
        )

    summary = (
        feature_importances.groupby("feature")["importance"]
        .agg(
            importance_mean="mean",
            importance_std="std",
            importance_median="median",
            n_folds="count",
        )
        .reset_index()
        .sort_values(["importance_mean", "importance_median"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary["importance_std"] = summary["importance_std"].fillna(0.0)
    return summary


def _normalize_comparison_label(label: str) -> str:
    normalized = str(label).strip().upper()
    if normalized not in DEFAULT_PAIRWISE_COMPARISON_LABELS:
        raise ValueError(
            "comparison_label must be one of: "
            f"{', '.join(DEFAULT_PAIRWISE_COMPARISON_LABELS)}"
        )
    return normalized


def _normalize_analysis_mode(analysis_mode: str) -> str:
    normalized = str(analysis_mode).strip().lower()
    if normalized not in DEFAULT_PAIRWISE_ANALYSIS_MODES:
        raise ValueError(
            "analysis_mode must be one of: "
            f"{', '.join(DEFAULT_PAIRWISE_ANALYSIS_MODES)}"
        )
    return normalized
