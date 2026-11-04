from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, StratifiedShuffleSplit

from sit_kit.classification.data import (
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    add_case_type_columns,
)
from sit_kit.classification.metrics import compute_per_label_binary_metrics

DEFAULT_THRESHOLD_VALUES: tuple[float, ...] = tuple(
    round(float(value), 2) for value in np.arange(0.05, 0.951, 0.01)
)
DEFAULT_THRESHOLD_OBJECTIVES: tuple[str, ...] = (
    "f1",
    "youden_j",
    "recall_at_min_specificity",
    "precision_at_min_recall",
)
DEFAULT_INNER_SPLIT_MODE = "loocv"
DEFAULT_MIN_SPECIFICITY = 0.80
DEFAULT_MIN_RECALL = 0.80


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Result of threshold selection on inner validation predictions."""

    threshold: float
    objective: str
    objective_value: float
    feasible: bool
    selection_reason: str
    precision: float
    recall: float
    specificity: float
    npv: float
    f1: float
    youden_j: float
    false_positive_rate: float
    false_negative_rate: float
    n_samples: int
    support_positive: int
    support_negative: int
    inner_fold_count: int = 0


def make_inner_splits(
    y: Sequence[int],
    *,
    split_mode: str = DEFAULT_INNER_SPLIT_MODE,
    validation_fraction: float = 0.2,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create inner train/validation splits for threshold optimization."""

    y_array = np.asarray(y, dtype=int)
    if len(y_array) < 2 or len(np.unique(y_array)) < 2:
        return []

    normalized_mode = str(split_mode).strip().lower()
    if normalized_mode == "loocv":
        splitter = LeaveOneOut()
        return [
            (train_idx.astype(int), valid_idx.astype(int))
            for train_idx, valid_idx in splitter.split(np.arange(len(y_array)))
        ]

    if normalized_mode != "holdout":
        raise ValueError("split_mode must be either 'loocv' or 'holdout'.")

    positive_count = int((y_array == 1).sum())
    negative_count = int((y_array == 0).sum())
    if positive_count < 2 or negative_count < 2:
        return []

    test_size = float(np.clip(validation_fraction, 0.1, 0.5))
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    return [
        (train_idx.astype(int), valid_idx.astype(int))
        for train_idx, valid_idx in splitter.split(np.zeros(len(y_array)), y_array)
    ]


def select_optimal_threshold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    objective: str = "f1",
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_VALUES,
    min_specificity: float = DEFAULT_MIN_SPECIFICITY,
    min_recall: float = DEFAULT_MIN_RECALL,
    default_threshold: float = 0.5,
    inner_fold_count: int = 0,
) -> ThresholdSelectionResult:
    """Select the best decision threshold from inner validation predictions."""

    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    normalized_objective = str(objective).strip().lower()
    if normalized_objective not in DEFAULT_THRESHOLD_OBJECTIVES:
        raise ValueError(
            "objective must be one of: "
            f"{', '.join(DEFAULT_THRESHOLD_OBJECTIVES)}"
        )

    if len(y_true_array) == 0:
        return _default_threshold_result(
            threshold=default_threshold,
            objective=normalized_objective,
            reason="empty_validation_predictions",
            inner_fold_count=inner_fold_count,
        )
    if len(np.unique(y_true_array)) < 2:
        return _default_threshold_result(
            threshold=default_threshold,
            objective=normalized_objective,
            reason="one_class_validation_predictions",
            y_true=y_true_array,
            y_prob=y_prob_array,
            inner_fold_count=inner_fold_count,
        )

    candidates: list[dict[str, object]] = []
    for threshold in thresholds:
        threshold_metrics = compute_threshold_metrics(
            y_true_array,
            y_prob_array,
            threshold=float(threshold),
        )
        ranking_details = _objective_ranking_details(
            threshold_metrics,
            objective=normalized_objective,
            min_specificity=min_specificity,
            min_recall=min_recall,
            threshold=float(threshold),
        )
        candidate = {
            **threshold_metrics,
            "threshold": float(threshold),
            **ranking_details,
        }
        candidates.append(candidate)

    if not candidates:
        return _default_threshold_result(
            threshold=default_threshold,
            objective=normalized_objective,
            reason="no_threshold_candidates",
            y_true=y_true_array,
            y_prob=y_prob_array,
            inner_fold_count=inner_fold_count,
        )

    best_candidate = max(candidates, key=lambda candidate: candidate["ranking_key"])
    selection_reason = (
        "optimized_threshold"
        if bool(best_candidate["feasible"])
        else "optimized_threshold_constraint_fallback"
    )
    return ThresholdSelectionResult(
        threshold=float(best_candidate["threshold"]),
        objective=normalized_objective,
        objective_value=float(best_candidate["objective_value"]),
        feasible=bool(best_candidate["feasible"]),
        selection_reason=selection_reason,
        precision=float(best_candidate["precision"]),
        recall=float(best_candidate["recall"]),
        specificity=float(best_candidate["specificity"]),
        npv=float(best_candidate["npv"]),
        f1=float(best_candidate["f1"]),
        youden_j=float(best_candidate["youden_j"]),
        false_positive_rate=float(best_candidate["false_positive_rate"]),
        false_negative_rate=float(best_candidate["false_negative_rate"]),
        n_samples=int(best_candidate["n_samples"]),
        support_positive=int(best_candidate["support_positive"]),
        support_negative=int(best_candidate["support_negative"]),
        inner_fold_count=int(inner_fold_count),
    )


def compute_threshold_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    threshold: float,
) -> dict[str, float | int]:
    """Compute binary threshold metrics from probabilities and a cutoff."""

    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    y_pred_array = (y_prob_array >= float(threshold)).astype(int)
    row = compute_per_label_binary_metrics(
        label="threshold",
        y_true=y_true_array,
        y_pred=y_pred_array,
        y_prob=y_prob_array,
        subgroup_name="validation",
        row_type="threshold",
    )
    support_positive = int(row["support_positive"])
    support_negative = int(row["support_negative"])
    specificity = float(row["specificity"]) if pd.notna(row["specificity"]) else np.nan
    recall = float(row["recall"]) if pd.notna(row["recall"]) else np.nan
    f1 = float(row["f1"]) if pd.notna(row["f1"]) else np.nan
    precision = float(row["precision"]) if pd.notna(row["precision"]) else np.nan
    npv = float(row["npv"]) if pd.notna(row["npv"]) else np.nan
    youden_j = np.nan
    if pd.notna(recall) and pd.notna(specificity):
        youden_j = float(recall + specificity - 1.0)

    false_positive_rate = np.nan
    if support_negative > 0:
        false_positive_rate = float(row["fp"] / (row["fp"] + row["tn"]))
    false_negative_rate = np.nan
    if support_positive > 0:
        false_negative_rate = float(row["fn"] / (row["fn"] + row["tp"]))

    return {
        "n_samples": int(row["n_samples"]),
        "support_positive": support_positive,
        "support_negative": support_negative,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": npv,
        "f1": f1,
        "youden_j": youden_j,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
    }


def summarize_threshold_folds(
    threshold_folds: pd.DataFrame,
    *,
    label_col: str = "label",
    threshold_col: str = "threshold",
) -> pd.DataFrame:
    """Summarize fold-specific thresholds with mean/std/median per label."""

    if threshold_folds.empty:
        return pd.DataFrame(
            columns=[
                label_col,
                "n_folds",
                "threshold_mean",
                "threshold_std",
                "threshold_median",
                "threshold_min",
                "threshold_max",
            ]
        )

    grouped = (
        threshold_folds.groupby(label_col)[threshold_col]
        .agg(
            n_folds="count",
            threshold_mean="mean",
            threshold_std="std",
            threshold_median="median",
            threshold_min="min",
            threshold_max="max",
        )
        .reset_index()
    )
    grouped["threshold_std"] = grouped["threshold_std"].fillna(0.0)
    return grouped


def compute_label_threshold_analysis(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    thresholds: Optional[Sequence[float]] = None,
    subgroup_names: Sequence[str] = ("full_sample", "clean_control", "clear_case", "comorbid_case"),
) -> pd.DataFrame:
    """Compute screening-style threshold diagnostics for each target label."""

    threshold_values = (
        list(thresholds)
        if thresholds is not None
        else [round(float(value), 2) for value in np.arange(0.05, 1.0, 0.05)]
    )
    working = ensure_helper_columns(
        frame,
        target_labels=target_labels,
        other_label=other_label,
    )
    subgroup_masks = {
        "full_sample": np.ones(len(working), dtype=bool),
        "clean_control": working["is_clean_control"].to_numpy(dtype=bool),
        "clear_case": working["is_clear_case"].to_numpy(dtype=bool),
        "comorbid_case": working["is_comorbid_case"].to_numpy(dtype=bool),
        "other_present": working["is_other_present"].to_numpy(dtype=bool),
    }

    rows: list[dict[str, object]] = []
    for label in target_labels:
        true_all = working[f"{label}_true"].to_numpy(dtype=int)
        prob_all = working[f"{label}_prob"].to_numpy(dtype=float)
        clean_control_mask = subgroup_masks["clean_control"]
        for threshold in threshold_values:
            pred_all = (prob_all >= float(threshold)).astype(int)
            clean_control_flag_rate = (
                float(pred_all[clean_control_mask].mean()) if clean_control_mask.any() else np.nan
            )
            positive_detection_rate = (
                float(pred_all[true_all == 1].mean()) if np.any(true_all == 1) else np.nan
            )
            for subgroup_name in subgroup_names:
                mask = subgroup_masks[subgroup_name]
                subgroup = working.loc[mask].reset_index(drop=True)
                y_true = subgroup[f"{label}_true"].to_numpy(dtype=int)
                y_prob = subgroup[f"{label}_prob"].to_numpy(dtype=float)
                y_pred = (y_prob >= float(threshold)).astype(int)
                metric_row = compute_per_label_binary_metrics(
                    label=label,
                    y_true=y_true,
                    y_pred=y_pred,
                    y_prob=y_prob,
                    subgroup_name=subgroup_name,
                    row_type="threshold",
                )
                support_positive = int(metric_row["support_positive"])
                support_negative = int(metric_row["support_negative"])
                metric_row.update(
                    {
                        "threshold": float(threshold),
                        "false_positive_rate": (
                            np.nan
                            if support_negative == 0
                            else float(metric_row["fp"] / (metric_row["fp"] + metric_row["tn"]))
                        ),
                        "false_negative_rate": (
                            np.nan
                            if support_positive == 0
                            else float(metric_row["fn"] / (metric_row["fn"] + metric_row["tp"]))
                        ),
                        "clean_control_flag_rate": clean_control_flag_rate,
                        "positive_detection_rate": positive_detection_rate,
                    }
                )
                rows.append(metric_row)
    return pd.DataFrame(rows)


def build_label_threshold_operating_points(
    analysis_df: pd.DataFrame,
    *,
    recall_targets: Sequence[float] = (0.80, 0.90),
) -> pd.DataFrame:
    """Extract notable threshold operating points per label and subgroup."""

    rows: list[dict[str, object]] = []
    for (label, subgroup_name), subgroup_df in analysis_df.groupby(["label", "subgroup"], sort=False):
        subgroup_df = subgroup_df.sort_values("threshold").reset_index(drop=True)
        rows.append(
            _operating_point_row(
                label=label,
                subgroup_name=subgroup_name,
                operating_point="threshold_0.50",
                analysis_df=subgroup_df,
                threshold=0.5,
            )
        )
        best_idx = subgroup_df["f1"].fillna(-np.inf).idxmax()
        rows.append(
            _operating_point_row(
                label=label,
                subgroup_name=subgroup_name,
                operating_point="best_f1",
                analysis_df=subgroup_df,
                row=subgroup_df.loc[best_idx],
            )
        )
        for target in recall_targets:
            match = subgroup_df.loc[subgroup_df["recall"].fillna(-np.inf) >= float(target)]
            rows.append(
                _operating_point_row(
                    label=label,
                    subgroup_name=subgroup_name,
                    operating_point=f"recall_ge_{target:.2f}",
                    analysis_df=subgroup_df,
                    row=None if match.empty else match.iloc[0],
                )
            )
    return pd.DataFrame(rows)


def ensure_helper_columns(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str],
    other_label: str,
) -> pd.DataFrame:
    """Ensure subgroup helper columns exist on a prediction frame."""

    working = frame.copy().reset_index(drop=True)
    if all(
        column in working.columns
        for column in ["is_clean_control", "is_clear_case", "is_comorbid_case", "is_other_present"]
    ):
        return working

    helper_source = pd.DataFrame(
        {
            **{
                label: working[f"{label}_true"] if f"{label}_true" in working.columns else working[label]
                for label in target_labels
            },
            other_label: (
                working[f"{other_label}_true"]
                if f"{other_label}_true" in working.columns
                else working[other_label]
            ),
        }
    )
    helpers = add_case_type_columns(
        helper_source,
        target_labels=target_labels,
        other_label=other_label,
    )
    for helper_column in [
        "n_target_labels",
        "is_clean_control",
        "is_clear_case",
        "is_comorbid_case",
        "is_other_present",
    ]:
        working[helper_column] = helpers[helper_column]
    return working


def _objective_ranking_details(
    metrics: dict[str, float | int],
    *,
    objective: str,
    min_specificity: float,
    min_recall: float,
    threshold: float,
) -> dict[str, object]:
    feasible = False
    objective_value = np.nan
    precision = _nan_to_neg_inf(metrics["precision"])
    recall = _nan_to_neg_inf(metrics["recall"])
    specificity = _nan_to_neg_inf(metrics["specificity"])
    f1 = _nan_to_neg_inf(metrics["f1"])
    youden_j = _nan_to_neg_inf(metrics["youden_j"])
    false_positive_rate = _nan_to_neg_inf(-float(metrics["false_positive_rate"]))
    threshold_score = -float(threshold)

    if objective == "f1":
        feasible = pd.notna(metrics["f1"])
        objective_value = float(metrics["f1"]) if feasible else np.nan
        ranking_key = (1.0 if feasible else 0.0, f1, recall, specificity, threshold_score)
        return {"feasible": feasible, "objective_value": objective_value, "ranking_key": ranking_key}

    if objective == "youden_j":
        feasible = pd.notna(metrics["youden_j"])
        objective_value = float(metrics["youden_j"]) if feasible else np.nan
        ranking_key = (1.0 if feasible else 0.0, youden_j, recall, specificity, threshold_score)
        return {"feasible": feasible, "objective_value": objective_value, "ranking_key": ranking_key}

    if objective == "recall_at_min_specificity":
        feasible = pd.notna(metrics["specificity"]) and float(metrics["specificity"]) >= float(min_specificity)
        objective_value = float(metrics["recall"]) if pd.notna(metrics["recall"]) else np.nan
        ranking_key = (
            1.0 if feasible else 0.0,
            recall if feasible else specificity,
            specificity,
            precision,
            threshold_score,
        )
        return {"feasible": feasible, "objective_value": objective_value, "ranking_key": ranking_key}

    if objective == "precision_at_min_recall":
        feasible = pd.notna(metrics["recall"]) and float(metrics["recall"]) >= float(min_recall)
        objective_value = float(metrics["precision"]) if pd.notna(metrics["precision"]) else np.nan
        ranking_key = (
            1.0 if feasible else 0.0,
            precision if feasible else recall,
            recall,
            false_positive_rate,
            threshold_score,
        )
        return {"feasible": feasible, "objective_value": objective_value, "ranking_key": ranking_key}

    raise ValueError(f"Unsupported objective '{objective}'.")


def _default_threshold_result(
    *,
    threshold: float,
    objective: str,
    reason: str,
    y_true: Optional[np.ndarray] = None,
    y_prob: Optional[np.ndarray] = None,
    inner_fold_count: int = 0,
) -> ThresholdSelectionResult:
    if y_true is None or y_prob is None or len(y_true) == 0:
        metrics = {
            "n_samples": 0,
            "support_positive": 0,
            "support_negative": 0,
            "precision": np.nan,
            "recall": np.nan,
            "specificity": np.nan,
            "npv": np.nan,
            "f1": np.nan,
            "youden_j": np.nan,
            "false_positive_rate": np.nan,
            "false_negative_rate": np.nan,
        }
    else:
        metrics = compute_threshold_metrics(
            y_true,
            y_prob,
            threshold=float(threshold),
        )
    return ThresholdSelectionResult(
        threshold=float(threshold),
        objective=str(objective).strip().lower(),
        objective_value=np.nan,
        feasible=False,
        selection_reason=reason,
        precision=float(metrics["precision"]) if pd.notna(metrics["precision"]) else np.nan,
        recall=float(metrics["recall"]) if pd.notna(metrics["recall"]) else np.nan,
        specificity=float(metrics["specificity"]) if pd.notna(metrics["specificity"]) else np.nan,
        npv=float(metrics["npv"]) if pd.notna(metrics["npv"]) else np.nan,
        f1=float(metrics["f1"]) if pd.notna(metrics["f1"]) else np.nan,
        youden_j=float(metrics["youden_j"]) if pd.notna(metrics["youden_j"]) else np.nan,
        false_positive_rate=float(metrics["false_positive_rate"]) if pd.notna(metrics["false_positive_rate"]) else np.nan,
        false_negative_rate=float(metrics["false_negative_rate"]) if pd.notna(metrics["false_negative_rate"]) else np.nan,
        n_samples=int(metrics["n_samples"]),
        support_positive=int(metrics["support_positive"]),
        support_negative=int(metrics["support_negative"]),
        inner_fold_count=int(inner_fold_count),
    )


def _operating_point_row(
    *,
    label: str,
    subgroup_name: str,
    operating_point: str,
    analysis_df: pd.DataFrame,
    threshold: Optional[float] = None,
    row: Optional[pd.Series] = None,
) -> dict[str, object]:
    selected_row = row
    if selected_row is None and threshold is not None:
        match = analysis_df.loc[np.isclose(analysis_df["threshold"].to_numpy(dtype=float), float(threshold))]
        selected_row = None if match.empty else match.iloc[0]
    if selected_row is None:
        return {
            "label": label,
            "subgroup": subgroup_name,
            "operating_point": operating_point,
            "threshold": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "specificity": np.nan,
            "f1": np.nan,
            "npv": np.nan,
            "false_positive_rate": np.nan,
            "false_negative_rate": np.nan,
            "clean_control_flag_rate": np.nan,
            "positive_detection_rate": np.nan,
        }
    return {
        "label": label,
        "subgroup": subgroup_name,
        "operating_point": operating_point,
        "threshold": float(selected_row["threshold"]),
        "precision": selected_row["precision"],
        "recall": selected_row["recall"],
        "specificity": selected_row["specificity"],
        "f1": selected_row["f1"],
        "npv": selected_row["npv"],
        "false_positive_rate": selected_row["false_positive_rate"],
        "false_negative_rate": selected_row["false_negative_rate"],
        "clean_control_flag_rate": selected_row["clean_control_flag_rate"],
        "positive_detection_rate": selected_row["positive_detection_rate"],
    }


def _nan_to_neg_inf(value: object) -> float:
    if pd.isna(value):
        return float("-inf")
    return float(value)
