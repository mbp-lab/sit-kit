from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    coverage_error,
    confusion_matrix,
    f1_score,
    hamming_loss,
    label_ranking_loss,
    roc_auc_score,
)

from sit_kit.classification.data import (
    DEFAULT_MULTICLASS_CLASSES,
    DEFAULT_MULTICLASS_TARGET_COLUMN,
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    add_case_type_columns,
)


@dataclass(frozen=True)
class MulticlassEvaluationResult:
    """Tabular metrics plus a confusion-matrix table for multiclass evaluation."""

    metrics: pd.DataFrame
    confusion_matrix: pd.DataFrame


def compute_per_label_binary_metrics(
    *,
    label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    subgroup_name: str = "full_sample",
    row_type: str = "label",
) -> dict[str, float | int | str | None]:
    """Compute one binary label metric row in a consistent tabular format."""

    label_metrics = _binary_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    return {
        "subgroup": subgroup_name,
        "row_type": row_type,
        "label": label,
        **label_metrics,
        "macro_auroc": np.nan,
        "macro_auprc": np.nan,
        "macro_f1": np.nan,
        "micro_f1": np.nan,
        "hamming_loss": np.nan,
        "subset_accuracy": np.nan,
        "label_ranking_loss": np.nan,
        "coverage_error": np.nan,
    }


def compute_multilabel_aggregate_metrics(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
    y_prob: pd.DataFrame,
    *,
    subgroup_name: str = "full_sample",
    per_label_rows: Optional[Sequence[dict[str, float | int | str | None]]] = None,
) -> dict[str, float | int | str | None]:
    """Compute aggregate multilabel metrics for one cohort or subgroup."""

    if len(y_true) == 0:
        return _empty_multilabel_aggregate_row(subgroup_name)

    label_rows = list(per_label_rows or [])
    ranking_loss = np.nan
    coverage = np.nan
    try:
        ranking_loss = float(
            label_ranking_loss(
                y_true.to_numpy(dtype=int),
                y_prob.to_numpy(dtype=float),
            )
        )
    except ValueError:
        pass
    try:
        coverage = float(
            coverage_error(
                y_true.to_numpy(dtype=int),
                y_prob.to_numpy(dtype=float),
            )
        )
    except ValueError:
        pass

    return {
        "subgroup": subgroup_name,
        "row_type": "aggregate",
        "label": "__overall__",
        "n_samples": int(len(y_true)),
        "support_positive": np.nan,
        "support_negative": np.nan,
        "predicted_positive": np.nan,
        "predicted_negative": np.nan,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "npv": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_auroc": _nanmean([row["auroc"] for row in label_rows]),
        "macro_auprc": _nanmean([row["auprc"] for row in label_rows]),
        "macro_f1": _nanmean([row["f1"] for row in label_rows]),
        "micro_f1": float(
            f1_score(
                y_true.to_numpy(dtype=int),
                y_pred.to_numpy(dtype=int),
                average="micro",
                zero_division=0,
            )
        ),
        "hamming_loss": float(
            hamming_loss(y_true.to_numpy(dtype=int), y_pred.to_numpy(dtype=int))
        ),
        "subset_accuracy": float(
            np.mean(
                np.all(
                    y_true.to_numpy(dtype=int) == y_pred.to_numpy(dtype=int),
                    axis=1,
                )
            )
        ),
        "label_ranking_loss": ranking_loss,
        "coverage_error": coverage,
    }


def evaluate_multilabel_predictions(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    subgroup_name: str = "full_sample",
) -> pd.DataFrame:
    """Evaluate multilabel OOF predictions for one cohort or subgroup."""

    y_true = _extract_multilabel_matrix(frame, target_labels=target_labels, suffix="true")
    y_pred = _extract_multilabel_matrix(frame, target_labels=target_labels, suffix="pred")
    y_prob = _extract_multilabel_matrix(frame, target_labels=target_labels, suffix="prob")

    rows: list[dict[str, float | int | str | None]] = []
    if len(frame) == 0:
        for label in target_labels:
            rows.append(_empty_multilabel_label_row(subgroup_name, label))
        rows.append(_empty_multilabel_aggregate_row(subgroup_name))
        return pd.DataFrame(rows)

    per_label_metrics: list[dict[str, float | int | str | None]] = []
    for label in target_labels:
        label_metrics = compute_per_label_binary_metrics(
            label=label,
            y_true=y_true[label].to_numpy(dtype=int),
            y_pred=y_pred[label].to_numpy(dtype=int),
            y_prob=y_prob[label].to_numpy(dtype=float),
            subgroup_name=subgroup_name,
        )
        per_label_metrics.append(label_metrics)
        rows.append(label_metrics)

    aggregate_row = compute_multilabel_aggregate_metrics(
        y_true,
        y_pred,
        y_prob,
        subgroup_name=subgroup_name,
        per_label_rows=per_label_metrics,
    )
    rows.append(aggregate_row)
    return pd.DataFrame(rows)


def evaluate_subgroups_from_oof(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    exclude_other_from_comorbid: bool = False,
) -> pd.DataFrame:
    """Evaluate full-sample and subgroup multilabel metrics from the same OOF predictions."""

    working = frame.copy().reset_index(drop=True)
    subgroup_helper_source = pd.DataFrame(
        {
            **{
                label: _resolve_multilabel_column(working, label, suffix="true")
                for label in target_labels
            },
            other_label: _resolve_multilabel_column(working, other_label, suffix="true", required=False),
        }
    )
    if subgroup_helper_source[other_label].isna().all():
        raise ValueError(
            f"Expected '{other_label}' or '{other_label}_true' in multilabel OOF predictions."
        )
    subgroup_helper_source[other_label] = subgroup_helper_source[other_label].astype(int)
    helpers = add_case_type_columns(
        subgroup_helper_source,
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

    subgroup_masks = {
        "full_sample": np.ones(len(working), dtype=bool),
        "clean_control": working["is_clean_control"].to_numpy(dtype=bool),
        "clear_case": working["is_clear_case"].to_numpy(dtype=bool),
        "comorbid_case": working["is_comorbid_case"].to_numpy(dtype=bool),
        "other_present": working["is_other_present"].to_numpy(dtype=bool),
    }
    if exclude_other_from_comorbid:
        subgroup_masks["comorbid_case"] = subgroup_masks["comorbid_case"] & (
            ~working["is_other_present"].to_numpy(dtype=bool)
        )

    evaluated = [
        evaluate_multilabel_predictions(
            working.loc[mask].reset_index(drop=True),
            target_labels=target_labels,
            subgroup_name=subgroup_name,
        )
        for subgroup_name, mask in subgroup_masks.items()
    ]
    return pd.concat(evaluated, ignore_index=True)


def evaluate_multilabel_by_group(
    frame: pd.DataFrame,
    *,
    group_col: str,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
) -> pd.DataFrame:
    """Evaluate multilabel predictions separately for each value in a grouping column."""

    if group_col not in frame.columns:
        raise ValueError(f"Expected grouping column '{group_col}' in multilabel OOF predictions.")
    grouped_frames: list[pd.DataFrame] = []
    for group_value, group_df in frame.groupby(group_col, dropna=False, sort=True):
        metrics = evaluate_multilabel_predictions(
            group_df.reset_index(drop=True),
            target_labels=target_labels,
            subgroup_name=str(group_value),
        ).copy()
        metrics.insert(0, group_col, str(group_value))
        grouped_frames.append(metrics)
    if not grouped_frames:
        return pd.DataFrame()
    return pd.concat(grouped_frames, ignore_index=True)


def evaluate_clean_controls(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    subgroup_name: str = "full_sample",
) -> pd.DataFrame:
    """Evaluate clean controls as a derived binary target from multilabel outputs."""

    if frame.empty:
        return pd.DataFrame(
            [compute_per_label_binary_metrics(
                label="CLEAN_CONTROL",
                y_true=np.array([], dtype=int),
                y_pred=np.array([], dtype=int),
                y_prob=np.array([], dtype=float),
                subgroup_name=subgroup_name,
                row_type="control",
            )]
        )

    helper_source = pd.DataFrame(
        {
            **{
                label: _resolve_multilabel_column(frame, label, suffix="true")
                for label in target_labels
            },
            other_label: _resolve_multilabel_column(
                frame,
                other_label,
                suffix="true",
                required=False,
            ),
        }
    )
    if helper_source[other_label].isna().all():
        raise ValueError(
            f"Expected '{other_label}' or '{other_label}_true' in multilabel OOF predictions."
        )
    helper_source[other_label] = helper_source[other_label].astype(int)
    helpers = add_case_type_columns(
        helper_source,
        target_labels=target_labels,
        other_label=other_label,
    )

    prob_frame = _extract_multilabel_matrix(frame, target_labels=target_labels, suffix="prob")
    pred_frame = _extract_multilabel_matrix(frame, target_labels=target_labels, suffix="pred")
    control_true = helpers["is_clean_control"].to_numpy(dtype=int)
    control_pred = (pred_frame.sum(axis=1) == 0).astype(int).to_numpy()
    control_prob = np.prod(1.0 - prob_frame.to_numpy(dtype=float), axis=1)

    row = compute_per_label_binary_metrics(
        label="CLEAN_CONTROL",
        y_true=control_true,
        y_pred=control_pred,
        y_prob=control_prob,
        subgroup_name=subgroup_name,
        row_type="control",
    )
    return pd.DataFrame([row])


def compute_threshold_diagnostics(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    thresholds: Optional[Sequence[float]] = None,
    subgroup_name: str = "full_sample",
) -> pd.DataFrame:
    """Compute descriptive threshold sweeps for multilabel probabilities."""

    threshold_values = (
        list(thresholds)
        if thresholds is not None
        else [round(value, 1) for value in np.arange(0.1, 1.0, 0.1)]
    )
    rows: list[dict[str, float | int | str | None]] = []
    for label in target_labels:
        y_true = _resolve_multilabel_column(frame, label, suffix="true").to_numpy(dtype=int)
        y_prob = _resolve_multilabel_column(frame, label, suffix="prob").to_numpy(dtype=float)
        for threshold in threshold_values:
            y_pred = (y_prob >= float(threshold)).astype(int)
            metrics_row = compute_per_label_binary_metrics(
                label=label,
                y_true=y_true,
                y_pred=y_pred,
                y_prob=y_prob,
                subgroup_name=subgroup_name,
                row_type="threshold",
            )
            metrics_row["threshold"] = float(threshold)
            rows.append(metrics_row)
    return pd.DataFrame(rows)


def evaluate_multiclass_predictions(
    frame: pd.DataFrame,
    *,
    class_labels: Sequence[str] = DEFAULT_MULTICLASS_CLASSES,
    target_col: str = DEFAULT_MULTICLASS_TARGET_COLUMN,
    pred_col: str = "multiclass_pred",
    prob_prefix: str = "multiclass_prob_",
) -> MulticlassEvaluationResult:
    """Evaluate clean multiclass OOF predictions and return metrics plus confusion matrix."""

    class_order = tuple(class_labels)
    rows: list[dict[str, float | int | str | None]] = []

    if frame.empty:
        rows.append(_empty_multiclass_overall_row())
        for label in class_order:
            rows.append(_empty_multiclass_class_row(label))
        empty_cm = pd.DataFrame(
            {
                "true_label": list(class_order),
                **{f"pred_{label}": [0] * len(class_order) for label in class_order},
            }
        )
        return MulticlassEvaluationResult(metrics=pd.DataFrame(rows), confusion_matrix=empty_cm)

    y_true = frame[target_col].astype(str).to_numpy()
    y_pred = frame[pred_col].astype(str).to_numpy()

    per_class_rows: list[dict[str, float | int | str | None]] = []
    for label in class_order:
        probability_column = f"{prob_prefix}{label}"
        if probability_column not in frame.columns:
            raise ValueError(
                f"Missing probability column '{probability_column}' in multiclass OOF frame."
            )
        class_metrics = _binary_metrics(
            y_true=(y_true == label).astype(int),
            y_pred=(y_pred == label).astype(int),
            y_prob=frame[probability_column].to_numpy(dtype=float),
        )
        row = {
            "row_type": "class",
            "class_label": label,
            **class_metrics,
            "support": class_metrics["support_positive"],
            "overall_accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_precision": np.nan,
            "macro_recall": np.nan,
            "macro_f1": np.nan,
        }
        per_class_rows.append(row)
        rows.append(row)

    balanced_acc = np.nan
    if len(np.unique(y_true)) > 1:
        balanced_acc = float(balanced_accuracy_score(y_true, y_pred))

    overall_row = {
        "row_type": "overall",
        "class_label": "__overall__",
        "n_samples": int(len(frame)),
        "support": int(len(frame)),
        "support_positive": np.nan,
        "support_negative": np.nan,
        "predicted_positive": np.nan,
        "predicted_negative": np.nan,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_acc,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_precision": _nanmean([row["precision"] for row in per_class_rows]),
        "macro_recall": _nanmean([row["recall"] for row in per_class_rows]),
        "macro_f1": _nanmean([row["f1"] for row in per_class_rows]),
    }
    rows.insert(0, overall_row)

    cm = confusion_matrix(y_true, y_pred, labels=list(class_order))
    cm_df = pd.DataFrame(cm, columns=[f"pred_{label}" for label in class_order])
    cm_df.insert(0, "true_label", list(class_order))

    return MulticlassEvaluationResult(
        metrics=pd.DataFrame(rows),
        confusion_matrix=cm_df,
    )


def _extract_multilabel_matrix(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str],
    suffix: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            label: _resolve_multilabel_column(frame, label, suffix=suffix)
            for label in target_labels
        }
    )


def _resolve_multilabel_column(
    frame: pd.DataFrame,
    label: str,
    *,
    suffix: str,
    required: bool = True,
) -> pd.Series:
    column_name = f"{label}_{suffix}"
    if column_name in frame.columns:
        return frame[column_name]
    if suffix == "true" and label in frame.columns:
        return frame[label]
    if required:
        raise ValueError(
            f"Expected column '{column_name}' in multilabel OOF predictions."
        )
    return pd.Series(np.nan, index=frame.index)


def _binary_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float | int | None]:
    n_samples = int(len(y_true))
    if n_samples == 0:
        return {
            "n_samples": 0,
            "support_positive": 0,
            "support_negative": 0,
            "predicted_positive": 0,
            "predicted_negative": 0,
            "prevalence": np.nan,
            "tp": np.nan,
            "fp": np.nan,
            "tn": np.nan,
            "fn": np.nan,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "specificity": np.nan,
            "npv": np.nan,
            "f1": np.nan,
            "auroc": np.nan,
            "auprc": np.nan,
        }

    support_positive = int((y_true == 1).sum())
    support_negative = int((y_true == 0).sum())
    predicted_positive = int((y_pred == 1).sum())
    predicted_negative = int((y_pred == 0).sum())

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    recall = np.nan
    if support_positive > 0:
        recall = float(tp / (tp + fn))

    specificity = np.nan
    if support_negative > 0:
        specificity = float(tn / (tn + fp))

    precision = np.nan
    if support_positive > 0:
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    npv = np.nan
    if (tn + fn) > 0:
        npv = float(tn / (tn + fn))

    f1_value = np.nan
    if support_positive > 0:
        if (precision + recall) == 0:
            f1_value = 0.0
        else:
            f1_value = float(2.0 * precision * recall / (precision + recall))

    balanced_acc = np.nan
    if support_positive > 0 and support_negative > 0:
        balanced_acc = float(balanced_accuracy_score(y_true, y_pred))

    auroc = np.nan
    auprc = np.nan
    if support_positive > 0 and support_negative > 0:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))

    return {
        "n_samples": n_samples,
        "support_positive": support_positive,
        "support_negative": support_negative,
        "predicted_positive": predicted_positive,
        "predicted_negative": predicted_negative,
        "prevalence": float(support_positive / n_samples),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": npv,
        "f1": f1_value,
        "auroc": auroc,
        "auprc": auprc,
    }


def _nanmean(values: Sequence[float | int | None]) -> float:
    numeric = np.asarray(values, dtype=float)
    if np.isnan(numeric).all():
        return np.nan
    return float(np.nanmean(numeric))


def _empty_multilabel_label_row(subgroup_name: str, label: str) -> dict[str, float | int | str | None]:
    return {
        "subgroup": subgroup_name,
        "row_type": "label",
        "label": label,
        "n_samples": 0,
        "support_positive": 0,
        "support_negative": 0,
        "predicted_positive": 0,
        "predicted_negative": 0,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "npv": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_auroc": np.nan,
        "macro_auprc": np.nan,
        "macro_f1": np.nan,
        "micro_f1": np.nan,
        "hamming_loss": np.nan,
        "subset_accuracy": np.nan,
        "label_ranking_loss": np.nan,
        "coverage_error": np.nan,
    }


def _empty_multilabel_aggregate_row(
    subgroup_name: str,
) -> dict[str, float | int | str | None]:
    return {
        "subgroup": subgroup_name,
        "row_type": "aggregate",
        "label": "__overall__",
        "n_samples": 0,
        "support_positive": np.nan,
        "support_negative": np.nan,
        "predicted_positive": np.nan,
        "predicted_negative": np.nan,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "npv": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_auroc": np.nan,
        "macro_auprc": np.nan,
        "macro_f1": np.nan,
        "micro_f1": np.nan,
        "hamming_loss": np.nan,
        "subset_accuracy": np.nan,
        "label_ranking_loss": np.nan,
        "coverage_error": np.nan,
    }


def _empty_multiclass_overall_row() -> dict[str, float | int | str | None]:
    return {
        "row_type": "overall",
        "class_label": "__overall__",
        "n_samples": 0,
        "support": 0,
        "support_positive": np.nan,
        "support_negative": np.nan,
        "predicted_positive": np.nan,
        "predicted_negative": np.nan,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "overall_accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_precision": np.nan,
        "macro_recall": np.nan,
        "macro_f1": np.nan,
    }


def _empty_multiclass_class_row(label: str) -> dict[str, float | int | str | None]:
    return {
        "row_type": "class",
        "class_label": label,
        "n_samples": 0,
        "support": 0,
        "support_positive": 0,
        "support_negative": 0,
        "predicted_positive": 0,
        "predicted_negative": 0,
        "prevalence": np.nan,
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
        "accuracy": np.nan,
        "overall_accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "specificity": np.nan,
        "f1": np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
        "macro_precision": np.nan,
        "macro_recall": np.nan,
        "macro_f1": np.nan,
    }
