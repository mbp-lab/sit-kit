from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from sit_kit.classification.data import (
    DEFAULT_DATASET_COLUMN,
    DEFAULT_ID_COLUMN,
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    metadata_columns_for_outputs,
)
from sit_kit.classification.metrics import (
    evaluate_clean_controls,
    evaluate_multilabel_by_group,
    evaluate_multilabel_predictions,
)
from sit_kit.classification.thresholding import (
    DEFAULT_INNER_SPLIT_MODE,
    DEFAULT_MIN_RECALL,
    DEFAULT_MIN_SPECIFICITY,
    DEFAULT_THRESHOLD_VALUES,
)
from sit_kit.classification.xgb_loocv import run_multilabel_leave_one_dataset_out


@dataclass(frozen=True)
class MultilabelLodoAnalysisResult:
    """Outputs for leave-one-dataset-out multilabel evaluation."""

    oof_predictions: pd.DataFrame
    pooled_metrics: pd.DataFrame
    per_dataset_metrics: pd.DataFrame
    control_metrics: pd.DataFrame
    threshold_folds: pd.DataFrame
    threshold_summary: pd.DataFrame


def run_multilabel_lodo_analysis(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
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
    base_params: Optional[Mapping[str, Any]] = None,
    label_params: Optional[Mapping[str, Mapping[str, Any]]] = None,
    training_regime: str = "full",
    random_state: int = 42,
    n_jobs: int = 1,
    scale: bool = False,
    show_progress: bool = True,
    logger=None,
) -> MultilabelLodoAnalysisResult:
    """Run leave-one-dataset-out evaluation and compute pooled/per-dataset metrics."""

    metadata_cols = metadata_columns_for_outputs(
        frame,
        id_col=id_col,
        dataset_col=dataset_col,
        other_label=other_label,
        extra_columns=["gender", "sex", "age"],
    )
    result = run_multilabel_leave_one_dataset_out(
        frame,
        feature_cols=feature_cols,
        target_labels=target_labels,
        other_label=other_label,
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
        label_params=label_params,
        training_regime=training_regime,
        random_state=random_state,
        n_jobs=n_jobs,
        scale=scale,
        show_progress=show_progress,
        logger=logger,
    )
    pooled_metrics = evaluate_multilabel_predictions(
        result.oof_predictions,
        target_labels=target_labels,
        subgroup_name="pooled",
    )
    per_dataset_metrics = evaluate_multilabel_by_group(
        result.oof_predictions,
        group_col="held_out_dataset",
        target_labels=target_labels,
    )
    control_metrics = evaluate_clean_controls(
        result.oof_predictions,
        target_labels=target_labels,
        other_label=other_label,
        subgroup_name="pooled",
    )
    return MultilabelLodoAnalysisResult(
        oof_predictions=result.oof_predictions,
        pooled_metrics=pooled_metrics,
        per_dataset_metrics=per_dataset_metrics,
        control_metrics=control_metrics,
        threshold_folds=result.threshold_folds,
        threshold_summary=result.threshold_summary,
    )
