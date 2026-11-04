from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from sit_kit.classification.data import (
    DEFAULT_DATASET_COLUMN,
    DEFAULT_ID_COLUMN,
    DEFAULT_MULTICLASS_CLASSES,
    DEFAULT_MULTICLASS_TARGET_COLUMN,
    DEFAULT_MULTILABEL_TRAINING_REGIMES,
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    filter_multilabel_training_frame,
    metadata_columns_for_outputs,
)
from sit_kit.classification.thresholding import (
    DEFAULT_INNER_SPLIT_MODE,
    DEFAULT_MIN_RECALL,
    DEFAULT_MIN_SPECIFICITY,
    DEFAULT_THRESHOLD_VALUES,
    ThresholdSelectionResult,
    make_inner_splits,
    select_optimal_threshold,
    summarize_threshold_folds,
)


@dataclass(frozen=True)
class BinaryLabelFitInfo:
    """Per-fold metadata for one binary target model."""

    train_positive_count: int
    train_negative_count: int
    scale_pos_weight: float | None
    used_fallback: bool


@dataclass(frozen=True)
class BinaryCVResult:
    """OOF predictions, threshold metadata, and feature importances for one binary task."""

    oof_predictions: pd.DataFrame
    metadata_columns: tuple[str, ...]
    threshold_folds: pd.DataFrame
    feature_importances: pd.DataFrame
    positive_label: str
    negative_label: str


@dataclass(frozen=True)
class MultilabelLOOCVResult:
    """OOF predictions and metadata for the multilabel full-sample analysis."""

    oof_predictions: pd.DataFrame
    target_labels: tuple[str, ...]
    metadata_columns: tuple[str, ...]
    training_regime: str
    threshold_folds: pd.DataFrame
    threshold_summary: pd.DataFrame


@dataclass(frozen=True)
class MultilabelGroupedCVResult:
    """OOF predictions and threshold metadata for grouped outer splits such as LODO."""

    oof_predictions: pd.DataFrame
    target_labels: tuple[str, ...]
    metadata_columns: tuple[str, ...]
    training_regime: str
    grouping_column: str
    threshold_folds: pd.DataFrame
    threshold_summary: pd.DataFrame


@dataclass(frozen=True)
class MulticlassLOOCVResult:
    """OOF predictions and metadata for the clean multiclass analysis."""

    oof_predictions: pd.DataFrame
    class_labels: tuple[str, ...]
    metadata_columns: tuple[str, ...]


class ConstantBinaryPredictor:
    """Constant binary predictor used when a training fold has a single class."""

    classes_ = np.array([0, 1], dtype=int)

    def __init__(self, positive_probability: float):
        self.positive_probability = float(np.clip(positive_probability, 0.0, 1.0))

    def predict_proba(self, X) -> np.ndarray:
        n_rows = len(X)
        return np.tile(
            np.array([1.0 - self.positive_probability, self.positive_probability], dtype=float),
            (n_rows, 1),
        )


class ConstantMulticlassPredictor:
    """Constant multiclass predictor used when a training fold has one observed class."""

    def __init__(self, class_index: int, num_classes: int):
        self.class_index = int(class_index)
        self.num_classes = int(num_classes)
        self.classes_ = np.array([self.class_index], dtype=int)

    def predict_proba(self, X) -> np.ndarray:
        n_rows = len(X)
        return np.ones((n_rows, 1), dtype=float)


def fit_binary_xgb_for_label(
    X_train,
    y_train: Sequence[int],
    *,
    params: Optional[Mapping[str, Any]] = None,
    random_state: int = 42,
    n_jobs: int = 1,
    logger: Optional[logging.Logger] = None,
    label_name: str = "label",
) -> tuple[Any, BinaryLabelFitInfo]:
    """Fit one binary XGBoost model for one target label, or a constant fallback."""

    y_series = pd.Series(y_train).astype(int).reset_index(drop=True)
    positive_count = int((y_series == 1).sum())
    negative_count = int((y_series == 0).sum())

    if positive_count == 0 or negative_count == 0:
        fallback_probability = 1.0 if positive_count > 0 else 0.0
        if logger:
            logger.warning(
                "Using fallback predictor for %s: one-class training fold "
                "(positives=%d, negatives=%d)",
                label_name,
                positive_count,
                negative_count,
            )
        return ConstantBinaryPredictor(fallback_probability), BinaryLabelFitInfo(
            train_positive_count=positive_count,
            train_negative_count=negative_count,
            scale_pos_weight=None,
            used_fallback=True,
        )

    scale_pos_weight = float(negative_count / positive_count)
    model = _make_binary_xgb_classifier(
        params=params,
        random_state=random_state,
        n_jobs=n_jobs,
        scale_pos_weight=scale_pos_weight,
    )
    model.fit(X_train, y_series.to_numpy())
    return model, BinaryLabelFitInfo(
        train_positive_count=positive_count,
        train_negative_count=negative_count,
        scale_pos_weight=scale_pos_weight,
        used_fallback=False,
    )


def run_multilabel_loocv(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    metadata_cols: Optional[Sequence[str]] = None,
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
    logger: Optional[logging.Logger] = None,
) -> MultilabelLOOCVResult:
    """Run participant-level LOOCV for the main 4-label multilabel analysis."""

    normalized_training_regime = str(training_regime).strip().lower()
    if normalized_training_regime not in DEFAULT_MULTILABEL_TRAINING_REGIMES:
        raise ValueError(
            "training_regime must be one of: "
            f"{', '.join(DEFAULT_MULTILABEL_TRAINING_REGIMES)}"
        )
    normalized_threshold_mode = str(threshold_mode).strip().lower()
    if normalized_threshold_mode not in {"fixed", "nested"}:
        raise ValueError("threshold_mode must be either 'fixed' or 'nested'.")

    working = frame.reset_index(drop=True).copy()
    use_metadata_cols = list(
        metadata_cols
        or metadata_columns_for_outputs(
            working,
            id_col=id_col,
            dataset_col=dataset_col,
            other_label=other_label,
        )
    )

    loo = LeaveOneOut()
    iterator = loo.split(working.loc[:, list(feature_cols)])
    if show_progress:
        iterator = tqdm(
            iterator,
            total=len(working),
            desc=f"Multilabel LOO ({normalized_training_regime})",
        )

    records: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(iterator):
        train_frame_raw = working.iloc[train_idx].reset_index(drop=True)
        train_frame = filter_multilabel_training_frame(
            train_frame_raw,
            training_regime=normalized_training_regime,
            target_labels=target_labels,
            other_label=other_label,
        )
        test_frame = working.iloc[test_idx].reset_index(drop=True)
        X_train_raw = train_frame.loc[:, list(feature_cols)]
        X_test_raw = test_frame.loc[:, list(feature_cols)]
        X_train, X_test = _prepare_fold_features(
            X_train_raw,
            X_test_raw,
            scale=scale,
        )

        test_row = test_frame.iloc[0]
        record: dict[str, Any] = {
            "fold_index": int(fold_index),
            "training_regime": normalized_training_regime,
            "train_sample_count_before_filter": int(len(train_frame_raw)),
            "train_sample_count": int(len(train_frame)),
            "train_sample_count_removed": int(len(train_frame_raw) - len(train_frame)),
        }
        for column in use_metadata_cols:
            if column in working.columns:
                record[column] = test_row[column]

        for label_index, label_name in enumerate(target_labels):
            y_train = train_frame[label_name] if label_name in train_frame.columns else pd.Series(dtype=int)
            params = dict(base_params or {})
            params.update((label_params or {}).get(label_name, {}))
            if normalized_threshold_mode == "nested":
                threshold_result = _optimize_binary_threshold_on_training_frame(
                    train_frame,
                    feature_cols=feature_cols,
                    target_col=label_name,
                    params=params,
                    default_threshold=threshold,
                    threshold_objective=threshold_objective,
                    threshold_values=threshold_values,
                    min_specificity=min_specificity,
                    min_recall=min_recall,
                    inner_split_mode=inner_split_mode,
                    inner_validation_fraction=inner_validation_fraction,
                    random_state=random_state + fold_index * max(1, len(target_labels)) + label_index,
                    n_jobs=n_jobs,
                    scale=scale,
                    logger=logger,
                    label_name=label_name,
                )
            else:
                threshold_result = _fixed_threshold_result(
                    threshold=threshold,
                    objective=threshold_objective,
                )
            model, fit_info = fit_binary_xgb_for_label(
                X_train,
                y_train,
                params=params,
                random_state=random_state + fold_index * max(1, len(target_labels)) + label_index,
                n_jobs=n_jobs,
                logger=logger,
                label_name=label_name,
            )
            probability = float(model.predict_proba(X_test)[0, 1])
            prediction = int(probability >= float(threshold_result.threshold))

            record[f"{label_name}_true"] = int(test_row[label_name])
            record[f"{label_name}_prob"] = probability
            record[f"{label_name}_pred"] = prediction
            record[f"{label_name}_threshold"] = float(threshold_result.threshold)
            record[f"{label_name}_threshold_mode"] = normalized_threshold_mode
            record[f"{label_name}_threshold_objective"] = threshold_objective
            record[f"{label_name}_threshold_feasible"] = bool(threshold_result.feasible)
            record[f"{label_name}_threshold_reason"] = threshold_result.selection_reason
            record[f"{label_name}_train_pos"] = fit_info.train_positive_count
            record[f"{label_name}_train_neg"] = fit_info.train_negative_count
            record[f"{label_name}_scale_pos_weight"] = fit_info.scale_pos_weight
            record[f"{label_name}_used_fallback"] = fit_info.used_fallback
            threshold_rows.append(
                {
                    "fold_index": int(fold_index),
                    "label": label_name,
                    "threshold": float(threshold_result.threshold),
                    "threshold_mode": normalized_threshold_mode,
                    "objective": threshold_objective,
                    "objective_value": threshold_result.objective_value,
                    "feasible": bool(threshold_result.feasible),
                    "selection_reason": threshold_result.selection_reason,
                    "precision": threshold_result.precision,
                    "recall": threshold_result.recall,
                    "specificity": threshold_result.specificity,
                    "npv": threshold_result.npv,
                    "f1": threshold_result.f1,
                    "youden_j": threshold_result.youden_j,
                    "false_positive_rate": threshold_result.false_positive_rate,
                    "false_negative_rate": threshold_result.false_negative_rate,
                    "inner_fold_count": int(threshold_result.inner_fold_count),
                    "inner_n_samples": int(threshold_result.n_samples),
                    "inner_support_positive": int(threshold_result.support_positive),
                    "inner_support_negative": int(threshold_result.support_negative),
                    "train_positive_count": int(fit_info.train_positive_count),
                    "train_negative_count": int(fit_info.train_negative_count),
                }
            )

        records.append(record)

    threshold_folds = pd.DataFrame(threshold_rows)
    return MultilabelLOOCVResult(
        oof_predictions=pd.DataFrame(records),
        target_labels=tuple(target_labels),
        metadata_columns=tuple(use_metadata_cols),
        training_regime=normalized_training_regime,
        threshold_folds=threshold_folds,
        threshold_summary=summarize_threshold_folds(threshold_folds),
    )


def run_multiclass_loocv(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str = DEFAULT_MULTICLASS_TARGET_COLUMN,
    class_labels: Sequence[str] = DEFAULT_MULTICLASS_CLASSES,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    metadata_cols: Optional[Sequence[str]] = None,
    base_params: Optional[Mapping[str, Any]] = None,
    random_state: int = 42,
    n_jobs: int = 1,
    use_balanced_sample_weights: bool = True,
    scale: bool = False,
    show_progress: bool = True,
    logger: Optional[logging.Logger] = None,
) -> MulticlassLOOCVResult:
    """Run participant-level LOOCV for the clean multiclass analysis."""

    if target_col not in frame.columns:
        raise ValueError(f"Expected multiclass target column '{target_col}' in input frame.")

    working = frame.reset_index(drop=True).copy()
    working[target_col] = working[target_col].astype(str)
    class_order = tuple(class_labels)
    class_to_index = {label: idx for idx, label in enumerate(class_order)}

    unknown = sorted(set(working[target_col].unique().tolist()) - set(class_to_index))
    if unknown:
        raise ValueError(
            f"Found unexpected multiclass labels {unknown}. Expected one of {class_order}."
        )

    encoded_targets = working[target_col].map(class_to_index).astype(int)
    X = working.loc[:, list(feature_cols)]
    use_metadata_cols = list(
        metadata_cols
        or metadata_columns_for_outputs(
            working,
            id_col=id_col,
            dataset_col=dataset_col,
            other_label=DEFAULT_OTHER_LABEL,
        )
    )

    loo = LeaveOneOut()
    iterator = loo.split(X)
    if show_progress:
        iterator = tqdm(iterator, total=len(working), desc="Clean multiclass LOO")

    records: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(iterator):
        X_train_raw = X.iloc[train_idx]
        X_test_raw = X.iloc[test_idx]
        X_train, X_test = _prepare_fold_features(X_train_raw, X_test_raw, scale=scale)

        y_train = encoded_targets.iloc[train_idx].to_numpy(dtype=int)
        observed_classes = np.unique(y_train)
        used_fallback = False

        if len(observed_classes) < 2:
            used_fallback = True
            fallback_class_index = int(observed_classes[0]) if len(observed_classes) > 0 else 0
            if logger:
                logger.warning(
                    "Using multiclass fallback predictor for fold=%d with observed_classes=%s",
                    fold_index,
                    observed_classes.tolist(),
                )
            model = ConstantMulticlassPredictor(
                class_index=fallback_class_index,
                num_classes=len(class_order),
            )
        else:
            model = _make_multiclass_xgb_classifier(
                params=base_params,
                random_state=random_state + fold_index,
                n_jobs=n_jobs,
                num_classes=len(class_order),
            )
            fit_kwargs: dict[str, Any] = {}
            if use_balanced_sample_weights:
                fit_kwargs["sample_weight"] = _balanced_sample_weights(y_train)
            model.fit(X_train, y_train, **fit_kwargs)

        raw_probabilities = model.predict_proba(X_test)[0]
        fold_classes = np.array(getattr(model, "classes_", np.arange(len(class_order))))
        aligned_probabilities = _align_probabilities(
            raw_probabilities,
            fold_classes=fold_classes,
            num_classes=len(class_order),
        )

        predicted_index = int(np.argmax(aligned_probabilities))
        test_row = working.iloc[test_idx[0]]
        record: dict[str, Any] = {
            "fold_index": int(fold_index),
            target_col: str(test_row[target_col]),
            "multiclass_pred": class_order[predicted_index],
            "multiclass_used_fallback": used_fallback,
        }
        for column in use_metadata_cols:
            if column in working.columns:
                record[column] = test_row[column]
        for label_name, label_index in class_to_index.items():
            record[f"multiclass_prob_{label_name}"] = float(
                aligned_probabilities[label_index]
            )

        records.append(record)

    return MulticlassLOOCVResult(
        oof_predictions=pd.DataFrame(records),
        class_labels=class_order,
        metadata_columns=tuple(use_metadata_cols),
    )


def run_binary_loocv(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    positive_label: str,
    negative_label: str,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    metadata_cols: Optional[Sequence[str]] = None,
    threshold: float = 0.5,
    threshold_mode: str = "fixed",
    threshold_objective: str = "f1",
    threshold_values: Sequence[float] = DEFAULT_THRESHOLD_VALUES,
    min_specificity: float = DEFAULT_MIN_SPECIFICITY,
    min_recall: float = DEFAULT_MIN_RECALL,
    inner_split_mode: str = DEFAULT_INNER_SPLIT_MODE,
    inner_validation_fraction: float = 0.2,
    base_params: Optional[Mapping[str, Any]] = None,
    random_state: int = 42,
    n_jobs: int = 1,
    scale: bool = False,
    show_progress: bool = True,
    logger: Optional[logging.Logger] = None,
) -> BinaryCVResult:
    """Run LOOCV for one binary classification task."""

    working = frame.reset_index(drop=True).copy()
    if target_col not in working.columns:
        raise ValueError(f"Expected binary target column '{target_col}' in input frame.")
    use_metadata_cols = list(
        metadata_cols
        or metadata_columns_for_outputs(
            working,
            id_col=id_col,
            dataset_col=dataset_col,
            other_label=DEFAULT_OTHER_LABEL,
            extra_columns=[target_col],
        )
    )

    loo = LeaveOneOut()
    iterator = loo.split(working.loc[:, list(feature_cols)])
    if show_progress:
        iterator = tqdm(iterator, total=len(working), desc=f"Binary LOO ({positive_label} vs {negative_label})")

    splits = [
        (fold_index, None, train_idx.astype(int), test_idx.astype(int))
        for fold_index, (train_idx, test_idx) in enumerate(iterator)
    ]
    return _run_binary_outer_cv(
        working,
        outer_splits=splits,
        feature_cols=feature_cols,
        target_col=target_col,
        positive_label=positive_label,
        negative_label=negative_label,
        metadata_cols=use_metadata_cols,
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
        logger=logger,
        outer_group_name=None,
    )


def run_multilabel_leave_one_dataset_out(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    metadata_cols: Optional[Sequence[str]] = None,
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
    logger: Optional[logging.Logger] = None,
) -> MultilabelGroupedCVResult:
    """Run leave-one-dataset-out evaluation for the multilabel task."""

    normalized_training_regime = str(training_regime).strip().lower()
    if normalized_training_regime not in DEFAULT_MULTILABEL_TRAINING_REGIMES:
        raise ValueError(
            "training_regime must be one of: "
            f"{', '.join(DEFAULT_MULTILABEL_TRAINING_REGIMES)}"
        )
    normalized_threshold_mode = str(threshold_mode).strip().lower()
    if normalized_threshold_mode not in {"fixed", "nested"}:
        raise ValueError("threshold_mode must be either 'fixed' or 'nested'.")

    working = frame.reset_index(drop=True).copy()
    if dataset_col not in working.columns:
        raise ValueError(f"Expected dataset column '{dataset_col}' in input frame.")
    use_metadata_cols = list(
        metadata_cols
        or metadata_columns_for_outputs(
            working,
            id_col=id_col,
            dataset_col=dataset_col,
            other_label=other_label,
        )
    )
    held_out_values = sorted(working[dataset_col].dropna().astype(str).unique().tolist())

    records: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    iterator = enumerate(held_out_values)
    if show_progress:
        iterator = enumerate(
            tqdm(held_out_values, total=len(held_out_values), desc="Multilabel leave-one-dataset-out")
        )
    for fold_index, held_out_dataset in iterator:
        train_frame_raw = working.loc[working[dataset_col].astype(str) != held_out_dataset].reset_index(drop=True)
        train_frame = filter_multilabel_training_frame(
            train_frame_raw,
            training_regime=normalized_training_regime,
            target_labels=target_labels,
            other_label=other_label,
        )
        test_frame = working.loc[working[dataset_col].astype(str) == held_out_dataset].reset_index(drop=True)
        if test_frame.empty:
            continue

        X_train_raw = train_frame.loc[:, list(feature_cols)]
        X_test_raw = test_frame.loc[:, list(feature_cols)]
        X_train, X_test = _prepare_fold_features(
            X_train_raw,
            X_test_raw,
            scale=scale,
        )
        fold_records: list[dict[str, Any]] = []
        for row_index in range(len(test_frame)):
            test_row = test_frame.iloc[row_index]
            record: dict[str, Any] = {
                "fold_index": int(fold_index),
                "held_out_dataset": held_out_dataset,
                "training_regime": normalized_training_regime,
                "train_sample_count_before_filter": int(len(train_frame_raw)),
                "train_sample_count": int(len(train_frame)),
                "train_sample_count_removed": int(len(train_frame_raw) - len(train_frame)),
            }
            for column in use_metadata_cols:
                if column in working.columns:
                    record[column] = test_row[column]
            fold_records.append(record)

        for label_index, label_name in enumerate(target_labels):
            y_train = train_frame[label_name] if label_name in train_frame.columns else pd.Series(dtype=int)
            params = dict(base_params or {})
            params.update((label_params or {}).get(label_name, {}))
            if normalized_threshold_mode == "nested":
                threshold_result = _optimize_binary_threshold_on_training_frame(
                    train_frame,
                    feature_cols=feature_cols,
                    target_col=label_name,
                    params=params,
                    default_threshold=threshold,
                    threshold_objective=threshold_objective,
                    threshold_values=threshold_values,
                    min_specificity=min_specificity,
                    min_recall=min_recall,
                    inner_split_mode=inner_split_mode,
                    inner_validation_fraction=inner_validation_fraction,
                    random_state=random_state + fold_index * max(1, len(target_labels)) + label_index,
                    n_jobs=n_jobs,
                    scale=scale,
                    logger=logger,
                    label_name=label_name,
                )
            else:
                threshold_result = _fixed_threshold_result(
                    threshold=threshold,
                    objective=threshold_objective,
                )
            model, fit_info = fit_binary_xgb_for_label(
                X_train,
                y_train,
                params=params,
                random_state=random_state + fold_index * max(1, len(target_labels)) + label_index,
                n_jobs=n_jobs,
                logger=logger,
                label_name=label_name,
            )
            probabilities = model.predict_proba(X_test)[:, 1].astype(float)
            predictions = (probabilities >= float(threshold_result.threshold)).astype(int)
            for row_index in range(len(test_frame)):
                test_row = test_frame.iloc[row_index]
                fold_records[row_index][f"{label_name}_true"] = int(test_row[label_name])
                fold_records[row_index][f"{label_name}_prob"] = float(probabilities[row_index])
                fold_records[row_index][f"{label_name}_pred"] = int(predictions[row_index])
                fold_records[row_index][f"{label_name}_threshold"] = float(threshold_result.threshold)
                fold_records[row_index][f"{label_name}_threshold_mode"] = normalized_threshold_mode
                fold_records[row_index][f"{label_name}_threshold_objective"] = threshold_objective
                fold_records[row_index][f"{label_name}_threshold_feasible"] = bool(threshold_result.feasible)
                fold_records[row_index][f"{label_name}_threshold_reason"] = threshold_result.selection_reason
                fold_records[row_index][f"{label_name}_train_pos"] = fit_info.train_positive_count
                fold_records[row_index][f"{label_name}_train_neg"] = fit_info.train_negative_count
                fold_records[row_index][f"{label_name}_scale_pos_weight"] = fit_info.scale_pos_weight
                fold_records[row_index][f"{label_name}_used_fallback"] = fit_info.used_fallback
            threshold_rows.append(
                {
                    "fold_index": int(fold_index),
                    "held_out_dataset": held_out_dataset,
                    "label": label_name,
                    "threshold": float(threshold_result.threshold),
                    "threshold_mode": normalized_threshold_mode,
                    "objective": threshold_objective,
                    "objective_value": threshold_result.objective_value,
                    "feasible": bool(threshold_result.feasible),
                    "selection_reason": threshold_result.selection_reason,
                    "precision": threshold_result.precision,
                    "recall": threshold_result.recall,
                    "specificity": threshold_result.specificity,
                    "npv": threshold_result.npv,
                    "f1": threshold_result.f1,
                    "youden_j": threshold_result.youden_j,
                    "false_positive_rate": threshold_result.false_positive_rate,
                    "false_negative_rate": threshold_result.false_negative_rate,
                    "inner_fold_count": int(threshold_result.inner_fold_count),
                    "inner_n_samples": int(threshold_result.n_samples),
                    "inner_support_positive": int(threshold_result.support_positive),
                    "inner_support_negative": int(threshold_result.support_negative),
                    "train_positive_count": int(fit_info.train_positive_count),
                    "train_negative_count": int(fit_info.train_negative_count),
                }
            )

        records.extend(fold_records)

    threshold_folds = pd.DataFrame(threshold_rows)
    return MultilabelGroupedCVResult(
        oof_predictions=pd.DataFrame(records),
        target_labels=tuple(target_labels),
        metadata_columns=tuple(use_metadata_cols),
        training_regime=normalized_training_regime,
        grouping_column=dataset_col,
        threshold_folds=threshold_folds,
        threshold_summary=summarize_threshold_folds(threshold_folds),
    )


def _run_binary_outer_cv(
    frame: pd.DataFrame,
    *,
    outer_splits: Sequence[tuple[int, Optional[str], np.ndarray, np.ndarray]],
    feature_cols: Sequence[str],
    target_col: str,
    positive_label: str,
    negative_label: str,
    metadata_cols: Sequence[str],
    threshold: float,
    threshold_mode: str,
    threshold_objective: str,
    threshold_values: Sequence[float],
    min_specificity: float,
    min_recall: float,
    inner_split_mode: str,
    inner_validation_fraction: float,
    base_params: Optional[Mapping[str, Any]],
    random_state: int,
    n_jobs: int,
    scale: bool,
    logger: Optional[logging.Logger],
    outer_group_name: Optional[str],
) -> BinaryCVResult:
    normalized_threshold_mode = str(threshold_mode).strip().lower()
    if normalized_threshold_mode not in {"fixed", "nested"}:
        raise ValueError("threshold_mode must be either 'fixed' or 'nested'.")

    records: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    feature_importance_rows: list[dict[str, Any]] = []
    for fold_index, outer_group_value, train_idx, test_idx in outer_splits:
        train_frame = frame.iloc[train_idx].reset_index(drop=True)
        test_frame = frame.iloc[test_idx].reset_index(drop=True)
        X_train_raw = train_frame.loc[:, list(feature_cols)]
        X_test_raw = test_frame.loc[:, list(feature_cols)]
        X_train, X_test = _prepare_fold_features(X_train_raw, X_test_raw, scale=scale)
        params = dict(base_params or {})
        if normalized_threshold_mode == "nested":
            threshold_result = _optimize_binary_threshold_on_training_frame(
                train_frame,
                feature_cols=feature_cols,
                target_col=target_col,
                params=params,
                default_threshold=threshold,
                threshold_objective=threshold_objective,
                threshold_values=threshold_values,
                min_specificity=min_specificity,
                min_recall=min_recall,
                inner_split_mode=inner_split_mode,
                inner_validation_fraction=inner_validation_fraction,
                random_state=random_state + int(fold_index),
                n_jobs=n_jobs,
                scale=scale,
                logger=logger,
                label_name=positive_label,
            )
        else:
            threshold_result = _fixed_threshold_result(
                threshold=threshold,
                objective=threshold_objective,
            )

        model, fit_info = fit_binary_xgb_for_label(
            X_train,
            train_frame[target_col].astype(int),
            params=params,
            random_state=random_state + int(fold_index),
            n_jobs=n_jobs,
            logger=logger,
            label_name=positive_label,
        )
        probabilities = model.predict_proba(X_test)[:, 1].astype(float)
        predictions = (probabilities >= float(threshold_result.threshold)).astype(int)
        fold_records: list[dict[str, Any]] = []
        for row_index in range(len(test_frame)):
            test_row = test_frame.iloc[row_index]
            record: dict[str, Any] = {
                "fold_index": int(fold_index),
                "target_col": target_col,
                "positive_label": positive_label,
                "negative_label": negative_label,
                "binary_true": int(test_row[target_col]),
                "binary_prob": float(probabilities[row_index]),
                "binary_pred": int(predictions[row_index]),
                "threshold": float(threshold_result.threshold),
                "threshold_mode": normalized_threshold_mode,
                "threshold_objective": threshold_objective,
                "threshold_feasible": bool(threshold_result.feasible),
                "threshold_reason": threshold_result.selection_reason,
                "train_positive_count": int(fit_info.train_positive_count),
                "train_negative_count": int(fit_info.train_negative_count),
                "scale_pos_weight": fit_info.scale_pos_weight,
                "used_fallback": fit_info.used_fallback,
            }
            if outer_group_name is not None:
                record[outer_group_name] = outer_group_value
            for column in metadata_cols:
                if column in frame.columns:
                    record[column] = test_row[column]
            fold_records.append(record)
        records.extend(fold_records)
        threshold_row = {
            "fold_index": int(fold_index),
            "label": positive_label,
            "threshold": float(threshold_result.threshold),
            "threshold_mode": normalized_threshold_mode,
            "objective": threshold_objective,
            "objective_value": threshold_result.objective_value,
            "feasible": bool(threshold_result.feasible),
            "selection_reason": threshold_result.selection_reason,
            "precision": threshold_result.precision,
            "recall": threshold_result.recall,
            "specificity": threshold_result.specificity,
            "npv": threshold_result.npv,
            "f1": threshold_result.f1,
            "youden_j": threshold_result.youden_j,
            "false_positive_rate": threshold_result.false_positive_rate,
            "false_negative_rate": threshold_result.false_negative_rate,
            "inner_fold_count": int(threshold_result.inner_fold_count),
            "inner_n_samples": int(threshold_result.n_samples),
            "inner_support_positive": int(threshold_result.support_positive),
            "inner_support_negative": int(threshold_result.support_negative),
            "train_positive_count": int(fit_info.train_positive_count),
            "train_negative_count": int(fit_info.train_negative_count),
        }
        if outer_group_name is not None:
            threshold_row[outer_group_name] = outer_group_value
        threshold_rows.append(threshold_row)

        feature_importances = _extract_feature_importances(model, feature_cols=feature_cols)
        if feature_importances is not None:
            for feature_name, importance in feature_importances.items():
                row = {
                    "fold_index": int(fold_index),
                    "feature": feature_name,
                    "importance": float(importance),
                    "positive_label": positive_label,
                    "negative_label": negative_label,
                }
                if outer_group_name is not None:
                    row[outer_group_name] = outer_group_value
                feature_importance_rows.append(row)

    return BinaryCVResult(
        oof_predictions=pd.DataFrame(records),
        metadata_columns=tuple(metadata_cols),
        threshold_folds=pd.DataFrame(threshold_rows),
        feature_importances=pd.DataFrame(feature_importance_rows),
        positive_label=positive_label,
        negative_label=negative_label,
    )


def _optimize_binary_threshold_on_training_frame(
    train_frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    params: Optional[Mapping[str, Any]],
    default_threshold: float,
    threshold_objective: str,
    threshold_values: Sequence[float],
    min_specificity: float,
    min_recall: float,
    inner_split_mode: str,
    inner_validation_fraction: float,
    random_state: int,
    n_jobs: int,
    scale: bool,
    logger: Optional[logging.Logger],
    label_name: str,
) -> ThresholdSelectionResult:
    y_train = train_frame[target_col].astype(int).reset_index(drop=True)
    if len(y_train) == 0 or y_train.nunique() < 2:
        if logger:
            logger.warning(
                "Using fixed threshold %.2f for %s because outer-train data is one-class or empty.",
                default_threshold,
                label_name,
            )
        return _fixed_threshold_result(
            threshold=default_threshold,
            objective=threshold_objective,
            reason="outer_train_one_class",
        )

    inner_splits = make_inner_splits(
        y_train.to_numpy(dtype=int),
        split_mode=inner_split_mode,
        validation_fraction=inner_validation_fraction,
        random_state=random_state,
    )
    if not inner_splits:
        if logger:
            logger.warning(
                "Using fixed threshold %.2f for %s because inner split generation was unavailable.",
                default_threshold,
                label_name,
            )
        return _fixed_threshold_result(
            threshold=default_threshold,
            objective=threshold_objective,
            reason="inner_split_unavailable",
        )

    inner_true: list[int] = []
    inner_prob: list[float] = []
    for inner_fold_index, (inner_train_idx, inner_valid_idx) in enumerate(inner_splits):
        inner_train_frame = train_frame.iloc[inner_train_idx].reset_index(drop=True)
        inner_valid_frame = train_frame.iloc[inner_valid_idx].reset_index(drop=True)
        X_inner_train_raw = inner_train_frame.loc[:, list(feature_cols)]
        X_inner_valid_raw = inner_valid_frame.loc[:, list(feature_cols)]
        X_inner_train, X_inner_valid = _prepare_fold_features(
            X_inner_train_raw,
            X_inner_valid_raw,
            scale=scale,
        )
        model, _ = fit_binary_xgb_for_label(
            X_inner_train,
            inner_train_frame[target_col].astype(int),
            params=params,
            random_state=random_state + inner_fold_index,
            n_jobs=n_jobs,
            logger=logger,
            label_name=label_name,
        )
        inner_probabilities = model.predict_proba(X_inner_valid)[:, 1].astype(float)
        inner_prob.extend(inner_probabilities.tolist())
        inner_true.extend(inner_valid_frame[target_col].astype(int).tolist())

    return select_optimal_threshold(
        inner_true,
        inner_prob,
        objective=threshold_objective,
        thresholds=threshold_values,
        min_specificity=min_specificity,
        min_recall=min_recall,
        default_threshold=default_threshold,
        inner_fold_count=len(inner_splits),
    )


def _fixed_threshold_result(
    *,
    threshold: float,
    objective: str,
    reason: str = "fixed_threshold",
) -> ThresholdSelectionResult:
    return ThresholdSelectionResult(
        threshold=float(threshold),
        objective=str(objective).strip().lower(),
        objective_value=np.nan,
        feasible=False,
        selection_reason=reason,
        precision=np.nan,
        recall=np.nan,
        specificity=np.nan,
        npv=np.nan,
        f1=np.nan,
        youden_j=np.nan,
        false_positive_rate=np.nan,
        false_negative_rate=np.nan,
        n_samples=0,
        support_positive=0,
        support_negative=0,
        inner_fold_count=0,
    )


def _extract_feature_importances(model: Any, *, feature_cols: Sequence[str]) -> Optional[dict[str, float]]:
    if not hasattr(model, "feature_importances_"):
        return None
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return None
    importance_array = np.asarray(importances, dtype=float)
    if importance_array.ndim != 1 or len(importance_array) != len(feature_cols):
        return None
    return {
        str(feature_name): float(importance)
        for feature_name, importance in zip(feature_cols, importance_array, strict=False)
    }


def _make_binary_xgb_classifier(
    *,
    params: Optional[Mapping[str, Any]],
    random_state: int,
    n_jobs: int,
    scale_pos_weight: float,
):
    XGBClassifier = _import_xgb_classifier()
    clean_params = dict(params or {})
    for key in [
        "objective",
        "eval_metric",
        "random_state",
        "n_jobs",
        "verbosity",
        "scale_pos_weight",
    ]:
        clean_params.pop(key, None)
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
        scale_pos_weight=scale_pos_weight,
        **clean_params,
    )


def _make_multiclass_xgb_classifier(
    *,
    params: Optional[Mapping[str, Any]],
    random_state: int,
    n_jobs: int,
    num_classes: int,
):
    XGBClassifier = _import_xgb_classifier()
    clean_params = dict(params or {})
    for key in [
        "objective",
        "num_class",
        "eval_metric",
        "random_state",
        "n_jobs",
        "verbosity",
    ]:
        clean_params.pop(key, None)
    return XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
        **clean_params,
    )


def _prepare_fold_features(X_train_raw, X_test_raw, *, scale: bool):
    if len(X_train_raw) == 0 or not scale:
        return X_train_raw, X_test_raw

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    return X_train, X_test


def _balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    values, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    class_count = float(len(values))
    weights = {
        int(value): total / (class_count * float(count))
        for value, count in zip(values, counts, strict=False)
    }
    return np.array([weights[int(value)] for value in y], dtype=float)


def _align_probabilities(
    probabilities: Sequence[float],
    *,
    fold_classes: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    aligned = np.zeros(num_classes, dtype=float)
    for probability, class_index in zip(probabilities, fold_classes, strict=False):
        aligned[int(class_index)] = float(probability)
    total = float(aligned.sum())
    if total > 0.0:
        aligned = aligned / total
    return aligned


def _import_xgb_classifier():
    from xgboost import XGBClassifier

    return XGBClassifier
