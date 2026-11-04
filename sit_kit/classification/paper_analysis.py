from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from sit_kit.classification.data import (
    DEFAULT_OTHER_LABEL,
    DEFAULT_TARGET_LABELS,
    add_case_type_columns,
    select_feature_columns_for_ablation,
)
from sit_kit.classification.metrics import (
    compute_per_label_binary_metrics,
    evaluate_clean_controls,
    evaluate_multilabel_predictions,
    evaluate_subgroups_from_oof,
)
from sit_kit.classification.thresholding import (
    build_label_threshold_operating_points,
    compute_label_threshold_analysis,
    ensure_helper_columns,
)
from sit_kit.classification.xgb_loocv import run_multilabel_loocv


DEFAULT_ABLATION_NAMES: tuple[str, ...] = (
    "all_features",
    "no_mimicry",
    "no_audio",
    "no_gaze",
    "no_facial",
    "no_head",
    "facial_gaze_only",
    "audio_only",
    "mimicry_only",
    "non_mimicry_all",
)
DEFAULT_BOOTSTRAP_OVERALL_METRICS: tuple[str, ...] = (
    "macro_auroc",
    "macro_auprc",
    "macro_f1",
    "micro_f1",
)
DEFAULT_BOOTSTRAP_ASD_METRICS: tuple[str, ...] = ("auroc", "auprc", "f1")
DEFAULT_BOOTSTRAP_SUBGROUPS: tuple[str, ...] = ("clear_case", "comorbid_case", "other_present")


@dataclass(frozen=True)
class AblationExperimentResult:
    """OOF predictions and summary tables for one modality ablation sweep."""

    oof_by_ablation: dict[str, pd.DataFrame]
    overall_metrics: pd.DataFrame
    per_label_metrics: pd.DataFrame
    subgroup_metrics: pd.DataFrame
    control_metrics: pd.DataFrame
    ablation_feature_counts: pd.DataFrame


def run_modality_ablations(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    metadata_cols: Optional[Sequence[str]] = None,
    ablation_names: Sequence[str] = DEFAULT_ABLATION_NAMES,
    base_params: Optional[Mapping[str, object]] = None,
    label_params: Optional[Mapping[str, Mapping[str, object]]] = None,
    threshold: float = 0.5,
    exclude_other_from_comorbid: bool = False,
    random_state: int = 42,
    n_jobs: int = 1,
    scale: bool = False,
    show_progress: bool = True,
    logger=None,
) -> AblationExperimentResult:
    """Run full-training multilabel LOOCV over a set of modality ablations."""

    oof_by_ablation: dict[str, pd.DataFrame] = {}
    overall_rows: list[pd.DataFrame] = []
    per_label_rows: list[pd.DataFrame] = []
    subgroup_rows: list[pd.DataFrame] = []
    control_rows: list[pd.DataFrame] = []
    feature_count_rows: list[dict[str, object]] = []

    for ablation_name in ablation_names:
        selected_cols = select_feature_columns_for_ablation(
            feature_cols,
            ablation_name=ablation_name,
        )
        if not selected_cols:
            if logger:
                logger.warning("Skipping ablation '%s' because it has zero selected features.", ablation_name)
            feature_count_rows.append(
                {
                    "ablation": ablation_name,
                    "n_features": 0,
                    "status": "skipped_empty_features",
                }
            )
            continue

        if logger:
            logger.info(
                "Running ablation '%s' with %d features.",
                ablation_name,
                len(selected_cols),
            )
        result = run_multilabel_loocv(
            frame,
            feature_cols=selected_cols,
            target_labels=target_labels,
            other_label=other_label,
            metadata_cols=metadata_cols,
            threshold=threshold,
            base_params=base_params,
            label_params=label_params,
            training_regime="full",
            random_state=random_state,
            n_jobs=n_jobs,
            scale=scale,
            show_progress=show_progress,
            logger=logger,
        )
        oof_by_ablation[ablation_name] = result.oof_predictions

        overall_df = evaluate_multilabel_predictions(
            result.oof_predictions,
            target_labels=target_labels,
        ).loc[lambda df: df["row_type"] == "aggregate"].copy()
        overall_df.insert(0, "ablation", ablation_name)
        overall_df.insert(1, "n_features", len(selected_cols))
        overall_rows.append(overall_df)

        per_label_df = evaluate_multilabel_predictions(
            result.oof_predictions,
            target_labels=target_labels,
        ).loc[lambda df: df["row_type"] == "label"].copy()
        per_label_df.insert(0, "ablation", ablation_name)
        per_label_df.insert(1, "n_features", len(selected_cols))
        per_label_rows.append(per_label_df)

        subgroup_df = evaluate_subgroups_from_oof(
            result.oof_predictions,
            target_labels=target_labels,
            other_label=other_label,
            exclude_other_from_comorbid=exclude_other_from_comorbid,
        ).copy()
        subgroup_df.insert(0, "ablation", ablation_name)
        subgroup_df.insert(1, "n_features", len(selected_cols))
        subgroup_rows.append(subgroup_df)

        control_df = evaluate_clean_controls(
            result.oof_predictions,
            target_labels=target_labels,
            other_label=other_label,
        ).copy()
        control_df.insert(0, "ablation", ablation_name)
        control_df.insert(1, "n_features", len(selected_cols))
        control_rows.append(control_df)

        feature_count_rows.append(
            {
                "ablation": ablation_name,
                "n_features": len(selected_cols),
                "status": "completed",
            }
        )

    return AblationExperimentResult(
        oof_by_ablation=oof_by_ablation,
        overall_metrics=_concat_or_empty(overall_rows),
        per_label_metrics=_concat_or_empty(per_label_rows),
        subgroup_metrics=_concat_or_empty(subgroup_rows),
        control_metrics=_concat_or_empty(control_rows),
        ablation_feature_counts=pd.DataFrame(feature_count_rows),
    )


def bootstrap_confidence_intervals(
    oof_by_experiment: Mapping[str, pd.DataFrame],
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    metrics_overall: Sequence[str] = DEFAULT_BOOTSTRAP_OVERALL_METRICS,
    metrics_asd: Sequence[str] = DEFAULT_BOOTSTRAP_ASD_METRICS,
    subgroup_names: Sequence[str] = DEFAULT_BOOTSTRAP_SUBGROUPS,
    n_resamples: int = 1000,
    random_state: int = 42,
    exclude_other_from_comorbid: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compute bootstrap confidence intervals from saved OOF predictions."""

    rng = np.random.default_rng(seed=random_state)
    overall_rows: list[dict[str, object]] = []
    asd_rows: list[dict[str, object]] = []
    subgroup_rows: list[dict[str, object]] = []

    for experiment_name, frame in oof_by_experiment.items():
        if frame.empty:
            continue

        overall_metrics = evaluate_multilabel_predictions(
            frame,
            target_labels=target_labels,
        )
        overall_point = overall_metrics.loc[overall_metrics["row_type"] == "aggregate"].iloc[0]
        asd_point = overall_metrics.loc[
            (overall_metrics["row_type"] == "label") & (overall_metrics["label"] == "ASD")
        ].iloc[0]
        subgroup_point = evaluate_subgroups_from_oof(
            frame,
            target_labels=target_labels,
            other_label=other_label,
            exclude_other_from_comorbid=exclude_other_from_comorbid,
        ).loc[lambda df: df["row_type"] == "aggregate"]

        bootstrap_overall = {metric: [] for metric in metrics_overall}
        bootstrap_asd = {metric: [] for metric in metrics_asd}
        bootstrap_subgroups = {
            subgroup_name: {metric: [] for metric in metrics_overall}
            for subgroup_name in subgroup_names
        }

        for _ in range(int(n_resamples)):
            sample_idx = rng.integers(0, len(frame), size=len(frame))
            sample = frame.iloc[sample_idx].reset_index(drop=True)

            sample_overall = evaluate_multilabel_predictions(
                sample,
                target_labels=target_labels,
            )
            sample_overall_row = sample_overall.loc[sample_overall["row_type"] == "aggregate"].iloc[0]
            sample_asd_row = sample_overall.loc[
                (sample_overall["row_type"] == "label") & (sample_overall["label"] == "ASD")
            ].iloc[0]
            sample_subgroups = evaluate_subgroups_from_oof(
                sample,
                target_labels=target_labels,
                other_label=other_label,
                exclude_other_from_comorbid=exclude_other_from_comorbid,
            ).loc[lambda df: df["row_type"] == "aggregate"]

            for metric in metrics_overall:
                bootstrap_overall[metric].append(sample_overall_row[metric])
            for metric in metrics_asd:
                bootstrap_asd[metric].append(sample_asd_row[metric])
            for subgroup_name in subgroup_names:
                subgroup_match = sample_subgroups.loc[sample_subgroups["subgroup"] == subgroup_name]
                for metric in metrics_overall:
                    value = np.nan if subgroup_match.empty else subgroup_match.iloc[0][metric]
                    bootstrap_subgroups[subgroup_name][metric].append(value)

        for metric in metrics_overall:
            overall_rows.append(
                _bootstrap_row(
                    experiment_name=experiment_name,
                    metric=metric,
                    point_estimate=overall_point[metric],
                    samples=bootstrap_overall[metric],
                )
            )
        for metric in metrics_asd:
            asd_rows.append(
                _bootstrap_row(
                    experiment_name=experiment_name,
                    metric=f"ASD_{metric}",
                    point_estimate=asd_point[metric],
                    samples=bootstrap_asd[metric],
                )
            )
        for subgroup_name in subgroup_names:
            subgroup_match = subgroup_point.loc[subgroup_point["subgroup"] == subgroup_name]
            if subgroup_match.empty:
                point_row = None
            else:
                point_row = subgroup_match.iloc[0]
            for metric in metrics_overall:
                subgroup_row = _bootstrap_row(
                    experiment_name=experiment_name,
                    metric=metric,
                    point_estimate=np.nan if point_row is None else point_row[metric],
                    samples=bootstrap_subgroups[subgroup_name][metric],
                )
                subgroup_row["subgroup"] = subgroup_name
                subgroup_rows.append(subgroup_row)

    return {
        "bootstrap_ci_overall": pd.DataFrame(overall_rows),
        "bootstrap_ci_asd": pd.DataFrame(asd_rows),
        "bootstrap_ci_subgroups": pd.DataFrame(subgroup_rows),
    }


def compute_multilabel_threshold_analysis(
    frame: pd.DataFrame,
    *,
    thresholds: Optional[Sequence[float]] = None,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute threshold diagnostics and operating points for all multilabel targets."""

    analysis_df = compute_label_threshold_analysis(
        frame,
        target_labels=target_labels,
        other_label=other_label,
        thresholds=thresholds,
    )
    operating_points_df = build_label_threshold_operating_points(analysis_df)
    return analysis_df, operating_points_df


def compute_asd_threshold_analysis(
    frame: pd.DataFrame,
    *,
    thresholds: Optional[Sequence[float]] = None,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible ASD-specific threshold diagnostics wrapper."""

    analysis_df, operating_points_df = compute_multilabel_threshold_analysis(
        frame,
        thresholds=thresholds,
        target_labels=target_labels,
        other_label=other_label,
    )
    asd_analysis_df = analysis_df.loc[analysis_df["label"] == "ASD"].reset_index(drop=True)
    asd_operating_points_df = operating_points_df.loc[
        operating_points_df["label"] == "ASD"
    ].reset_index(drop=True)
    return asd_analysis_df, asd_operating_points_df


def compute_asd_error_analysis(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    gender_columns: Sequence[str] = ("gender", "sex"),
) -> pd.DataFrame:
    """Aggregate ASD false positives and false negatives by subgroup, composition, and sex."""

    working = _ensure_helper_columns(frame, target_labels=target_labels, other_label=other_label)
    gender_series = pd.Series("unknown", index=working.index, dtype="string")
    for column in gender_columns:
        if column in working.columns:
            gender_series = (
                working[column]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .replace({"": "unknown", "nan": "unknown", "None": "unknown"})
                .str.lower()
            )
            break
    working["error_gender"] = gender_series
    working["diagnosis_composition"] = working.apply(
        lambda row: _diagnosis_composition_label(row, target_labels=target_labels, other_label=other_label),
        axis=1,
    )

    error_masks = {
        "false_positive": (working["ASD_true"] == 0) & (working["ASD_pred"] == 1),
        "false_negative": (working["ASD_true"] == 1) & (working["ASD_pred"] == 0),
    }
    rows: list[dict[str, object]] = []
    for error_type, mask in error_masks.items():
        subset = working.loc[mask].copy()
        if subset.empty:
            continue
        group_counts = (
            subset.groupby(["diagnosis_composition", "is_clean_control", "is_clear_case", "is_comorbid_case", "is_other_present"])
            .size()
            .reset_index(name="count")
        )
        for _, row in group_counts.iterrows():
            rows.append(
                {
                    "analysis_type": "diagnosis_composition",
                    "error_type": error_type,
                    "subgroup": _coarse_subgroup_label(row),
                    "diagnosis_composition": row["diagnosis_composition"],
                    "is_clean_control": bool(row["is_clean_control"]),
                    "is_clear_case": bool(row["is_clear_case"]),
                    "is_comorbid_case": bool(row["is_comorbid_case"]),
                    "is_other_present": bool(row["is_other_present"]),
                    "gender": pd.NA,
                    "count": int(row["count"]),
                }
            )
        gender_counts = subset.groupby(["error_gender", "is_clean_control", "is_clear_case", "is_comorbid_case", "is_other_present"]).size().reset_index(name="count")
        for _, row in gender_counts.iterrows():
            rows.append(
                {
                    "analysis_type": "gender",
                    "error_type": error_type,
                    "subgroup": _coarse_subgroup_label(row),
                    "diagnosis_composition": pd.NA,
                    "is_clean_control": bool(row["is_clean_control"]),
                    "is_clear_case": bool(row["is_clear_case"]),
                    "is_comorbid_case": bool(row["is_comorbid_case"]),
                    "is_other_present": bool(row["is_other_present"]),
                    "gender": row["error_gender"],
                    "count": int(row["count"]),
                }
            )
    return pd.DataFrame(rows)


def _ensure_helper_columns(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str],
    other_label: str,
) -> pd.DataFrame:
    working = frame.copy().reset_index(drop=True)
    if all(column in working.columns for column in ["is_clean_control", "is_clear_case", "is_comorbid_case", "is_other_present"]):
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


def _bootstrap_row(
    *,
    experiment_name: str,
    metric: str,
    point_estimate: object,
    samples: Sequence[object],
) -> dict[str, object]:
    sample_array = pd.to_numeric(pd.Series(samples), errors="coerce").dropna().to_numpy(dtype=float)
    if len(sample_array) == 0:
        ci_low = np.nan
        ci_high = np.nan
    else:
        ci_low = float(np.quantile(sample_array, 0.025))
        ci_high = float(np.quantile(sample_array, 0.975))
    return {
        "experiment": experiment_name,
        "metric": metric,
        "estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_bootstrap": int(len(samples)),
        "n_valid_bootstrap": int(len(sample_array)),
    }


def _operating_point_row(
    subgroup_name: str,
    operating_point: str,
    analysis_df: pd.DataFrame,
    *,
    threshold: Optional[float] = None,
    row: Optional[pd.Series] = None,
) -> dict[str, object]:
    selected_row = row
    if selected_row is None and threshold is not None:
        match = analysis_df.loc[np.isclose(analysis_df["threshold"].to_numpy(dtype=float), float(threshold))]
        selected_row = None if match.empty else match.iloc[0]
    if selected_row is None:
        return {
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
            "asd_detection_rate": np.nan,
        }
    return {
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
        "asd_detection_rate": selected_row["asd_detection_rate"],
    }


def _diagnosis_composition_label(
    row: pd.Series,
    *,
    target_labels: Sequence[str],
    other_label: str,
) -> str:
    active_labels = [label for label in target_labels if int(row[f"{label}_true"]) == 1]
    if f"{other_label}_true" in row.index and int(row[f"{other_label}_true"]) == 1:
        active_labels.append(other_label)
    elif other_label in row.index and int(row[other_label]) == 1:
        active_labels.append(other_label)
    if not active_labels:
        return "CONTROL"
    return "+".join(active_labels)


def _coarse_subgroup_label(row: pd.Series) -> str:
    if bool(row["is_clean_control"]):
        return "clean_control"
    if bool(row["is_comorbid_case"]):
        return "comorbid_case"
    if bool(row["is_clear_case"]):
        return "clear_case"
    if bool(row["is_other_present"]):
        return "other_present"
    return "other"


def _concat_or_empty(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    usable = [frame for frame in frames if isinstance(frame, pd.DataFrame) and not frame.empty]
    if not usable:
        return pd.DataFrame()
    return pd.concat(usable, ignore_index=True)
