from itertools import combinations
from math import sqrt
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from sit_kit.visualizations.config import (
    DEFAULT_PHASE_ORDER,
    GROUP_LABEL_COLUMN,
    ID_LIKE_COLUMNS,
)
from sit_kit.visualizations.data import CONDITION_GROUP_ALIASES, condition_group_mask, merge_with_labels


def numeric_feature_columns(
    df: pd.DataFrame,
    exclude_columns: Iterable[str] = (),
) -> List[str]:
    """Return numeric columns that look like actual features rather than identifiers."""
    blocked = set(ID_LIKE_COLUMNS) | set(exclude_columns)
    numeric = []
    for column in df.columns:
        if column in blocked:
            continue
        if str(column).startswith("group_"):
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            numeric.append(column)
    return numeric


def resolve_feature_columns(
    df: pd.DataFrame,
    requested: Optional[Iterable[str]] = None,
    exclude_columns: Iterable[str] = (),
    max_auto_features: Optional[int] = None,
) -> List[str]:
    """Resolve a feature list from explicit names or from numeric columns."""
    requested_list = [column for column in (requested or []) if column in df.columns]
    if requested_list:
        return requested_list

    available = numeric_feature_columns(df, exclude_columns=exclude_columns)
    if max_auto_features is None:
        return available
    return available[:max_auto_features]


def collapse_to_subject_level(
    feature_df: pd.DataFrame,
    labels: pd.DataFrame,
    feature_columns: Optional[Iterable[str]] = None,
    extra_group_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Average repeated rows into one subject-level feature table."""
    merged = merge_with_labels(feature_df, labels)
    if merged.empty:
        return pd.DataFrame()

    base_columns = ["id"]
    if "dataset" in merged.columns:
        base_columns.append("dataset")
    base_columns.extend([GROUP_LABEL_COLUMN, "gender", "age"])
    condition_columns = [
        column_name
        for aliases in CONDITION_GROUP_ALIASES.values()
        for column_name in aliases
        if column_name in merged.columns
    ]
    base_columns.extend(condition_columns)
    base_columns.extend(extra_group_columns)
    base_columns = list(dict.fromkeys(column for column in base_columns if column in merged.columns))
    features = resolve_feature_columns(merged, feature_columns, exclude_columns=base_columns)
    if not features:
        return pd.DataFrame()

    return merged.groupby(base_columns, dropna=False)[features].mean().reset_index()


def summarize_groups(
    feature_df: pd.DataFrame,
    labels: pd.DataFrame,
    feature_columns: Optional[Iterable[str]] = None,
    extra_group_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Summarize each feature for each group using subject-level values."""
    subject_level = collapse_to_subject_level(
        feature_df,
        labels,
        feature_columns=feature_columns,
        extra_group_columns=extra_group_columns,
    )
    if subject_level.empty:
        return pd.DataFrame()

    group_columns = [GROUP_LABEL_COLUMN]
    group_columns.extend(extra_group_columns)
    rows = []
    features = resolve_feature_columns(subject_level, feature_columns, exclude_columns=group_columns)
    condition_groups = [
        group_name
        for group_name in CONDITION_GROUP_ALIASES
        if condition_group_mask(subject_level, group_name).any()
    ]
    if condition_groups and not extra_group_columns:
        for group_name in condition_groups:
            subset = subject_level.loc[condition_group_mask(subject_level, group_name)]
            for feature in features:
                series = subset[feature].dropna().astype(float)
                if series.empty:
                    continue
                rows.append(
                    {
                        GROUP_LABEL_COLUMN: group_name,
                        "feature": feature,
                        "count": int(series.count()),
                        "mean": float(series.mean()),
                        "std": float(series.std(ddof=1)) if len(series) > 1 else np.nan,
                        "median": float(series.median()),
                        "q1": float(series.quantile(0.25)),
                        "q3": float(series.quantile(0.75)),
                        "minimum": float(series.min()),
                        "maximum": float(series.max()),
                    }
                )
        return pd.DataFrame(rows)

    for group_keys, subset in subject_level.groupby(group_columns, dropna=False):
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        base = {column: value for column, value in zip(group_columns, group_keys)}
        for feature in features:
            series = subset[feature].dropna().astype(float)
            if series.empty:
                continue
            rows.append(
                {
                    **base,
                    "feature": feature,
                    "count": int(series.count()),
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)) if len(series) > 1 else np.nan,
                    "median": float(series.median()),
                    "q1": float(series.quantile(0.25)),
                    "q3": float(series.quantile(0.75)),
                    "minimum": float(series.min()),
                    "maximum": float(series.max()),
                }
            )
    return pd.DataFrame(rows)


def check_group_test_assumptions(
    left: Sequence[float],
    right: Sequence[float],
    alpha: float = 0.05,
) -> dict:
    """Check simple normality assumptions before choosing a pairwise group test."""
    left_values = pd.to_numeric(pd.Series(left), errors="coerce").dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(pd.Series(right), errors="coerce").dropna().to_numpy(dtype=float)

    left_normality_p = np.nan
    right_normality_p = np.nan
    if len(left_values) >= 3:
        left_normality_p = float(scipy_stats.shapiro(left_values).pvalue)
    if len(right_values) >= 3:
        right_normality_p = float(scipy_stats.shapiro(right_values).pvalue)

    can_use_parametric = (
        len(left_values) >= 3
        and len(right_values) >= 3
        and np.isfinite(left_normality_p)
        and np.isfinite(right_normality_p)
        and left_normality_p > alpha
        and right_normality_p > alpha
    )

    return {
        "left_count": int(len(left_values)),
        "right_count": int(len(right_values)),
        "left_normality_pvalue": left_normality_p,
        "right_normality_pvalue": right_normality_p,
        "can_use_parametric": bool(can_use_parametric),
    }


def compare_two_groups(
    left: Sequence[float],
    right: Sequence[float],
    alpha: float = 0.05,
) -> dict:
    """Compare two groups with Welch t-test or Mann-Whitney depending on assumptions."""
    left_values = pd.to_numeric(pd.Series(left), errors="coerce").dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(pd.Series(right), errors="coerce").dropna().to_numpy(dtype=float)
    assumptions = check_group_test_assumptions(left_values, right_values, alpha=alpha)

    if len(left_values) == 0 or len(right_values) == 0:
        return {
            **assumptions,
            "test_name": "none",
            "pvalue": np.nan,
            "statistic": np.nan,
        }

    if assumptions["can_use_parametric"]:
        result = scipy_stats.ttest_ind(left_values, right_values, equal_var=False, nan_policy="omit")
        return {
            **assumptions,
            "test_name": "welch_t",
            "pvalue": float(result.pvalue),
            "statistic": float(result.statistic),
        }

    result = scipy_stats.mannwhitneyu(left_values, right_values, alternative="two-sided")
    return {
        **assumptions,
        "test_name": "mannwhitneyu",
        "pvalue": float(result.pvalue),
        "statistic": float(result.statistic),
    }


def compare_subject_to_group(
    feature_df: pd.DataFrame,
    labels: pd.DataFrame,
    subject_id: str,
    group_name: str,
    feature_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compare one subject to one reference group using subject-level summaries."""
    subject_level = collapse_to_subject_level(feature_df, labels, feature_columns=feature_columns)
    if subject_level.empty:
        return pd.DataFrame()

    features = resolve_feature_columns(subject_level, feature_columns)
    subject_rows = subject_level[subject_level["id"].astype(str) == str(subject_id)]
    group_rows = subject_level[
        condition_group_mask(subject_level, group_name) & (subject_level["id"].astype(str) != str(subject_id))
    ]
    if subject_rows.empty or group_rows.empty:
        return pd.DataFrame()

    rows = []
    for feature in features:
        subject_value = pd.to_numeric(subject_rows[feature], errors="coerce").mean()
        group_values = pd.to_numeric(group_rows[feature], errors="coerce").dropna()
        if group_values.empty or pd.isna(subject_value):
            continue
        group_mean = float(group_values.mean())
        group_std = float(group_values.std(ddof=1)) if len(group_values) > 1 else np.nan
        z_score = float((subject_value - group_mean) / group_std) if np.isfinite(group_std) and group_std > 0 else np.nan
        percentile = float(scipy_stats.percentileofscore(group_values, subject_value)) if len(group_values) > 0 else np.nan
        rows.append(
            {
                "id": str(subject_id),
                "group": str(group_name).upper(),
                "feature": feature,
                "subject_value": float(subject_value),
                "group_mean": group_mean,
                "group_std": group_std,
                "difference": float(subject_value - group_mean),
                "z_score": z_score,
                "percentile": percentile,
            }
        )
    return pd.DataFrame(rows)


def _cohens_d(left: pd.Series, right: pd.Series) -> float:
    left_values = pd.to_numeric(left, errors="coerce").dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(right, errors="coerce").dropna().to_numpy(dtype=float)
    if len(left_values) < 2 or len(right_values) < 2:
        return np.nan

    left_std = float(np.std(left_values, ddof=1))
    right_std = float(np.std(right_values, ddof=1))
    pooled = sqrt(
        (((len(left_values) - 1) * left_std**2) + ((len(right_values) - 1) * right_std**2))
        / (len(left_values) + len(right_values) - 2)
    )
    if pooled == 0:
        return np.nan
    return float((np.mean(left_values) - np.mean(right_values)) / pooled)


def pairwise_group_differences(
    feature_df: pd.DataFrame,
    labels: pd.DataFrame,
    feature_columns: Optional[Iterable[str]] = None,
    group_order: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compare all requested groups feature by feature using assumption-aware tests."""
    subject_level = collapse_to_subject_level(feature_df, labels, feature_columns=feature_columns)
    if subject_level.empty:
        return pd.DataFrame()

    features = resolve_feature_columns(subject_level, feature_columns)
    groups = list(group_order) if group_order else subject_level[GROUP_LABEL_COLUMN].dropna().astype(str).unique().tolist()
    rows = []
    for feature in features:
        for left_group, right_group in combinations(groups, 2):
            left_values = subject_level.loc[condition_group_mask(subject_level, left_group), feature].dropna()
            right_values = subject_level.loc[condition_group_mask(subject_level, right_group), feature].dropna()
            if left_values.empty or right_values.empty:
                continue
            test_result = compare_two_groups(left_values, right_values)
            rows.append(
                {
                    "feature": feature,
                    "left_group": left_group,
                    "right_group": right_group,
                    "left_mean": float(left_values.mean()),
                    "right_mean": float(right_values.mean()),
                    "mean_difference": float(left_values.mean() - right_values.mean()),
                    "cohens_d": _cohens_d(left_values, right_values),
                    **test_result,
                }
            )
    return pd.DataFrame(rows)


def melt_voice_features(
    voice_df: pd.DataFrame,
    phase_order: Iterable[str] = DEFAULT_PHASE_ORDER,
) -> pd.DataFrame:
    """Convert wide OpenSmile feature columns into a long table with feature and phase."""
    if voice_df is None or voice_df.empty:
        return pd.DataFrame()

    phases = tuple(phase_order)
    rows = []
    id_columns = [column for column in voice_df.columns if column in {"id", "dataset"}]

    for _, record in voice_df.iterrows():
        base = {column: record[column] for column in id_columns}
        for column in voice_df.columns:
            if not str(column).startswith("audio_"):
                continue
            feature_name = str(column)[len("audio_") :]
            phase_name = "all"
            for phase in phases:
                suffix = f"_{phase}"
                if feature_name.endswith(suffix):
                    feature_name = feature_name[: -len(suffix)]
                    phase_name = phase
                    break

            rows.append(
                {
                    **base,
                    "feature": feature_name,
                    "phase": phase_name,
                    "value": pd.to_numeric(record[column], errors="coerce"),
                }
            )
    return pd.DataFrame(rows)
