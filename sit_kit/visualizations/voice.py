from itertools import combinations
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sit_kit.visualizations.common import (
    build_figure_path,
    build_stats_path,
    get_plot_profile,
    grouped_distribution_plot,
    maybe_set_title,
    save_dataframe,
    save_figure,
)
from sit_kit.visualizations.config import DEFAULT_MODALITY_SPECS, DEFAULT_PHASE_ORDER
from sit_kit.visualizations.data import VisualizationDataBundle, merge_with_labels, restrict_to_condition_groups
from sit_kit.visualizations.stats import compare_two_groups, melt_voice_features


def prepare_voice_long(bundle: VisualizationDataBundle) -> pd.DataFrame:
    """Convert wide voice features into a long table merged with labels."""
    long_df = melt_voice_features(bundle.voice_features)
    if long_df.empty:
        return long_df
    merged = merge_with_labels(long_df, bundle.labels)
    merged = restrict_to_condition_groups(merged)
    if merged.empty:
        return merged
    merged["value"] = pd.to_numeric(merged["value"], errors="coerce")
    return merged.dropna(subset=["value"]).copy()


def select_voice_features(long_df: pd.DataFrame, requested: Sequence[str]) -> List[str]:
    """Resolve the voice features that should be plotted."""
    available = sorted(long_df["feature"].dropna().astype(str).unique().tolist())
    selected = [feature for feature in requested if feature in available]
    if selected:
        return selected
    return available[:3]


def summarize_voice_features(long_df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Summarize voice features by group and phase."""
    rows = []
    for feature in features:
        feature_rows = long_df[long_df["feature"] == feature]
        for (group_name, phase_name), subset in feature_rows.groupby(["group", "phase"], dropna=False):
            values = subset["value"].dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "group": group_name,
                    "phase": phase_name,
                    "feature": feature,
                    "count": int(values.count()),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def compare_voice_groups(
    long_df: pd.DataFrame,
    features: Sequence[str],
    group_names: Sequence[str],
) -> pd.DataFrame:
    """Compare voice features across groups phase by phase."""
    rows = []
    for feature in features:
        for phase_name in DEFAULT_PHASE_ORDER:
            feature_rows = long_df[(long_df["feature"] == feature) & (long_df["phase"] == phase_name)]
            for left_group, right_group in combinations(group_names, 2):
                left_values = feature_rows.loc[feature_rows["group"] == left_group, "value"].dropna()
                right_values = feature_rows.loc[feature_rows["group"] == right_group, "value"].dropna()
                if left_values.empty or right_values.empty:
                    continue
                test_result = compare_two_groups(left_values, right_values)
                rows.append(
                    {
                        "feature": feature,
                        "phase": phase_name,
                        "left_group": left_group,
                        "right_group": right_group,
                        "left_mean": float(left_values.mean()),
                        "right_mean": float(right_values.mean()),
                        "mean_difference": float(left_values.mean() - right_values.mean()),
                        **test_result,
                    }
                )
    return pd.DataFrame(rows)


def compare_subject_voice(
    long_df: pd.DataFrame,
    patient_id: str,
    group_name: str,
    features: Sequence[str],
) -> pd.DataFrame:
    """Compare one subject's voice features to one group across phases."""
    rows = []
    patient_rows = long_df[long_df["id"].astype(str) == str(patient_id)]
    if patient_rows.empty:
        return pd.DataFrame()

    for feature in features:
        for phase_name in DEFAULT_PHASE_ORDER:
            patient_value = patient_rows.loc[
                (patient_rows["feature"] == feature) & (patient_rows["phase"] == phase_name),
                "value",
            ].dropna()
            group_values = long_df.loc[
                (long_df["group"] == group_name)
                & (long_df["id"].astype(str) != str(patient_id))
                & (long_df["feature"] == feature)
                & (long_df["phase"] == phase_name),
                "value",
            ].dropna()
            if patient_value.empty or group_values.empty:
                continue

            rows.append(
                {
                    "id": str(patient_id),
                    "group": group_name,
                    "feature": feature,
                    "phase": phase_name,
                    "subject_value": float(patient_value.iloc[0]),
                    "group_mean": float(group_values.mean()),
                    "group_std": float(group_values.std(ddof=1)) if len(group_values) > 1 else np.nan,
                    "difference": float(patient_value.iloc[0] - group_values.mean()),
                }
            )
    return pd.DataFrame(rows)


def render_voice_distribution(
    feature_df: pd.DataFrame,
    output_path: Path,
    group_names: Sequence[str],
    feature_name: str,
    gender: str,
    profile_name: str,
    patient_values: Optional[pd.DataFrame] = None,
) -> Path:
    """Render one grouped voice violin plot across phases."""
    profile = get_plot_profile(profile_name)
    fig, ax = plt.subplots(figsize=profile.figsize, dpi=profile.dpi)
    grouped_distribution_plot(
        ax,
        feature_df,
        category_col="phase",
        value_col="value",
        group_col="group",
        group_order=group_names,
        category_order=DEFAULT_PHASE_ORDER,
        kind="violin",
        ylabel=feature_name,
        profile=profile,
        patient_values=patient_values,
    )
    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Voice feature: {}{}".format(feature_name, gender_suffix))
    ax.set_xlabel("Phase", fontsize=profile.label_size)
    return save_figure(fig, output_path)


def build_voice_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
) -> List[Path]:
    """Build all voice figures and summary tables for one experiment."""
    created = []
    long_df = prepare_voice_long(bundle)
    if long_df.empty:
        return created

    normalized_groups = [str(group).upper() for group in group_names]
    modality_spec = DEFAULT_MODALITY_SPECS["voice"]
    features = select_voice_features(long_df, modality_spec.default_features)

    summary_df = summarize_voice_features(long_df, features)
    if not summary_df.empty:
        created.append(save_dataframe(summary_df, build_stats_path(output_root, "voice", "voice__group-summary")))

    pairwise_df = compare_voice_groups(long_df, features, normalized_groups)
    if not pairwise_df.empty:
        created.append(
            save_dataframe(pairwise_df, build_stats_path(output_root, "voice", "voice__pairwise-comparisons"))
        )

    for gender in genders:
        plot_df = long_df if gender == "all" else long_df[long_df["gender"] == gender].copy()
        if plot_df.empty:
            continue
        patient_values = pd.DataFrame()
        if patient_id:
            patient_values = plot_df[plot_df["id"].astype(str) == str(patient_id)].copy()

        for feature_name in features:
            feature_df = plot_df[plot_df["feature"] == feature_name].copy()
            if feature_df.empty:
                continue
            for profile_name in profiles:
                figure_path = build_figure_path(
                    output_root,
                    "voice",
                    profile_name,
                    "voice__feature-{}__gender-{}".format(feature_name, gender),
                )
                created.append(
                    render_voice_distribution(
                        feature_df,
                        output_path=figure_path,
                        group_names=normalized_groups,
                        feature_name=feature_name,
                        gender=gender,
                        profile_name=profile_name,
                        patient_values=patient_values[patient_values["feature"] == feature_name],
                    )
                )

    if patient_id:
        for group_name in normalized_groups:
            comparison_df = compare_subject_voice(long_df, str(patient_id), group_name, features)
            if comparison_df.empty:
                continue
            created.append(
                save_dataframe(
                    comparison_df,
                    build_stats_path(
                        output_root,
                        "voice",
                        "voice__patient-{}__group-{}".format(patient_id, group_name),
                    ),
                )
            )
    return created
