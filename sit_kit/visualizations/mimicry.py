from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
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
from sit_kit.visualizations.config import DEFAULT_MODALITY_SPECS
from sit_kit.visualizations.data import VisualizationDataBundle, restrict_to_condition_groups
from sit_kit.visualizations.stats import (
    collapse_to_subject_level,
    compare_subject_to_group,
    pairwise_group_differences,
    summarize_groups,
)


MIMICRY_METHOD_SUFFIXES = ("max_corr_mean", "max_cosine")
MIMICRY_AU_SET_GROUPS = (
    ("smile",),
    ("frown_disgust",),
    ("all_selected", "all_detected"),
)
MIMICRY_FEATURE_LABELS = {
    "max_corr_mean": "Best correlation",
    "max_cosine": "Best expression similarity",
}


def resolve_mimicry_features(df: pd.DataFrame, requested_features: Sequence[str]) -> List[str]:
    """Pick therapist-facing mimicry features for smile, frown/disgust, and all AUs."""
    requested = [str(feature) for feature in requested_features]
    selected = []
    for au_set_aliases in MIMICRY_AU_SET_GROUPS:
        for metric_suffix in MIMICRY_METHOD_SUFFIXES:
            expected = [
                "mimicry_{}_{}".format(au_set, metric_suffix)
                for au_set in au_set_aliases
            ]
            requested_match = [
                feature for feature in requested if feature in expected and feature in df.columns
            ]
            if requested_match:
                selected.append(requested_match[0])
                continue

            available_match = [feature for feature in expected if feature in df.columns]
            if available_match:
                selected.append(available_match[0])
    return selected


def label_mimicry_feature(feature_name: str) -> str:
    """Return a readable label for one selected mimicry feature."""
    text = str(feature_name)
    for suffix, label in MIMICRY_FEATURE_LABELS.items():
        if text.endswith("_{}".format(suffix)):
            if "_smile_" in text:
                return "{} (smile)".format(label)
            if "_frown_disgust_" in text:
                return "{} (frown/disgust)".format(label)
            if "_all_selected_" in text or "_all_detected_" in text:
                return "{} (all AUs)".format(label)
            return label
    return text.replace("mimicry_", "").replace("_", " ")


def prepare_mimicry_long(
    bundle: VisualizationDataBundle,
    requested_features: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert subject-level mimicry features into a long table for grouped plots."""
    subject_level = collapse_to_subject_level(bundle.mimicry_features, bundle.labels)
    if subject_level.empty:
        return pd.DataFrame(), []
    subject_level = restrict_to_condition_groups(subject_level)
    if subject_level.empty:
        return pd.DataFrame(), []

    features = resolve_mimicry_features(subject_level, requested_features)
    if not features:
        return pd.DataFrame(), []

    long_df = subject_level.melt(
        id_vars=[column for column in ("id", "dataset", "group", "gender") if column in subject_level.columns],
        value_vars=features,
        var_name="feature",
        value_name="value",
    )
    long_df["feature_label"] = long_df["feature"].map(label_mimicry_feature)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    return long_df.dropna(subset=["value"]).copy(), features


def render_mimicry_distribution(
    mimicry_df: pd.DataFrame,
    output_path: Path,
    group_names: Sequence[str],
    gender: str,
    profile_name: str,
    patient_values: Optional[pd.DataFrame] = None,
) -> Path:
    """Render one grouped mimicry comparison plot."""
    profile = get_plot_profile(profile_name)
    fig, ax = plt.subplots(figsize=profile.figsize, dpi=profile.dpi)
    category_order = mimicry_df["feature_label"].dropna().astype(str).unique().tolist()
    grouped_distribution_plot(
        ax,
        mimicry_df,
        category_col="feature_label",
        value_col="value",
        group_col="group",
        group_order=group_names,
        category_order=category_order,
        kind="box",
        ylabel="Mimicry score",
        profile=profile,
        patient_values=patient_values,
    )
    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Mimicry summary{}".format(gender_suffix))
    ax.set_xlabel("Feature", fontsize=profile.label_size)
    return save_figure(fig, output_path)


def build_mimicry_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
) -> List[Path]:
    """Build all mimicry figures and summary tables for one experiment."""
    created = []
    modality_spec = DEFAULT_MODALITY_SPECS["mimicry"]
    normalized_groups = [str(group).upper() for group in group_names]
    selected_features = resolve_mimicry_features(bundle.mimicry_features, modality_spec.default_features)

    summary_df = summarize_groups(
        bundle.mimicry_features,
        bundle.labels,
        feature_columns=selected_features,
    )
    if not summary_df.empty:
        created.append(
            save_dataframe(summary_df, build_stats_path(output_root, "mimicry", "mimicry__group-summary"))
        )

    pairwise_df = pairwise_group_differences(
        bundle.mimicry_features,
        bundle.labels,
        feature_columns=selected_features,
        group_order=normalized_groups,
    )
    if not pairwise_df.empty:
        created.append(
            save_dataframe(
                pairwise_df,
                build_stats_path(output_root, "mimicry", "mimicry__pairwise-comparisons"),
            )
        )

    long_df, features = prepare_mimicry_long(bundle, selected_features)
    if long_df.empty:
        return created

    for gender in genders:
        plot_df = long_df if gender == "all" else long_df[long_df["gender"] == gender].copy()
        if plot_df.empty:
            continue
        patient_values = pd.DataFrame()
        if patient_id:
            patient_values = plot_df[plot_df["id"].astype(str) == str(patient_id)].copy()

        for profile_name in profiles:
            figure_path = build_figure_path(
                output_root,
                "mimicry",
                profile_name,
                "mimicry__gender-{}".format(gender),
            )
            created.append(
                render_mimicry_distribution(
                    plot_df,
                    output_path=figure_path,
                    group_names=normalized_groups,
                    gender=gender,
                    profile_name=profile_name,
                    patient_values=patient_values,
                )
            )

    if patient_id:
        for group_name in normalized_groups:
            comparison_df = compare_subject_to_group(
                bundle.mimicry_features,
                bundle.labels,
                subject_id=str(patient_id),
                group_name=group_name,
                feature_columns=features,
            )
            if comparison_df.empty:
                continue
            created.append(
                save_dataframe(
                    comparison_df,
                    build_stats_path(
                        output_root,
                        "mimicry",
                        "mimicry__patient-{}__group-{}".format(patient_id, group_name),
                    ),
                )
            )
    return created
