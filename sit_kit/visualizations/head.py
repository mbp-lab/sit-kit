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
    resolve_feature_columns,
    summarize_groups,
)


def prepare_head_long(
    bundle: VisualizationDataBundle,
    requested_features: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert subject-level head features into a long table for grouped plots."""
    subject_level = collapse_to_subject_level(bundle.head_features, bundle.labels)
    if subject_level.empty:
        return pd.DataFrame(), []
    subject_level = restrict_to_condition_groups(subject_level)
    if subject_level.empty:
        return pd.DataFrame(), []

    features = resolve_feature_columns(
        subject_level,
        requested_features,
        exclude_columns=("group", "gender", "age"),
        max_auto_features=3,
    )
    if not features:
        return pd.DataFrame(), []

    long_df = subject_level.melt(
        id_vars=[column for column in ("id", "dataset", "group", "gender") if column in subject_level.columns],
        value_vars=features,
        var_name="feature",
        value_name="value",
    )
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    return long_df.dropna(subset=["value"]).copy(), features


def render_head_distribution(
    head_df: pd.DataFrame,
    output_path: Path,
    group_names: Sequence[str],
    gender: str,
    profile_name: str,
    patient_values: Optional[pd.DataFrame] = None,
) -> Path:
    """Render one grouped head-feature comparison plot."""
    profile = get_plot_profile(profile_name)
    fig, ax = plt.subplots(figsize=profile.figsize, dpi=profile.dpi)
    category_order = head_df["feature"].dropna().astype(str).unique().tolist()
    grouped_distribution_plot(
        ax,
        head_df,
        category_col="feature",
        value_col="value",
        group_col="group",
        group_order=group_names,
        category_order=category_order,
        kind="box",
        ylabel="Head feature value",
        profile=profile,
        patient_values=patient_values,
    )
    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Head movement summary{}".format(gender_suffix))
    ax.set_xlabel("Feature", fontsize=profile.label_size)
    return save_figure(fig, output_path)


def build_head_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
) -> List[Path]:
    """Build all head figures and summary tables for one experiment."""
    created = []
    modality_spec = DEFAULT_MODALITY_SPECS["head"]
    normalized_groups = [str(group).upper() for group in group_names]

    summary_df = summarize_groups(bundle.head_features, bundle.labels)
    if not summary_df.empty:
        created.append(save_dataframe(summary_df, build_stats_path(output_root, "head", "head__group-summary")))

    pairwise_df = pairwise_group_differences(
        bundle.head_features,
        bundle.labels,
        group_order=normalized_groups,
    )
    if not pairwise_df.empty:
        created.append(save_dataframe(pairwise_df, build_stats_path(output_root, "head", "head__pairwise-comparisons")))

    long_df, features = prepare_head_long(bundle, modality_spec.default_features)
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
                "head",
                profile_name,
                "head__gender-{}".format(gender),
            )
            created.append(
                render_head_distribution(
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
                bundle.head_features,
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
                        "head",
                        "head__patient-{}__group-{}".format(patient_id, group_name),
                    ),
                )
            )
    return created
