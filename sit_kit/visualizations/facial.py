from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import pandas as pd

from sit_kit.visualizations.common import (
    build_figure_path,
    build_stats_path,
    get_plot_profile,
    maybe_set_title,
    save_dataframe,
    save_figure,
    style_axes,
)
from sit_kit.visualizations.config import DEFAULT_MODALITY_SPECS, DEFAULT_PHASE_ORDER
from sit_kit.visualizations.data import VisualizationDataBundle, filter_by_group
from sit_kit.visualizations.stats import compare_subject_to_group, pairwise_group_differences, summarize_groups


def add_au_mean_column(df: pd.DataFrame, trace_columns: Sequence[str]) -> pd.DataFrame:
    """Add a combined AU mean column used for facial trace visualizations."""
    out = df.copy()
    if "AU_mean_r" in out.columns:
        out["AU_mean_r"] = pd.to_numeric(out["AU_mean_r"], errors="coerce")
        return out

    usable_columns = [column for column in trace_columns if column in out.columns]
    if not usable_columns:
        usable_columns = [column for column in out.columns if column.startswith("AU") and column.endswith("_r")]
    if not usable_columns:
        return out

    out["AU_mean_r"] = out[usable_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    return out


def prepare_trace(df: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    """Prepare one facial signal table for reference-trace plotting."""
    work = df.copy()
    if "speaker" in work.columns:
        work = work[work["speaker"].astype(str).str.lower() == "participant"]
    if "timestamps" not in work.columns and "timestamp" in work.columns:
        work["timestamps"] = pd.to_numeric(work["timestamp"], errors="coerce")
    work["timestamps"] = pd.to_numeric(work["timestamps"], errors="coerce")
    work = work.dropna(subset=["timestamps", feature_name]).copy()
    if work.empty:
        return work
    work["time_sec"] = work["timestamps"].round().astype(int)
    work[feature_name] = pd.to_numeric(work[feature_name], errors="coerce")
    return work.dropna(subset=[feature_name]).copy()


def get_phase_boundaries(df: pd.DataFrame) -> List[tuple]:
    """Return phase end times for labeling the facial trace plot."""
    boundaries = []
    if "part" not in df.columns or "timestamps" not in df.columns:
        return boundaries
    for phase_name in DEFAULT_PHASE_ORDER:
        phase_rows = df[df["part"] == phase_name]
        if phase_rows.empty:
            continue
        boundaries.append((phase_name, float(phase_rows["timestamps"].max())))
    return boundaries


def render_reference_trace(
    reference_df: pd.DataFrame,
    output_path: Path,
    group_name: str,
    gender: str,
    profile_name: str,
    patient_df: Optional[pd.DataFrame] = None,
    feature_name: str = "AU_mean_r",
) -> Path:
    """Render a reference trace with one group mean band and an optional subject overlay."""
    profile = get_plot_profile(profile_name)
    reference_trace = prepare_trace(reference_df, feature_name)
    if reference_trace.empty:
        raise ValueError("Cannot render a facial reference trace from an empty table")

    reference_subject = (
        reference_trace.groupby(["id", "time_sec"], dropna=False)[feature_name]
        .mean()
        .reset_index()
    )
    reference_stats = (
        reference_subject.groupby("time_sec", dropna=False)[feature_name]
        .agg(["mean", "std"])
        .reset_index()
    )
    reference_stats["std"] = reference_stats["std"].fillna(0.0)

    fig, ax = plt.subplots(figsize=profile.figsize, dpi=profile.dpi)
    ax.fill_between(
        reference_stats["time_sec"],
        reference_stats["mean"] - reference_stats["std"],
        reference_stats["mean"] + reference_stats["std"],
        alpha=0.2,
        color="#6b7280",
        label="{} mean ± std".format(group_name),
    )
    ax.plot(
        reference_stats["time_sec"],
        reference_stats["mean"],
        color="#374151",
        linewidth=profile.line_width,
        label="{} mean".format(group_name),
    )

    if patient_df is not None and not patient_df.empty:
        patient_trace = prepare_trace(patient_df, feature_name)
        if not patient_trace.empty:
            patient_line = patient_trace.groupby("time_sec", dropna=False)[feature_name].mean().reset_index()
            ax.plot(
                patient_line["time_sec"],
                patient_line[feature_name],
                color="#111827",
                linewidth=profile.line_width,
                label="Patient",
            )

    for phase_name, phase_end in get_phase_boundaries(reference_trace)[:-1]:
        ax.axvline(phase_end, color="#d1d5db", linestyle="--", linewidth=1.0)
        ax.text(
            phase_end,
            ax.get_ylim()[1],
            phase_name,
            va="bottom",
            ha="right",
            fontsize=profile.tick_size,
            color="#6b7280",
        )

    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Facial trace: {}{}".format(group_name, gender_suffix))
    ax.set_xlabel("Time (s)", fontsize=profile.label_size)
    ax.set_ylabel(feature_name.replace("_", " "), fontsize=profile.label_size)
    ax.legend(frameon=False, fontsize=profile.tick_size)
    style_axes(ax, profile)
    return save_figure(fig, output_path)


def build_facial_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
) -> List[Path]:
    """Build all facial figures and summary tables for one experiment."""
    created = []
    modality_spec = DEFAULT_MODALITY_SPECS["facial"]

    summary_df = summarize_groups(
        bundle.facial_features,
        bundle.labels,
        feature_columns=modality_spec.default_features,
    )
    if not summary_df.empty:
        created.append(save_dataframe(summary_df, build_stats_path(output_root, "facial", "facial__group-summary")))

    pairwise_df = pairwise_group_differences(
        bundle.facial_features,
        bundle.labels,
        feature_columns=modality_spec.default_features,
        group_order=[str(group).upper() for group in group_names],
    )
    if not pairwise_df.empty:
        created.append(
            save_dataframe(pairwise_df, build_stats_path(output_root, "facial", "facial__pairwise-comparisons"))
        )

    facial_raw = add_au_mean_column(bundle.facial_raw, modality_spec.trace_columns)
    patient_raw = pd.DataFrame()
    if patient_id:
        patient_raw = add_au_mean_column(
            facial_raw[facial_raw["id"].astype(str) == str(patient_id)].copy(),
            modality_spec.trace_columns,
        )

    for group_name in [str(group).upper() for group in group_names]:
        for gender in genders:
            subset = add_au_mean_column(
                filter_by_group(facial_raw, bundle.labels, group_name, gender=gender),
                modality_spec.trace_columns,
            )
            if subset.empty or "AU_mean_r" not in subset.columns:
                continue
            for profile_name in profiles:
                figure_path = build_figure_path(
                    output_root,
                    "facial",
                    profile_name,
                    "facial__group-{}__gender-{}".format(group_name, gender),
                )
                created.append(
                    render_reference_trace(
                        subset,
                        output_path=figure_path,
                        group_name=group_name,
                        gender=gender,
                        profile_name=profile_name,
                        patient_df=patient_raw,
                        feature_name="AU_mean_r",
                    )
                )

    if patient_id:
        for group_name in [str(group).upper() for group in group_names]:
            comparison_df = compare_subject_to_group(
                bundle.facial_features,
                bundle.labels,
                subject_id=str(patient_id),
                group_name=group_name,
                feature_columns=modality_spec.default_features,
            )
            if comparison_df.empty:
                continue
            created.append(
                save_dataframe(
                    comparison_df,
                    build_stats_path(
                        output_root,
                        "facial",
                        "facial__patient-{}__group-{}".format(patient_id, group_name),
                    ),
                )
            )
    return created
