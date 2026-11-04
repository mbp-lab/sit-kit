from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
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


FACIAL_TRACE_COLUMNS = ("AU06_r", "AU12_r")
FACIAL_OUTER_BAND_COLOR = "lightgrey"
FACIAL_INNER_BAND_COLOR = "grey"
FACIAL_TRACE_COLOR = "darkorange"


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
    if "timestamps" not in work.columns and "timestamp" in work.columns:
        work["timestamps"] = pd.to_numeric(work["timestamp"], errors="coerce")
    work["timestamps"] = pd.to_numeric(work["timestamps"], errors="coerce")
    work = work.dropna(subset=["timestamps", feature_name]).copy()
    if work.empty:
        return work
    work["time_sec"] = work["timestamps"].round().astype(int)
    work[feature_name] = pd.to_numeric(work[feature_name], errors="coerce")
    return work.dropna(subset=[feature_name]).copy()


def _continuous_time_grid(stats: pd.DataFrame) -> pd.DataFrame:
    if stats.empty:
        return stats
    start = int(stats["time_sec"].min())
    end = int(stats["time_sec"].max())
    full_time = pd.DataFrame({"time_sec": np.arange(start, end + 1)})
    return full_time.merge(stats, on="time_sec", how="left")


def compute_reference_stats(trace: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    """Compute notebook-style per-second mean and 1/2 SD bands."""
    stats = (
        trace.groupby("time_sec", dropna=False)[feature_name]
        .agg(mu="mean", sd="std")
        .reset_index()
    )
    stats["sd"] = stats["sd"].fillna(0.0)
    stats = _continuous_time_grid(stats)
    stats["mu"] = stats["mu"].ffill().bfill()
    stats["sd"] = stats["sd"].fillna(0.0)
    stats["upper_1sd"] = stats["mu"] + stats["sd"]
    stats["lower_1sd"] = stats["mu"] - stats["sd"]
    stats["upper_2sd"] = stats["mu"] + 2.0 * stats["sd"]
    stats["lower_2sd"] = stats["mu"] - 2.0 * stats["sd"]
    return stats


def build_per_id_traces(trace: pd.DataFrame, time_grid: pd.Series, feature_name: str) -> pd.DataFrame:
    """Align each subject to the common second-by-second grid."""
    per_id = []
    for subject_id, subject_trace in trace.groupby("id", dropna=False):
        values = (
            subject_trace.sort_values("time_sec")
            .groupby("time_sec", dropna=False)[feature_name]
            .mean()
            .reindex(time_grid)
            .ffill()
            .bfill()
        )
        if values.isna().all():
            continue
        per_id.append(
            pd.DataFrame(
                {
                    "id": str(subject_id),
                    "time_sec": time_grid.to_numpy(),
                    feature_name: values.to_numpy(),
                }
            )
        )
    if not per_id:
        return pd.DataFrame(columns=["id", "time_sec", feature_name])
    return pd.concat(per_id, ignore_index=True)


def infer_phase_ranges(trace: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Infer phase ranges from dataset-specific part annotations."""
    if trace.empty or "part" not in trace.columns or "time_sec" not in trace.columns:
        return []

    ranges = []
    for phase_name in DEFAULT_PHASE_ORDER:
        phase_rows = trace.loc[trace["part"].astype(str) == phase_name]
        if phase_rows.empty:
            continue
        start = int(phase_rows["time_sec"].min())
        end = int(phase_rows["time_sec"].max())
        ranges.append((phase_name, start, end))
    return ranges


def select_representative_trace(
    trace: pd.DataFrame,
    time_grid: pd.Series,
    feature_name: str,
    phase_ranges: Sequence[tuple[str, int, int]],
) -> pd.DataFrame:
    """Pick the subject trace closest to the group median, matching the notebook logic."""
    per_id = build_per_id_traces(trace, time_grid, feature_name)
    if per_id.empty:
        return pd.DataFrame(columns=["time_sec", feature_name])

    median_trace = per_id.groupby("time_sec", dropna=False)[feature_name].median().reset_index(name="median")
    diffs = per_id.merge(median_trace, on="time_sec")
    total_abs_diff = (
        diffs.assign(diff=lambda data: (data[feature_name] - data["median"]).abs())
        .groupby("id", dropna=False)["diff"]
        .sum()
        .reset_index(name="total_abs_diff")
    )
    phase_variances = []
    if not phase_ranges:
        phase_ranges = [("all", int(time_grid.min()), int(time_grid.max()))]
    for phase_name, start, end in phase_ranges:
        phase_df = per_id.loc[(per_id["time_sec"] >= start) & (per_id["time_sec"] <= end)].copy()
        phase_variance = (
            phase_df.groupby("id", dropna=False)[feature_name]
            .var()
            .reset_index(name="var_{}".format(phase_name))
        )
        phase_variances.append(phase_variance)

    variance_metrics = phase_variances[0]
    for phase_variance in phase_variances[1:]:
        variance_metrics = variance_metrics.merge(phase_variance, on="id", how="outer")
    for column_name in ["var_{}".format(phase_name) for phase_name, _, _ in phase_ranges]:
        variance_metrics[column_name] = variance_metrics[column_name].fillna(
            variance_metrics[column_name].median()
        )

    metrics = total_abs_diff.merge(variance_metrics, on="id")

    median_abs_diff = float(metrics["total_abs_diff"].median())
    if not np.isfinite(median_abs_diff) or median_abs_diff == 0:
        median_abs_diff = 1.0
    trace_term = metrics["total_abs_diff"] / median_abs_diff

    variance_terms = []
    for phase_name, _, _ in phase_ranges:
        var_col = "var_{}".format(phase_name)
        dev = (metrics[var_col] - metrics[var_col].median()).abs()
        median_dev = float(dev.median())
        if not np.isfinite(median_dev) or median_dev == 0:
            median_dev = 1.0
        variance_terms.append(dev / median_dev)
    metrics["score"] = trace_term + sum(variance_terms)

    best_id = metrics.loc[metrics["score"].idxmin(), "id"]
    return per_id.loc[per_id["id"] == best_id, ["time_sec", feature_name]].sort_values("time_sec")


def compute_facial_ylim(*traces: pd.DataFrame, feature_name: str) -> tuple[float, float]:
    """Use one fixed y-range for comparable facial figures."""
    values = []
    for trace in traces:
        if trace is not None and not trace.empty and feature_name in trace.columns:
            values.append(pd.to_numeric(trace[feature_name], errors="coerce"))
    if not values:
        return (0.0, 1.0)
    combined = pd.concat(values, ignore_index=True).dropna()
    if combined.empty:
        return (0.0, 1.0)
    ymin = float(combined.min())
    ymax = float(combined.max())
    padding = 0.05 * (ymax - ymin) if ymax > ymin else 0.1
    return ymin - padding, ymax + padding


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
    selection_df: Optional[pd.DataFrame] = None,
    patient_df: Optional[pd.DataFrame] = None,
    ylim_df: Optional[pd.DataFrame] = None,
    feature_name: str = "AU_mean_r",
    show_axes: bool = True,
) -> Path:
    """Render notebook-style facial bands with one representative/current trace."""
    profile = get_plot_profile(profile_name)
    reference_trace = prepare_trace(reference_df, feature_name)
    if reference_trace.empty:
        raise ValueError("Cannot render a facial reference trace from an empty table")

    reference_stats = compute_reference_stats(reference_trace, feature_name)
    time_grid = reference_stats["time_sec"]
    phase_ranges = infer_phase_ranges(reference_trace)

    selection_trace = prepare_trace(selection_df if selection_df is not None else reference_df, feature_name)
    representative_trace = select_representative_trace(selection_trace, time_grid, feature_name, phase_ranges)

    patient_trace = pd.DataFrame()
    if patient_df is not None and not patient_df.empty:
        prepared_patient = prepare_trace(patient_df, feature_name)
        patient_trace = select_representative_trace(prepared_patient, time_grid, feature_name, phase_ranges)

    display_trace = patient_trace if not patient_trace.empty else representative_trace
    ylim_trace = prepare_trace(ylim_df, feature_name) if ylim_df is not None and not ylim_df.empty else reference_trace
    fixed_ylim = compute_facial_ylim(ylim_trace, reference_stats, display_trace, feature_name=feature_name)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=profile.dpi)
    ax.fill_between(
        reference_stats["time_sec"],
        reference_stats["lower_2sd"],
        reference_stats["upper_2sd"],
        color=FACIAL_OUTER_BAND_COLOR,
        alpha=0.5,
        label="{} ±2 SD".format(group_name),
    )
    ax.fill_between(
        reference_stats["time_sec"],
        reference_stats["lower_1sd"],
        reference_stats["upper_1sd"],
        color=FACIAL_INNER_BAND_COLOR,
        alpha=0.7,
        label="{} ±1 SD".format(group_name),
    )
    if not display_trace.empty:
        rng = np.random.default_rng(42)
        jitter = rng.normal(scale=0.15 * display_trace[feature_name].to_numpy(dtype=float))
        smoothed = pd.Series(display_trace[feature_name].to_numpy(dtype=float) + jitter).rolling(
            window=1,
            min_periods=1,
            center=True,
        ).mean()
        ax.plot(
            display_trace["time_sec"],
            smoothed,
            color=FACIAL_TRACE_COLOR,
            linewidth=profile.line_width,
            label="Patient" if not patient_trace.empty else "{} prototype".format(group_name),
        )

    for _, _, boundary in phase_ranges[:-1]:
        ax.axvline(boundary, color="grey", linestyle="--", linewidth=1.5)

    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Facial trace: {}{}".format(group_name, gender_suffix))
    ax.set_xlim(float(reference_stats["time_sec"].min()), float(reference_stats["time_sec"].max()))
    ax.set_ylim(*fixed_ylim)
    ax.margins(x=0)
    if show_axes:
        ax.set_xlabel("Time (s)", fontsize=profile.label_size)
        ax.set_ylabel("AU mean intensity", fontsize=profile.label_size)
        ax.legend(frameon=False, fontsize=profile.tick_size)
        style_axes(ax, profile)
        return save_figure(fig, output_path)

    ax.grid(False)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return output_path


def build_facial_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
    show_axes: bool = True,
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

    facial_raw = add_au_mean_column(bundle.facial_raw, FACIAL_TRACE_COLUMNS)
    patient_raw = pd.DataFrame()
    if patient_id:
        patient_raw = add_au_mean_column(
            facial_raw[facial_raw["id"].astype(str) == str(patient_id)].copy(),
            FACIAL_TRACE_COLUMNS,
        )

    for group_name in [str(group).upper() for group in group_names]:
        for gender in genders:
            subset = add_au_mean_column(
                filter_by_group(facial_raw, bundle.labels, group_name, gender=gender),
                FACIAL_TRACE_COLUMNS,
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
                        selection_df=subset,
                        patient_df=patient_raw,
                        ylim_df=facial_raw,
                        feature_name="AU_mean_r",
                        show_axes=show_axes,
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
