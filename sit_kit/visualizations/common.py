import re
from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from sit_kit.visualizations.config import (
    DEFAULT_PLOT_PROFILES,
    PATIENT_COLOR,
    PlotProfile,
    get_group_color,
)


def get_plot_profile(profile_name: str) -> PlotProfile:
    """Return the plot profile for one output target."""
    return DEFAULT_PLOT_PROFILES[profile_name]


def slugify(value: str) -> str:
    """Convert free text into a deterministic file-name fragment."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip())
    text = re.sub(r"-{2,}", "-", text)
    return text.strip("-").lower() or "value"


def ensure_output_dir(root: Path, modality: str, profile_name: str) -> Path:
    """Create and return the figure output directory for a modality/profile pair."""
    out_dir = root.resolve() / "figures" / profile_name / modality
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def ensure_stats_dir(root: Path, modality: str) -> Path:
    """Create and return the stats output directory for one modality."""
    out_dir = root.resolve() / "stats" / modality
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def build_figure_path(root: Path, modality: str, profile_name: str, stem: str) -> Path:
    """Build the output path for one figure artifact."""
    out_dir = ensure_output_dir(root, modality, profile_name)
    extension = get_plot_profile(profile_name).output_extension
    return out_dir / f"{slugify(stem)}.{extension}"


def build_stats_path(root: Path, modality: str, stem: str) -> Path:
    """Build the output path for one tabular stats artifact."""
    out_dir = ensure_stats_dir(root, modality)
    return out_dir / f"{slugify(stem)}.csv"


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save a figure and return the created path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame as CSV and return the created path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def style_axes(ax: plt.Axes, profile: PlotProfile) -> None:
    """Apply consistent axis styling to one plot."""
    ax.tick_params(axis="both", labelsize=profile.tick_size)
    ax.grid(alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)


def maybe_set_title(ax: plt.Axes, profile: PlotProfile, title: str) -> None:
    """Set a title when the profile requires visible figure titles."""
    if profile.show_title and title:
        ax.set_title(title, fontsize=profile.title_size)


def grouped_distribution_plot(
    ax: plt.Axes,
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    group_col: str,
    group_order: Iterable[str],
    category_order: Iterable[str],
    kind: str,
    ylabel: str,
    profile: PlotProfile,
    patient_values: Optional[pd.DataFrame] = None,
) -> None:
    """Draw grouped violin or box plots for repeated category comparisons."""
    categories = list(category_order)
    groups = list(group_order)
    if not categories or not groups:
        raise ValueError("At least one category and one group are required")

    centers = np.arange(len(categories), dtype=float)
    if len(groups) == 1:
        offsets = np.array([0.0])
        width = 0.5
    else:
        width = min(0.75 / len(groups), 0.22)
        offsets = np.linspace(
            -(len(groups) - 1) / 2.0,
            (len(groups) - 1) / 2.0,
            len(groups),
        ) * width

    for index, group_name in enumerate(groups):
        positions = []
        series = []
        for center, category in zip(centers, categories):
            values = (
                df.loc[
                    (df[group_col] == group_name) & (df[category_col] == category),
                    value_col,
                ]
                .dropna()
                .to_numpy(dtype=float)
            )
            if len(values) == 0:
                continue
            positions.append(float(center + offsets[index]))
            series.append(values)

        if not series:
            continue

        color = get_group_color(group_name)
        if kind == "violin":
            parts = ax.violinplot(
                dataset=series,
                positions=positions,
                widths=width * 0.9,
                showmeans=False,
                showextrema=False,
                showmedians=False,
            )
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.35)
                body.set_linewidth(1.0)
        else:
            box = ax.boxplot(
                series,
                positions=positions,
                widths=width * 0.9,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for patch in box["boxes"]:
                patch.set_facecolor(color)
                patch.set_edgecolor(color)
                patch.set_alpha(0.35)
            for median in box["medians"]:
                median.set_color(color)
                median.set_linewidth(profile.line_width)
            for whisker in box["whiskers"]:
                whisker.set_color(color)
            for cap in box["caps"]:
                cap.set_color(color)

        medians = [float(np.nanmedian(values)) for values in series]
        ax.scatter(positions, medians, s=18, color=color, zorder=4)

    if patient_values is not None and not patient_values.empty:
        patient_positions = []
        patient_series = []
        for center, category in zip(centers, categories):
            series = patient_values.loc[patient_values[category_col] == category, value_col].dropna()
            if series.empty:
                continue
            patient_positions.append(center)
            patient_series.append(float(series.iloc[0]))
        if patient_positions:
            ax.scatter(
                patient_positions,
                patient_series,
                color=PATIENT_COLOR,
                marker="D",
                s=26,
                zorder=5,
                label="Patient",
            )

    ax.set_xticks(centers)
    ax.set_xticklabels(categories, fontsize=profile.tick_size)
    ax.set_ylabel(ylabel, fontsize=profile.label_size)

    legend_items = [
        Patch(facecolor=get_group_color(group_name), edgecolor=get_group_color(group_name), alpha=0.35, label=group_name)
        for group_name in groups
    ]
    if patient_values is not None and not patient_values.empty:
        legend_items.append(Patch(facecolor=PATIENT_COLOR, edgecolor=PATIENT_COLOR, label="Patient"))
    ax.legend(handles=legend_items, frameon=False, fontsize=profile.tick_size)
    style_axes(ax, profile)
