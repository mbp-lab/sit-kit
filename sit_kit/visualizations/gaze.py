from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sit_kit.features.signal_utils import DEFAULT_GAZE_GEOMETRY
from sit_kit.visualizations.common import (
    build_figure_path,
    build_stats_path,
    get_plot_profile,
    maybe_set_title,
    save_dataframe,
    save_figure,
    style_axes,
)
from sit_kit.visualizations.config import GazeBackgroundConfig
from sit_kit.visualizations.data import VisualizationDataBundle, filter_by_group
from sit_kit.visualizations.stats import compare_subject_to_group, pairwise_group_differences, summarize_groups


def transform_to_screen_coordinates(gaze_df: pd.DataFrame) -> np.ndarray:
    """Transform yaw and pitch gaze angles into the notebook's screen coordinate system."""
    yaw_pitch = gaze_df[["gaze_angle_x", "gaze_angle_y"]].to_numpy(dtype=float).copy()
    yaw_pitch *= -1.0
    yaw_pitch[:, 1] = yaw_pitch[:, 1] + DEFAULT_GAZE_GEOMETRY.vfov / 2.0
    return yaw_pitch


def sample_rows(df: pd.DataFrame, max_points: int = 25_000, seed: int = 42) -> pd.DataFrame:
    """Subsample dense gaze tables deterministically for reproducible heatmaps."""
    if len(df) <= max_points:
        return df.copy()
    return df.sample(n=max_points, random_state=seed).copy()


def _resolve_monitor_extent(config: GazeBackgroundConfig) -> Optional[Sequence[float]]:
    if config.monitor_image is None:
        return None
    image = plt.imread(config.monitor_image)
    height_px, width_px = image.shape[:2]
    x0_px, y0_px = config.screen_origin_px
    screen_width_px, screen_height_px = config.screen_size_px
    x1_px = x0_px + screen_width_px
    y1_px = y0_px + screen_height_px

    sx0 = x0_px / width_px
    sx1 = x1_px / width_px
    sy_top0 = y0_px / height_px
    sy_top1 = y1_px / height_px
    sy0 = 1 - sy_top1
    sy1 = 1 - sy_top0

    x0_act, x1_act, y0_act, y1_act = config.actress_extent
    matrix_x = np.array([[1 - sx0, sx0], [1 - sx1, sx1]])
    vector_x = np.array([x0_act, x1_act])
    x0_monitor, x1_monitor = np.linalg.solve(matrix_x, vector_x)

    matrix_y = np.array([[1 - sy0, sy0], [1 - sy1, sy1]])
    vector_y = np.array([y0_act, y1_act])
    y0_monitor, y1_monitor = np.linalg.solve(matrix_y, vector_y)
    return [x0_monitor, x1_monitor, y0_monitor, y1_monitor]


def overlay_gaze_background(ax: plt.Axes, config: Optional[GazeBackgroundConfig]) -> None:
    """Overlay actress and monitor background images when image paths are provided."""
    if config is None:
        return

    if config.actress_image is not None:
        actress_image = plt.imread(config.actress_image)
        ax.imshow(actress_image, aspect="auto", extent=config.actress_extent, zorder=-1)

    if config.monitor_image is not None:
        monitor_image = plt.imread(config.monitor_image)
        monitor_extent = _resolve_monitor_extent(config)
        if monitor_extent is not None:
            ax.imshow(monitor_image, aspect="auto", extent=monitor_extent, zorder=-1)


def render_heatmap(
    gaze_df: pd.DataFrame,
    output_path: Path,
    group_name: str,
    gender: str,
    profile_name: str,
    background: Optional[GazeBackgroundConfig] = None,
) -> Path:
    """Render one gaze heatmap for a group, gender slice, and profile."""
    profile = get_plot_profile(profile_name)
    work = gaze_df.dropna(subset=["gaze_angle_x", "gaze_angle_y"]).copy()
    if work.empty:
        raise ValueError("Cannot render a gaze heatmap from an empty table")

    work = sample_rows(work)
    points = transform_to_screen_coordinates(work)
    fig, ax = plt.subplots(figsize=profile.figsize, dpi=profile.dpi)
    histogram = ax.hist2d(
        points[:, 0],
        points[:, 1],
        bins=80,
        range=[
            [-DEFAULT_GAZE_GEOMETRY.hfov, DEFAULT_GAZE_GEOMETRY.hfov],
            [-DEFAULT_GAZE_GEOMETRY.vfov, DEFAULT_GAZE_GEOMETRY.vfov],
        ],
        norm=mcolors.LogNorm(vmin=1),
        cmap="coolwarm_r",
        cmin=1,
    )

    overlay_gaze_background(ax, background)

    gender_suffix = "" if gender == "all" else " ({})".format(gender)
    maybe_set_title(ax, profile, "Gaze heatmap: {}{}".format(group_name, gender_suffix))
    ax.set_xlabel("Horizontal field of view", fontsize=profile.label_size)
    ax.set_ylabel("Vertical field of view", fontsize=profile.label_size)
    style_axes(ax, profile)

    colorbar = fig.colorbar(histogram[3], ax=ax, orientation="vertical")
    colorbar.set_label("View duration", fontsize=profile.label_size)
    colorbar.ax.tick_params(labelsize=profile.tick_size)
    return save_figure(fig, output_path)


def build_gaze_outputs(
    bundle: VisualizationDataBundle,
    output_root: Path,
    group_names: Iterable[str],
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
    background: Optional[GazeBackgroundConfig] = None,
) -> List[Path]:
    """Build all gaze figures and tables for the selected groups and profiles."""
    created = []
    summary_df = summarize_groups(bundle.gaze_features, bundle.labels)
    if not summary_df.empty:
        created.append(save_dataframe(summary_df, build_stats_path(output_root, "gaze", "gaze__group-summary")))

    pairwise_df = pairwise_group_differences(
        bundle.gaze_features,
        bundle.labels,
        group_order=[str(group).upper() for group in group_names],
    )
    if not pairwise_df.empty:
        created.append(
            save_dataframe(pairwise_df, build_stats_path(output_root, "gaze", "gaze__pairwise-comparisons"))
        )

    normalized_groups = [str(group).upper() for group in group_names]
    for group_name in normalized_groups:
        for gender in genders:
            subset = filter_by_group(bundle.gaze_raw, bundle.labels, group_name, gender=gender)
            if subset.empty:
                continue
            for profile_name in profiles:
                figure_path = build_figure_path(
                    output_root,
                    "gaze",
                    profile_name,
                    "gaze__group-{}__gender-{}".format(group_name, gender),
                )
                created.append(
                    render_heatmap(
                        subset,
                        output_path=figure_path,
                        group_name=group_name,
                        gender=gender,
                        profile_name=profile_name,
                        background=background,
                    )
                )

    if patient_id:
        patient_subset = bundle.gaze_raw[bundle.gaze_raw["id"].astype(str) == str(patient_id)].copy()
        if not patient_subset.empty:
            for profile_name in profiles:
                figure_path = build_figure_path(
                    output_root,
                    "gaze",
                    profile_name,
                    "gaze__patient-{}".format(patient_id),
                )
                created.append(
                    render_heatmap(
                        patient_subset,
                        output_path=figure_path,
                        group_name="patient-{}".format(patient_id),
                        gender="all",
                        profile_name=profile_name,
                        background=background,
                    )
                )
        for group_name in normalized_groups:
            comparison_df = compare_subject_to_group(
                bundle.gaze_features,
                bundle.labels,
                subject_id=str(patient_id),
                group_name=group_name,
            )
            if comparison_df.empty:
                continue
            created.append(
                save_dataframe(
                    comparison_df,
                    build_stats_path(
                        output_root,
                        "gaze",
                        "gaze__patient-{}__group-{}".format(patient_id, group_name),
                    ),
                )
            )
    return created
