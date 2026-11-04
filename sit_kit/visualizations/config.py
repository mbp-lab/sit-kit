from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

from sit_kit.features.signal_utils import DEFAULT_GAZE_GEOMETRY


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_GROUP_COLUMN = "SITCondition.MULT"
GROUP_COLUMN_ALIASES = ("SITCondition.MULT", "MULT")
DEFAULT_GROUPS = ("ASD", "MDD", "SAD", "ADHD", "HG")
DEFAULT_PHASE_ORDER = ("neutral", "joy", "disgust")
DEFAULT_GROUP_COLORS = {
    "ASD": "#c2410c",
    "MDD": "#7c3aed",
    "SAD": "#2563eb",
    "ADHD": "#ea580c",
    "HG": "#0f766e",
    "CON": "#0f766e",
}
PATIENT_COLOR = "#111827"
LABEL_ID_COLUMN = "id"
LABEL_GENDER_COLUMN = "gender"
LABEL_AGE_COLUMN = "age"
LABEL_DATASET_COLUMN = "__dataset__"
GROUP_LABEL_COLUMN = "group"
ID_LIKE_COLUMNS = {
    LABEL_ID_COLUMN,
    LABEL_DATASET_COLUMN,
    LABEL_GENDER_COLUMN,
    LABEL_AGE_COLUMN,
    GROUP_LABEL_COLUMN,
    "dataset",
    "id",
    "part",
    "speaker",
    "clip",
    "frame",
    "frames",
    "timestamp",
    "timestamps",
}


@dataclass(frozen=True)
class PlotProfile:
    """Describe output styling for one visualization target."""

    name: str
    figsize: Tuple[float, float]
    dpi: int
    output_extension: str
    title_size: int
    label_size: int
    tick_size: int
    line_width: float
    show_title: bool


@dataclass(frozen=True)
class VisualizationSources:
    """Select which feature source should feed each modality."""

    gaze: str = "openface"
    facial: str = "openface"
    head: str = "openface"
    mimicry: str = "openface"
    voice: str = "opensmile"


@dataclass(frozen=True)
class ModalitySpec:
    """Describe the default features and plot type for one modality."""

    name: str
    plot_kind: str
    description: str
    default_features: Tuple[str, ...] = ()
    trace_columns: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GazeBackgroundConfig:
    """Describe optional background images for gaze heatmaps."""

    actress_image: Optional[Path] = ASSETS_DIR / "actress_transparent.png"
    monitor_image: Optional[Path] = ASSETS_DIR / "monitor_transparent.png"
    actress_extent: Tuple[float, float, float, float] = (
        -DEFAULT_GAZE_GEOMETRY.hfov / 2.0,
        DEFAULT_GAZE_GEOMETRY.hfov / 2.0,
        -DEFAULT_GAZE_GEOMETRY.vfov / 2.0,
        DEFAULT_GAZE_GEOMETRY.vfov / 2.0,
    )
    screen_origin_px: Tuple[int, int] = (245, 740)
    screen_size_px: Tuple[int, int] = (4495, 2790)


@dataclass(frozen=True)
class VisualizationCacheConfig:
    """Describe how per-dataset visualization tables should be cached."""

    enabled: bool = False
    refresh: bool = False
    raw_bundle_stem: str = "visualization_raw_bundle"
    feature_bundle_stem: str = "visualization_feature_bundle"
    extension: str = ".pkl"


DEFAULT_PLOT_PROFILES = {
    "web": PlotProfile(
        name="web",
        figsize=(8.5, 4.8),
        dpi=160,
        output_extension="png",
        title_size=12,
        label_size=10,
        tick_size=9,
        line_width=2.0,
        show_title=False,
    ),
    "pub": PlotProfile(
        name="pub",
        figsize=(9.5, 5.5),
        dpi=300,
        output_extension="svg",
        title_size=14,
        label_size=12,
        tick_size=11,
        line_width=2.3,
        show_title=True,
    ),
}

DEFAULT_CACHE_CONFIG = VisualizationCacheConfig()

DEFAULT_MODALITY_SPECS = {
    "gaze": ModalitySpec(
        name="gaze",
        plot_kind="heatmap",
        description="Reference-group gaze heatmaps plus summary tables.",
    ),
    "facial": ModalitySpec(
        name="facial",
        plot_kind="reference_trace",
        description="Reference traces with a group band and optional subject overlay.",
        default_features=("AU06_r_mean", "AU12_r_mean", "AU04_r_mean"),
        trace_columns=("AU06_r", "AU12_r"),
    ),
    "voice": ModalitySpec(
        name="voice",
        plot_kind="violin",
        description="Phase-wise voice distributions for selected acoustic features.",
        default_features=(
            "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2",
            "loudness_sma3_amean",
            "VoicedSegmentsPerSec",
        ),
    ),
    "head": ModalitySpec(
        name="head",
        plot_kind="boxplot",
        description="Reference-group head movement comparisons from head-pose functionals.",
    ),
    "mimicry": ModalitySpec(
        name="mimicry",
        plot_kind="boxplot",
        description="Reference-group facial mimicry comparisons.",
        default_features=(
            "mimicry_smile_max_corr_mean",
            "mimicry_smile_max_cosine",
            "mimicry_frown_disgust_max_corr_mean",
            "mimicry_frown_disgust_max_cosine",
            "mimicry_all_selected_max_corr_mean",
            "mimicry_all_selected_max_cosine",
        ),
    ),
}


def get_group_color(group_name: str) -> str:
    """Return a deterministic color for a group label."""
    if group_name in DEFAULT_GROUP_COLORS:
        return DEFAULT_GROUP_COLORS[group_name]
    fallback_colors = ("#2563eb", "#059669", "#7c3aed", "#ea580c", "#475569")
    return fallback_colors[hash(group_name) % len(fallback_colors)]


def get_available_groups(values: Sequence[str], preferred: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Return ordered group labels, keeping preferred labels first when present."""
    normalized = [str(value) for value in values if pd_notna(value)]
    seen = []
    for value in normalized:
        if value not in seen:
            seen.append(value)
    if not preferred:
        return tuple(seen)
    ordered = [group for group in preferred if group in seen]
    ordered.extend(group for group in seen if group not in ordered)
    return tuple(ordered)


def pd_notna(value: object) -> bool:
    """Return True when a value should be treated as present."""
    return value is not None and str(value).strip() != "" and str(value).lower() != "nan"
