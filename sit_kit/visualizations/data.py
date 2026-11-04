import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from sit_kit.features.signal_utils import add_parts, calculate_cumulative
from sit_kit.visualizations.config import (
    DEFAULT_CACHE_CONFIG,
    DEFAULT_GROUP_COLUMN,
    GROUP_COLUMN_ALIASES,
    GROUP_LABEL_COLUMN,
    LABEL_AGE_COLUMN,
    LABEL_DATASET_COLUMN,
    LABEL_GENDER_COLUMN,
    LABEL_ID_COLUMN,
    VisualizationCacheConfig,
    VisualizationSources,
)

if TYPE_CHECKING:
    from sit_kit.data.loader import SITDatasetConfig


@dataclass
class VisualizationDataBundle:
    """Store labels and modality tables needed for visualization building."""

    labels: pd.DataFrame
    gaze_raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    facial_raw: pd.DataFrame = field(default_factory=pd.DataFrame)
    gaze_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    facial_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    head_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    mimicry_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    voice_features: pd.DataFrame = field(default_factory=pd.DataFrame)


RAW_TABLE_NAMES = ("gaze_raw", "facial_raw")
FEATURE_TABLE_NAMES = (
    "gaze_features",
    "facial_features",
    "head_features",
    "mimicry_features",
    "voice_features",
)
ALL_TABLE_NAMES = RAW_TABLE_NAMES + FEATURE_TABLE_NAMES
CONDITION_GROUP_ALIASES = {
    "ASD": ("SITCondition.ASD", "ASD"),
    "MDD": ("SITCondition.MDD", "MDD"),
    "SAD": ("SITCondition.SAD", "SAD"),
    "ADHD": ("SITCondition.ADHD", "ADHD"),
    "HG": ("SITCondition.HG", "HG", "SITCondition.CON", "CON"),
}
OTHER_GROUP_ALIASES = ("SITCondition.OTHER", "OTHER")


def resolve_requested_tables(requested_tables: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve the visualization tables that should be loaded or computed."""
    if requested_tables is None:
        return list(ALL_TABLE_NAMES)
    return [table_name for table_name in ALL_TABLE_NAMES if table_name in set(requested_tables)]


def _concat_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    usable = [frame for frame in frames if isinstance(frame, pd.DataFrame) and not frame.empty]
    if not usable:
        return pd.DataFrame()
    return pd.concat(usable, ignore_index=True)


def _append_dataset_column(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["dataset"] = dataset_name
    return out


def _bundle_signature(bundle_kind: str, sources: VisualizationSources) -> str:
    if bundle_kind == "raw":
        parts = (("gaze", sources.gaze), ("facial", sources.facial))
    else:
        parts = (
            ("gaze", sources.gaze),
            ("facial", sources.facial),
            ("head", sources.head),
            ("mimicry", sources.mimicry),
            ("voice", sources.voice),
        )
    return "__".join("{}-{}".format(name, value) for name, value in parts)


def build_visualization_cache_paths(
    processed_dir: Path,
    sources: Optional[VisualizationSources] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
) -> Dict[str, Path]:
    """Build the per-dataset raw and aggregated cache paths."""
    use_sources = sources or VisualizationSources()
    use_cache = cache_config or DEFAULT_CACHE_CONFIG
    return {
        "raw": processed_dir / "{}__{}{}".format(
            use_cache.raw_bundle_stem,
            _bundle_signature("raw", use_sources),
            use_cache.extension,
        ),
        "feature": processed_dir / "{}__{}{}".format(
            use_cache.feature_bundle_stem,
            _bundle_signature("feature", use_sources),
            use_cache.extension,
        ),
    }


def _read_bundle_cache(path: Path) -> Dict[str, pd.DataFrame]:
    if not path.exists():
        return {}

    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception:
        return {}

    if not isinstance(payload, dict):
        return {}

    tables = payload.get("tables", payload)
    if not isinstance(tables, dict):
        return {}

    out = {}
    for table_name, frame in tables.items():
        if isinstance(frame, pd.DataFrame):
            out[table_name] = frame
    return out


def _write_bundle_cache(
    path: Path,
    bundle_kind: str,
    tables: Dict[str, pd.DataFrame],
    sources: VisualizationSources,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "version": 1,
            "bundle_kind": bundle_kind,
            "sources": {
                "gaze": sources.gaze,
                "facial": sources.facial,
                "head": sources.head,
                "mimicry": sources.mimicry,
                "voice": sources.voice,
            },
            "tables": sorted(tables.keys()),
        },
        "tables": tables,
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_cached_visualization_tables(
    processed_dir: Path,
    requested_tables: Optional[Sequence[str]] = None,
    sources: Optional[VisualizationSources] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
) -> Dict[str, pd.DataFrame]:
    """Load requested cached visualization tables from one dataset's processed folder."""
    use_cache = cache_config or DEFAULT_CACHE_CONFIG
    if not use_cache.enabled:
        return {}

    use_sources = sources or VisualizationSources()
    paths = build_visualization_cache_paths(processed_dir, sources=use_sources, cache_config=use_cache)
    requested = resolve_requested_tables(requested_tables)
    raw_requested = [table_name for table_name in requested if table_name in RAW_TABLE_NAMES]
    feature_requested = [table_name for table_name in requested if table_name in FEATURE_TABLE_NAMES]

    cached = {}
    if raw_requested and paths["raw"].exists():
        raw_tables = _read_bundle_cache(paths["raw"])
        for table_name in raw_requested:
            if table_name in raw_tables:
                cached[table_name] = raw_tables[table_name]

    if feature_requested and paths["feature"].exists():
        feature_tables = _read_bundle_cache(paths["feature"])
        for table_name in feature_requested:
            if table_name in feature_tables:
                cached[table_name] = feature_tables[table_name]

    return cached


def save_cached_visualization_tables(
    processed_dir: Path,
    tables: Dict[str, pd.DataFrame],
    sources: Optional[VisualizationSources] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
) -> None:
    """Save raw and aggregated visualization tables into per-dataset cache bundles."""
    use_cache = cache_config or DEFAULT_CACHE_CONFIG
    if not use_cache.enabled:
        return

    use_sources = sources or VisualizationSources()
    paths = build_visualization_cache_paths(processed_dir, sources=use_sources, cache_config=use_cache)
    raw_updates = {name: frame for name, frame in tables.items() if name in RAW_TABLE_NAMES and isinstance(frame, pd.DataFrame)}
    feature_updates = {name: frame for name, frame in tables.items() if name in FEATURE_TABLE_NAMES and isinstance(frame, pd.DataFrame)}

    if raw_updates:
        existing_raw = {} if use_cache.refresh else _read_bundle_cache(paths["raw"])
        existing_raw.update(raw_updates)
        _write_bundle_cache(paths["raw"], "raw", existing_raw, use_sources)

    if feature_updates:
        existing_feature = {} if use_cache.refresh else _read_bundle_cache(paths["feature"])
        existing_feature.update(feature_updates)
        _write_bundle_cache(paths["feature"], "feature", existing_feature, use_sources)


def normalize_gender(value: object) -> str:
    """Normalize free-text gender values into stable labels."""
    text = str(value).strip().lower()
    if text in {"m", "male", "man"}:
        return "male"
    if text in {"f", "female", "woman"}:
        return "female"
    return "unknown"


def resolve_group_column(frame: pd.DataFrame, preferred: Optional[str] = None) -> Optional[str]:
    """Resolve the multiclass group column used for visualization comparisons."""
    if preferred and preferred in frame.columns:
        return preferred
    for column_name in GROUP_COLUMN_ALIASES:
        if column_name in frame.columns:
            return column_name
    return None


def _truthy_condition(frame: pd.DataFrame, aliases: Sequence[str]) -> pd.Series:
    """Return rows where any alias column stores a positive/bool label."""
    mask = pd.Series(False, index=frame.index)
    for column_name in aliases:
        if column_name not in frame.columns:
            continue
        values = frame[column_name]
        if values.dtype == bool:
            column_mask = values.fillna(False)
        else:
            numeric = pd.to_numeric(values, errors="coerce")
            text = values.astype(str).str.strip().str.lower()
            column_mask = numeric.eq(1) | text.isin({"1", "true", "t", "yes", "y"})
        mask |= column_mask.fillna(False)
    return mask


def _has_any_alias(frame: pd.DataFrame, aliases: Sequence[str]) -> bool:
    return any(column_name in frame.columns for column_name in aliases)


def _all_condition_mask(frame: pd.DataFrame, exclude_group: Optional[str] = None) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for group_name, aliases in CONDITION_GROUP_ALIASES.items():
        if exclude_group is not None and group_name == exclude_group:
            continue
        mask |= _truthy_condition(frame, aliases)
    return mask


def condition_group_mask(frame: pd.DataFrame, group_name: str) -> pd.Series:
    """Return clear rows for one requested condition group."""
    normalized_group = str(group_name).strip().upper()
    if normalized_group == "CON":
        normalized_group = "HG"

    aliases = CONDITION_GROUP_ALIASES.get(normalized_group, ())
    other_mask = _truthy_condition(frame, OTHER_GROUP_ALIASES)
    if aliases and _has_any_alias(frame, aliases):
        group_mask = _truthy_condition(frame, aliases)
        if normalized_group == "HG":
            return group_mask & ~_all_condition_mask(frame, exclude_group="HG") & ~other_mask
        return group_mask & ~_all_condition_mask(frame, exclude_group=normalized_group) & ~other_mask

    diagnostic_aliases = tuple(
        alias
        for alias_group, group_aliases in CONDITION_GROUP_ALIASES.items()
        for alias in group_aliases
        if alias_group != "HG"
    )
    if normalized_group == "HG" and _has_any_alias(frame, diagnostic_aliases):
        return ~_all_condition_mask(frame) & ~other_mask

    if GROUP_LABEL_COLUMN in frame.columns:
        labels = frame[GROUP_LABEL_COLUMN].astype(str).str.strip().str.upper()
        if normalized_group == "HG":
            return labels.isin({"HG", "CON"})
        return labels == normalized_group

    return pd.Series(False, index=frame.index)


def derive_group_labels(frame: pd.DataFrame) -> pd.Series:
    """Derive a primary condition label when an explicit group column is absent."""
    labels = pd.Series(pd.NA, index=frame.index, dtype="string")

    for group_name in ("ASD", "MDD", "SAD", "ADHD", "HG"):
        group_mask = condition_group_mask(frame, group_name)
        labels.loc[group_mask] = group_name
    return labels


def normalize_label_frame(
    frame: pd.DataFrame,
    dataset_name: str,
    group_column: Optional[str] = None,
) -> pd.DataFrame:
    """Normalize label columns and copy the multiclass group label into a stable field."""
    rename_to_string = {column: str(column) for column in frame.columns}
    out = frame.rename(columns=rename_to_string).copy()

    if LABEL_ID_COLUMN not in out.columns:
        raise ValueError(f"Expected '{LABEL_ID_COLUMN}' column in labels for dataset {dataset_name}")

    out[LABEL_ID_COLUMN] = out[LABEL_ID_COLUMN].astype(str).str.strip()
    out = out.drop_duplicates(subset=[LABEL_ID_COLUMN]).reset_index(drop=True)
    out[GROUP_LABEL_COLUMN] = pd.Series(pd.NA, index=out.index, dtype="string")

    derived_groups = derive_group_labels(out)
    if derived_groups.notna().any():
        out[GROUP_LABEL_COLUMN] = derived_groups
    else:
        use_group_column = resolve_group_column(out, preferred=group_column)
        if use_group_column is None:
            out[GROUP_LABEL_COLUMN] = derived_groups
        else:
            group_mask = out[use_group_column].notna()
            out.loc[group_mask, GROUP_LABEL_COLUMN] = (
                out.loc[group_mask, use_group_column].astype(str).str.strip().str.upper()
            )

    if LABEL_GENDER_COLUMN not in out.columns:
        out[LABEL_GENDER_COLUMN] = "unknown"
    out[LABEL_GENDER_COLUMN] = out[LABEL_GENDER_COLUMN].map(normalize_gender)

    if LABEL_AGE_COLUMN in out.columns:
        out[LABEL_AGE_COLUMN] = pd.to_numeric(out[LABEL_AGE_COLUMN], errors="coerce")
    else:
        out[LABEL_AGE_COLUMN] = pd.NA

    out[LABEL_DATASET_COLUMN] = dataset_name
    return out


def annotate_signal_table(df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """Convert raw per-clip frame tables into cumulative, part-labeled signal tables."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
        out.loc[out["timestamp"] == 0, "timestamp"] = 0.001
    out = calculate_cumulative(out, "frame")
    out = calculate_cumulative(out, "timestamp")
    out = add_parts(out, parts)
    return out


def get_dataset_configs(dataset_names: Optional[List[str]] = None) -> Dict[str, "SITDatasetConfig"]:
    """Return the dataset configs used for visualization loading."""
    from sit_kit.data.datasets import initialize_active_datasets

    return initialize_active_datasets(active_datasets=dataset_names)


def merge_with_labels(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Merge any modality table with normalized labels."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "dataset" in df.columns:
        return out.merge(
            labels,
            left_on=["id", "dataset"],
            right_on=[LABEL_ID_COLUMN, LABEL_DATASET_COLUMN],
            how="left",
        )
    return out.merge(labels, left_on="id", right_on=LABEL_ID_COLUMN, how="left")


def filter_by_group(
    df: pd.DataFrame,
    labels: pd.DataFrame,
    group_name: str,
    gender: str = "all",
) -> pd.DataFrame:
    """Filter a modality table to one multiclass group and optional gender."""
    if df is None or df.empty or labels is None or labels.empty:
        return pd.DataFrame()

    label_mask = condition_group_mask(labels, group_name)
    if gender != "all":
        label_mask &= labels[LABEL_GENDER_COLUMN] == gender
    selected_labels = labels.loc[label_mask, [LABEL_ID_COLUMN, LABEL_DATASET_COLUMN]].copy()
    if selected_labels.empty:
        return pd.DataFrame()

    frame_ids = df["id"].astype(str)
    selected_labels[LABEL_ID_COLUMN] = selected_labels[LABEL_ID_COLUMN].astype(str)

    if "dataset" in df.columns:
        selected_pairs = pd.MultiIndex.from_frame(
            selected_labels[[LABEL_ID_COLUMN, LABEL_DATASET_COLUMN]].rename(
                columns={LABEL_ID_COLUMN: "id", LABEL_DATASET_COLUMN: "dataset"}
            )
        )
        frame_pairs = pd.MultiIndex.from_arrays([frame_ids, df["dataset"]], names=["id", "dataset"])
        return df.loc[frame_pairs.isin(selected_pairs)].copy()

    selected_ids = set(selected_labels[LABEL_ID_COLUMN].tolist())
    return df.loc[frame_ids.isin(selected_ids)].copy()


def restrict_to_condition_groups(
    df: pd.DataFrame,
    group_names: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Return rows assigned to clear condition groups using current group semantics."""
    if df is None or df.empty:
        return pd.DataFrame()

    use_groups = [str(group).upper() for group in (group_names or CONDITION_GROUP_ALIASES.keys())]
    rows = []
    for group_name in use_groups:
        subset = df.loc[condition_group_mask(df, group_name)].copy()
        if subset.empty:
            continue
        subset[GROUP_LABEL_COLUMN] = "HG" if group_name == "CON" else group_name
        rows.append(subset)
    if not rows:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(rows, ignore_index=True)


def get_available_groups(labels: pd.DataFrame, preferred: Optional[Iterable[str]] = None) -> List[str]:
    """Return the observed groups in a stable order."""
    condition_groups = [
        group_name
        for group_name in ("ASD", "MDD", "SAD", "ADHD", "HG")
        if condition_group_mask(labels, group_name).any()
    ]
    if condition_groups:
        if not preferred:
            return condition_groups
        ordered = [group for group in preferred if str(group).upper() in condition_groups]
        ordered.extend(group for group in condition_groups if group not in ordered)
        return ordered

    values = labels[GROUP_LABEL_COLUMN].dropna().astype(str).tolist()
    observed = []
    for value in values:
        upper_value = value.upper()
        if upper_value not in observed:
            observed.append(upper_value)

    if not preferred:
        return observed

    ordered = [group for group in preferred if str(group).upper() in observed]
    ordered.extend(group for group in observed if group not in ordered)
    return ordered


def _load_openface_tables(
    cfg: "SITDatasetConfig",
    include_facial: bool,
    include_gaze: bool,
    include_head: bool,
    include_mimicry: bool,
    logger: Optional[logging.Logger],
) -> Dict[str, pd.DataFrame]:
    from sit_kit.features.context_keys import ContextKeys
    from sit_kit.features.openface_features import OpenFaceFeatureLoader, OpenFaceFunctionals

    ctx = {"dataset": cfg, "logger": logger}
    ctx = OpenFaceFeatureLoader(
        load_au=include_facial or include_mimicry,
        load_gaze=include_gaze,
        load_head=include_head,
    ).run(ctx)
    ctx = OpenFaceFunctionals(
        compute_au=include_facial,
        compute_gaze=include_gaze,
        compute_head=include_head,
        compute_mimicry=include_mimicry,
    ).run(ctx)

    return {
        "facial_raw": _append_dataset_column(
            annotate_signal_table(ctx.get(ContextKeys.AU_RAW, pd.DataFrame()), cfg.parts),
            cfg.name,
        ),
        "gaze_raw": _append_dataset_column(
            annotate_signal_table(ctx.get(ContextKeys.GAZE_RAW, pd.DataFrame()), cfg.parts),
            cfg.name,
        ),
        "facial_features": _append_dataset_column(ctx.get(ContextKeys.AU_FEATURES, pd.DataFrame()), cfg.name),
        "gaze_features": _append_dataset_column(ctx.get(ContextKeys.GAZE_FEATURES, pd.DataFrame()), cfg.name),
        "head_features": _append_dataset_column(ctx.get(ContextKeys.HEAD_FEATURES, pd.DataFrame()), cfg.name),
        "mimicry_features": _append_dataset_column(ctx.get(ContextKeys.MIMICRY_FEATURES, pd.DataFrame()), cfg.name),
    }


def _load_l2cs_tables(
    cfg: "SITDatasetConfig",
    logger: Optional[logging.Logger],
) -> Dict[str, pd.DataFrame]:
    from sit_kit.features.context_keys import ContextKeys
    from sit_kit.features.l2cs_features import L2CSGazeFeatureLoader, L2CSGazeFunctionals

    ctx = {"dataset": cfg, "logger": logger}
    ctx = L2CSGazeFeatureLoader().run(ctx)
    ctx = L2CSGazeFunctionals().run(ctx)
    return {
        "gaze_raw": _append_dataset_column(
            annotate_signal_table(ctx.get(ContextKeys.GAZE_RAW, pd.DataFrame()), cfg.parts),
            cfg.name,
        ),
        "gaze_features": _append_dataset_column(ctx.get(ContextKeys.GAZE_FEATURES, pd.DataFrame()), cfg.name),
    }


def _load_megraph_tables(
    cfg: "SITDatasetConfig",
    include_mimicry: bool,
    logger: Optional[logging.Logger],
) -> Dict[str, pd.DataFrame]:
    from sit_kit.features.context_keys import ContextKeys
    from sit_kit.features.megraph_features import MeGraphFeatureLoader, MeGraphFunctionals

    ctx = {"dataset": cfg, "logger": logger}
    ctx = MeGraphFeatureLoader().run(ctx)
    ctx = MeGraphFunctionals(compute_mimicry=include_mimicry).run(ctx)
    return {
        "facial_raw": _append_dataset_column(
            annotate_signal_table(ctx.get(ContextKeys.AU_RAW, pd.DataFrame()), cfg.parts),
            cfg.name,
        ),
        "facial_features": _append_dataset_column(ctx.get(ContextKeys.AU_FEATURES, pd.DataFrame()), cfg.name),
        "mimicry_features": _append_dataset_column(ctx.get(ContextKeys.MIMICRY_FEATURES, pd.DataFrame()), cfg.name),
    }


def _load_voice_tables(
    cfg: "SITDatasetConfig",
    logger: Optional[logging.Logger],
) -> Dict[str, pd.DataFrame]:
    from sit_kit.features.context_keys import ContextKeys
    from sit_kit.features.opensmile_features import OpenSmileLoader

    ctx = {"dataset": cfg, "logger": logger}
    ctx = OpenSmileLoader().run(ctx)
    return {
        "voice_features": _append_dataset_column(ctx.get(ContextKeys.OPENSMILE_FEATURES, pd.DataFrame()), cfg.name),
    }


def _compute_dataset_visualization_tables(
    cfg: "SITDatasetConfig",
    requested_tables: Sequence[str],
    sources: VisualizationSources,
    logger: Optional[logging.Logger],
) -> Dict[str, pd.DataFrame]:
    requested = set(resolve_requested_tables(requested_tables))
    include_gaze = bool({"gaze_raw", "gaze_features"} & requested)
    include_facial = bool({"facial_raw", "facial_features"} & requested)
    include_head = "head_features" in requested
    include_mimicry = "mimicry_features" in requested
    include_voice = "voice_features" in requested

    tables = {table_name: pd.DataFrame() for table_name in requested}
    openface_tables = {}
    if any(
        (
            include_gaze and sources.gaze == "openface",
            include_facial and sources.facial == "openface",
            include_head and sources.head == "openface",
            include_mimicry and sources.mimicry == "openface",
        )
    ):
        openface_tables = _load_openface_tables(
            cfg,
            include_facial=include_facial and sources.facial == "openface",
            include_gaze=include_gaze and sources.gaze == "openface",
            include_head=include_head and sources.head == "openface",
            include_mimicry=include_mimicry and sources.mimicry == "openface",
            logger=logger,
        )

    l2cs_tables = {}
    if include_gaze and sources.gaze == "l2cs":
        l2cs_tables = _load_l2cs_tables(cfg, logger=logger)

    megraph_tables = {}
    if (include_facial and sources.facial == "megraph") or (include_mimicry and sources.mimicry == "megraph"):
        megraph_tables = _load_megraph_tables(
            cfg,
            include_mimicry=include_mimicry and sources.mimicry == "megraph",
            logger=logger,
        )

    voice_tables = {}
    if include_voice:
        voice_tables = _load_voice_tables(cfg, logger=logger)

    if "gaze_raw" in requested:
        if sources.gaze == "l2cs":
            tables["gaze_raw"] = l2cs_tables.get("gaze_raw", pd.DataFrame())
        else:
            tables["gaze_raw"] = openface_tables.get("gaze_raw", pd.DataFrame())

    if "gaze_features" in requested:
        if sources.gaze == "l2cs":
            tables["gaze_features"] = l2cs_tables.get("gaze_features", pd.DataFrame())
        else:
            tables["gaze_features"] = openface_tables.get("gaze_features", pd.DataFrame())

    if "facial_raw" in requested:
        if sources.facial == "megraph":
            tables["facial_raw"] = megraph_tables.get("facial_raw", pd.DataFrame())
        else:
            tables["facial_raw"] = openface_tables.get("facial_raw", pd.DataFrame())

    if "facial_features" in requested:
        if sources.facial == "megraph":
            tables["facial_features"] = megraph_tables.get("facial_features", pd.DataFrame())
        else:
            tables["facial_features"] = openface_tables.get("facial_features", pd.DataFrame())

    if "head_features" in requested:
        tables["head_features"] = openface_tables.get("head_features", pd.DataFrame())

    if "mimicry_features" in requested:
        if sources.mimicry == "megraph":
            tables["mimicry_features"] = megraph_tables.get("mimicry_features", pd.DataFrame())
        else:
            tables["mimicry_features"] = openface_tables.get("mimicry_features", pd.DataFrame())

    if "voice_features" in requested:
        tables["voice_features"] = voice_tables.get("voice_features", pd.DataFrame())

    return tables


def load_visualization_bundle(
    dataset_names: Optional[List[str]] = None,
    sources: Optional[VisualizationSources] = None,
    logger: Optional[logging.Logger] = None,
    group_column: str = DEFAULT_GROUP_COLUMN,
    requested_tables: Optional[Sequence[str]] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
) -> VisualizationDataBundle:
    """Load all labels and modality tables needed for visualization building."""
    use_sources = sources or VisualizationSources()
    use_cache = cache_config or DEFAULT_CACHE_CONFIG
    selected_tables = resolve_requested_tables(requested_tables)
    dataset_configs = get_dataset_configs(dataset_names)

    label_frames = []
    gaze_raw_frames = []
    facial_raw_frames = []
    gaze_feature_frames = []
    facial_feature_frames = []
    head_feature_frames = []
    mimicry_feature_frames = []
    voice_feature_frames = []

    for cfg in dataset_configs.values():
        label_frames.append(normalize_label_frame(cfg.label_fn(), dataset_name=cfg.name, group_column=group_column))
        dataset_tables = {}
        if use_cache.enabled and not use_cache.refresh:
            dataset_tables = load_cached_visualization_tables(
                cfg.processed,
                requested_tables=selected_tables,
                sources=use_sources,
                cache_config=use_cache,
            )
            if logger and dataset_tables:
                logger.info(
                    "[%s] loaded %d cached visualization table(s)",
                    cfg.name,
                    len(dataset_tables),
                )

        missing_tables = [table_name for table_name in selected_tables if table_name not in dataset_tables]
        if missing_tables:
            computed_tables = _compute_dataset_visualization_tables(
                cfg,
                requested_tables=missing_tables,
                sources=use_sources,
                logger=logger,
            )
            dataset_tables.update(computed_tables)
            if use_cache.enabled:
                save_cached_visualization_tables(
                    cfg.processed,
                    computed_tables,
                    sources=use_sources,
                    cache_config=use_cache,
                )
                if logger:
                    logger.info(
                        "[%s] saved %d visualization table(s) to cache",
                        cfg.name,
                        len(computed_tables),
                    )

        gaze_raw_frames.append(dataset_tables.get("gaze_raw", pd.DataFrame()))
        facial_raw_frames.append(dataset_tables.get("facial_raw", pd.DataFrame()))
        gaze_feature_frames.append(dataset_tables.get("gaze_features", pd.DataFrame()))
        facial_feature_frames.append(dataset_tables.get("facial_features", pd.DataFrame()))
        head_feature_frames.append(dataset_tables.get("head_features", pd.DataFrame()))
        mimicry_feature_frames.append(dataset_tables.get("mimicry_features", pd.DataFrame()))
        voice_feature_frames.append(dataset_tables.get("voice_features", pd.DataFrame()))

    labels = _concat_frames(label_frames)
    if not labels.empty:
        labels = labels.drop_duplicates(subset=[LABEL_ID_COLUMN, LABEL_DATASET_COLUMN]).reset_index(drop=True)

    return VisualizationDataBundle(
        labels=labels,
        gaze_raw=_concat_frames(gaze_raw_frames),
        facial_raw=_concat_frames(facial_raw_frames),
        gaze_features=_concat_frames(gaze_feature_frames),
        facial_features=_concat_frames(facial_feature_frames),
        head_features=_concat_frames(head_feature_frames),
        mimicry_features=_concat_frames(mimicry_feature_frames),
        voice_features=_concat_frames(voice_feature_frames),
    )
