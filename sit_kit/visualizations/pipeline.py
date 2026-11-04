import logging
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from sit_kit.visualizations.config import GazeBackgroundConfig, VisualizationCacheConfig, VisualizationSources
from sit_kit.visualizations.data import (
    ALL_TABLE_NAMES,
    FEATURE_TABLE_NAMES,
    VisualizationDataBundle,
    get_available_groups,
    load_visualization_bundle,
)
from sit_kit.visualizations.facial import build_facial_outputs
from sit_kit.visualizations.gaze import build_gaze_outputs
from sit_kit.visualizations.head import build_head_outputs
from sit_kit.visualizations.mimicry import build_mimicry_outputs
from sit_kit.visualizations.voice import build_voice_outputs


def _dispatch_build(
    modality: str,
    bundle: VisualizationDataBundle,
    output_root: Path,
    use_groups: Sequence[str],
    profiles: Sequence[str],
    genders: Sequence[str],
    patient_id: Optional[str],
    gaze_background: Optional[GazeBackgroundConfig],
    facial_visible: bool = True,
) -> List[Path]:
    """Dispatch one modality to the correct package-level builder."""
    if modality == "gaze":
        return build_gaze_outputs(
            bundle,
            output_root=output_root,
            group_names=use_groups,
            profiles=profiles,
            genders=genders,
            patient_id=patient_id,
            background=gaze_background,
        )
    if modality == "facial":
        return build_facial_outputs(
            bundle,
            output_root=output_root,
            group_names=use_groups,
            profiles=profiles,
            genders=genders,
            patient_id=patient_id,
            show_axes=facial_visible,
        )
    if modality == "voice":
        return build_voice_outputs(
            bundle,
            output_root=output_root,
            group_names=use_groups,
            profiles=profiles,
            genders=genders,
            patient_id=patient_id,
        )
    if modality == "head":
        return build_head_outputs(
            bundle,
            output_root=output_root,
            group_names=use_groups,
            profiles=profiles,
            genders=genders,
            patient_id=patient_id,
        )
    if modality == "mimicry":
        return build_mimicry_outputs(
            bundle,
            output_root=output_root,
            group_names=use_groups,
            profiles=profiles,
            genders=genders,
            patient_id=patient_id,
        )
    raise ValueError("Unsupported modality: {}".format(modality))


def _requested_tables_for_modality(modality: str, include_figures: bool) -> List[str]:
    """Resolve the tables needed for one modality build."""
    if modality == "gaze":
        return ["gaze_raw", "gaze_features"] if include_figures else ["gaze_features"]
    if modality == "facial":
        return ["facial_raw", "facial_features"] if include_figures else ["facial_features"]
    if modality == "voice":
        return ["voice_features"]
    if modality == "head":
        return ["head_features"]
    if modality == "mimicry":
        return ["mimicry_features"]
    raise ValueError("Unsupported modality: {}".format(modality))


def build_modality_outputs(
    modality: str,
    output_root: Path,
    dataset_names: Optional[List[str]] = None,
    group_names: Optional[Sequence[str]] = None,
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
    sources: Optional[VisualizationSources] = None,
    logger: Optional[logging.Logger] = None,
    group_column: str = "SITCondition.MULT",
    gaze_background: Optional[GazeBackgroundConfig] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
    facial_visible: bool = True,
) -> List[Path]:
    """Build all outputs for one modality using a shared visualization bundle."""
    include_figures = bool(profiles)
    bundle = load_visualization_bundle(
        dataset_names=dataset_names,
        sources=sources,
        logger=logger,
        group_column=group_column,
        requested_tables=_requested_tables_for_modality(modality, include_figures=include_figures),
        cache_config=cache_config,
    )
    use_groups = list(group_names) if group_names else get_available_groups(bundle.labels)
    return _dispatch_build(
        modality,
        bundle=bundle,
        output_root=output_root,
        use_groups=use_groups,
        profiles=profiles,
        genders=genders,
        patient_id=patient_id,
        gaze_background=gaze_background,
        facial_visible=facial_visible,
    )


def build_all_outputs(
    output_root: Path,
    dataset_names: Optional[List[str]] = None,
    group_names: Optional[Sequence[str]] = None,
    profiles: Sequence[str] = ("web", "pub"),
    genders: Sequence[str] = ("all",),
    patient_id: Optional[str] = None,
    sources: Optional[VisualizationSources] = None,
    logger: Optional[logging.Logger] = None,
    group_column: str = "SITCondition.MULT",
    gaze_background: Optional[GazeBackgroundConfig] = None,
    cache_config: Optional[VisualizationCacheConfig] = None,
    facial_visible: bool = True,
) -> List[Path]:
    """Build all modalities using one consistent set of settings."""
    include_figures = bool(profiles)
    bundle = load_visualization_bundle(
        dataset_names=dataset_names,
        sources=sources,
        logger=logger,
        group_column=group_column,
        requested_tables=list(ALL_TABLE_NAMES) if include_figures else list(FEATURE_TABLE_NAMES),
        cache_config=cache_config,
    )
    use_groups = list(group_names) if group_names else get_available_groups(bundle.labels)
    created = []
    for modality in ("gaze", "facial", "voice", "head", "mimicry"):
        created.extend(
            _dispatch_build(
                modality,
                bundle=bundle,
                output_root=output_root,
                use_groups=use_groups,
                profiles=profiles,
                genders=genders,
                patient_id=patient_id,
                gaze_background=gaze_background,
                facial_visible=facial_visible,
            )
        )
    return created
