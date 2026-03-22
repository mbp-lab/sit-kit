from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


DEFAULT_TARGET_LABELS: tuple[str, ...] = ("ASD", "ADHD", "MDD", "SAD")
DEFAULT_OTHER_LABEL = "OTHER"
DEFAULT_ID_COLUMN = "id"
DEFAULT_DATASET_COLUMN = "__dataset__"
DEFAULT_MULTICLASS_TARGET_COLUMN = "multiclass_target"
DEFAULT_MULTICLASS_CLASSES: tuple[str, ...] = ("ASD", "ADHD", "MDD", "SAD", "CON")
DEFAULT_MULTILABEL_TRAINING_REGIMES: tuple[str, ...] = ("full", "clear")
DEFAULT_MODALITIES: tuple[str, ...] = ("facial", "gaze", "head", "audio", "mimicry")
DEFAULT_MODALITY_PREFIXES: dict[str, tuple[str, ...]] = {
    "facial": ("facial_",),
    "gaze": ("gaze_",),
    "head": ("head_",),
    "audio": ("audio_",),
    "mimicry": ("mimicry_",),
}

DEFAULT_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "ASD": ("ASD", "SITCondition.ASD"),
    "ADHD": ("ADHD", "SITCondition.ADHD"),
    "MDD": ("MDD", "SITCondition.MDD"),
    "SAD": ("SAD", "SITCondition.SAD"),
}
DEFAULT_OTHER_ALIASES: tuple[str, ...] = ("OTHER", "SITCondition.OTHER")

LABEL_LIKE_COLUMNS = {
    "group",
    "GROUP",
    "MULT",
    "SITCondition.MULT",
    "SITCondition.HG",
    "HG",
}
HELPER_COLUMNS = (
    "n_target_labels",
    "is_clean_control",
    "is_clear_case",
    "is_comorbid_case",
    "is_other_present",
)


@dataclass(frozen=True)
class ClassificationTable:
    """Validated participant-level classification data plus feature selection."""

    data: pd.DataFrame
    feature_cols: tuple[str, ...]
    target_labels: tuple[str, ...]
    other_label: str
    id_col: str = DEFAULT_ID_COLUMN
    dataset_col: str = DEFAULT_DATASET_COLUMN

    @property
    def X(self) -> pd.DataFrame:
        """Return the feature matrix used for model fitting."""
        return self.data.loc[:, list(self.feature_cols)]

    @property
    def y_multilabel(self) -> pd.DataFrame:
        """Return the canonical multilabel target matrix."""
        return self.data.loc[:, list(self.target_labels)]


def load_classification_table_from_cfgs(
    cfgs: Sequence,
    *,
    version_tag: str,
    target_aliases: Mapping[str, Sequence[str]] = DEFAULT_TARGET_ALIASES,
    other_aliases: Sequence[str] = DEFAULT_OTHER_ALIASES,
    feature_cols: Optional[Sequence[str]] = None,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    extra_feature_exclude_cols: Optional[Sequence[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> ClassificationTable:
    """
    Load and validate participant-level classification tables from active datasets.

    Each dataset config is expected to expose `cfg.processed` and `cfg.name`, and the
    feature table is read from:

        cfg.processed / f"classification_features_{version_tag}.csv"
    """

    frames: list[pd.DataFrame] = []
    for cfg in cfgs:
        path = cfg.processed / f"classification_features_{version_tag}.csv"
        if not path.exists():
            if logger:
                logger.warning("Skipping missing classification features: %s", path)
            continue
        frame = pd.read_csv(path)
        if dataset_col not in frame.columns:
            frame[dataset_col] = getattr(cfg, "name", "unknown")
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(
            f"No classification feature tables found for version_tag='{version_tag}'."
        )

    data = pd.concat(frames, ignore_index=True)
    data = normalize_target_columns(
        data,
        target_aliases=target_aliases,
        other_aliases=other_aliases,
    )
    data = validate_classification_table(
        data,
        target_labels=tuple(target_aliases.keys()),
        other_label=DEFAULT_OTHER_LABEL,
        id_col=id_col,
    )
    data = add_case_type_columns(
        data,
        target_labels=tuple(target_aliases.keys()),
        other_label=DEFAULT_OTHER_LABEL,
    )

    inferred_feature_cols = infer_feature_columns(
        data,
        target_labels=tuple(target_aliases.keys()),
        other_label=DEFAULT_OTHER_LABEL,
        id_col=id_col,
        dataset_col=dataset_col,
        feature_cols=feature_cols,
        extra_feature_exclude_cols=extra_feature_exclude_cols,
        logger=logger,
    )

    return ClassificationTable(
        data=data,
        feature_cols=tuple(inferred_feature_cols),
        target_labels=tuple(target_aliases.keys()),
        other_label=DEFAULT_OTHER_LABEL,
        id_col=id_col,
        dataset_col=dataset_col,
    )


def normalize_target_columns(
    frame: pd.DataFrame,
    *,
    target_aliases: Mapping[str, Sequence[str]] = DEFAULT_TARGET_ALIASES,
    other_aliases: Sequence[str] = DEFAULT_OTHER_ALIASES,
) -> pd.DataFrame:
    """Resolve source target aliases and normalize them into canonical short names."""

    out = frame.copy()
    resolved = {
        **{label: _resolve_and_canonicalize_column(out, label, aliases) for label, aliases in target_aliases.items()},
        DEFAULT_OTHER_LABEL: _resolve_and_canonicalize_column(
            out,
            DEFAULT_OTHER_LABEL,
            other_aliases,
        ),
    }
    for canonical_name, source_name in resolved.items():
        if source_name != canonical_name:
            out = out.rename(columns={source_name: canonical_name})
    return out


def validate_classification_table(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
) -> pd.DataFrame:
    """Validate target columns and participant identifiers."""

    required_columns = [id_col, *target_labels, other_label]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = frame.copy()
    out[id_col] = out[id_col].astype(str).str.strip()
    if out[id_col].eq("").any():
        raise ValueError("Participant IDs must not be empty.")
    if out[id_col].duplicated().any():
        dup_ids = out.loc[out[id_col].duplicated(keep=False), id_col].tolist()
        raise ValueError(f"Participant IDs must be unique. Duplicates: {dup_ids[:10]}")

    for label in [*target_labels, other_label]:
        out[label] = _coerce_binary_series(out[label], label)

    return out.reset_index(drop=True)


def infer_feature_columns(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    feature_cols: Optional[Sequence[str]] = None,
    extra_feature_exclude_cols: Optional[Sequence[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> list[str]:
    """Infer or validate the feature columns used for classification."""

    excluded = build_feature_exclusion_set(
        frame,
        target_labels=target_labels,
        other_label=other_label,
        id_col=id_col,
        dataset_col=dataset_col,
        extra_feature_exclude_cols=extra_feature_exclude_cols,
    )

    if feature_cols is not None:
        feature_list = [column for column in feature_cols]
        missing = [column for column in feature_list if column not in frame.columns]
        if missing:
            raise ValueError(f"Requested feature columns are missing: {missing}")
        leaks = [column for column in feature_list if column in excluded]
        if leaks:
            raise ValueError(
                f"Feature columns include target or metadata leakage columns: {leaks}"
            )
        non_numeric = [column for column in feature_list if not _is_numeric_like(frame[column])]
        if non_numeric:
            raise ValueError(f"Feature columns must be numeric or boolean. Got: {non_numeric}")
        return feature_list

    feature_list: list[str] = []
    ignored_non_numeric: list[str] = []
    for column in frame.columns:
        if column in excluded:
            continue
        if _is_numeric_like(frame[column]):
            feature_list.append(column)
        else:
            ignored_non_numeric.append(column)

    if logger and ignored_non_numeric:
        logger.info("Ignoring non-numeric non-feature columns: %s", ignored_non_numeric)

    if not feature_list:
        raise ValueError("No usable feature columns remain after excluding target/metadata columns.")
    return feature_list


def build_feature_exclusion_set(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    extra_feature_exclude_cols: Optional[Sequence[str]] = None,
) -> set[str]:
    """Return the columns that must never leak into the feature matrix."""

    excluded = {
        id_col,
        dataset_col,
        *target_labels,
        other_label,
        *HELPER_COLUMNS,
        *LABEL_LIKE_COLUMNS,
    }
    excluded.update(column for column in frame.columns if str(column).startswith("SITCondition."))
    if extra_feature_exclude_cols:
        excluded.update(extra_feature_exclude_cols)
    return excluded


def add_case_type_columns(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
) -> pd.DataFrame:
    """Add clinically useful helper columns used for subgrouping and clean subsets."""

    out = frame.copy()
    out["n_target_labels"] = out.loc[:, list(target_labels)].sum(axis=1).astype(int)
    out["is_clean_control"] = (
        (out["n_target_labels"] == 0) & (out[other_label] == 0)
    )
    out["is_clear_case"] = (
        (out["n_target_labels"] == 1) & (out[other_label] == 0)
    )
    out["is_comorbid_case"] = out["n_target_labels"] >= 2
    out["is_other_present"] = out[other_label] == 1
    return out


def filter_multilabel_training_frame(
    frame: pd.DataFrame,
    *,
    training_regime: str = "full",
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
) -> pd.DataFrame:
    """Filter one training fold according to the requested multilabel regime."""

    normalized_regime = str(training_regime).strip().lower()
    if normalized_regime not in DEFAULT_MULTILABEL_TRAINING_REGIMES:
        raise ValueError(
            "training_regime must be one of: "
            f"{', '.join(DEFAULT_MULTILABEL_TRAINING_REGIMES)}"
        )

    working = add_case_type_columns(
        frame,
        target_labels=target_labels,
        other_label=other_label,
    )
    if normalized_regime == "full":
        return working.reset_index(drop=True)

    mask = working["is_clean_control"] | working["is_clear_case"]
    return working.loc[mask].reset_index(drop=True)


def build_clean_multiclass_subset(
    frame: pd.DataFrame,
    *,
    target_labels: Sequence[str] = DEFAULT_TARGET_LABELS,
    other_label: str = DEFAULT_OTHER_LABEL,
    multiclass_target_col: str = DEFAULT_MULTICLASS_TARGET_COLUMN,
    control_label: str = "CON",
) -> pd.DataFrame:
    """Filter to single-diagnosis cases plus clean controls and build one target column."""

    working = add_case_type_columns(
        frame,
        target_labels=target_labels,
        other_label=other_label,
    )

    selection_mask = working["is_clean_control"]
    label_masks: dict[str, pd.Series] = {}
    for label in target_labels:
        other_targets = [target for target in target_labels if target != label]
        label_mask = (
            (working[label] == 1)
            & (working[other_targets].sum(axis=1) == 0)
            & (working[other_label] == 0)
        )
        label_masks[label] = label_mask
        selection_mask |= label_mask

    subset = working.loc[selection_mask].copy()
    subset[multiclass_target_col] = pd.Series(pd.NA, index=subset.index, dtype="string")

    subset.loc[subset["is_clean_control"], multiclass_target_col] = control_label
    for label, label_mask in label_masks.items():
        subset.loc[label_mask.loc[subset.index], multiclass_target_col] = label

    if subset[multiclass_target_col].isna().any():
        raise ValueError("Clean multiclass subset contains rows with an undefined target label.")

    return subset.reset_index(drop=True)


def metadata_columns_for_outputs(
    frame: pd.DataFrame,
    *,
    id_col: str = DEFAULT_ID_COLUMN,
    dataset_col: str = DEFAULT_DATASET_COLUMN,
    other_label: str = DEFAULT_OTHER_LABEL,
    extra_columns: Optional[Sequence[str]] = None,
) -> list[str]:
    """Return a stable list of metadata columns to keep in output CSVs."""

    columns = [id_col]
    for candidate in [dataset_col, other_label, *HELPER_COLUMNS]:
        if candidate in frame.columns and candidate not in columns:
            columns.append(candidate)
    if extra_columns:
        for candidate in extra_columns:
            if candidate in frame.columns and candidate not in columns:
                columns.append(candidate)
    return columns


def group_feature_columns_by_modality(
    feature_cols: Sequence[str],
    *,
    modality_prefixes: Mapping[str, Sequence[str]] = DEFAULT_MODALITY_PREFIXES,
) -> dict[str, list[str]]:
    """Group feature columns by modality prefix."""

    groups = {modality: [] for modality in modality_prefixes}
    unmatched: list[str] = []
    for column in feature_cols:
        matched = False
        for modality, prefixes in modality_prefixes.items():
            if any(str(column).startswith(prefix) for prefix in prefixes):
                groups[modality].append(str(column))
                matched = True
                break
        if not matched:
            unmatched.append(str(column))
    groups["unmatched"] = unmatched
    return groups


def select_feature_columns_for_ablation(
    feature_cols: Sequence[str],
    *,
    ablation_name: str,
    modality_prefixes: Mapping[str, Sequence[str]] = DEFAULT_MODALITY_PREFIXES,
) -> list[str]:
    """Select feature columns for one named ablation setting."""

    normalized_name = str(ablation_name).strip().lower()
    groups = group_feature_columns_by_modality(
        feature_cols,
        modality_prefixes=modality_prefixes,
    )
    all_features = [str(column) for column in feature_cols]

    if normalized_name == "all_features":
        return all_features
    if normalized_name == "no_mimicry":
        return [column for column in all_features if column not in groups["mimicry"]]
    if normalized_name == "no_audio":
        return [column for column in all_features if column not in groups["audio"]]
    if normalized_name == "no_gaze":
        return [column for column in all_features if column not in groups["gaze"]]
    if normalized_name == "no_facial":
        return [column for column in all_features if column not in groups["facial"]]
    if normalized_name == "no_head":
        return [column for column in all_features if column not in groups["head"]]
    if normalized_name == "facial_gaze_only":
        return [*groups["facial"], *groups["gaze"]]
    if normalized_name == "audio_only":
        return [*groups["audio"]]
    if normalized_name == "mimicry_only":
        return [*groups["mimicry"]]
    if normalized_name == "non_mimicry_all":
        return [
            *groups["facial"],
            *groups["gaze"],
            *groups["head"],
            *groups["audio"],
            *groups["unmatched"],
        ]

    raise ValueError(
        "Unsupported ablation_name. "
        "Expected one of: all_features, no_mimicry, no_audio, no_gaze, "
        "no_facial, no_head, facial_gaze_only, audio_only, mimicry_only, non_mimicry_all"
    )


def _resolve_and_canonicalize_column(
    frame: pd.DataFrame,
    canonical_name: str,
    aliases: Sequence[str],
) -> str:
    present = [alias for alias in aliases if alias in frame.columns]
    if not present:
        raise ValueError(
            f"Could not resolve '{canonical_name}'. Expected one of: {list(aliases)}"
        )

    preferred = canonical_name if canonical_name in present else present[0]
    for alias in present:
        if alias == preferred:
            continue
        if not frame[alias].equals(frame[preferred]):
            raise ValueError(
                f"Conflicting values found for '{canonical_name}' across columns "
                f"{present}. Please keep only one source column."
            )
        frame.drop(columns=[alias], inplace=True)
    return preferred


def _coerce_binary_series(series: pd.Series, column_name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        missing_idx = numeric[numeric.isna()].index[:10].tolist()
        raise ValueError(
            f"Column '{column_name}' contains missing or non-numeric values at rows {missing_idx}."
        )

    invalid_values = sorted(set(numeric.astype(int).unique().tolist()) - {0, 1})
    if invalid_values:
        raise ValueError(
            f"Column '{column_name}' must be binary (0/1). Found values: {invalid_values}"
        )
    return numeric.astype(int)


def _is_numeric_like(series: pd.Series) -> bool:
    return bool(is_numeric_dtype(series) or is_bool_dtype(series))
