from collections import namedtuple
from typing import Iterable, Optional

import pandas as pd


EYE_GAZE_COLUMNS = ["gaze_angle_x", "gaze_angle_y"]
HEAD_POSE_COLUMNS = ["pose_Rx", "pose_Ry", "pose_Rz"]
GazeGeometry = namedtuple("GazeGeometry", ["vfov", "hfov"])
DEFAULT_GAZE_GEOMETRY = GazeGeometry(vfov=0.28880, hfov=0.50545)


def ensure_frame_timestamp(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Ensure a signal table contains numeric frame and timestamp columns."""
    out = df.copy().reset_index(drop=True)
    if "frame" not in out.columns:
        out["frame"] = range(len(out))
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
    if "timestamp" not in out.columns:
        out["timestamp"] = out.index.to_series() / float(fps)
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    return out


def calculate_cumulative(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Convert per-clip frame or timestamp columns into cumulative coordinates."""
    if column not in df.columns:
        return df

    out = df.copy()
    cumulative_column = f"{column}s"
    out[cumulative_column] = pd.to_numeric(out[column], errors="coerce")
    if "clip" not in out.columns:
        return out

    out["clip"] = out["clip"].astype(str)
    clips = sorted(
        out["clip"].unique().tolist(),
        key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)),
    )
    for index, clip in enumerate(clips[1:], 1):
        previous_clip = clips[index - 1]
        previous_max = out.loc[out["clip"] == previous_clip, cumulative_column].max()
        previous_max = float(previous_max) if pd.notna(previous_max) else 0.0
        out.loc[out["clip"] == clip, cumulative_column] = (
            out.loc[out["clip"] == clip, cumulative_column] + previous_max
        )
    return out


def add_parts(
    df: pd.DataFrame,
    parts: dict,
    timestamp_column: str = "timestamp",
    fill_missing: bool = False,
) -> pd.DataFrame:
    """Attach SIT part and speaker labels to a signal table using clip timing."""
    out = df.copy()
    out["part"] = None
    out["speaker"] = None

    if "clip" not in out.columns:
        if fill_missing:
            out["part"] = "all"
            out["speaker"] = "participant"
        return out

    out["clip"] = out["clip"].astype(str)
    timestamps = None
    if timestamp_column in out.columns:
        timestamps = pd.to_numeric(out[timestamp_column], errors="coerce")

    for clip, part_list in parts.items():
        base_mask = out["clip"] == str(clip)
        for part in part_list:
            mask = base_mask.copy()
            if timestamps is not None:
                if part.start is not None:
                    mask &= timestamps >= part.start
                if part.end is not None:
                    mask &= timestamps < part.end
            out.loc[mask, ["part", "speaker"]] = part.name, part.speaker

    if fill_missing:
        missing = out["part"].isna()
        out.loc[missing, "part"] = "all"
        out.loc[missing, "speaker"] = "participant"
    return out


def prepare_for_functionals(
    df: pd.DataFrame,
    parts: dict,
    drop_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Prepare a raw signal table for per-part functional feature extraction."""
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
        out.loc[out["timestamp"] == 0, "timestamp"] = 0.001
    out = calculate_cumulative(out, "frame")
    out = calculate_cumulative(out, "timestamp")
    out = add_parts(out, parts)
    if drop_columns:
        out = out.drop(columns=list(drop_columns), errors="ignore")
    return out


def compute_gaze_functionals(
    df: pd.DataFrame,
    geometry_setup: GazeGeometry = DEFAULT_GAZE_GEOMETRY,
) -> dict:
    """Compute gaze functionals from a table with cumulative timestamps."""
    from mbp.transformers.eye_gaze import EyeGazeFeatures

    required = set(EYE_GAZE_COLUMNS + ["timestamps"])
    if not required.issubset(df.columns):
        return {}
    values = EyeGazeFeatures(geometry_setup=geometry_setup).fit_transform(
        df[EYE_GAZE_COLUMNS + ["timestamps"]]
    )
    return {key: float(value) for key, value in values.items()}


def compute_head_functionals(df: pd.DataFrame) -> dict:
    """Compute head-pose functionals from a table with cumulative frame and time."""
    from mbp.transformers.head_pose import HeadPoseFeatures

    required = set(HEAD_POSE_COLUMNS + ["timestamps", "frames"])
    if not required.issubset(df.columns):
        return {}
    values = HeadPoseFeatures().fit_transform(df[HEAD_POSE_COLUMNS + ["timestamps", "frames"]])
    return {key: float(value) for key, value in values.items()}
