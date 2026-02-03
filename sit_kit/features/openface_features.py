import pandas as pd
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
from collections import namedtuple

from mbp.utils.media_metadata import extract_video_metadata  # or ffprobe_json
from mbp.transformers.eye_gaze import EyeGazeFeatures, AversionExtractor
from mbp.transformers.head_pose import HeadPoseFeatures
from sit_kit.features.helpers import get_feature_artifacts
from sit_kit.features.context_keys import ContextKeys

EYE_GAZE_COLS = ["gaze_angle_x", "gaze_angle_y"]
HEAD_COLS = ["pose_Rx", "pose_Ry", "pose_Rz"]
AU_INTENSITY_COLS = [
    "AU01_r","AU02_r","AU04_r","AU05_r","AU06_r","AU07_r","AU09_r","AU10_r",
    "AU12_r","AU14_r","AU15_r","AU17_r","AU20_r","AU23_r","AU25_r","AU26_r","AU45_r"
]
AU_PRESENCE_COLS = [
    "AU01_c","AU02_c","AU04_c","AU05_c","AU06_c","AU07_c","AU09_c","AU10_c",
    "AU12_c","AU14_c","AU15_c","AU17_c","AU20_c","AU23_c","AU25_c","AU26_c",
    "AU28_c","AU45_c"
]
GENERAL_COLS = ["frame","timestamp","confidence","success"]

Geometry = namedtuple("Geometry", ["vfov", "hfov"])
GEOM = Geometry(vfov=0.28880, hfov=0.50545)

# -------------------- OpenFace Feature Loader and helper functions --------------------
def _get_ledger_entries(cfg):
    ledger_path = cfg.processed / "ledger.sqlite"
    df = get_feature_artifacts(ledger_path, cfg.name, "openface")
    if df.empty:
        raise ValueError(f"[{cfg.name}] no OpenFace entries found.")
    return df

def _load_and_fix_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    columns_needed = GENERAL_COLS + EYE_GAZE_COLS + HEAD_COLS + AU_INTENSITY_COLS + AU_PRESENCE_COLS
    df = df[columns_needed]
    if "timestamp" in df and df["timestamp"].nunique() > 1:  # todo fix timestamps if needed
        return df
    return df

class OpenFaceFeatureLoader:
    """Load OpenFace features from ledger and concatenate all CSVs."""
    def run(self, ctx):
        entries = _get_ledger_entries(ctx["dataset"])
        if entries.empty:
            return ctx

        # load and concatenate all CSVs (fix timestamps if needed)
        all_rows = []
        for _, r in tqdm(entries.iterrows(), total=len(entries), desc=f"{ctx["dataset"].name} | load"):
            df = _load_and_fix_csv(Path(r["artifact"]))
            df["id"] = r["id"]
            df["clip"] = r["clip"]
            all_rows.append(df)
        ctx[ContextKeys.OPENFACE_RAW] = pd.concat(all_rows, ignore_index=True)
        return ctx

# -------------------- OpenFace Feature Processor (calculating functionals) and helper functions --------------------
def _calculate_cumulative(df: pd.DataFrame, col: str) -> pd.DataFrame:
    cum_col = f"{col}s"
    df[cum_col] = df[col]
    clips = sorted(df["clip"].unique())
    for i, clip in enumerate(clips[1:], 1):
        prev_max = df[df["clip"] == clips[i-1]][cum_col].max()
        df.loc[df["clip"] == clip, cum_col] += prev_max
    return df

def _add_parts(df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    df["part"], df["speaker"] = None, None
    for clip, part_list in parts.items():
        for p in part_list:
            mask = df["clip"] == clip
            if "timestamp" in df.columns:
                if p.start is not None:
                    mask &= df["timestamp"] >= p.start
                if p.end is not None:
                    mask &= df["timestamp"] < p.end
            df.loc[mask, ["part","speaker"]] = (p.name, p.speaker)
    return df

def _prepare_for_functionals(pid_df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    pid_df.loc[pid_df["timestamp"] == 0, "timestamp"] = 0.001
    pid_df = _calculate_cumulative(pid_df, "frame")
    pid_df = _calculate_cumulative(pid_df, "timestamp")
    pid_df = _add_parts(pid_df, parts)
    pid_df = pid_df.drop(columns=GENERAL_COLS + ["successful"])
    return pid_df

def _action_unit_stats(df):
    out = {}
    for c in AU_PRESENCE_COLS:
        if c in df: out[f"{c}_mean"] = df[c].mean()
    for c in AU_INTENSITY_COLS:
        if c in df:
            out[f"{c}_mean"] = df[c].mean()
            out[f"{c}_var"] = df[c].var()
            out[f"{c}_median"] = df[c].median()
    return out

def _compute_functionals(df: pd.DataFrame) -> dict:
    item = _action_unit_stats(df)
    if set(EYE_GAZE_COLS).issubset(df.columns):
        eg = EyeGazeFeatures().fit_transform(df[EYE_GAZE_COLS + ["timestamps"]])
        item.update(eg)
    if set(HEAD_COLS).issubset(df.columns):
        hp = HeadPoseFeatures().fit_transform(df[HEAD_COLS + ["timestamps","frames"]])
        item.update(hp)
    av = AversionExtractor(geometry=GEOM).fit_transform(df[EYE_GAZE_COLS + ["timestamps"]])
    item.update({  # todo fix it in mbp lib
        "gaze_mean_view_distance_from_center": av["gaze_distance_from_center"].mean(),
        "gaze_std_view_distance_from_center": av["gaze_distance_from_center"].std(),
        "gaze_skew_view_distance_from_center": av["gaze_distance_from_center"].skew(),
        "gaze_kurtosis_view_distance_from_center": av["gaze_distance_from_center"].kurtosis(),
        "gaze_var_view_distance_from_center": av["gaze_distance_from_center"].var(),
        "gaze_min_view_distance_from_center": av["gaze_distance_from_center"].min(),
        "gaze_max_view_distance_from_center": av["gaze_distance_from_center"].max(),
        "gaze_mean_view_looks_at_display": av["gaze_looks_at_display"].mean(),
        "gaze_off_screen_fixations_sum": av["gaze_off_screen_fixations"].sum(),
    })
    return item

class OpenFaceFunctionals:
    """Compute OpenFace functionals."""
    def run(self, ctx):
        df = ctx[ContextKeys.OPENFACE_RAW]
        feats = []
        for pid in tqdm(df["id"].unique(), desc="Processing IDs"):
            pid_df = df[df["id"] == pid]
            pid_df["successful"] = pid_df.T.apply(lambda x: x['confidence'] >= 0.75 and x['success'])
            indices_to_exclude = pid_df[pid_df["successful"] != 1].index
            if len(indices_to_exclude) < len(pid_df) / 10:  # todo threshold should be configurable
                pid_df = _prepare_for_functionals(pid_df, ctx["dataset"].parts)
                for (part, speaker), subset in pid_df.groupby(["part", "speaker"]):
                    item = {"id": pid, "part": part, "speaker": speaker}
                    item.update(_compute_functionals(subset))
                    feats.append(item)
            else:
                ctx["logger"].warning(f"Unsuccessfully extracted frame count exceeds the threshold. Excluding participant with {pid=}")

        ctx[ContextKeys.OPENFACE_FEATURES] = pd.DataFrame(feats)
        ctx["logger"].info(f"[{ctx['dataset'].name}] computed features for {len(feats)} (id,part,speaker).")
        return ctx

