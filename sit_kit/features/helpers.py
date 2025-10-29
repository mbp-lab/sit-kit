import pandas as pd
import sqlite3
import numpy as np


def get_feature_artifacts(ledger_path, dataset_name, tool_name, stage="extract", status="done"):
    """Query ledger for all extracted artifacts for a given dataset/tool."""
    con = sqlite3.connect(ledger_path)
    query = """
        SELECT id, clip, artifact
        FROM tasks
        WHERE dataset=? AND tool=? AND stage=? AND status=?
    """
    df = pd.read_sql_query(query, con, params=[dataset_name, tool_name, stage, status])
    con.close()
    return df


def compute_functionals(df: pd.DataFrame) -> dict:
    """Simple statistical functionals for AU, gaze, pose, etc."""
    feats = {}
    au_intensity_cols = [c for c in df.columns if "_r" in c]
    gaze_cols = [c for c in df.columns if "gaze_angle" in c]
    pose_cols = [c for c in df.columns if "pose_R" in c]

    for col in au_intensity_cols + gaze_cols + pose_cols:
        feats[f"{col}_mean"] = df[col].mean(skipna=True)
        feats[f"{col}_std"] = df[col].std(skipna=True)
        feats[f"{col}_median"] = df[col].median(skipna=True)
    return feats


def add_part_information(df: pd.DataFrame, dataset_cfg) -> pd.DataFrame:
    """Annotate DataFrame with part/speaker information from dataset_cfg.parts."""
    df = df.copy()
    df["part"] = None
    df["speaker"] = None
    for clip, part_list in dataset_cfg.parts.items():
        for part in part_list:
            mask = df["clip"].astype(str) == str(clip)
            if "timestamp" in df.columns:
                if part.start is not None:
                    mask &= df["timestamp"] >= part.start
                if part.end is not None:
                    mask &= df["timestamp"] < part.end
            df.loc[mask, ["part", "speaker"]] = (part.name, part.speaker)
    return df
