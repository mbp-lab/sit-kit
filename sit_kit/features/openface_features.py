import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from collections import namedtuple

from mbp.transformers.eye_gaze import EyeGazeFeatures
from mbp.transformers.head_pose import HeadPoseFeatures
from sit_kit.feature_engineering import MimicryExtractor
from sit_kit.features.helpers import get_feature_artifacts
from sit_kit.features.context_keys import ContextKeys

EYE_GAZE_COLS = ["gaze_angle_x", "gaze_angle_y"]
HEAD_COLS = ["pose_Rx", "pose_Ry", "pose_Rz"]
AU_INTENSITY_COLS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r", "AU10_r",
    "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
]
AU_PRESENCE_COLS = [
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c", "AU09_c", "AU10_c",
    "AU12_c", "AU14_c", "AU15_c", "AU17_c", "AU20_c", "AU23_c", "AU25_c", "AU26_c",
    "AU28_c", "AU45_c",
]
GENERAL_COLS = ["frame", "timestamp", "confidence", "success"]

Geometry = namedtuple("Geometry", ["vfov", "hfov"])
GEOM = Geometry(vfov=0.28880, hfov=0.50545)
MIMICRY_PARTNER_DF = (
    Path(__file__).resolve().parents[2]
    / "experiments/playground/features/openface_features/v_1.csv"  # todo move to datasetconfig for each dataset
)


def _get_ledger_entries(cfg):
    ledger_path = cfg.processed / "ledger.sqlite"
    df = get_feature_artifacts(ledger_path, cfg.name, "openface")
    if df.empty:
        raise ValueError(f"[{cfg.name}] no OpenFace entries found.")
    return df


def _load_and_fix_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    wanted = GENERAL_COLS + EYE_GAZE_COLS + HEAD_COLS + AU_INTENSITY_COLS + AU_PRESENCE_COLS
    keep = [c for c in wanted if c in df.columns]
    return df[keep].copy()


def _calculate_cumulative(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        return df
    out = df.copy()
    cum_col = f"{col}s"
    out[cum_col] = pd.to_numeric(out[col], errors="coerce")
    out["clip"] = out["clip"].astype(str)
    clips = sorted(out["clip"].unique().tolist(), key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)))
    for i, clip in enumerate(clips[1:], 1):
        prev_clip = clips[i - 1]
        prev_max = out.loc[out["clip"] == prev_clip, cum_col].max()
        prev_max = float(prev_max) if pd.notna(prev_max) else 0.0
        out.loc[out["clip"] == clip, cum_col] = out.loc[out["clip"] == clip, cum_col] + prev_max
    return out


def _add_parts(df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    out = df.copy()
    out["part"] = None
    out["speaker"] = None
    out["clip"] = out["clip"].astype(str)
    ts = pd.to_numeric(out["timestamp"], errors="coerce") if "timestamp" in out.columns else pd.Series([None] * len(out))

    for clip, part_list in parts.items():
        clip_str = str(clip)
        for p in part_list:
            mask = out["clip"] == clip_str
            if "timestamp" in out.columns:
                if p.start is not None:
                    mask &= ts >= p.start
                if p.end is not None:
                    mask &= ts < p.end
            out.loc[mask, ["part", "speaker"]] = p.name, p.speaker

    # fallback if part windows did not match
    missing = out["part"].isna()
    out.loc[missing, "part"] = "all"
    out.loc[missing, "speaker"] = "participant"
    return out


def _prepare_for_functionals(pid_df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    out = pid_df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
        out.loc[out["timestamp"] == 0, "timestamp"] = 0.001
    out = _calculate_cumulative(out, "frame")
    out = _calculate_cumulative(out, "timestamp")
    out = _add_parts(out, parts)
    out = out.drop(columns=GENERAL_COLS + ["successful"], errors="ignore")
    return out


def _action_unit_stats(df: pd.DataFrame) -> dict:
    out = {}
    for c in AU_PRESENCE_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").fillna(0)
            out[f"{c}_mean"] = float(s.mean())
            out[f"{c}_onsets"] = int((s.diff() == 1).sum())
    for c in AU_INTENSITY_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            out[f"{c}_mean"] = float(s.mean())
            out[f"{c}_std"] = float(s.std())
            out[f"{c}_median"] = float(s.median())
    return out


def _compute_gaze_functionals(df: pd.DataFrame) -> dict:
    if not set(EYE_GAZE_COLS + ["timestamps"]).issubset(df.columns):
        return {}
    eg = EyeGazeFeatures(geometry_setup=GEOM).fit_transform(df[EYE_GAZE_COLS + ["timestamps"]])
    return {k: float(v) for k, v in eg.items()}


def _compute_head_functionals(df: pd.DataFrame) -> dict:
    if not set(HEAD_COLS + ["timestamps", "frames"]).issubset(df.columns):
        return {}
    hp = HeadPoseFeatures().fit_transform(df[HEAD_COLS + ["timestamps", "frames"]])
    return {k: float(v) for k, v in hp.items()}


def _to_mimicry_input(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["timestamps"] + [c for c in AU_INTENSITY_COLS if c in df.columns]
    return df[cols].copy()


def _compute_mimicry_functionals(
    participant_df: pd.DataFrame,
    partner_df: pd.DataFrame,
    mimicry_extractor: MimicryExtractor,
) -> dict:
    if partner_df.empty:
        return {}
    p_in = _to_mimicry_input(participant_df)
    i_in = _to_mimicry_input(partner_df)
    if p_in.empty or i_in.empty:
        return {}
    row = mimicry_extractor.compute_df(p_in, i_in).iloc[0]
    return row.to_dict()


def _load_partner_mimicry_df(parts: dict) -> pd.DataFrame:
    if not MIMICRY_PARTNER_DF.exists():
        raise FileNotFoundError(
            f"Expected mimicry partner file at {MIMICRY_PARTNER_DF}, but it does not exist."
        )

    partner_df = _load_and_fix_csv(MIMICRY_PARTNER_DF)
    partner_df = partner_df.copy()
    if "clip" not in partner_df.columns:
        if not parts:
            raise ValueError("DatasetConfig.parts is empty. Cannot align mimicry partner parts.")
        partner_df["clip"] = str(next(iter(parts.keys())))
    else:
        partner_df["clip"] = partner_df["clip"].astype(str)

    if {"confidence", "success"}.issubset(partner_df.columns):
        partner_df["successful"] = (
            pd.to_numeric(partner_df["confidence"], errors="coerce").ge(0.75)
            & partner_df["success"].astype(bool)
        )
    return _prepare_for_functionals(partner_df, parts)


def _merge_signal_feature_frames(frames: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    nonempty = [(name, df.copy()) for name, df in frames if isinstance(df, pd.DataFrame) and not df.empty]
    if not nonempty:
        return pd.DataFrame(columns=["id", "part", "speaker"])

    merged = nonempty[0][1]
    for name, df in nonempty[1:]:
        overlap = (set(merged.columns) & set(df.columns)) - {"id", "part", "speaker"}
        if overlap:
            df = df.rename(columns={c: f"{name}_{c}" for c in overlap})
        merged = pd.merge(merged, df, on=["id", "part", "speaker"], how="outer")
    return merged


def _merge_raw_signal_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    usable = [df.copy() for df in frames if isinstance(df, pd.DataFrame) and not df.empty]
    if not usable:
        return pd.DataFrame()

    merged = usable[0]
    for df in usable[1:]:
        key_pref = ["id", "clip", "frame", "timestamp"]
        keys = [k for k in key_pref if k in merged.columns and k in df.columns]
        if not keys:
            keys = [k for k in ("id", "clip") if k in merged.columns and k in df.columns]
        if not keys:
            continue

        overlap = (set(merged.columns) & set(df.columns)) - set(keys)
        if overlap:
            df = df.drop(columns=list(overlap))
        merged = pd.merge(merged, df, on=keys, how="outer")
    return merged


class OpenFaceFeatureLoader:
    """Load OpenFace frame-level data and publish signal-level raw tables."""

    def __init__(self, load_au: bool = True, load_gaze: bool = True, load_head: bool = True):
        self.load_au = load_au
        self.load_gaze = load_gaze
        self.load_head = load_head

    def run(self, ctx):
        entries = _get_ledger_entries(ctx["dataset"])
        if entries.empty:
            return ctx

        all_rows = []
        for _, row in tqdm(entries.iterrows(), total=len(entries), desc=f"{ctx['dataset'].name} | load"):
            if row["id"] in ctx["dataset"].blacklist:
                if ctx.get("logger"):
                    ctx["logger"].info(f"[{ctx['dataset'].name}] Skipping {row['id']} because it is in the blacklist.")
                continue
            df = _load_and_fix_csv(Path(row["artifact"]))
            df["id"] = row["id"]
            df["clip"] = str(row["clip"])
            all_rows.append(df)

        if not all_rows:
            if self.load_au:
                ctx[ContextKeys.AU_RAW] = pd.DataFrame()
            if self.load_gaze:
                ctx[ContextKeys.GAZE_RAW] = pd.DataFrame()
            if self.load_head:
                ctx[ContextKeys.HEAD_RAW] = pd.DataFrame()
            return ctx

        raw = pd.concat(all_rows, ignore_index=True)

        au_cols = [c for c in AU_INTENSITY_COLS + AU_PRESENCE_COLS if c in raw.columns]
        gaze_cols = [c for c in EYE_GAZE_COLS if c in raw.columns]
        head_cols = [c for c in HEAD_COLS if c in raw.columns]
        common_cols = [c for c in ("id", "clip", "frame", "timestamp", "confidence", "success") if c in raw.columns]

        if self.load_au:
            ctx[ContextKeys.AU_RAW] = raw[common_cols + au_cols].copy()
        if self.load_gaze:
            ctx[ContextKeys.GAZE_RAW] = raw[common_cols + gaze_cols].copy()
        if self.load_head:
            ctx[ContextKeys.HEAD_RAW] = raw[common_cols + head_cols].copy()
        return ctx


class OpenFaceFunctionals:
    """Compute signal-level feature tables from OpenFace raw data."""

    def __init__(
        self,
        compute_au: bool = True,
        compute_gaze: bool = True,
        compute_head: bool = True,
        compute_mimicry: bool = True,
    ):
        self.compute_au = compute_au
        self.compute_gaze = compute_gaze
        self.compute_head = compute_head
        self.compute_mimicry = compute_mimicry

    def run(self, ctx):
        logger = ctx.get("logger")
        raw_sources = []
        if self.compute_au or self.compute_mimicry:
            raw_sources.append(ctx.get(ContextKeys.AU_RAW, pd.DataFrame()))
        if self.compute_gaze:
            raw_sources.append(ctx.get(ContextKeys.GAZE_RAW, pd.DataFrame()))
        if self.compute_head:
            raw_sources.append(ctx.get(ContextKeys.HEAD_RAW, pd.DataFrame()))
        raw = _merge_raw_signal_frames(raw_sources)
        if raw is None or raw.empty:
            if logger:
                logger.warning("[%s] signal raws empty, no OpenFace signal functionals computed", ctx["dataset"].name)
            if self.compute_au:
                ctx[ContextKeys.AU_FEATURES] = pd.DataFrame()
            if self.compute_gaze:
                ctx[ContextKeys.GAZE_FEATURES] = pd.DataFrame()
            if self.compute_head:
                ctx[ContextKeys.HEAD_FEATURES] = pd.DataFrame()
            if self.compute_mimicry:
                ctx[ContextKeys.MIMICRY_FEATURES] = pd.DataFrame()
            return ctx

        mimicry_partner_df = pd.DataFrame()
        mimicry_extractor = MimicryExtractor()
        compute_mimicry = self.compute_mimicry
        if compute_mimicry:
            try:
                mimicry_partner_df = _load_partner_mimicry_df(ctx["dataset"].parts)
            except Exception as e:
                if logger:
                    logger.warning("[%s] mimicry partner data unavailable; skip mimicry (%s)", ctx["dataset"].name, e)
                compute_mimicry = False

        au_rows, gaze_rows, head_rows, mimicry_rows = [], [], [], []
        for pid in tqdm(raw["id"].astype(str).unique().tolist(), desc="Processing IDs"):
            pid_df = raw[raw["id"].astype(str) == pid].copy()
            if {"confidence", "success"}.issubset(pid_df.columns):
                pid_df["successful"] = (
                    pd.to_numeric(pid_df["confidence"], errors="coerce").ge(0.75)
                    & pid_df["success"].astype(bool)
                )
                bad_idx = pid_df[pid_df["successful"] != 1].index
                if len(bad_idx) >= len(pid_df) / 10:
                    if logger:
                        logger.warning(
                            "Unsuccessfully extracted frame count exceeds threshold. Excluding participant %s",
                            pid,
                        )
                    continue
                pid_df = pid_df.drop(index=bad_idx).reset_index(drop=True)

            pid_df = _prepare_for_functionals(pid_df, ctx["dataset"].parts)
            for (part, speaker), subset in pid_df.groupby(["part", "speaker"]):
                base = {"id": pid, "part": part, "speaker": speaker}

                if self.compute_au:
                    au_vals = _action_unit_stats(subset)
                    if au_vals:
                        au_rows.append({**base, **au_vals})

                if self.compute_gaze:
                    gaze_vals = _compute_gaze_functionals(subset)
                    if gaze_vals:
                        gaze_rows.append({**base, **gaze_vals})

                if self.compute_head:
                    head_vals = _compute_head_functionals(subset)
                    if head_vals:
                        head_rows.append({**base, **head_vals})

                if compute_mimicry and str(speaker).lower() == "actress":
                    partner_subset = mimicry_partner_df[
                        (mimicry_partner_df["part"] == part)
                        & (mimicry_partner_df["speaker"] == speaker)
                    ]
                    mimicry_vals = _compute_mimicry_functionals(
                        participant_df=subset,
                        partner_df=partner_subset,
                        mimicry_extractor=mimicry_extractor,
                    )
                    if mimicry_vals:
                        mimicry_rows.append({**base, **mimicry_vals})

        if self.compute_au:
            ctx[ContextKeys.AU_FEATURES] = pd.DataFrame(au_rows)
        if self.compute_gaze:
            ctx[ContextKeys.GAZE_FEATURES] = pd.DataFrame(gaze_rows)
        if self.compute_head:
            ctx[ContextKeys.HEAD_FEATURES] = pd.DataFrame(head_rows)
        if compute_mimicry:
            ctx[ContextKeys.MIMICRY_FEATURES] = pd.DataFrame(mimicry_rows)

        visual = _merge_signal_feature_frames(
            [
                ("au", ctx.get(ContextKeys.AU_FEATURES, pd.DataFrame())),
                ("gaze", ctx.get(ContextKeys.GAZE_FEATURES, pd.DataFrame())),
                ("head", ctx.get(ContextKeys.HEAD_FEATURES, pd.DataFrame())),
                ("mimicry", ctx.get(ContextKeys.MIMICRY_FEATURES, pd.DataFrame())),
            ]
        )
        ctx[ContextKeys.VISUAL_FEATURES] = visual

        if logger:
            logger.info(
                "[%s] signal functionals | au=%d gaze=%d head=%d mimicry=%d visual=%d",
                ctx["dataset"].name,
                len(ctx.get(ContextKeys.AU_FEATURES, pd.DataFrame())),
                len(ctx.get(ContextKeys.GAZE_FEATURES, pd.DataFrame())),
                len(ctx.get(ContextKeys.HEAD_FEATURES, pd.DataFrame())),
                len(ctx.get(ContextKeys.MIMICRY_FEATURES, pd.DataFrame())),
                len(visual),
            )
        return ctx

