import logging
import re
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from sit_kit.feature_engineering import MimicryExtractor
from sit_kit.features.context_keys import ContextKeys
from sit_kit.features.signal_utils import (
    add_parts as _add_parts,
    calculate_cumulative as _calculate_cumulative,
    ensure_frame_timestamp as _ensure_frame_timestamp,
)
from sit_kit.pipeline.media import ffprobe_json, _first_video_stream

MIMICRY_PARTNER_DF = (
    Path(__file__).resolve().parents[2]
    / "experiments/playground/features/megraph/v_1.csv"
)


def _detect_au_intensity_columns(columns: list[str]) -> list[str]:
    """
    Keep only central-face AU intensity columns:
      - accepted: AU4, AU10, AU45, ... (also tolerates AU10_r for compatibility)
      - ignored:  AUL**, AUR**
    """
    out: list[str] = []
    for col in columns:
        if col.startswith("AUL") or col.startswith("AUR"):
            continue
        if re.match(r"^AU\d+(?:_r)?$", col):
            out.append(col)
    return sorted(out)


def _action_unit_stats(df: pd.DataFrame, au_cols: list[str]) -> dict:
    out = {}
    for c in au_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        out[f"{c}_mean"] = float(s.mean())
        out[f"{c}_std"] = float(s.std())
        out[f"{c}_median"] = float(s.median())
    return out


def _au_col_for_number(au_cols: list[str], num: int) -> str | None:
    candidates = [
        f"AU{num}",
        f"AU{num:02d}",
        f"AU{num}_r",
        f"AU{num:02d}_r",
    ]
    for c in candidates:
        if c in au_cols:
            return c
    return None


def _build_mimicry_au_sets(au_cols: list[str]) -> dict[str, list[str]]:
    au_sets: dict[str, list[str]] = {}

    smile = [_au_col_for_number(au_cols, 6), _au_col_for_number(au_cols, 12)]
    smile = [c for c in smile if c]
    if len(smile) == 2:
        au_sets["smile"] = smile

    frown = [_au_col_for_number(au_cols, 4), _au_col_for_number(au_cols, 9)]
    frown = [c for c in frown if c]
    if len(frown) == 2:
        au_sets["frown_disgust"] = frown

    if au_cols:
        au_sets["all_detected"] = sorted(au_cols)
    return au_sets


def _to_mimicry_input(df: pd.DataFrame, au_cols: list[str]) -> pd.DataFrame:
    cols = ["timestamps"] + [c for c in au_cols if c in df.columns]
    return df[cols].copy()


def _compute_mimicry_functionals(
    participant_df: pd.DataFrame,
    partner_df: pd.DataFrame,
    au_cols: list[str],
) -> dict:
    if partner_df.empty:
        return {}

    p_cols = [c for c in au_cols if c in participant_df.columns and c in partner_df.columns]
    if not p_cols:
        return {}

    p_in = _to_mimicry_input(participant_df, p_cols)
    i_in = _to_mimicry_input(partner_df, p_cols)
    if p_in.empty or i_in.empty or "timestamps" not in p_in.columns or "timestamps" not in i_in.columns:
        return {}

    mimicry_extractor = MimicryExtractor(au_sets=_build_mimicry_au_sets(p_cols))
    row = mimicry_extractor.compute_df(p_in, i_in).iloc[0]
    return row.to_dict()


def _load_partner_mimicry_df(parts: dict, assumed_fps: float, partner_path: Path | None = None) -> pd.DataFrame:
    use_path = Path(partner_path) if partner_path is not None else MIMICRY_PARTNER_DF
    if not use_path.exists():
        raise FileNotFoundError(f"Expected MeGraph mimicry partner file at {use_path}, but it does not exist.")

    df = pd.read_csv(use_path)
    au_cols = _detect_au_intensity_columns(list(df.columns))
    keep = [c for c in ("frame", "timestamp", "clip") if c in df.columns] + au_cols
    if not keep:
        raise ValueError("Partner MeGraph file has no supported AU intensity columns.")

    out = df[keep].copy()
    out = _ensure_frame_timestamp(out, fps=assumed_fps)
    if "clip" not in out.columns:
        if not parts:
            raise ValueError("DatasetConfig.parts is empty. Cannot align mimicry partner parts.")
        out["clip"] = str(next(iter(parts.keys())))
    else:
        out["clip"] = out["clip"].astype(str)
    out = _calculate_cumulative(out, "frame")
    out = _calculate_cumulative(out, "timestamp")
    out = _add_parts(out, parts)
    return out


def _video_duration_seconds(path) -> float | None:
    try:
        meta = ffprobe_json(path)
        v = _first_video_stream(meta)
        dur = v.get("duration") or meta.get("format", {}).get("duration")
        if dur is None:
            return None
        return float(dur)
    except Exception:
        return None


class MeGraphFeatureLoader:
    """
    Drop-in replacement for OpenFaceFeatureLoader.
    Loads frame-level MeGraph AU files from processed/features/megraph and writes into AU_RAW.
    """

    def __init__(
        self,
        subdir_name: str = "megraph",
        assumed_fps: float = 30.0,
        duration_warn_ratio: float = 0.03,
    ):
        self.subdir_name = subdir_name
        self.assumed_fps = float(assumed_fps)
        self.duration_warn_ratio = float(duration_warn_ratio)

    def run(self, ctx):
        cfg = ctx["dataset"]
        logger: logging.Logger | None = ctx.get("logger")
        root = cfg.processed / "features" / self.subdir_name
        files = sorted(root.rglob("*.csv")) if root.exists() else []

        if not files:
            if logger:
                logger.warning("[%s] no MeGraph files found in %s", cfg.name, root)
            ctx[ContextKeys.AU_RAW] = pd.DataFrame()
            return ctx

        all_rows = []
        skipped = 0
        for path in tqdm(files, total=len(files), desc=f"{cfg.name} | MeGraph load"):
            m = cfg.id_pattern.match(path.stem)
            if not m:
                skipped += 1
                if logger:
                    logger.warning("[%s] skip unparseable MeGraph file name via cfg.id_pattern: %s", cfg.name, path.name)
                continue
            pid = str(m.group("id")).strip()
            clip = m.groupdict().get("clip")
            if clip is None:
                skipped += 1
                if logger:
                    logger.warning("[%s] missing 'clip' group in parsed MeGraph file name: %s", cfg.name, path.name)
                continue
            if pid in getattr(cfg, "blacklist", []):
                continue

            try:
                df = pd.read_csv(path)
            except Exception as e:
                skipped += 1
                if logger:
                    logger.warning("[%s] failed reading %s: %s", cfg.name, path, e)
                continue

            au_cols = _detect_au_intensity_columns(list(df.columns))
            keep = [c for c in ("frame", "timestamp") if c in df.columns] + au_cols
            if not keep:
                skipped += 1
                if logger:
                    logger.warning("[%s] no supported AU intensity columns in %s", cfg.name, path.name)
                continue

            item = _ensure_frame_timestamp(df[keep].copy(), fps=self.assumed_fps)
            item["id"] = str(pid)
            item["clip"] = str(clip)

            # Safety check: inferred duration from MeGraph rows vs normalized video duration.
            norm_video = cfg.processed / "normalized" / f"{path.stem}.mkv"
            n_rows = len(item)
            inferred = (float(n_rows) / self.assumed_fps) if n_rows > 0 else None
            video_dur = _video_duration_seconds(norm_video) if norm_video.exists() else None
            if (
                logger
                and inferred is not None
                and video_dur is not None
                and video_dur > 0
            ):
                rel = abs(inferred - video_dur) / video_dur
                if rel > self.duration_warn_ratio:
                    logger.warning(
                        "[%s] MeGraph duration mismatch %s | inferred=%.3fs rows=%d fps=%.3f vs video=%.3fs (rel=%.2f%%)",
                        cfg.name,
                        path.name,
                        inferred,
                        n_rows,
                        self.assumed_fps,
                        video_dur,
                        rel * 100.0,
                    )
            all_rows.append(item)

        if not all_rows:
            ctx[ContextKeys.AU_RAW] = pd.DataFrame()
            if logger:
                logger.warning("[%s] no usable MeGraph rows after loading", cfg.name)
            return ctx

        raw = pd.concat(all_rows, ignore_index=True)
        ctx[ContextKeys.AU_RAW] = raw
        if logger:
            logger.info(
                "[%s] loaded MeGraph rows=%d from files=%d (skipped=%d)",
                cfg.name,
                len(raw),
                len(files),
                skipped,
            )
        return ctx


class MeGraphFunctionals:
    """
    Drop-in replacement for OpenFaceFunctionals.
    Computes AU functionals from MeGraph frame-level data and writes into AU_FEATURES.
    """

    def __init__(
        self,
        compute_mimicry: bool = True,
        mimicry_partner_path: Path | None = None,
        assumed_fps: float = 30.0,
    ):
        self.compute_mimicry = compute_mimicry
        self.mimicry_partner_path = mimicry_partner_path
        self.assumed_fps = float(assumed_fps)

    def run(self, ctx):
        logger: logging.Logger | None = ctx.get("logger")
        df = ctx.get(ContextKeys.AU_RAW, pd.DataFrame())
        if df is None or df.empty:
            ctx[ContextKeys.AU_FEATURES] = pd.DataFrame()
            if self.compute_mimicry:
                ctx[ContextKeys.MIMICRY_FEATURES] = pd.DataFrame()
            if logger:
                logger.warning("[%s] AU_RAW empty, no MeGraph functionals computed", ctx["dataset"].name)
            return ctx

        work = df.copy()
        if "timestamp" in work.columns:
            work["timestamp"] = pd.to_numeric(work["timestamp"], errors="coerce")
            work.loc[work["timestamp"] == 0, "timestamp"] = 0.001

        compute_mimicry = self.compute_mimicry
        partner_df = pd.DataFrame()
        if compute_mimicry:
            try:
                partner_df = _load_partner_mimicry_df(
                    parts=ctx["dataset"].parts,
                    assumed_fps=self.assumed_fps,
                    partner_path=self.mimicry_partner_path,
                )
            except Exception as e:
                compute_mimicry = False
                if logger:
                    logger.warning("[%s] MeGraph mimicry disabled: %s", ctx["dataset"].name, e)

        feats = []
        mimicry_rows = []
        for pid in tqdm(work["id"].astype(str).unique().tolist(), desc="MeGraph functionals"):
            pid_df = work[work["id"].astype(str) == str(pid)].copy()
            pid_df = _calculate_cumulative(pid_df, "frame")
            pid_df = _calculate_cumulative(pid_df, "timestamp")
            pid_df = _add_parts(pid_df, ctx["dataset"].parts)

            au_cols = _detect_au_intensity_columns(list(pid_df.columns))
            if not au_cols:
                continue

            for (part, speaker), subset in pid_df.groupby(["part", "speaker"]):
                item = {"id": str(pid), "part": part, "speaker": speaker}
                item.update(_action_unit_stats(subset, au_cols=au_cols))
                feats.append(item)

                if compute_mimicry and str(speaker).lower() == "actress":
                    partner_subset = partner_df[
                        (partner_df["part"] == part)
                        & (partner_df["speaker"] == speaker)
                    ]
                    mimicry_vals = _compute_mimicry_functionals(
                        participant_df=subset,
                        partner_df=partner_subset,
                        au_cols=au_cols,
                    )
                    if mimicry_vals:
                        mimicry_rows.append(
                            {"id": str(pid), "part": part, "speaker": speaker, **mimicry_vals}
                        )

        out = pd.DataFrame(feats)
        ctx[ContextKeys.AU_FEATURES] = out
        if compute_mimicry:
            ctx[ContextKeys.MIMICRY_FEATURES] = pd.DataFrame(mimicry_rows)
        else:
            ctx[ContextKeys.MIMICRY_FEATURES] = pd.DataFrame()
        if logger:
            logger.info("[%s] computed MeGraph AU functionals for %d (id,part,speaker) rows", ctx["dataset"].name, len(out))
            if compute_mimicry:
                logger.info("[%s] computed MeGraph mimicry for %d (id,part,speaker) rows", ctx["dataset"].name, len(mimicry_rows))
        return ctx
