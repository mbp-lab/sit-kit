import logging
import re

import pandas as pd
from tqdm.auto import tqdm

from sit_kit.features.context_keys import ContextKeys
from sit_kit.pipeline.media import ffprobe_json, _first_video_stream


def _parse_id_clip(stem: str) -> tuple[str | None, str | None]:
    m = re.match(r"^(?P<id>.+)_part_(?P<clip>\d+)$", stem) or re.match(
        r"^(?P<id>.+)_video_(?P<clip>\d+)$", stem
    )
    if not m:
        return None, None
    return m.group("id"), m.group("clip")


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


def _calculate_cumulative(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        return df
    out = df.copy()
    cum_col = f"{col}s"
    out[cum_col] = pd.to_numeric(out[col], errors="coerce")
    out["clip"] = out["clip"].astype(str)
    clips = sorted(
        out["clip"].unique().tolist(),
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
    )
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

    if "timestamp" not in out.columns:
        out["part"] = "all"
        out["speaker"] = "participant"
        return out

    ts = pd.to_numeric(out["timestamp"], errors="coerce")
    for clip, part_list in parts.items():
        clip_str = str(clip)
        base_mask = out["clip"] == clip_str
        for p in part_list:
            mask = base_mask.copy()
            if p.start is not None:
                mask &= ts >= p.start
            if p.end is not None:
                mask &= ts < p.end
            out.loc[mask, ["part", "speaker"]] = p.name, p.speaker

    # If nothing matched part windows (e.g. timestamp scale mismatch), fall back to one global block.
    if out["part"].isna().all():
        out["part"] = "all"
        out["speaker"] = "participant"
    return out


def _action_unit_stats(df: pd.DataFrame, au_cols: list[str]) -> dict:
    out = {}
    for c in au_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        out[f"{c}_mean"] = float(s.mean())
        out[f"{c}_std"] = float(s.std())
        out[f"{c}_median"] = float(s.median())
    return out


def _ensure_frame_timestamp(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    MeGraph files may not contain frame/timestamp.
    Build them from row order so part segmentation can run.
    """
    out = df.copy().reset_index(drop=True)
    if "frame" not in out.columns:
        out["frame"] = range(len(out))
    out["frame"] = pd.to_numeric(out["frame"], errors="coerce")
    if "timestamp" not in out.columns:
        out["timestamp"] = out.index.to_series() / float(fps)
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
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
            pid, clip = _parse_id_clip(path.stem)
            if pid is None or clip is None:
                skipped += 1
                if logger:
                    logger.warning("[%s] skip unparseable MeGraph file name: %s", cfg.name, path.name)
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

    def run(self, ctx):
        logger: logging.Logger | None = ctx.get("logger")
        df = ctx.get(ContextKeys.AU_RAW, pd.DataFrame())
        if df is None or df.empty:
            ctx[ContextKeys.AU_FEATURES] = pd.DataFrame()
            if logger:
                logger.warning("[%s] AU_RAW empty, no MeGraph functionals computed", ctx["dataset"].name)
            return ctx

        work = df.copy()
        if "timestamp" in work.columns:
            work["timestamp"] = pd.to_numeric(work["timestamp"], errors="coerce")
            work.loc[work["timestamp"] == 0, "timestamp"] = 0.001

        feats = []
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

        out = pd.DataFrame(feats)
        ctx[ContextKeys.AU_FEATURES] = out
        if logger:
            logger.info("[%s] computed MeGraph AU functionals for %d (id,part,speaker) rows", ctx["dataset"].name, len(out))
        return ctx
