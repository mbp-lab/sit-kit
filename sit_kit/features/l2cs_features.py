import logging

import pandas as pd
from tqdm.auto import tqdm

from sit_kit.features.context_keys import ContextKeys
from sit_kit.features.signal_utils import (
    EYE_GAZE_COLUMNS as EYE_GAZE_COLS,
    compute_gaze_functionals as _compute_gaze_functionals,
    ensure_frame_timestamp as _ensure_frame_timestamp,
    prepare_for_functionals as _prepare_for_functionals,
)


class L2CSGazeFeatureLoader:
    """
    Load L2CS-Net frame-level gaze files from processed/features/l2cs into GAZE_RAW.
    Required columns: pitch, yaw
    """

    def __init__(self, subdir_name: str = "l2cs", assumed_fps: float = 30.0):
        self.subdir_name = subdir_name
        self.assumed_fps = float(assumed_fps)

    def run(self, ctx):
        cfg = ctx["dataset"]
        logger: logging.Logger | None = ctx.get("logger")
        root = cfg.processed / "features" / self.subdir_name
        files = sorted(root.rglob("*.csv")) if root.exists() else []

        if not files:
            if logger:
                logger.warning("[%s] no L2CS gaze files found in %s", cfg.name, root)
            ctx[ContextKeys.GAZE_RAW] = pd.DataFrame()
            return ctx

        rows = []
        skipped = 0
        for path in tqdm(files, total=len(files), desc=f"{cfg.name} | L2CS load"):
            m = cfg.id_pattern.match(path.stem)
            if not m:
                skipped += 1
                if logger:
                    logger.warning("[%s] skip unparseable L2CS file name via cfg.id_pattern: %s", cfg.name, path.name)
                continue
            pid = str(m.group("id")).strip()
            clip = m.groupdict().get("clip")
            if clip is None:
                skipped += 1
                if logger:
                    logger.warning("[%s] missing 'clip' group for L2CS file name: %s", cfg.name, path.name)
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

            if "pitch" not in df.columns or "yaw" not in df.columns:
                skipped += 1
                if logger:
                    logger.warning("[%s] missing required columns pitch/yaw in %s", cfg.name, path.name)
                continue

            keep = [c for c in ("frame", "timestamp", "pitch", "yaw") if c in df.columns]
            item = df[keep].copy()
            item = item.rename(columns={"pitch": "gaze_angle_x", "yaw": "gaze_angle_y"})
            item = _ensure_frame_timestamp(item, fps=self.assumed_fps)
            item["id"] = pid
            item["clip"] = str(clip)
            rows.append(item)

        if not rows:
            ctx[ContextKeys.GAZE_RAW] = pd.DataFrame()
            if logger:
                logger.warning("[%s] no usable L2CS rows after loading", cfg.name)
            return ctx

        raw = pd.concat(rows, ignore_index=True)
        ctx[ContextKeys.GAZE_RAW] = raw
        if logger:
            logger.info(
                "[%s] loaded L2CS gaze rows=%d from files=%d (skipped=%d)",
                cfg.name,
                len(raw),
                len(files),
                skipped,
            )
        return ctx


class L2CSGazeFunctionals:
    """Compute gaze functionals from L2CS GAZE_RAW into GAZE_FEATURES."""

    def run(self, ctx):
        logger: logging.Logger | None = ctx.get("logger")
        df = ctx.get(ContextKeys.GAZE_RAW, pd.DataFrame())
        if df is None or df.empty:
            ctx[ContextKeys.GAZE_FEATURES] = pd.DataFrame()
            if logger:
                logger.warning("[%s] GAZE_RAW empty, no L2CS gaze functionals computed", ctx["dataset"].name)
            return ctx

        feats = []
        for pid in tqdm(df["id"].astype(str).unique().tolist(), desc="L2CS gaze functionals"):
            pid_df = df[df["id"].astype(str) == pid].copy()
            pid_df = _prepare_for_functionals(pid_df, ctx["dataset"].parts)
            for (part, speaker), subset in pid_df.groupby(["part", "speaker"]):
                item = {"id": str(pid), "part": part, "speaker": speaker}
                item.update(_compute_gaze_functionals(subset))
                if len(item) > 3:
                    feats.append(item)

        out = pd.DataFrame(feats)
        ctx[ContextKeys.GAZE_FEATURES] = out
        if logger:
            logger.info("[%s] computed L2CS gaze functionals for %d (id,part,speaker) rows", ctx["dataset"].name, len(out))
        return ctx
