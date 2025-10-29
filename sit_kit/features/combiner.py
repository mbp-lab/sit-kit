import pandas as pd

class AudioVisualCombiner:
    """Merge visual + audio features + labels."""
    def run(self, ctx):
        cfg = ctx["dataset"]
        logger = ctx.get("logger")
        vis = ctx.get("openface_features", pd.DataFrame())
        aud = ctx.get("opensmile_features", pd.DataFrame())
        labels = cfg.label_fn.copy()

        merged = pd.merge(labels, vis, on="id", how="inner")
        merged = pd.merge(merged, aud, on="id", how="left")
        ctx["combined_features"] = merged

        if logger:
            logger.info(f"[{cfg.name}] Combined audiovisual features → {len(merged)} rows.")
        return ctx
