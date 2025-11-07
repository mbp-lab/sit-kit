import pandas as pd

from tqdm.auto import tqdm
from sit_kit.features.helpers import get_feature_artifacts

class OpenSmileLoader:
    def run(self, ctx):
        cfg = ctx["dataset"]
        logger = ctx.get("logger")
        ledger_path = cfg.processed / "ledger.sqlite"

        df = get_feature_artifacts(ledger_path, cfg.name, tool_name="opensmile")
        if logger:
            logger.info(f"[{cfg.name}] Loaded {len(df)} OpenSmile entries.")
        ctx["opensmile_files"] = df
        return ctx


class OpenSmileFunctionals:
    """Aggregate per-participant acoustic features (mean/std)."""
    def run(self, ctx):
        logger = ctx.get("logger")
        files = ctx["opensmile_files"]
        all_feats = []
        for _, row in tqdm(files.iterrows(), total=len(files), desc=f"{ctx["dataset"].name} | OpenSmile func"):
            df = pd.read_csv(row["artifact"])
            f = {f"{c}_mean": df[c].mean(skipna=True) for c in df.columns if c not in ("id", "part")}
            f["id"] = row["id"]
            all_feats.append(f)
        ctx["opensmile_features"] = pd.DataFrame(all_feats)
        if logger:
            logger.info(f"Computed OpenSmile functionals for {len(all_feats)} participants.")
        return ctx
