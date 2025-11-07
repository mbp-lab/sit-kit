import pandas as pd

from tqdm.auto import tqdm
from sit_kit.features.helpers import get_feature_artifacts, compute_functionals, add_part_information

class OpenFaceLoader:
    def run(self, ctx):
        cfg = ctx["dataset"]
        logger = ctx.get("logger")
        ledger_path = cfg.processed / "ledger.sqlite"

        df = get_feature_artifacts(ledger_path, cfg.name, tool_name="openface")
        if logger:
            logger.info(f"[{cfg.name}] Loaded {len(df)} OpenFace feature entries.")
        ctx["openface_files"] = df
        return ctx


class OpenFaceFunctionals:
    def __init__(self, min_conf=0.75):
        self.min_conf = min_conf

    def run(self, ctx):
        cfg = ctx["dataset"]
        files = ctx["openface_files"]
        logger = ctx.get("logger")
        all_feats = []

        for _, row in tqdm(files.iterrows(), total=len(files), desc=f"{cfg.name} | OpenFace func"):
            df = pd.read_csv(row["artifact"])
            df = df[df["confidence"] >= self.min_conf]
            df['clip'] = row['clip']
            df = add_part_information(df, cfg)
            f = compute_functionals(df)
            f["id"] = row["id"]
            # f["clip"] = row["clip"]
            all_feats.append(f)

        ctx["openface_features"] = pd.DataFrame(all_feats)
        if logger:
            logger.info(f"[{cfg.name}] Computed OpenFace functionals for {len(all_feats)} clips.")
        return ctx
