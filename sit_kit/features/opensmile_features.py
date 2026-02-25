import pandas as pd

from tqdm.auto import tqdm
from sit_kit.features.context_keys import ContextKeys
from sit_kit.features.helpers import get_feature_artifacts

class OpenSmileLoader:
    def run(self, ctx):
        cfg = ctx["dataset"]
        ledger_path = cfg.processed / "ledger.sqlite"
        all_feats = pd.DataFrame()
        files_df = get_feature_artifacts(ledger_path, cfg.name, tool_name="opensmile")
        for _, row in tqdm(files_df.iterrows(), total=len(files_df), desc=f"{cfg.name} | OpenSmile"):
            if row["id"] in cfg.blacklist:
                ctx['logger'].info(f"[{cfg.name}] Skipping {row['id']} because it is in the blacklist.")
                continue
            df = pd.read_csv(row["artifact"])
            f = {'id': row["id"]}
            for _, feature in df.iterrows():
                for column in feature.drop(['id', 'part']).index:
                    f[f"audio_{column}_{feature['part']}"] = feature[column]  # todo move modality names to config file
            all_feats = pd.concat([all_feats, pd.DataFrame([f])], ignore_index=True)
        ctx['logger'].info(f"[{cfg.name}] Loaded {len(all_feats)} OpenSmile entries.")
        ctx[ContextKeys.OPENSMILE_FEATURES] = all_feats
        return ctx

