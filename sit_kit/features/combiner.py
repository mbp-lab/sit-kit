import pandas as pd
from tqdm.auto import tqdm

from sit_kit.features.context_keys import ContextKeys


def _expand_visual(visual_df: pd.DataFrame) -> pd.DataFrame:
    ids = visual_df["id"].unique()
    cols = [c for c in visual_df.columns if
            c not in ("id", "part", "speaker")]
    out = []
    for pid in tqdm(ids, desc="Transforming visual features into long one-row-per-participant format", total=len(ids)):
        sub = visual_df[visual_df["id"] == pid]
        rec = {"id": pid}
        for _, r in sub.iterrows():
            for c in cols:
                key = (f"facial_{c}" if c.startswith(
                    "AU") else c) + f"_{r['part']}_{r['speaker']}"
                rec[key] = r[c]
        out.append(rec)
    return pd.DataFrame(out)

class MultimodalFeatureCombiner:
    def run(self, ctx):
        visual = _expand_visual(ctx[ContextKeys.OPENFACE_FEATURES])
        merged = pd.merge(ctx['dataset'].label_fn(), visual, on="id", how="inner")
        merged = pd.merge(merged, ctx[ContextKeys.OPENSMILE_FEATURES], on="id", how="inner")
        ctx[ContextKeys.COMBINED_FEATURES] = merged
        return ctx
