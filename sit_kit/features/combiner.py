import pandas as pd
from tqdm.auto import tqdm

from sit_kit.features.context_keys import ContextKeys


def _is_nonempty_df(x) -> bool:
    return isinstance(x, pd.DataFrame) and not x.empty


def _merge_signal_frames(frames: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    usable = [(name, df.copy()) for name, df in frames if _is_nonempty_df(df)]
    if not usable:
        return pd.DataFrame(columns=["id", "part", "speaker"])

    merged = usable[0][1]
    for name, df in usable[1:]:
        overlap = (set(merged.columns) & set(df.columns)) - {"id", "part", "speaker"}
        if overlap:
            df = df.rename(columns={c: f"{name}_{c}" for c in overlap})
        merged = pd.merge(merged, df, on=["id", "part", "speaker"], how="outer")
    return merged


def _expand_visual(visual_df: pd.DataFrame) -> pd.DataFrame:
    if visual_df is None or visual_df.empty:
        return pd.DataFrame(columns=["id"])
    ids = visual_df["id"].unique()
    cols = [c for c in visual_df.columns if c not in ("id", "part", "speaker")]
    out = []
    for pid in tqdm(ids, desc="Transforming visual features into long one-row-per-participant format", total=len(ids)):
        sub = visual_df[visual_df["id"] == pid]
        rec = {"id": pid}
        for _, r in sub.iterrows():
            for c in cols:
                key = (f"facial_{c}" if c.startswith("AU") else c) + f"_{r['part']}_{r['speaker']}"
                rec[key] = r[c]
        out.append(rec)
    return pd.DataFrame(out)


class MultimodalFeatureCombiner:
    def run(self, ctx):
        visual_signals = _merge_signal_frames(
            [
                ("au", ctx.get(ContextKeys.AU_FEATURES, pd.DataFrame())),
                ("gaze", ctx.get(ContextKeys.GAZE_FEATURES, pd.DataFrame())),
                ("head", ctx.get(ContextKeys.HEAD_FEATURES, pd.DataFrame())),
                ("mimicry", ctx.get(ContextKeys.MIMICRY_FEATURES, pd.DataFrame())),
            ]
        )
        ctx[ContextKeys.VISUAL_FEATURES] = visual_signals
        visual = _expand_visual(visual_signals)
        # visual.to_csv(ctx['dataset'].processed / "wwu_visual.csv", index=False)
        merged = pd.merge(ctx['dataset'].label_fn(), visual, on="id", how="inner")
        opensmile = ctx.get(ContextKeys.OPENSMILE_FEATURES, pd.DataFrame())
        # opensmile.to_csv(ctx['dataset'].processed / "wwu_audio.csv", index=False)
        if _is_nonempty_df(opensmile):
            merged = pd.merge(merged, opensmile, on="id", how="inner")
        ctx[ContextKeys.COMBINED_FEATURES] = merged
        return ctx
