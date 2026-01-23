import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import logging

from mbp.feature_extraction.open_face import OpenFaceFeatureExtractor
from mbp.feature_extraction.open_smile import OpenSmileFeatureExtractor

from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.normalize import normalized_index_path
from sit_kit.utils.logging import setup_logger
from sit_kit.data.datasets import initialize_active_datasets


def _safe_concat(frames):
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _extract_opensmile_for_clip(extractor, row, dataset_cfg, logger):
    """Run OpenSmile on participant speaking parts of a single clip."""
    parts = dataset_cfg.parts.get(row["clip"], [])
    parts = [p for p in parts if p.speaker == "participant"]
    all_parts = []

    for part in parts:
        try:
            fpath = extractor.run(row["norm_path"], start=part.start, end=part.end)
            features = pd.read_csv(fpath)
            fpath.unlink(missing_ok=True)
            features["id"] = row["id"]
            features["part"] = part.name
            all_parts.append(features)
        except Exception as e:
            logger.error(f"OpenSmile error: id={row['id']} clip={row['clip']} part={part.name}: {e}")
    return _safe_concat(all_parts)


def extract_features_for_dataset(dataset_cfg, logger: logging.Logger):
    """
    Extract OpenFace and OpenSmile features for all validated clips in a dataset.
    Each extracted artifact is logged into the ledger.
    """
    processed = dataset_cfg.processed
    index_path = normalized_index_path(dataset_cfg)

    if not index_path.exists():
        logger.warning(f"[{dataset_cfg.name}] No normalized index found at {index_path}")
        return

    df = pd.read_parquet(index_path)
    if df.empty:
        logger.warning(f"[{dataset_cfg.name}] Empty index, skipping.")
        return

    ledger = Ledger(processed / "ledger.sqlite")

    # -------------------- OpenFace --------------------
    openface_out = processed / "features" / "openface"
    openface_out.mkdir(parents=True, exist_ok=True)
    openface_extractor = OpenFaceFeatureExtractor(
        openface_out,
        correct_timespan=True,
        aus=True,
        au_static=True,
        pose=True,
        tracked=False,
        gaze=True
    )

    logger.info(f"[{dataset_cfg.name}] Extracting OpenFace features...")
    for r in tqdm(df.itertuples(), total=len(df), desc=f"{dataset_cfg.name} | OpenFace"):
        row_key = dict(dataset=dataset_cfg.name, id=r.id, clip=r.clip,
                       stage="extract", tool="openface", version="v1", input_hash="N/A")
        cached = ledger.get(**row_key)
        if cached and Path(cached[1]).exists():
            continue
        try:
            openface_extractor.run(Path(r.norm_path))
            ledger.upsert(**row_key, status="done", artifact=str(openface_out / f'{Path(r.norm_path).stem}.csv'))
        except Exception as e:
            logger.error(f"OpenFace error {r.id}_{r.clip}: {e}")

    # -------------------- OpenSmile --------------------
    opensmile_out = processed / "features" / "opensmile"
    opensmile_out.mkdir(parents=True, exist_ok=True)
    opensmile_extractor = OpenSmileFeatureExtractor(opensmile_out)

    logger.info(f"[{dataset_cfg.name}] Extracting OpenSmile features...")
    for pid in tqdm(df["id"].unique(), desc=f"{dataset_cfg.name} | OpenSmile"):
        out_csv = opensmile_out / f"{pid}.csv"
        row_key = dict(dataset=dataset_cfg.name, id=pid, clip="*",
                       # clip-less, one file per participant
                       stage="extract", tool="opensmile", version="v1",
                       input_hash="N/A")

        cached = ledger.get(**row_key)
        if cached and Path(cached[1]).exists():
            continue

        clips = df[df["id"] == pid]
        frames = []
        for _, row in clips.iterrows():
            frames.append(_extract_opensmile_for_clip(opensmile_extractor, row, dataset_cfg, logger))

        participant_feats = _safe_concat(frames)
        if not participant_feats.empty:
            participant_feats.to_csv(out_csv, index=False)
            ledger.upsert(**row_key, status="done", artifact=str(out_csv))

    logger.info(f"[{dataset_cfg.name}] Feature extraction done.")


def main():
    logger = setup_logger("sitkit.features", Path("logs/features.log"))
    active_datasets = initialize_active_datasets()

    logger.info(f"Starting feature extraction for {len(active_datasets)} dataset(s)...")

    for cfg in active_datasets.values():
        extract_features_for_dataset(cfg, logger)

    logger.info("✅ All datasets processed.")


if __name__ == "__main__":
    main()
