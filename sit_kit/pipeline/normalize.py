from pathlib import Path
from typing import Optional, Iterable
import logging

from tqdm.auto import tqdm

from sit_kit.utils.logging import setup_logger
from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.steps_video import ProbeStep, NormalizeStep, ValidateStep
from sit_kit.data.loader import DatasetLoader, SITDatasetConfig
from sit_kit.data.datasets import initialize_active_datasets


def normalized_index_path(cfg: SITDatasetConfig, out_name: Optional[str] = None) -> Path:
    base_name = out_name or f"index_normalized_{cfg.name}.parquet"
    return cfg.processed / base_name


def normalize_dataset(
    cfg: SITDatasetConfig,
    keep_unlabeled: bool = True,
    logger: Optional[logging.Logger] = None,
    out_name: Optional[str] = None,
) -> Optional[Path]:
    """
    Normalize a dataset and return the index path.
    This is the package-level API used by experiments.
    """
    processed = cfg.processed
    if logger is None:
        logger = setup_logger(f"sitkit.{cfg.name}", processed / "logs" / f"{cfg.name}.log")

    logger.info(
        "normalize start | dataset=%s | source=raw | only_labeled=%s",
        cfg.name, not keep_unlabeled
    )

    loader = DatasetLoader(cfg, load_raw=True, only_labeled=not keep_unlabeled, logger=logger)
    df = loader.load()
    if df.empty:
        logger.warning("[%s] No files to process. Skipping.", cfg.name)
        return None

    ledger = Ledger(processed / "ledger.sqlite")

    # 1) probe
    probe = ProbeStep(out_dir=(processed / "probes"), ledger=ledger, dataset_name=cfg.name, logger=logger)
    df["probe_json"] = [
        probe.run_one(r.id, r.clip, r.path)
        for r in tqdm(df.itertuples(), total=len(df), desc=f"[{cfg.name}] probe", leave=False)
    ]

    # 2) normalize (to MKV CFR yuv420p). Skips if already canonical/cached.
    norm = NormalizeStep(
        out_dir=(processed / "normalized"),
        ledger=ledger,
        dataset_name=cfg.name,
        logger=logger,
        force_normalize=cfg.force_normalize if hasattr(cfg, "force_normalize") else []
    )
    df["norm_path"] = [
        norm.run_one(r.id, r.clip, r.path, r.probe_json)
        for r in tqdm(df.itertuples(), total=len(df), desc=f"[{cfg.name}] normalize", leave=False)
    ]
    df = df[df["norm_path"].notna()]  # drop skipped clips

    # 3) validate (decoding OK)
    val = ValidateStep(out_dir=(processed / "normalized"), ledger=ledger, dataset_name=cfg.name, logger=logger)
    df["ok"] = [
        val.run_one(r.id, r.clip, r.norm_path)
        for r in tqdm(df.itertuples(), total=len(df), desc=f"[{cfg.name}] validate", leave=False)
    ]
    kept = df[df["ok"]].copy()

    for c in ["path", "probe_json", "norm_path"]:
        if c in kept.columns:
            kept[c] = kept[c].astype(str)

    out_idx = normalized_index_path(cfg, out_name=out_name)
    kept.to_parquet(out_idx, index=False)

    logger.info("normalize done | kept=%d / total=%d | index=%s", len(kept), len(df), out_idx)
    return out_idx


def normalize_dataset_by_key(
    dataset_key: str,
    keep_unlabeled: bool = True,
    log_level: str = "INFO",
    out_name: Optional[str] = None,
    registry: Optional[dict] = None,
) -> Optional[Path]:
    registry = registry or initialize_active_datasets()
    if dataset_key not in registry:
        choices = ", ".join(sorted(registry.keys()))
        raise KeyError(f"Unknown dataset '{dataset_key}'. Available: {choices}")

    cfg = registry[dataset_key]
    logger = setup_logger(f"sitkit.{dataset_key}", cfg.processed / "logs" / f"{dataset_key}.log")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    return normalize_dataset(cfg, keep_unlabeled=keep_unlabeled, logger=logger, out_name=out_name)


def normalize_datasets(
    keys: Optional[Iterable[str]] = None,
    keep_unlabeled: bool = True,
    log_level: str = "INFO",
    out_name: Optional[str] = None,
) -> list[Path]:
    registry = initialize_active_datasets()
    dataset_keys = list(keys) if keys else list(registry.keys())

    results: list[Path] = []
    for key in dataset_keys:
        out = normalize_dataset_by_key(
            dataset_key=key,
            keep_unlabeled=keep_unlabeled,
            log_level=log_level,
            out_name=out_name,
            registry=registry,
        )
        if out is not None:
            results.append(out)
    return results
