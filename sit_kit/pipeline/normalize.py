from collections import Counter
import logging
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Iterable, Optional

import pandas as pd

from sit_kit.data.loader import DatasetLoader, SITDatasetConfig
from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.normalization_console import (
    dataset_label, format_summary, frame_summary, review_hint, source_summary, summarize,
)
from sit_kit.pipeline.normalization_private import publish_review, retire_review, review_available
from sit_kit.pipeline.normalization_progress import ClipProgress
from sit_kit.pipeline.normalization_qc import (
    ClipResult, RunReport, StorageUnavailable, atomic_destination,
)
from sit_kit.pipeline.normalization_review import Review, render_private
from sit_kit.pipeline.steps_video import ProbeStep, NormalizeStep
from sit_kit.utils.logging import setup_logger


def normalized_index_path(cfg: SITDatasetConfig, out_name: Optional[str] = None) -> Path:
    """Reserve internal artifacts even on case-insensitive filesystems."""
    relative = Path(out_name or f"index_normalized_{cfg.name}.parquet")
    invalid = "Invalid or protected normalization index destination"
    if relative.is_absolute():
        if not relative.is_relative_to(cfg.processed.absolute()):
            raise ValueError(invalid)
        relative = relative.relative_to(cfg.processed.absolute())
    if not relative.parts or ".." in relative.parts:
        raise ValueError(invalid)
    if relative.parts[0].casefold() in {
        "logs", "qc", "probes", "normalized", "ledger.sqlite",
        "ledger.sqlite-wal", "ledger.sqlite-shm", "ledger.sqlite-journal",
    }:
        raise ValueError(invalid)
    target = cfg.processed
    for component in relative.parts:
        target = target / component
        if target.is_symlink():
            raise ValueError(invalid)
    if target.exists() and (not target.is_file() or target.stat().st_nlink > 1):
        raise ValueError(invalid)
    return target


def _write_index(kept, index):
    if kept.empty:
        kept = kept.astype({k: "string" for k in ("id", "clip", "path", "probe_json", "norm_path")})
    with atomic_destination(index) as tmp:
        kept.to_parquet(tmp, index=False)


def _empty_selection(index, loader, report):
    if not index.exists():
        return
    previous = pd.read_parquet(index)
    if previous.empty:
        return
    # Confirm that the input files are still visible. No discovery, or losing
    # previously indexed sources, could mean a missing mount rather than filtering.
    visible = {p.absolute() for p in getattr(loader, "files", ())}
    if not visible or any(Path(p).absolute() not in visible for p in previous["path"]):
        raise StorageUnavailable("Previous sources unavailable. Check storage.")
    backup = report.directory / f"index_before_empty_{report.run_id}.parquet"
    with atomic_destination(backup) as tmp:
        shutil.copyfile(index, tmp)
    report.index_backup_created = True
    _write_index(previous.iloc[:0], index)


def _normalization_ledger(processed, index):
    path = processed / "ledger.sqlite"
    # Ledger initialization creates a database. Don't do that over a missing
    # mount or beside artifacts whose original ledger needs to be restored.
    try:
        if not path.is_file() or not path.stat().st_size:
            if (index.exists() or any((processed / "probes").glob("*.json"))
                    or any((processed / "normalized").glob("*.mkv"))):
                raise StorageUnavailable("Historical cache has no ledger. Check storage.",
                                         reason="missing_ledger")
        return Ledger(path)
    except (OSError, sqlite3.DatabaseError) as error:
        raise StorageUnavailable("Cannot open normalization ledger. Check storage.",
                                 reason="unavailable_ledger") from error


def _check_indexed_cache(index, eligible_keys, records):
    # Only compare old keys still selected by the loader. Neither new successes
    # nor deliberate exclusions establish that the old cache is accessible.
    conflicts = {(r.id, r.clip) for r in records
                 if r.reason in {"artifact_path_mismatch", "unmatched_artifact"}}
    if not conflicts or not index.is_file():
        return
    previous = pd.read_parquet(index)
    selected = set(zip(previous["id"], previous["clip"])).intersection(eligible_keys)
    if selected and selected <= conflicts:
        raise StorageUnavailable("No selected historical artifact matched. Check storage.",
                                 reason="unmatched_indexed_cache")


def _process(cfg, df, report, append, logger, index, progress):
    processed = cfg.processed
    ledger = _normalization_ledger(processed, index)
    probe = ProbeStep(processed / "probes", ledger, cfg.name, logger)
    overrides = getattr(cfg, "force_normalize", None) or []
    norm = NormalizeStep(processed / "normalized", ledger, cfg.name, logger, overrides, report.history)
    deferred_probes = []
    keys = Counter(zip(df["id"], df["clip"]))
    # Case variants collide on common macOS volumes, but may be independent on Linux.
    case_insensitive = (processed / "QC").exists() and (processed / "QC").samefile(report.directory)

    def output_stem(path):
        return path.stem.casefold() if case_insensitive else path.stem

    stems = Counter(output_stem(p) for p in df["path"])
    keep, probes, outputs = [], [], []

    for i, row in enumerate(df.itertuples(), 1):
        key = (row.id, row.clip)
        result = ClipResult(cfg.name, report.version, *key, override_configured=key in overrides)
        if keys[key] > 1:
            result.finish("failed", "duplicate_key")
        elif stems[output_stem(row.path)] > 1:
            result.finish("failed", "output_name_collision")
        else:
            sidecar = probe.prepare(row.path, result)
            if sidecar is not None:
                out = norm.run_one(*key, row.path, sidecar, record=result)
                if out is not None:
                    keep.append(i - 1)
                    probes.append(str(sidecar.path))
                    outputs.append(str(out))
                elif sidecar.pending:
                    deferred_probes.append(sidecar)
        append(result)
        progress.record(result)
        if result.reason == "missing_artifact":
            raise StorageUnavailable("Multiple historical outputs missing. Check storage.")
        if result.review:
            logger.warning("id=%s clip=%s stage=%s reason=%s warnings=%s",
                           *key, result.stage, result.reason, result.warnings)

    _check_indexed_cache(index, keys, report.records)
    # Keep loader order and columns. Do not join by ID or add QC to the downstream schema.
    kept = df.iloc[keep].copy()
    kept["path"] = kept["path"].astype(str)
    kept["probe_json"] = probes
    kept["norm_path"] = outputs
    kept["ok"] = True
    _write_index(kept, index)
    # Failed or skipped replacements no longer have rows in the published
    # index. Their latest measurements are now safe to cache for a retry.
    for sidecar in deferred_probes:
        sidecar.publish(ledger)
    logger.info("normalize done | kept=%d / eligible=%d | index=%s", len(kept), len(df), index)
    return index


def _run(cfg, keep_unlabeled, logger, index, report):
    try:
        retire_review(report.directory, report.dataset, report.version)
    except Exception:
        # A foreign file or unsafe destination must not stop the actual normalization.
        print(f"[{dataset_label(cfg.name)}] Could not retire private review. "
              "Ignore any previous text report.", file=sys.stderr)
    try:
        with report.recording() as append:
            logger.info("normalize start | dataset=%s | source=raw | only_labeled=%s",
                        cfg.name, not keep_unlabeled)
            loader = DatasetLoader(cfg, load_raw=True, only_labeled=not keep_unlabeled, logger=logger)
            df = loader.load()
            report.eligible = len(df)
            if hasattr(loader, "files"):
                report.discovered = len(loader.files)
            report.write_summary("in_progress")
            if logger.isEnabledFor(logging.INFO):
                print(f"[{dataset_label(cfg.name)}] {len(df)} eligible clips", file=sys.stderr)
            if df.empty:
                _empty_selection(index, loader, report)
                logger.warning("No files to process. Skipping.")
                return None
            with ClipProgress(len(df), logger, cfg.name) as progress:
                return _process(cfg, df, report, append, logger, index, progress)
    except BaseException:
        logger.exception("Normalization interrupted")
        if report.storage_check_required:
            print("Check source and output storage. The previous index is historical.",
                  file=sys.stderr)
        print(f"[{dataset_label(cfg.name)}] Incomplete run. Check processed/qc/ and processed/logs/.",
              file=sys.stderr)
        raise


def _logger(cfg, key, level):
    return setup_logger(f"sitkit.{key}", cfg.processed / "logs" / f"{key}.log",
                        level=getattr(logging, level.upper(), logging.INFO), console=False)


def _completed(report, publications=None):
    # _run returns through the recording context only after the completed marker is published.
    summary = report.summary("completed")
    review = None
    try:
        review = Review(summary, report.records)
        publish_review(report.directory, summary, render_private([review]))
    except Exception:
        missing = "Private review" if review else "Frame checks and private review"
        print(f"[{dataset_label(report.dataset)}] Normalization completed. {missing} "
              "unavailable. Regenerate from the saved pair with --qc-dir . --source-qc "
              "--private-report-dir DIR in the QC directory.", file=sys.stderr)
        return summarize(summary, report.records, review=review, checks_failed=review is None)
    aggregate = summarize(summary, report.records, review=review, has_report=True)
    if publications is not None:
        publications.append((aggregate, report.directory, summary))
    return aggregate


def _run_single(cfg, keep_unlabeled, logger, index):
    report = RunReport(cfg)
    result = _run(cfg, keep_unlabeled, logger, index, report)
    summary = _completed(report)
    if summary.outputs and logger.isEnabledFor(logging.INFO):
        lines = [f"{frame_summary(summary.outputs)} | {source_summary(summary)}"]
        if hint := review_hint([summary]):
            lines.append(hint)
        print("\n".join(lines), file=sys.stderr)
    return result


def normalize_dataset(
    cfg: SITDatasetConfig,
    keep_unlabeled: bool = True,
    logger: Optional[logging.Logger] = None,
    out_name: Optional[str] = None,
) -> Optional[Path]:
    """Normalize an explicit config. Only validated clips enter the returned index."""
    index = normalized_index_path(cfg, out_name)
    logger = logger or _logger(cfg, cfg.name, "INFO")
    return _run_single(cfg, keep_unlabeled, logger, index)


def _registry_or_default(registry):
    if registry is None:
        from sit_kit.data.datasets import initialize_active_datasets

        return initialize_active_datasets()
    return registry


def _lookup(registry, key):
    if key not in registry:
        raise KeyError("Unknown normalization dataset key")
    return registry[key]


def normalize_dataset_by_key(
    dataset_key: str,
    keep_unlabeled: bool = True,
    log_level: str = "INFO",
    out_name: Optional[str] = None,
    registry: Optional[dict] = None,
) -> Optional[Path]:
    cfg = _lookup(_registry_or_default(registry), dataset_key)
    index = normalized_index_path(cfg, out_name)
    return _run_single(cfg, keep_unlabeled, _logger(cfg, dataset_key, log_level), index)


def normalize_datasets(
    keys: Optional[Iterable[str]] = None,
    keep_unlabeled: bool = True,
    log_level: str = "INFO",
    out_name: Optional[str] = None,
    registry: Optional[dict] = None,
) -> list[Path]:
    """Run selected keys, defaulting to all entries. An injected empty registry stays empty."""
    registry = _registry_or_default(registry)
    dataset_keys = list(keys) if keys else list(registry)
    # Reject configuration errors before any dataset publishes artifacts.
    selected = [(key, _lookup(registry, key)) for key in dataset_keys]
    jobs = [(key, cfg, normalized_index_path(cfg, out_name)) for key, cfg in selected]
    results, summaries, publications = [], [], []

    def show_results():
        # A later job can supersede an earlier report, even within the same batch.
        for aggregate, directory, summary in publications:
            aggregate.has_report = review_available(directory, summary)
        print(format_summary(summaries))

    for key, cfg, index in jobs:
        report = RunReport(cfg)
        try:
            out = _run(cfg, keep_unlabeled, _logger(cfg, key, log_level), index, report)
        except BaseException:
            summaries.append(summarize(report.summary("interrupted"), report.records))
            show_results()
            raise
        summaries.append(_completed(report, publications))
        if out is not None:
            results.append(out)
    show_results()
    return results
