from __future__ import annotations

import logging
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import typer

from sit_kit.data.datasets import initialize_active_datasets
from sit_kit.pipeline.normalize import normalized_index_path
from sit_kit.pipeline.ledger import Ledger
from sit_kit.utils.logging import setup_logger

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class RekeyReport:
    dataset: str
    index_path: Path
    ledger_path: Path
    index_rows: int
    index_unmatched: int
    opensmile_renamed: int
    ledger_rows: int
    ledger_unmatched: int
    opensmile_ambiguous: bool
    dry_run: bool


def _parse_id_clip(pattern, stem: str) -> Optional[Tuple[str, str]]:
    m = pattern.match(stem)
    if not m:
        return None
    return m.group("id").strip(), m.group("clip")


def _make_logger(cfg_name: str, processed: Path, logger: Optional[logging.Logger]) -> logging.Logger:
    if logger is not None:
        return logger
    log = setup_logger(f"sitkit.rekey.{cfg_name}", processed / "logs" / f"{cfg_name}_rekey.log")
    log.setLevel(logging.INFO)
    return log


def _backup_file(path: Path) -> None:
    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)


def _load_index(index_path: Path) -> pd.DataFrame:
    if not index_path.exists():
        raise FileNotFoundError(f"Normalized index not found: {index_path}")
    df = pd.read_parquet(index_path)
    if df.empty:
        raise ValueError(f"Normalized index is empty: {index_path}")
    return df


def _stem_from_row(row: pd.Series) -> str:
    if "path" in row and pd.notna(row["path"]):
        return Path(row["path"]).stem
    if "norm_path" in row and pd.notna(row["norm_path"]):
        return Path(row["norm_path"]).stem
    raise KeyError("Index row missing both 'path' and 'norm_path'")


def _compute_rekey(df: pd.DataFrame, pattern) -> Tuple[pd.DataFrame, pd.DataFrame, int, list[str]]:
    new_ids: list[str] = []
    new_clips: list[str] = []
    unmatched = 0
    unmatched_stems: list[str] = []

    for _, row in df.iterrows():
        stem = _stem_from_row(row)
        parsed = _parse_id_clip(pattern, stem)
        if not parsed:
            unmatched += 1
            unmatched_stems.append(stem)
            new_ids.append(row["id"])
            new_clips.append(row["clip"])
            continue
        new_id, new_clip = parsed
        new_ids.append(new_id)
        new_clips.append(new_clip)

    df_new = df.copy()
    df_new["id"] = new_ids
    df_new["clip"] = new_clips

    mapping = pd.DataFrame({"old_id": df["id"], "new_id": new_ids})
    return df_new, mapping, unmatched, unmatched_stems


def _rename_opensmile_files(cfg, mapping: pd.DataFrame, logger: logging.Logger, dry_run: bool) -> Tuple[int, bool]:
    opensmile_dir = cfg.processed / "features" / "opensmile"
    if not opensmile_dir.exists():
        logger.info("opensmile dir missing; skip renames")
        return 0, False

    unique_map = mapping.drop_duplicates()
    ambig_counts = unique_map.groupby("old_id")["new_id"].nunique()
    ambig_ids = ambig_counts[ambig_counts.gt(1)].index.tolist()
    ambig = len(ambig_ids) > 0
    if ambig:
        logger.warning(
            "opensmile id mapping is ambiguous; skip renames | ids=%s",
            ", ".join(ambig_ids),
        )
        return 0, True

    renamed = 0
    for _, row in unique_map.iterrows():
        old_id = row["old_id"]
        new_id = row["new_id"]
        if old_id == new_id:
            continue
        old_path = opensmile_dir / f"{old_id}.csv"
        new_path = opensmile_dir / f"{new_id}.csv"
        if not old_path.exists():
            continue
        if new_path.exists():
            logger.warning("opensmile target exists; skip rename: %s", new_path.name)
            continue
        if not dry_run:
            old_path.rename(new_path)
        renamed += 1

    if renamed:
        logger.info("opensmile files renamed: %d", renamed)
    return renamed, False


def _rewrite_ledger(
    cfg,
    pattern,
    mapping: pd.DataFrame,
    opensmile_ambiguous: bool,
    logger: logging.Logger,
    dry_run: bool,
) -> Tuple[int, int]:
    ledger_path = cfg.processed / "ledger.sqlite"
    if not ledger_path.exists():
        logger.info("ledger missing; skip ledger rewrite")
        return 0, 0

    if not dry_run:
        _backup_file(ledger_path)
    with sqlite3.connect(ledger_path) as con:
        rows = pd.read_sql_query("SELECT * FROM tasks", con)

    if rows.empty:
        logger.info("ledger has no rows; skip ledger rewrite")
        return 0, 0

    old_to_new = dict(mapping.drop_duplicates().values.tolist())
    ledger_unmatched = 0

    def rekey_row(row: pd.Series) -> pd.Series:
        nonlocal ledger_unmatched
        tool = row["tool"]
        stage = row["stage"]
        artifact = row.get("artifact") or ""
        new_id = row["id"]
        new_clip = row["clip"]

        if tool == "opensmile" and stage == "extract":
            if opensmile_ambiguous:
                return row
            new_id = old_to_new.get(row["id"], row["id"])
            if artifact:
                artifact_path = Path(artifact)
                new_artifact = artifact_path.with_name(f"{new_id}.csv")
                row["artifact"] = str(new_artifact)
            row["id"] = new_id
            return row

        if artifact:
            stem = Path(artifact).stem
            parsed = _parse_id_clip(pattern, stem)
            if parsed:
                new_id, new_clip = parsed
                row["id"] = new_id
                row["clip"] = new_clip
                return row

        ledger_unmatched += 1
        return row

    rows = rows.apply(rekey_row, axis=1)

    if not dry_run:
        with sqlite3.connect(ledger_path) as con:
            con.execute("DROP TABLE IF EXISTS tasks")
            Ledger(ledger_path)  # recreate schema
            cols = [
                "dataset", "id", "clip", "stage", "tool", "version", "input_hash",
                "status", "artifact", "created_at", "updated_at",
            ]
            insert_sql = f"INSERT OR REPLACE INTO tasks({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))})"
            con.executemany(insert_sql, rows[cols].itertuples(index=False, name=None))

    return len(rows), ledger_unmatched


def rekey_dataset_ids(
    dataset_key: str,
    *,
    index_name: Optional[str] = None,
    overwrite_index: bool = True,
    backup: bool = True,
    dry_run: bool = False,
    unmatched_out: Optional[Path] = None,
    unmatched_limit: int = 20,
    logger: Optional[logging.Logger] = None,
) -> RekeyReport:
    """
    Rekey IDs/clip values in the normalized index and ledger using the dataset's current id_pattern.
    This avoids re-normalizing videos or re-extracting OpenFace features.
    """
    registry = initialize_active_datasets()
    if dataset_key not in registry:
        choices = ", ".join(sorted(registry.keys()))
        raise KeyError(f"Unknown dataset '{dataset_key}'. Available: {choices}")

    cfg = registry[dataset_key]
    log = _make_logger(cfg.name, cfg.processed, logger)

    index_path = normalized_index_path(cfg, out_name=index_name)
    df = _load_index(index_path)

    df_new, mapping, index_unmatched, unmatched_stems = _compute_rekey(df, cfg.id_pattern)
    if index_unmatched:
        log.warning("[%s] index rows unmatched by new pattern: %d", cfg.name, index_unmatched)
        if unmatched_stems:
            preview = ", ".join(unmatched_stems[:unmatched_limit])
            log.info(
                "[%s] unmatched stems (first %d): %s",
                cfg.name,
                min(len(unmatched_stems), unmatched_limit),
                preview,
            )
        if unmatched_out:
            unmatched_path = Path(unmatched_out)
            unmatched_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"stem": unmatched_stems}).to_csv(unmatched_path, index=False)
            log.info("[%s] unmatched stems written: %s", cfg.name, unmatched_path)

    if overwrite_index:
        if backup and not dry_run:
            _backup_file(index_path)
        if not dry_run:
            df_new.to_parquet(index_path, index=False)
            log.info("normalized index updated: %s", index_path)

    opensmile_renamed = 0
    opensmile_ambiguous = False
    if overwrite_index:
        opensmile_renamed, opensmile_ambiguous = _rename_opensmile_files(cfg, mapping, log, dry_run)

    ledger_rows, ledger_unmatched = _rewrite_ledger(
        cfg,
        cfg.id_pattern,
        mapping,
        opensmile_ambiguous,
        log,
        dry_run,
    )

    return RekeyReport(
        dataset=cfg.name,
        index_path=index_path,
        ledger_path=cfg.processed / "ledger.sqlite",
        index_rows=len(df),
        index_unmatched=index_unmatched,
        opensmile_renamed=opensmile_renamed,
        ledger_rows=ledger_rows,
        ledger_unmatched=ledger_unmatched,
        opensmile_ambiguous=opensmile_ambiguous,
        dry_run=dry_run,
    )


@app.command()
def main(
    dataset_key: Optional[str] = typer.Argument(
        None,
        help="Dataset key from sit_kit.data.datasets. If omitted, run all active datasets.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Analyze changes without writing any files.",
    ),
    unmatched_out: Optional[Path] = typer.Option(
        None,
        "--unmatched-out",
        help="Write unmatched stems to CSV (per dataset if running all).",
    ),
    unmatched_limit: int = typer.Option(
        20,
        "--unmatched-limit",
        help="Log first N unmatched stems for quick inspection.",
    ),
):
    registry = initialize_active_datasets()
    keys = [dataset_key] if dataset_key else list(registry.keys())
    if not keys:
        raise typer.Exit("No active datasets configured.")

    reports = []
    for key in keys:
        out_path = None
        if unmatched_out:
            if dataset_key:
                out_path = unmatched_out
            else:
                out_path = Path(unmatched_out).with_name(f"{key}_unmatched_stems.csv")
        reports.append(
            rekey_dataset_ids(
                key,
                dry_run=dry_run,
                unmatched_out=out_path,
                unmatched_limit=unmatched_limit,
            )
        )
    for report in reports:
        typer.echo(report)


if __name__ == "__main__":
    app()