import re
import logging
import pandas as pd

from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, List, Pattern

from mbp.preprocessing.loader import Loader

from sit_kit.clip_identity import clip_key
from sit_kit.data.types import SITVersion, SIT_PARTS, Part
from sit_kit.utils.logging import CtxAdapter


@dataclass
class SITDatasetConfig:
    name: str
    path: Path
    raw: Path
    corrected: Path
    sit_version: SITVersion
    processed: Path = field(init=False)

    # returns a DataFrame with an 'id' column plus one column per condition.
    label_fn: Callable[[], pd.DataFrame]

    blacklist: List[str] = field(default_factory=list)
    force_normalize: List[tuple[str, str]] = field(default_factory=list)  # List of (id, clip) tuples to force normalize even if FPS unknown
    video_extensions: List[str] = field(default_factory=list)
    parts: dict[str, list[Part]] = field(default_factory=dict)

    # a regex with named groups 'id' and optional 'clip'; overrideable per-dataset
    id_pattern: Pattern = field(
        default=re.compile(r"^(?P<id>[^_]+).*_(?P<clip>\d+)$")
    )

    def __post_init__(self):
        self.processed = self.path / 'processed'
        # fill defaults based on version
        if not self.video_extensions:
            self.video_extensions = ['*.webm', '*.mkv', '*.mp4']
        if not self.parts and self.sit_version in SIT_PARTS:
            self.parts = SIT_PARTS[self.sit_version]


class DatasetLoader:
    def __init__(
            self,
            cfg: SITDatasetConfig,
            load_raw: bool = False,
            only_labeled: bool = True,
            logger: logging.Logger | None = None
    ):
        self.cfg = cfg
        self.logger = logger
        self._log = CtxAdapter(logger, {"dataset": getattr(cfg, "name",
                                                           cfg.path.name)}) if logger else None
        self.source_dir = cfg.raw if load_raw else cfg.corrected

        if not self.source_dir.is_dir():
            raise NotADirectoryError(f"{self.source_dir} not found")

        file_loader = Loader(self.source_dir, cfg.video_extensions)
        self.files = file_loader.load()
        if self._log:
            self._log.info(
                f"discovered {len(self.files)} files in {self.source_dir}")

        self.labels = cfg.label_fn()
        if 'id' not in self.labels.columns:
            raise ValueError("label_fn must return DataFrame with an 'id' column")
        self.only_labeled = only_labeled

    def load(self) -> pd.DataFrame:
        df = self._parse_file_records()
        if df.empty:
            if self._log:
                self._log.warning("no files parsed (regex mismatch or empty dir)")
            return df

        before = len(df)
        df = (
            df
            .pipe(self._filter_by_relevant_clips)
            .pipe(self._drop_incomplete_participants)
            .pipe(self._drop_blacklisted)
            .pipe(self._warn_and_filter_unlabeled)
        )

        if self._log:
            n_ids = df["id"].nunique() if not df.empty and "id" in df.columns else 0
            self._log.info(f"final dataset: {n_ids} participants, {len(df)}/{before} files retained")
        return df

    def _parse_file_records(self) -> pd.DataFrame:
        rows = []
        for f in self.files:
            key = clip_key(self.cfg.id_pattern, f.stem)
            if key is None:
                if self._log: self._log.warning(
                    f"could not parse id/clip from '{f.name}', skip")
                continue
            rows.append({
                'id':   key[0],
                'clip': key[1],
                'path': f
            })
        return pd.DataFrame(rows, columns=["id", "clip", "path"])

    def _filter_by_relevant_clips(self, df: pd.DataFrame) -> pd.DataFrame:
        expected = set(self.cfg.parts.keys())
        actual = set(df['clip'])
        bad = actual - expected
        if bad and self._log:
            self._log.warning(f"dropping files with unexpected clips: {sorted(bad)}")
        return df[df['clip'].isin(expected)]

    def _drop_incomplete_participants(self, df: pd.DataFrame) -> pd.DataFrame:
        to_drop = []
        expected = set(self.cfg.parts.keys())
        for pid, grp in df.groupby('id'):
            missing = expected - set(grp['clip'])
            if missing:
                if self._log:
                    self._log.warning(f"id={pid} missing parts {sorted(missing)} → drop participant")
                to_drop.append(pid)
        return df[~df['id'].isin(to_drop)]

    def _drop_blacklisted(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.cfg.blacklist:
            return df
        if self._log: self._log.info(
            f"apply blacklist ({len(self.cfg.blacklist)} ids)")
        return df[~df['id'].isin(self.cfg.blacklist)]

    def _warn_and_filter_unlabeled(self, df: pd.DataFrame) -> pd.DataFrame:
        file_ids  = set(df['id'])
        label_ids = set(self.labels['id'])
        unlabeled = sorted(file_ids - label_ids)
        if unlabeled and self._log:
            self._log.warning(f"[{self.cfg.name}] Files with no labels for IDs: {unlabeled}")
        if self.only_labeled:
            df = df[df['id'].isin(label_ids)]
        return df
