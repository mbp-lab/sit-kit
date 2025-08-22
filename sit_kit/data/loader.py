import re
import logging
import pandas as pd

from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, List, Pattern

from mbp.preprocessing.loader import Loader

from sit_kit.data.types import SITVersion, SIT_PARTS, Part


logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%d-%b-%y %H:%M:%S',
    level=logging.NOTSET
)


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
            only_labeled: bool = True
    ):
        self.cfg = cfg
        self.source_dir = cfg.raw if load_raw else cfg.corrected
        if not self.source_dir.is_dir():
            raise NotADirectoryError(f"{self.source_dir} not found")
        file_loader = Loader(self.source_dir, cfg.video_extensions)
        self.files = file_loader.load()
        logging.info(f"[{cfg.name}] found {len(self.files)} files...")

        self.labels = cfg.label_fn()
        if 'id' not in self.labels.columns:
            raise ValueError("label_fn must return DataFrame with an 'id' column")
        self.only_labeled = only_labeled

    def load(self) -> pd.DataFrame:
        df = self._parse_file_records()
        if df.empty:
            logging.warning(f"[{self.cfg.name}] no files parsed at all.")
            return df

        df = (
            df
            .pipe(self._filter_by_relevant_clips)
            .pipe(self._drop_incomplete_participants)
            .pipe(self._drop_blacklisted)
            .pipe(self._warn_and_filter_unlabeled)
        )

        logging.info(
            f"[{self.cfg.name}] final dataset: {df['id'].nunique()} participants")
        return df

    def _parse_file_records(self) -> pd.DataFrame:
        rows = []
        for f in self.files:
            m = self.cfg.id_pattern.match(f.stem)
            if not m:
                logging.warning(f"Could not parse id/clip from {f.stem}, skip")
                continue
            rows.append({
                'id':   m.group('id').strip(),
                'clip': m.group('clip'),
                'path': f
            })
        return pd.DataFrame(rows)

    def _filter_by_relevant_clips(self, df: pd.DataFrame) -> pd.DataFrame:
        expected = set(self.cfg.parts.keys())
        actual = set(df['clip'])
        bad = actual - expected
        if bad:
            logging.warning(f"[{self.cfg.name}] dropping files with clips: {bad}")
        return df[df['clip'].isin(expected)]

    def _drop_incomplete_participants(self, df: pd.DataFrame) -> pd.DataFrame:
        to_drop = []
        expected = set(self.cfg.parts.keys())
        for pid, grp in df.groupby('id'):
            missing = expected - set(grp['clip'])
            if missing:
                logging.warning(f"[{self.cfg.name}] id={pid} missing parts {missing}, skipping")
                to_drop.append(pid)
        return df[~df['id'].isin(to_drop)]

    def _drop_blacklisted(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.cfg.blacklist:
            return df
        return df[~df['id'].isin(self.cfg.blacklist)]

    def _warn_and_filter_unlabeled(self, df: pd.DataFrame) -> pd.DataFrame:
        file_ids  = set(df['id'])
        label_ids = set(self.labels['id'])
        unlabeled = sorted(file_ids - label_ids)
        if unlabeled:
            logging.warning(f"[{self.cfg.name}] Files with no labels for IDs: {unlabeled}")
        if self.only_labeled:
            df = df[df['id'].isin(label_ids)]
        return df
