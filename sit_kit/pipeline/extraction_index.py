"""Read the launcher's default normalized index without importing the data loader."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import stat
from typing import NamedTuple

from .normalization_private import _directory


class _Stamp(NamedTuple):
    device: int
    inode: int
    size: int
    modified: int
    changed: int


def _stamp(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a regular file with one link")
    return _Stamp(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata(parent, name):
    try:
        return _stamp(os.stat(name, dir_fd=parent, follow_symlinks=False))
    except FileNotFoundError:
        return None


def _index_stamp(path):
    with _directory(path.parent) as parent:
        return _metadata(parent, path.name)


@contextmanager
def _open_file(path):
    # Pin all parents as well as the leaf. Readers use the descriptor, never reopen a path.
    with _directory(path.parent) as parent:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as stream:
            if not _stamp(os.fstat(stream.fileno())).size:
                raise ValueError("Empty file")
            yield stream


def open_media(path):
    """For opt-in FFprobe only, using an already reconciled normalized path."""
    if path.parent.name != "normalized" or path.suffix != ".mkv":
        raise ValueError("Invalid normalized input")
    return _open_file(path)


def read_index(path):
    """Check all six field types but never read source or probe path columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = ["id", "clip", "norm_path", "ok"]
    with _open_file(path) as stream:
        parquet = pq.ParquetFile(stream)
        schema = parquet.schema_arrow
        if len(schema) != 6 or set(schema.names) != {*columns, "path", "probe_json"}:
            raise ValueError("Unexpected index columns")
        for field in schema:
            if field.name == "ok":
                if not pa.types.is_boolean(field.type):
                    raise ValueError("Invalid validation flag type")
            elif not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                raise ValueError("Invalid index string type")
        table = parquet.read(columns=columns)
    return zip(*(table.column(name).to_pylist() for name in columns), strict=True)


def _media_stamps(directory, files):
    if not files:
        return {}
    try:
        with _directory(directory) as parent:
            stamps = {key: _metadata(parent, path.name) for key, path in files.items()}
    except FileNotFoundError:
        # A missing output folder loses the indexed files, not their QC decisions.
        return dict.fromkeys(files)
    # Different spellings can name one file on case-insensitive volumes.
    identities = [(s.device, s.inode) for s in stamps.values() if s]
    if len(set(identities)) != len(identities):
        raise ValueError("Repeated normalized file")
    return stamps


@dataclass(repr=False)
class ReconciledIndex:
    files: dict[tuple[str, str], Path]
    missing: set[tuple[str, str]]
    _path: Path
    _before: _Stamp | None
    _media: dict

    @property
    def exists(self):
        return self._before is not None

    def stable(self, keys=None):
        """Check the index and either the entire selection or the current job's files."""
        files = self.files if keys is None else {k: self.files[k] for k in keys if k in self.files}
        expected = self._media if keys is None else {k: self._media[k] for k in files}
        try:
            return (self._before == _index_stamp(self._path)
                    and expected == _media_stamps(self._path.parent / "normalized", files))
        except (OSError, ValueError):
            return False


def reconcile_index(processed, summary, rows, index_reader=read_index):
    """Compare exact keys against an already verified v2 pair before inspecting media."""
    dataset = summary["dataset"]
    if "/" in dataset or "\\" in dataset:
        raise ValueError("Unsafe dataset name")
    processed = Path(processed).absolute()
    index = processed / f"index_normalized_{dataset}.parquet"
    before = _index_stamp(index)
    if before is None:
        if summary["eligible"] or rows:
            raise ValueError("Missing index")
        return ReconciledIndex({}, set(), index, None, {})
    if not before.size:
        raise ValueError("Empty index file")

    counts = Counter((r.id, r.clip) for r in rows)
    validated = {(r.id, r.clip) for r in rows if r.outcome == "validated"}
    if any(counts[key] != 1 for key in validated):
        raise ValueError("Ambiguous validated key")

    directory = processed / "normalized"
    files = {}
    for identifier, clip, value, ok in index_reader(index):
        if not all(isinstance(s, str) and s.strip() for s in (identifier, clip, value)):
            raise ValueError("Invalid index value")
        key = identifier, clip
        if ok is not True or key in files:
            raise ValueError("Unvalidated or repeated index key")
        # The writer records a flat <source-stem>.mkv. Do not resolve untrusted paths.
        path = Path(value)
        if (str(path) != value or ".." in path.parts or "\\" in value or "\0" in value
                or path.suffix != ".mkv" or path.absolute().parent != directory):
            raise ValueError("Invalid normalized path")
        files[key] = path.absolute()

    if files.keys() != validated or len(set(files.values())) != len(files):
        raise ValueError("Index and QC disagree or share normalized paths")
    if _index_stamp(index) != before:
        raise ValueError("Index changed during reading")
    media = _media_stamps(directory, files)
    missing = {key for key, info in media.items() if not info or not info.size}
    return ReconciledIndex(files, missing, index, before, media)
