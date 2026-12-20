"""Conservative access to the existing normalization ledger and feature files."""

from collections import defaultdict
from contextlib import suppress
import os
from pathlib import Path
import sqlite3
import stat
import time

from sit_kit.pipeline.extraction_index import _index_stamp, _stamp
from sit_kit.pipeline.normalization_private import _directory, _remove


EXISTING = "existing, coverage unverified"
_VERSION = "v1"
_HASH = "N/A"


class StoreError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _regular(info):
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _ledger_identity(path):
    with _directory(path.parent) as parent:
        info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not _regular(info) or not info.st_size:
            raise ValueError
        for suffix in ("-wal", "-shm", "-journal"):
            with suppress(FileNotFoundError):
                if not _regular(os.stat(path.name + suffix, dir_fd=parent, follow_symlinks=False)):
                    raise ValueError
        return info.st_dev, info.st_ino


def _install(processed, target, source):
    """Expose complete bytes without replacing even a dangling link at the destination."""
    relative = source.absolute().relative_to(processed)
    if (len(relative.parts) < 2 or not relative.parts[0].startswith(".extract-")
            or ".." in relative.parts):
        raise ValueError
    for folder in (target.parent.parent, target.parent):
        with _directory(folder.parent) as parent, suppress(FileExistsError):
            os.mkdir(folder.name, 0o700, dir_fd=parent)
    with _directory(source.parent) as scratch, _directory(target.parent) as dest:
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        with os.fdopen(os.open(source.name, flags, dir_fd=scratch), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not _regular(info) or not info.st_size:
                raise ValueError
            os.fchmod(stream.fileno(), 0o600)
            os.link(source.name, target.name, src_dir_fd=scratch, dst_dir_fd=dest,
                    follow_symlinks=False)
            _remove(scratch, source.name, info)
            with _directory(target.parent) as current:
                final = os.stat(target.name, dir_fd=current, follow_symlinks=False)
                if not os.path.samestat(info, final) or not _regular(final):
                    raise ValueError
                return _stamp(final)


class Store:
    """Never initialize or upsert a ledger while inspecting historical results."""

    def __init__(self, processed: Path, dataset: str):
        self.processed = processed.absolute()
        self.dataset = dataset
        self.path = self.processed / "ledger.sqlite"
        self.db = None

    def __enter__(self):
        try:
            self._version = None
            self._confirmed = {}
            self.identity = _ledger_identity(self.path)
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)
            schema = {r[1]: r[5] for r in self.db.execute("PRAGMA table_info(tasks)")}
            keys = ("dataset", "id", "clip", "stage", "tool", "version", "input_hash")
            expected = {name: position for position, name in enumerate(keys, 1)}
            if (not {"status", "artifact", "created_at", "updated_at"} <= schema.keys()
                    or {k: v for k, v in schema.items() if v} != expected):
                raise ValueError
            self._refresh()
        except (OSError, sqlite3.Error, ValueError, StoreError):
            if self.db is not None:
                self.db.close()
            raise StoreError("ledger unavailable or invalid") from None
        return self

    def __exit__(self, *exc):
        self.db.close()

    def _remember(self, dataset, tool, identifier, clip, version, digest, status, artifact):
        # A nonstandard speech clip key is still visible to the per-ID loader.
        key = dataset, tool, identifier, "*" if tool == "opensmile" else clip
        self._tasks[key].append((clip, version, digest, status, artifact))
        if isinstance(artifact, str) and artifact:
            self._owners[os.path.abspath(artifact)].add(key)

    def _check_ledger(self):
        try:
            if _ledger_identity(self.path) != self.identity:
                raise ValueError
        except (OSError, ValueError):
            raise StoreError("ledger changed or unavailable") from None

    def _refresh(self):
        # data_version changes for commits on other connections. Avoid scanning all
        # tasks for each new clip while still checking competing publishers.
        self._check_ledger()
        try:
            version, = self.db.execute("PRAGMA data_version").fetchone()
            if self._version != version:
                self._tasks = defaultdict(list)
                self._owners = defaultdict(set)
                for row in self.db.execute("""
                    SELECT dataset, tool, id, clip, version, input_hash, status, artifact
                    FROM tasks WHERE stage='extract'
                """):
                    self._remember(*row)
                self._version = version
        except sqlite3.Error:
            raise StoreError("ledger unavailable or invalid") from None

    def history(self, tool, identifier, clip, target):
        """Return None only if this logical task and destination are both unused."""
        self._refresh()
        if (tool not in ("openface", "opensmile")
                or target.absolute().parent != self.processed / "features" / tool
                or target.suffix != ".csv" or "\\" in target.name or "\0" in target.name
                or (tool == "opensmile" and (clip != "*" or target.name != f"{identifier}.csv"))):
            return "unsafe feature destination"
        key = self.dataset, tool, identifier, clip
        rows = self._tasks.get(key, [])
        if len(rows) > 1:
            return "ambiguous task history"
        if self._owners.get(os.path.abspath(target), set()) - {key}:
            return "conflicting artifact owner"
        try:
            with _directory(target.parent) as parent:
                info = os.stat(target.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            info = None
        except OSError:
            return "unsafe or inaccessible feature directory"
        if info and not _regular(info):
            return "unsafe feature destination"
        if not rows:
            return "orphan destination" if info else None
        prior_clip, version, digest, status, artifact = rows[0]
        if prior_clip != clip:
            return "conflicting speech task key"
        if (version, digest) != (_VERSION, _HASH):
            return "stale task version or inputs"
        if status == "failed":
            return "failed task with file" if info else "failed task without file"
        if status != "done":
            return "conflicting task status"
        if not isinstance(artifact, str) or Path(artifact).absolute() != target.absolute():
            return "conflicting artifact path"
        if not info or not info.st_size:
            return "missing or empty artifact"
        self._confirmed[key] = (target, _stamp(info), rows[0])
        return EXISTING

    def changed_artifacts(self):
        """One final pass over only the artifacts counted as fresh or preserved."""
        self._refresh()
        for key, (target, original, row) in self._confirmed.items():
            try:
                if (self._tasks[key] == [row] and self._owners[os.path.abspath(target)] == {key}
                        and _index_stamp(target) == original):
                    continue
            except (OSError, ValueError):
                pass
            yield key[1:]

    def publish(self, tool, identifier, clip, target, source, verify):
        """One insert after publication. A ledger failure leaves a visible orphan."""
        installed = False
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                conflict = self.history(tool, identifier, clip, target)
                if conflict is not None:
                    raise StoreError("history or destination changed before publication")
                verify()
                self._check_ledger()
                try:
                    original = _install(self.processed, target, source)
                except (OSError, ValueError):
                    raise StoreError("feature publication failed") from None
                installed = True
                now = time.time()
                row = self.dataset, tool, identifier, clip, _VERSION, _HASH, "done", str(target)
                recorded = self.db.execute("""
                    INSERT INTO tasks (dataset,tool,id,clip,version,input_hash,status,artifact,
                                       stage,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,'extract',?,?)
                """, (*row, now, now))
                if recorded.rowcount != 1:
                    raise StoreError("file published but ledger update failed")
                self._check_ledger()
        except sqlite3.Error:
            if installed:
                raise StoreError("file published but ledger update failed") from None
            raise StoreError("ledger unavailable for publication") from None
        self._remember(*row)
        key = self.dataset, tool, identifier, clip
        self._confirmed[key] = (target, original, self._tasks[key][0])
