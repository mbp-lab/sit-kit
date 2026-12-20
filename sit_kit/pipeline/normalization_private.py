"""Private derived views. Only the completed JSON marker identifies the current run."""

from contextlib import ExitStack, contextmanager, suppress
import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4


_REVIEW = "normalization_review.txt"


def review_header(summary):
    if summary["state"] != "completed":
        raise ValueError("Incomplete run")
    return (f'{json.dumps(summary["dataset"])} | completed | run {json.dumps(summary["run_id"])}'
            f' | protocol {json.dumps(summary["sit_version"])} | SIT-KIT normalization review')


@contextmanager
def _directory(directory, *, export=False):
    # Pin each component. A no-follow flag on the leaf alone permits redirected parents.
    path = Path(directory).absolute()
    if sys.platform == "darwin" and path.parts[1:2] in (("var",), ("tmp",)):
        # macOS spells its temporary roots /var and /tmp. Open their physical names.
        path = Path("/private") / path.relative_to("/")
    # Ancestors may grant traversal without directory listing rights.
    search = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
    with ExitStack() as stack:
        parent = None
        for part in path.parts:
            parent = os.open(part, search | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
            if export:
                try:
                    os.stat(".git", dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise ValueError("Choose a directory outside Git")
        yield parent


def _read(parent, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected a regular file with one link")
        if name == _REVIEW:
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
                raise ValueError("Unexpected review owner or permissions")
            header = stream.readline(4096)
            if not header.endswith(b"\n") or info.st_size <= len(header):
                raise ValueError("Incomplete review")
            return info, header.decode("utf-8").removesuffix("\n")
        return json.load(stream)


def _remove(parent, name, original):
    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not os.path.samestat(original, current):
        raise ValueError("File changed before cleanup")
    os.unlink(name, dir_fd=parent)


def retire_review(directory, dataset, version):
    """Before a new run, remove only a recognized view of the preceding completed run."""
    with _directory(directory) as parent:
        try:
            info, header = _read(parent, _REVIEW)
        except FileNotFoundError:
            return
        previous = _read(parent, "normalization_summary.json")
        if (previous["dataset"] != dataset or previous["sit_version"] != version
                or header != review_header(previous)):
            raise ValueError("Unrecognized review")
        _remove(parent, _REVIEW, info)


def review_available(directory, summary):
    """A missing or stale derived view does not invalidate a saved CSV/JSON pair."""
    try:
        with _directory(directory) as parent:
            _, header = _read(parent, _REVIEW)
            return (header == review_header(summary)
                    and _read(parent, "normalization_summary.json") == summary)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, AttributeError,
            NotImplementedError):
        return False


def _publish(parent, name, text, summary=None, *, verify=None):
    # A same-directory hard link exposes complete bytes atomically and refuses any
    # existing destination, including a symlink created while we were writing.
    tmp = f".{uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp, flags, 0o600, dir_fd=parent)
    info = os.fstat(fd)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(fd, 0o600)
            stream.write(text.rstrip("\n") + "\n")
        if summary is not None and _read(parent, "normalization_summary.json") != summary:
            raise ValueError("Run changed before publication")
        if verify is not None:
            verify()
        os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
    finally:
        _remove(parent, tmp, info)
    if summary is not None:
        try:
            if _read(parent, "normalization_summary.json") != summary:
                raise ValueError("Run changed during publication")
        except BaseException:
            _remove(parent, name, info)
            raise


def publish_review(directory, summary, text):
    if not text.startswith(review_header(summary) + "\n"):
        raise ValueError("Review header does not match the run")
    with _directory(directory) as parent:
        _publish(parent, _REVIEW, text, summary)
    return Path(directory) / _REVIEW


def export_review(directory, text, *, verify=None):
    """Create one new private directory per explicit export. Never reuse an old one."""
    folder = f"review-{uuid4().hex}"
    with _directory(directory, export=True) as parent:
        os.mkdir(folder, mode=0o700, dir_fd=parent)
        try:
            child = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            try:
                os.fchmod(child, 0o700)
                _publish(child, "review.txt", text, verify=verify)
            finally:
                os.close(child)
        except BaseException:
            with suppress(OSError):
                os.rmdir(folder, dir_fd=parent)
            raise
    return Path(directory) / folder / "review.txt"
