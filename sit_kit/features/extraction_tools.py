"""Isolate MBP calls from canonical files and validate their returned CSVs."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from io import TextIOWrapper
from itertools import groupby
import logging
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import stat
from uuid import uuid4

from sit_kit.pipeline.extraction_index import _open_file


class ToolError(Exception):
    """Only fixed, non-identifying reasons may leave the wrapper boundary."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@contextmanager
def _tool_call():
    # MBP can log paths, captured diagnostics and initialization messages. Avoid
    # its basicConfig installing a permanent handler on first import.
    root = logging.getLogger()
    handler = logging.NullHandler()
    previous = root.manager.disable
    root.addHandler(handler)
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            yield
    except ImportError:
        raise ToolError("dependency unavailable") from None
    except (csv.Error, ValueError):
        raise ToolError("malformed result") from None
    except OSError:
        raise ToolError("scratch storage error") from None
    finally:
        logging.disable(previous)
        root.removeHandler(handler)


def _rows(stream):
    """Check widths and raw headers before pandas can rename columns or infer an index."""
    reader = csv.reader(stream, strict=True)
    names = next(reader, None)
    if not names:
        raise ToolError("empty result")
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ToolError("malformed result")
    yield names
    for row in reader:
        if len(row) != len(names):
            raise ToolError("malformed result")
        yield row


def _visual_checks(stream, decoded):
    rows = _rows(stream)
    names = next(rows)
    required = ("frame", "timestamp", "confidence", "success")
    if not set(required) <= set(names):
        raise ToolError("missing signal columns")
    signals = []
    for pattern in (r"AU\d\d_[rc]", r"gaze_angle_[xy]", r"pose_R[xyz]"):
        columns = [i for i, name in enumerate(names) if re.fullmatch(pattern, name)]
        if not columns:
            raise ToolError("missing signal columns")
        signals.extend(columns)

    indices = [names.index(k) for k in required]
    previous_frame = previous_time = None
    irregular_frames = irregular_times = False
    count = failed = 0
    for row in rows:
        frame, timestamp, confidence, success = (float(row[i]) for i in indices)
        if success not in (0, 1) or not isfinite(confidence):
            raise ToolError("malformed result")
        for i in signals:
            if row[i] not in ("", "NA", "N/A"):
                float(row[i])  # Validate the fields without rewriting any measurements.
        expected = (0, 1) if previous_frame is None else (previous_frame + 1,)
        if frame not in expected:
            irregular_frames = True
        if not isfinite(timestamp) or (previous_time is not None and timestamp <= previous_time):
            irregular_times = True
        previous_frame, previous_time = frame, timestamp
        failed += success == 0
        count += 1
    if not count:
        raise ToolError("empty result")
    warnings = []
    if decoded is not None and count != decoded:
        warnings.append(f"frame count mismatch ({count} returned, {decoded} decoded)")
    if irregular_frames:
        warnings.append("irregular frame keys")
    if irregular_times:
        warnings.append("irregular timestamps")
    if failed:
        warnings.append(f"tracking failures ({failed} of {count} rows)")
    return tuple(warnings)


def _functional(stream):
    import pandas as pd

    rows = _rows(stream)
    names = next(rows)
    if set(names).intersection(("id", "part")):
        raise ToolError("malformed result")
    if next(rows, None) is None:
        raise ToolError("empty result")
    if next(rows, None) is not None:
        raise ToolError("ambiguous multi-row result")
    stream.seek(0)
    frame = pd.read_csv(stream)
    if frame.empty or frame.isna().all(axis=None):
        raise ToolError("empty result")
    if list(frame.columns) != names or any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ToolError("malformed result")
    return frame


class Tools:
    """One sequential runner per dataset, rooted in a private temporary directory."""

    def __init__(self, work: Path, face_factory=None, smile_factory=None):
        self.work = work
        self._factories = {"openface": face_factory, "opensmile": smile_factory}
        self._tools = {}
        self._columns = None

    def _initialize(self, name, directory):
        factory = self._factories[name]
        if name == "openface":
            if factory is None:
                from mbp.feature_extraction.open_face import OpenFaceFeatureExtractor as factory
            return factory(directory, correct_timespan=True, aus=True, au_static=True,
                           pose=True, tracked=False, gaze=True)
        if factory is None:
            from mbp.feature_extraction.open_smile import OpenSmileFeatureExtractor as factory
        return factory(directory)

    def _invoke(self, name, directory, path, bounds):
        if name not in self._tools:
            try:
                self._tools[name] = self._initialize(name, directory)
            except Exception:
                self._tools[name] = None
        if self._tools[name] is None:
            raise ToolError("dependency unavailable")
        try:
            return self._tools[name].run(path, **bounds)
        except ImportError:
            self._tools[name] = None
            raise ToolError("dependency unavailable") from None
        except Exception:
            raise ToolError("tool error") from None

    @contextmanager
    def _result(self, name, path, **bounds):
        # Both MBP tools cache by basename. Recreate their private output directory
        # on each call, including after errors, while keeping the initialized model.
        directory = self.work / name
        expected = directory / (path.stem + ".csv")
        directory.mkdir(mode=0o700)
        try:
            output = self._invoke(name, directory, path, bounds)
            if output is None:
                raise ToolError("missing result")
            if not isinstance(output, (str, Path)) or Path(output) != expected:
                raise ToolError("unexpected result path")
            try:
                info = expected.lstat()
            except FileNotFoundError:
                raise ToolError("missing result") from None
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ToolError("unsafe result path")
            if not info.st_size:
                raise ToolError("empty result")
            with _open_file(expected) as raw:
                with TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                    yield expected, stream
        finally:
            shutil.rmtree(directory)

    @_tool_call()
    def face(self, path: Path, decoded_frames: int | None):
        with self._result("openface", path) as (source, stream):
            warnings = _visual_checks(stream, decoded_frames)
            # Keep the original bytes, including any MBP timestamp correction.
            staged = self.work / f"{uuid4().hex}.csv"
            os.fchmod(stream.fileno(), 0o600)
            os.link(source, staged, follow_symlinks=False)
        return staged, warnings

    @_tool_call()
    def turn(self, path: Path, turn):
        with self._result("opensmile", path, start=turn.start, end=turn.end) as (_, stream):
            frame = _functional(stream)
            # Use declared functional names when exposed by the installed wrapper.
            # Otherwise bind this model to its first structurally valid header.
            if self._columns is None:
                model = getattr(self._tools["opensmile"], "_functional_features_setting", None)
                names = getattr(model, "feature_names", None)
                self._columns = (tuple(names) if isinstance(names, (list, tuple)) and names
                                 else tuple(frame.columns))
            if tuple(frame.columns) != self._columns:
                raise ToolError("incompatible feature columns")
            return frame

    @_tool_call()
    def aggregate(self, frames, identifier):
        import pandas as pd

        if not frames:
            raise ToolError("empty result")
        if any(not frame.columns.equals(frames[0][0].columns) for frame, _ in frames):
            raise ToolError("incompatible feature columns")
        # Preserve the original two concatenations, including pandas' dtype handling.
        clips = []
        for _, group in groupby(frames, key=lambda pair: pair[1].clip):
            labeled = [frame.assign(id=identifier, part=turn.label) for frame, turn in group]
            clips.append(pd.concat(labeled, ignore_index=True))
        staged = self.work / f"{uuid4().hex}.csv"
        with staged.open("x", encoding="utf-8", newline="") as stream:
            os.fchmod(stream.fileno(), 0o600)
            pd.concat(clips, ignore_index=True).to_csv(stream, index=False)
        return staged
