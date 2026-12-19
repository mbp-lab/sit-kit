"""Per-clip observations and descriptive comparisons. No media I/O or acceptance policy."""

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import median
from tempfile import mkstemp
from uuid import uuid4

from .media import _first_video_stream, _safe_ratio, fps_from_meta

PROFILE = "mkvcfr_interp_30"
OUTCOMES = ("validated", "manual_review", "excluded_low_fps", "failed")


class StorageUnavailable(RuntimeError):
    """Keep the previous index as historical evidence until storage is checked."""

    def __init__(self, message, *, reason=None):
        super().__init__(message)
        self.reason = reason


@contextmanager
def temporary_sibling(path: Path):
    """Keep the original suffix for FFmpeg's muxer. Discard unpublished candidates."""
    fd, name = mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def atomic_destination(path: Path):
    with temporary_sibling(path) as tmp:
        yield tmp
        tmp.replace(path)


def positive(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def frame_count(value):
    number = positive(value)
    return int(number) if number and number.is_integer() else None


@dataclass
class ClipResult:
    dataset: str
    sit_version: str
    id: str
    clip: str
    stage: str = "probe"
    outcome: str = ""
    reason: str = ""
    route: str = ""
    probe_hit: bool = False
    override_configured: bool = False
    override_applied: bool = False
    assumed_fps: float | None = None
    warnings: list[str] = field(default_factory=list)
    historical_warnings: list[str] = field(default_factory=list)
    source_frames: int | None = None
    source_frames_origin: str = ""
    source_duration_s: float | None = None
    source_duration_origin: str = ""
    source_fps: float | None = None
    source_fps_origin: str = ""
    source_resolution: str = ""
    output_frames: int | None = None
    output_frames_origin: str = ""
    output_probe_frames: int | None = None
    output_duration_s: float | None = None
    output_duration_origin: str = ""
    output_fps: float | None = None
    output_fps_origin: str = ""
    comparison: str = ""
    peer_count: int = 0
    median_frames: float | None = None
    p10_frames: float | None = None
    p90_frames: float | None = None
    median_duration_s: float | None = None
    median_fps: float | None = None
    difference_pct: float | None = None

    def finish(self, outcome, reason):
        self.outcome, self.reason = outcome, reason

    def measure_source(self, meta):
        # Reporting may use a valid declared fallback even if fps_from_meta cannot.
        video = _first_video_stream(meta)
        width, height = frame_count(video.get("width")), frame_count(video.get("height"))
        if width and height:
            self.source_resolution = f"{width}x{height}"
        for key in ("nb_read_frames", "nb_frames"):
            count = frame_count(video.get(key))
            if count:
                self.source_frames, self.source_frames_origin = count, key
                break
            if key in video:
                self.warnings.append(f"invalid_{key}")
        if not self.source_frames:
            self.warnings.append("missing_source_frames")

        for origin, obj in (("stream", video), ("format", meta.get("format", {}))):
            duration = positive(obj.get("duration"))
            if duration:
                self.source_duration_s, self.source_duration_origin = duration, origin
                break
            if "duration" in obj:
                self.warnings.append(f"invalid_{origin}_duration")
        if not self.source_duration_s:
            self.warnings.append("missing_source_duration")

        for key in ("avg_frame_rate", "r_frame_rate"):
            if key in video and positive(_safe_ratio(video[key])) is None:
                self.warnings.append(f"invalid_{key}")
        fps, self.source_fps_origin = fps_from_meta(meta)
        self.source_fps = positive(fps)

    @property
    def review(self):
        return self.outcome != "validated" or bool(self.warnings)

    def action(self):
        if self.outcome == "manual_review":
            return "Check source timing"
        if self.outcome == "excluded_low_fps":
            return "Review known low FPS exclusion"
        if self.outcome == "failed":
            if "artifact" in self.reason or self.reason in ("duplicate_key", "output_name_collision"):
                return "Check artifact identity"
            return {"probe": "Inspect source probe", "normalize": "Inspect conversion error",
                    "validate": "Inspect output validation"}[self.stage]
        if "source_probe_warning" in self.warnings:
            return "Inspect source probe diagnostics"
        if "output_probe_warning" in self.warnings:
            return "Inspect output probe diagnostics"
        if any(w in self.warnings for w in (
            "decode_warning", "uncertain_output_frames", "output_frame_count_mismatch",
        )):
            return "Check decoded frame count"
        if "encoder_warning" in self.warnings:
            return "Inspect encoder warnings"
        return "Check source timing" if self.warnings else ""

    def csv_row(self, run_id):
        row = asdict(self)
        row["warnings"] = "|".join(self.warnings)
        row["historical_warnings"] = "|".join(self.historical_warnings)
        row["action"] = self.action()
        row["run_id"] = run_id
        if self.outcome == "manual_review":
            row["override_candidate"] = f"({json.dumps(self.id)}, {json.dumps(self.clip)})"
        return row


def _percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lo = math.floor(position)
    hi = math.ceil(position)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def compare(records: list[ClipResult]):
    """Only exceptions need context. A warning-bearing target cannot be its own peer."""
    groups = defaultdict(lambda: defaultdict(list))
    keys = Counter((r.dataset, r.sit_version, r.clip, r.id) for r in records)
    for r in records:
        if (not r.review and not r.override_applied and r.source_fps
                and r.source_frames and r.source_duration_s
                and keys[r.dataset, r.sit_version, r.clip, r.id] == 1):
            profiles = groups[r.dataset, r.sit_version, r.clip]
            profiles[r.source_fps, r.source_resolution].append(r)

    # Compute each distribution once even when many exceptions share a profile.
    distributions = {}
    for r in records:
        if not r.review:
            continue
        profiles = groups[r.dataset, r.sit_version, r.clip]
        matches = [(rate, size) for rate, size in profiles
                   if (not r.source_resolution or r.source_resolution == size)
                   and (r.source_fps is None or r.source_fps == rate)]
        if len(matches) > 1:
            r.comparison = ("inconclusive_multiple_rates" if len({m[0] for m in matches}) > 1
                            else "inconclusive_multiple_resolutions")
            continue
        if not matches:
            r.comparison = "insufficient_no_compatible_peers"
            continue
        profile = matches[0]
        peers = profiles[profile]
        key = (r.dataset, r.sit_version, r.clip, profile)
        if key not in distributions:
            frames = sorted(p.source_frames for p in peers)
            durations = [p.source_duration_s for p in peers]
            distributions[key] = (
                median(frames), round(_percentile(frames, 0.1), 4),
                round(_percentile(frames, 0.9), 4), median(durations),
                min(durations) != max(durations),
            )
        r.peer_count = len(peers)
        r.median_fps = profile[0]
        (r.median_frames, r.p10_frames, r.p90_frames,
         r.median_duration_s, variable_duration) = distributions[key]
        flags = ["descriptive"]
        if r.source_fps is None:
            flags.append("target_rate_unknown")
        if len(peers) == 1:
            flags.append("insufficient_single_peer")
        if variable_duration:
            flags.append("variable_duration")
        if r.source_frames and r.median_frames:
            r.difference_pct = round(100 * (r.source_frames - r.median_frames) / r.median_frames, 4)
        else:
            flags.append("missing_count")
        r.comparison = "|".join(flags)


def _newly_incomplete(records, expected):
    before, after = defaultdict(set), defaultdict(set)
    for row in records:
        before[row.id].add(row.clip)
        if row.outcome == "validated":
            after[row.id].add(row.clip)
    return sum(expected <= clips and not expected <= after[pid] for pid, clips in before.items())


_COLUMNS = ["run_id", *(f.name for f in fields(ClipResult)), "action", "override_candidate"]


class ArtifactWarnings:
    """Keep only diagnostic codes, bound to the exact bytes that produced them."""

    def __init__(self, directory):
        self.path = directory / "normalization_warnings.json"
        self.entries = {}
        self.dirty = False

    @contextmanager
    def recording(self):
        if self.path.is_file():
            self.entries = json.loads(self.path.read_text())
        try:
            yield
        finally:
            if self.dirty:
                with atomic_destination(self.path) as tmp:
                    tmp.write_text(json.dumps(self.entries, sort_keys=True) + "\n")

    def match(self, row, source_hash, output_hash=None):
        # A raw-probe diagnostic belongs to the source alone. Conversion and
        # validation warnings also require a matching output, even on a rebuild.
        identity = [row.dataset, row.sit_version, row.id, row.clip, source_hash, output_hash]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        codes = ("source_probe_warning",) if output_hash is None else (
            "encoder_warning", "output_probe_warning", "decode_warning",
            "uncertain_output_frames", "output_frame_count_mismatch",
        )
        prior = self.entries.get(key, [])
        for code in codes:
            if code in prior and code not in row.warnings:
                row.warnings.append(code)
                row.historical_warnings.append(code)
        current = [code for code in codes if code in row.warnings]
        if current and current != prior:
            self.entries[key] = current
            self.dirty = True


class RunReport:
    """The JSON state is the publication marker. A flushed journal survives hard stops."""

    def __init__(self, cfg):
        self.directory = cfg.processed / "qc"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.run_id = uuid4().hex
        self.dataset = cfg.name
        self.version = cfg.sit_version.name
        self.expected = set(cfg.parts)
        self.history = ArtifactWarnings(self.directory)
        self.storage_check_required = False
        self.storage_reason = None
        self.index_backup_created = False
        self.eligible = self.discovered = None
        self.records: list[ClipResult] = []

    def summary(self, state):
        rows = self.records
        outcomes = Counter(r.outcome for r in rows)
        if state == "completed" and self.eligible != sum(outcomes[k] for k in OUTCOMES):
            raise ValueError("Incomplete normalization accounting")
        return {
            "schema_version": 2, "run_id": self.run_id, "state": state,
            "dataset": self.dataset, "sit_version": self.version, "profile": PROFILE,
            "storage_check_required": self.storage_check_required,
            "storage_reason": self.storage_reason,
            "index_backup_created": self.index_backup_created,
            "discovered": self.discovered, "eligible": self.eligible, "processed": len(rows),
            "pre_normalization_exclusions": (
                self.discovered - self.eligible if self.discovered is not None else None
            ),
            "outcomes": {k: outcomes[k] for k in OUTCOMES},
            "reasons": Counter(r.reason for r in rows),
            "warnings": Counter(w for r in rows for w in r.warnings),
            "warning_clips": sum(bool(r.warnings) for r in rows),
            "review_rows": sum(r.review for r in rows),
            "overrides": {
                "configured": sum(r.override_configured for r in rows),
                "applied": sum(r.override_applied for r in rows),
                "historical_unknown": sum("historical_override_unknown" in r.warnings for r in rows),
            },
            "activity": {
                "probe_hits": sum(r.probe_hit for r in rows),
                "normalized_hits": sum(r.route == "cached" for r in rows),
                "copies": sum(r.route == "copy" and r.stage == "validate" for r in rows),
                "encoder_attempts": sum(r.route == "encode" for r in rows),
                "encoder_failures": sum(r.route == "encode" and r.stage == "normalize" for r in rows),
            },
            "newly_incomplete": (
                _newly_incomplete(rows, self.expected) if state == "completed" else None
            ),
            "comparison": {
                "group_by": ["dataset", "sit_version", "clip", "exact_source_fps",
                             "source_resolution"],
                "percentiles": [10, 50, 90], "method": "linear at (n-1)*p",
                "rounding": "P10, P90 and percent difference to 4 decimal places",
                "interpretation": "Descriptive only. One peer is insufficient. Counts do not "
                                  "establish timing, completeness or synchronization.",
            },
        }

    def write_summary(self, state):
        with atomic_destination(self.directory / "normalization_summary.json") as tmp:
            tmp.write_text(json.dumps(self.summary(state), indent=2, allow_nan=False) + "\n")

    def _write_csvs(self):
        for name in ("normalization_report.csv", "manual_review.csv"):
            with atomic_destination(self.directory / name) as tmp, tmp.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(file, _COLUMNS)
                writer.writeheader()
                for r in self.records:
                    if name == "normalization_report.csv" or r.review:
                        writer.writerow(r.csv_row(self.run_id))

    @contextmanager
    def recording(self):
        self.write_summary("in_progress")
        journal = self.directory / "normalization_partial.csv"
        try:
            self._write_csvs()  # Never present last run's exceptions as current.
            with self.history.recording(), journal.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, _COLUMNS)
                writer.writeheader()

                def append(record):
                    self.records.append(record)
                    writer.writerow(record.csv_row(self.run_id))
                    file.flush()

                yield append
            compare(self.records)
            self._write_csvs()
            journal.unlink()
            self.write_summary("completed")
        except BaseException as error:
            self.storage_check_required = isinstance(error, (StorageUnavailable, NotADirectoryError))
            if isinstance(error, StorageUnavailable):
                self.storage_reason = error.reason
            self.write_summary("interrupted")
            raise
