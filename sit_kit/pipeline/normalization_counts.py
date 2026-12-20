"""Display-only checks on observations from one run. No media or report I/O."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .normalization_qc import ClipResult


FRAME_ORIGINS = ("nb_read_frames", "nb_frames")
RATE_ORIGINS = ("avg_frame_rate", "r_frame_rate", "count_over_duration")
OUTPUT_RATE_ORIGINS = ("avg_frame_rate", "r_frame_rate")
DURATION_ORIGINS = ("stream", "format")

# Manual inspection defaults for fixed-length clips, not scientific acceptance criteria.
OUTPUT_MIN_PEERS = 3
OUTPUT_THRESHOLD_PCT = 5
RAW_MIN_PEERS = 2
SOURCE_MIN_PER_SECOND = 15
INSUFFICIENT_PEERS = "insufficient peers"


def _reference_allowed(row):
    warnings = set(row.warnings) | set(row.historical_warnings)
    return (not row.override_applied and row.assumed_fps is None
            and warnings <= {"missing_source_duration"})


@dataclass(frozen=True)
class OutputCheck:
    row: "ClipResult"
    peers: int | None
    median: float | None = None
    difference_pct: float | None = None
    direction: str = ""
    reason: str = ""


@dataclass
class OutputGroup:
    clip: str
    fps: float | None
    references: list[int] = field(default_factory=list)
    checks: list[OutputCheck] = field(default_factory=list)


@dataclass(frozen=True)
class OutputTotals:
    validated: int
    compared: int
    low: int
    high: int

    @property
    def unassessed(self):
        return self.validated - self.compared

    @property
    def needs_review(self):
        return bool(self.low or self.high or self.unassessed)


def output_totals(groups):
    counts = Counter(check.direction or ("unassessed" if check.reason else "within")
                     for group in groups for check in group.checks)
    n = counts.total()
    return OutputTotals(n, n - counts["unassessed"], counts["Low"], counts["High"])


def _count_issue(row, duplicate):
    warnings = set(row.warnings) | set(row.historical_warnings)
    if duplicate:
        return "duplicate key"
    if "uncertain_output_frames" in warnings:
        return "uncertain decoded count"
    if type(row.output_frames) is not int or row.output_frames <= 0:
        return "missing decoded count"
    if row.output_frames_origin != "nb_read_frames":
        return "unknown count origin"
    if ("output_frame_count_mismatch" in warnings or
            row.output_probe_frames is not None and row.output_probe_frames != row.output_frames):
        return "conflicting probe count"
    return ""


def _check_output(row, group, issue, included):
    counts = group.references
    n = len(counts) - int(included)
    if n < OUTPUT_MIN_PEERS:
        return OutputCheck(row, n if group.fps else None, reason=issue or INSUFFICIENT_PEERS)

    # Skip one occurrence of the target in the sorted distribution. Ties are interchangeable.
    skip = bisect_left(counts, row.output_frames) if included else n
    left, right = (n - 1) // 2, n // 2
    twice = counts[left + (left >= skip)] + counts[right + (right >= skip)]
    if issue:
        return OutputCheck(row, n, twice / 2, reason=issue)

    # Integer cross-products keep the inclusive boundaries exact for half-frame medians.
    change = 100 * (2 * row.output_frames - twice)
    bound = OUTPUT_THRESHOLD_PCT * twice
    direction = "Low" if change <= -bound else "High" if change >= bound else ""
    return OutputCheck(row, n, twice / 2, change / twice, direction)


def compare_outputs(rows):
    """Partition validated targets by actual output FPS. Build each peer pool only once."""
    keys = Counter((r.dataset, r.sit_version, r.clip, r.id) for r in rows)
    groups, targets = {}, []
    for r in rows:
        if r.outcome != "validated":
            continue
        issue = _count_issue(r, keys[r.dataset, r.sit_version, r.clip, r.id] != 1)
        fps = r.output_fps
        if not fps or not isfinite(fps) or fps <= 0:
            issue = issue or "missing or invalid output FPS"
            fps = None
        elif r.output_fps_origin not in OUTPUT_RATE_ORIGINS:
            issue = issue or "unknown output FPS origin"
            fps = None
        key = (r.dataset, r.sit_version, r.clip, fps)
        if key not in groups:
            groups[key] = OutputGroup(r.clip, fps)
        group = groups[key]
        included = not issue and _reference_allowed(r)
        if included:
            group.references.append(r.output_frames)
        targets.append((r, group, issue, included))
    for group in groups.values():
        group.references.sort()
    for row, group, issue, included in targets:
        group.checks.append(_check_output(row, group, issue, included))
    return sorted(groups.values(), key=lambda g: (g.clip, g.fps or 0))


@dataclass(frozen=True)
class SourceCheck:
    """Keep the independent length verdict alongside this same clip's timing evidence."""

    output: OutputCheck
    ratio: Fraction | None = None
    reason: str = ""

    @property
    def sparse(self):
        return self.ratio is not None and self.ratio < SOURCE_MIN_PER_SECOND


def check_source(output):
    row = output.row
    if not all(isinstance(k, str) and k.strip()
               for k in (row.dataset, row.sit_version, row.id, row.clip)):
        return SourceCheck(output, reason="missing clip identity")
    # The output check already validates uniqueness, decoded evidence and output rate.
    # Having too few other people is irrelevant for a within-clip comparison.
    if output.reason and output.reason != INSUFFICIENT_PEERS:
        return SourceCheck(output, reason=f"output: {output.reason}")
    if isinstance(row.output_fps, bool):
        return SourceCheck(output, reason="invalid output FPS")
    warnings = set(row.warnings) | set(row.historical_warnings)
    for code in ("source_probe_warning", "output_probe_warning", "decode_warning"):
        if code in warnings:
            return SourceCheck(output, reason=code)
    if (type(row.source_frames) is not int or row.source_frames <= 0
            or "missing_source_frames" in warnings):
        return SourceCheck(output, reason="missing decoded source count")
    if row.source_frames_origin != "nb_read_frames" or "invalid_nb_read_frames" in warnings:
        return SourceCheck(output, reason="unreliable source count origin")
    # Use the decimal FPS recorded in v2. Avoid rounding either the ratio or a duration
    # before the strict comparison, including for non-integral rates such as 29.97.
    ratio = Fraction(str(row.output_fps)) * row.source_frames / row.output_frames
    return SourceCheck(output, ratio)


@dataclass(frozen=True)
class SourceTotals:
    assessed: int
    unassessed: int
    sparse: int
    ids: int
    repeated: int


def source_totals(checks):
    flagged = defaultdict(set)
    assessed = 0
    for check in checks:
        assessed += check.ratio is not None
        if check.sparse:
            row = check.output.row
            flagged[row.dataset, row.sit_version, row.id].add(row.clip)
    return SourceTotals(assessed, len(checks) - assessed, sum(map(len, flagged.values())),
                        len(flagged), sum(len(clips) > 1 for clips in flagged.values()))


@dataclass(frozen=True)
class RawGroup:
    clip: str
    fps: float
    resolution: str
    origin: str
    n: int
    total: int
    minimum: int
    maximum: int

    @property
    def average(self):
        return self.total / self.n

    def at_most_half(self, frames):
        return 2 * frames * self.n <= self.total


def reference_groups(rows, holds):
    """Match other IDs at the clip level. The reader already checked run, dataset and version."""
    keys = Counter((r.id, r.clip) for r in rows)
    clips = {r.clip for r in holds}
    counts = defaultdict(list)
    for r in rows:
        # A hold and a validation for the same key would be a duplicate, never a peer.
        if r.clip not in clips or r.outcome != "validated" or keys[r.id, r.clip] != 1:
            continue
        if not _reference_allowed(r):
            continue
        if (r.source_frames or 0) <= 0 or r.source_frames_origin not in FRAME_ORIGINS:
            continue
        if (r.source_fps or 0) <= 0 or r.source_fps_origin not in RATE_ORIGINS:
            continue
        counts[r.clip, r.source_fps, r.source_resolution, r.source_frames_origin].append(
            r.source_frames
        )

    by_clip = defaultdict(list)
    for profile, values in sorted(counts.items()):
        group = RawGroup(*profile, len(values), sum(values), min(values), max(values))
        by_clip[group.clip].append(group)

    matches = {}
    for r in holds:
        key = (r.clip, r.source_resolution, r.source_frames_origin)
        if key not in matches:
            matches[key] = tuple(
                g for g in by_clip[r.clip]
                if (not r.source_resolution or r.source_resolution == g.resolution)
                and (not r.source_frames_origin or r.source_frames_origin == g.origin)
            )
        yield matches[key]
