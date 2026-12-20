"""Read-only assessment of the normalized inputs selected by today's extractor."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import subprocess

from sit_kit.clip_identity import clip_key

from .extraction_index import ReconciledIndex, open_media, read_index, reconcile_index
from .normalization_private import _directory
from .normalization_review import Review
from .review_normalization import _Pair, _read_pair


class Unavailable(ValueError):
    """Only fixed, non-identifying messages may cross the CLI boundary."""


@dataclass(frozen=True)
class Turn:
    clip: str
    ordinal: int
    label: str
    speaker: str
    start: float | None
    end: float | None


@dataclass(frozen=True)
class Participant:
    status: str
    missing: tuple[str, ...] | None


@dataclass(frozen=True, repr=False)
class ClipInput:
    id: str
    clip: str
    indexed: bool
    turns: tuple[Turn, ...]
    audio: str
    outside: tuple[int, ...] | None
    issues: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(repr=False)
class Assessment:
    pair: _Pair
    index: ReconciledIndex
    review: Review
    schedule: dict[str, tuple[Turn, ...]] | None
    participants: dict[str, Participant]
    clips: list[ClipInput]
    audio_requested: bool
    pattern: object | None

    def stable(self):
        return self.index.stable() and self.pair.stable()

    @property
    def inspection_ok(self):
        """Review findings alone do not mean the requested inspection failed."""
        return (self.schedule is not None and not self.index.missing
                and all(c.audio != "check failed" for c in self.clips))


def _schedule(parts):
    if not parts:
        return None
    if not isinstance(parts, Mapping):
        raise ValueError
    schedule = {}
    for clip, intervals in parts.items():
        if not isinstance(clip, str) or not clip.strip() or not isinstance(intervals, (list, tuple)):
            raise ValueError
        turns = []
        # Ordinals refer to the full clip plan, even when labels repeat.
        for ordinal, part in enumerate(intervals, 1):
            if not all(isinstance(s, str) and s.strip() for s in (part.name, part.speaker)):
                raise ValueError
            if part.speaker != "participant":
                if part.speaker.strip().casefold() == "participant":
                    raise ValueError
                continue
            for value in (part.start, part.end):
                if value is not None and (type(value) not in (float, int)
                                          or not isfinite(value) or value < 0):
                    raise ValueError
            if part.end is not None and part.end <= (part.start or 0):
                raise ValueError
            turns.append(Turn(clip, ordinal, part.name, part.speaker, part.start, part.end))
        schedule[clip] = tuple(turns)
    return schedule


def _participants(pair, schedule):
    eligible, valid = defaultdict(set), defaultdict(set)
    for row in pair.rows:
        eligible[row.id].add(row.clip)
        if row.outcome == "validated":
            valid[row.id].add(row.clip)
    if schedule is None:
        return {key: Participant("unknown", None) for key in eligible}

    # The loader required the whole plan before QC. Count each key once, including
    # duplicate-key failures, and reconcile the same loss as _newly_incomplete.
    result = {}
    for key, clips in eligible.items():
        if clips != schedule.keys():
            raise ValueError
        missing = tuple(clip for clip in schedule if clip not in valid[key])
        status = "complete" if not missing else "partial" if valid[key] else "none"
        result[key] = Participant(status, missing)
    if sum(bool(p.missing) for p in result.values()) != pair.summary["newly_incomplete"]:
        raise ValueError
    return result


def probe_audio(path):
    """Return a boolean for interpretable metadata. The caller handles probe failures."""
    # stdin pins the already checked local file. No untrusted pathname or URL is passed
    # to FFprobe. Limit demuxing to normalized Matroska and do not request frame counts.
    command = ["ffprobe", "-v", "error", "-protocol_whitelist", "pipe", "-f", "matroska",
               "-show_entries", "stream=codec_type", "-of", "json", "-i", "pipe:0"]
    with open_media(path) as stream:
        result = subprocess.run(command, stdin=stream, timeout=15, capture_output=True, check=True)
    if result.returncode or result.stderr.strip():
        return None
    streams = json.loads(result.stdout)["streams"]
    if not isinstance(streams, list):
        return None
    kinds = [s["codec_type"] for s in streams]
    if "video" not in kinds or any(k not in ("video", "audio", "subtitle", "data", "attachment")
                                  for k in kinds):
        return None
    return "audio" in kinds


def _audio_status(index, key, turns, requested, probe):
    if turns is None:
        return "unknown plan"
    if not turns:
        return "no scheduled turns"
    if key not in index.files or key in index.missing:
        return "input missing"
    if not requested:
        return "not requested"
    try:
        found = probe(index.files[key])
    except Exception:
        # A failed tool or malformed response supplies no evidence about the stream.
        return "check failed"
    if type(found) is not bool:
        return "check failed"
    return "present" if found else "absent"


def _outside(row, turns):
    # A container duration may include other streams. It can flag a turn beyond
    # the whole container, but cannot establish that the speech track covers it.
    seconds = row.output_duration_s
    if (not seconds or row.output_duration_origin not in ("stream", "format")
            or "output_probe_warning" in row.warnings):
        return None
    return tuple(t.ordinal for t in turns if (t.start or 0) >= seconds
                 or t.end is not None and t.end > seconds)


def _clips(review, index, schedule, check_audio, probe):
    issues = defaultdict(list)
    warnings = defaultdict(set)
    for row in review.rows:
        key = row.id, row.clip
        warnings[key].update(row.warnings)
        if row.outcome != "validated":
            reason = f"{row.outcome} ({row.reason})"
            if reason not in issues[key]:
                issues[key].append(reason)
    for check in review.checks:
        out = check.output
        key = out.row.id, out.row.clip
        if check.sparse:
            issues[key].append("sparse source")
        if check.reason:
            issues[key].append(f"source unassessed ({check.reason})")
        if out.direction:
            issues[key].append(f"{out.direction.lower()} output length")
        if out.reason:
            issues[key].append(f"length unassessed ({out.reason})")

    # One result per distinct eligible key. Never call the probe once per interval.
    unique = {(row.id, row.clip): row for row in review.rows}
    for key, row in sorted(unique.items()):
        turns = schedule[row.clip] if schedule is not None else None
        indexed = key in index.files
        if key in index.missing:
            issues[key].append("indexed file missing or empty")
        audio = _audio_status(index, key, turns, check_audio, probe)
        if audio in ("absent", "check failed"):
            issues[key].append("audio " + audio)
        outside = _outside(row, turns) if indexed and turns else ()
        if outside:
            issues[key].append("turn outside reported duration")
        yield ClipInput(*key, indexed, turns or (), audio, outside, tuple(issues[key]),
                        tuple(sorted(warnings[key])))


def assess(cfg, *, check_audio=False, index_reader=read_index, audio_probe=probe_audio):
    """Inspect one explicit configuration. No registry, loader, ledger or extractor needed.

    cfg supplies name, sit_version.name, processed and the effective parts mapping.
    The returned object is private. Raise Unavailable on inconsistent evidence.
    """
    try:
        processed = Path(cfg.processed)
        with _directory(processed / "qc"):
            pair = _read_pair(processed / "qc")
        if (pair.summary["dataset"] != cfg.name
                or pair.summary["sit_version"] != cfg.sit_version.name or not pair.stable()):
            raise ValueError
        review = Review(pair.summary, pair.rows)
    except Exception:
        raise Unavailable("check completed QC pair, dataset and version") from None
    try:
        schedule = _schedule(getattr(cfg, "parts", None))
        people = _participants(pair, schedule)
    except Exception:
        raise Unavailable("protocol plan and QC eligibility disagree or plan is invalid") from None
    try:
        index = reconcile_index(processed, pair.summary, pair.rows, index_reader)
    except ImportError:
        raise Unavailable("Parquet reader unavailable") from None
    except Exception:
        raise Unavailable("check default index, validated keys and normalized paths") from None
    pattern = getattr(cfg, "id_pattern", None)
    if pattern is not None:
        try:
            if not callable(pattern.match) or any(
                    clip_key(pattern, path.stem) != key for key, path in index.files.items()):
                raise ValueError
        except Exception:
            raise Unavailable("review normalized stem identity and configured pattern") from None
    if check_audio and (not index.stable() or not pair.stable()):
        raise Unavailable("inputs changed during verification")
    clips = list(_clips(review, index, schedule, check_audio, audio_probe))
    result = Assessment(pair, index, review, schedule, people, clips, check_audio, pattern)
    if not result.stable():
        raise Unavailable("inputs changed during inspection")
    return result
