"""Extraction outcomes and private, per-run evidence. No scientific CSV fields."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from json import dumps as quote
import os
import re
import stat
from uuid import uuid4

from sit_kit.pipeline.extraction_inputs import Turn
from sit_kit.pipeline.normalization_console import dataset_label
from sit_kit.pipeline.normalization_private import _directory, _publish


LATEST = "extraction_review.txt"


@dataclass(repr=False)
class Outcome:
    id: str
    clip: str
    turn: Turn | None = None
    status: str = "not run"
    reason: str = ""
    warnings: tuple[str, ...] = ()
    audio: str | None = None

    def record(self, status, reason=""):
        self.status, self.reason = status, reason


def _counts(units, success):
    counts = Counter(unit.status for unit in units)
    first = f"{counts.pop(success, 0)}/{len(units)} {success}"
    return ", ".join([first, *(f"{v} {k}" for k, v in sorted(counts.items()))])


def _exception(unit):
    key = f"clip {quote(unit.clip)}" if unit.clip != "*" else "aggregate"
    t = unit.turn
    if t:
        bounds = (f"{t.start if t.start is not None else 'beginning'} to "
                  f"{t.end if t.end is not None else 'end'}")
        key += f" | {t.speaker} #{t.ordinal} {quote(t.label)} | {bounds} s"
    action = {
        "conflict": "inspect ledger and destination before reuse",
        "existing": "verify provenance and coverage separately",
        "missing": "check normalization, media and timing",
        "deferred": "review required clips",
        "failed": "inspect tool and storage before rerunning",
        "unavailable": "check installation and runtime access",
        "partial": "review missing turns before using speech features",
        "new": "inspect frame and tracking evidence",
        "not run": "check the stopped run",
    }.get(unit.status, "review the input")
    return f"  {key} | {unit.status} | {unit.reason or ', '.join(unit.warnings)} | {action}"


class Run:
    """One unit per required visual key, scheduled turn and eligible ID."""

    def __init__(self, assessment, full_protocol):
        self.run_id = uuid4().hex
        summary = assessment.pair.summary
        self.dataset = summary["dataset"]
        self.normalization_run_id = summary["run_id"]
        self.scope = "full protocol" if full_protocol else "available clips"
        self.state = "running"
        self.problem = ""
        self.saved = False
        self.files = len(assessment.index.files) - len(assessment.index.missing)
        self.validated = len(assessment.index.files)
        self.people = Counter(p.status for p in assessment.participants.values())
        self.visual = {}
        self.turns = {}
        # Dict order is Parquet order. Only append withheld keys after the surviving files.
        clips = {(c.id, c.clip): c for c in assessment.clips}
        for key in dict.fromkeys([*assessment.index.files, *clips]):
            c = clips[key]
            self.visual[key] = Outcome(*key)
            self.turns.setdefault(c.id, []).extend(Outcome(*key, turn=t) for t in c.turns)
        self.speech = {pid: Outcome(pid, "*") for pid in self.turns}
        self.audio = Counter()
        s, o = assessment.review.sources, assessment.review.outputs
        self.qc = (f"Source | {s.sparse} sparse, {s.unassessed} unassessed. "
                   f"Output | {o.low} low, {o.high} high, {o.unassessed} unassessed. "
                   f"{summary['warning_clips']} eligible rows with QC warnings.")

    @property
    def intervals(self):
        return [t for group in self.turns.values() for t in group]

    def finish(self):
        states = {u.status for u in (*self.visual.values(), *self.intervals, *self.speech.values())}
        if states & {"unavailable", "failed", "not run"}:
            self.state = "execution errors"
        elif not states or states - {"new", "successful", "complete", "no speech"}:
            self.state = "incomplete"
        else:
            self.state = "complete"

    @property
    def exit_code(self):
        if self.state == "interrupted":
            return 130
        return 0 if self.saved and self.state == "complete" else 1

    def summary(self):
        people = self.people
        yield (f"{dataset_label(self.dataset)} | {self.scope} | {self.state} | "
               f"{people['complete']} QC-complete IDs, {people['partial']} partial, "
               f"{people['none']} with none validated | {self.validated} validated, "
               f"{self.files}/{len(self.visual)} files available")
        visual = _counts(list(self.visual.values()), "new")
        flags = sum(bool(unit.warnings) for unit in self.visual.values())
        yield f"OpenFace clips | {visual}" + (f" | {flags} with warnings" if flags else "")
        yield f"openSMILE turns | {_counts(self.intervals, 'successful')}"
        yield f"openSMILE IDs | {_counts(list(self.speech.values()), 'complete')}"
        if self.audio:
            yield "Audio files checked | " + ", ".join(f"{n} {k}" for k, n in self.audio.items())
        if any(u.status == "existing" for u in (*self.visual.values(), *self.speech.values())):
            yield "Historical artifacts | existing, coverage unverified."
        if self.problem:
            yield self.problem

    def private(self):
        yield f"SIT-KIT extraction | {self.run_id} | {self.state}"
        yield (f"Normalization {self.normalization_run_id} | {quote(self.dataset)} | {self.scope}")
        yield "Exceptions and next actions"
        by_id = {pid: [] for pid in self.speech}
        for unit in self.visual.values():
            if unit.status not in ("new", "existing") or unit.warnings:
                by_id[unit.id].append(unit)
        for pid, group in self.turns.items():
            speech = self.speech[pid]
            if speech.status not in ("complete", "no speech", "existing"):
                by_id[pid].append(speech)
            if speech.status not in ("existing", "conflict", "deferred", "not run"):
                by_id[pid].extend(t for t in group if t.status != "successful")
        if self.problem:
            yield self.problem
        if not any(by_id.values()):
            yield "  No individual exceptions recorded."
        for pid, issues in by_id.items():
            if issues:
                yield f"ID {quote(pid)}"
                yield from map(_exception, issues)
        yield "Coverage and warnings"
        yield from self.summary()
        yield self.qc
        uncertain = sum("timing unassessed" in t.warnings for t in self.intervals)
        if uncertain:
            yield f"{uncertain} turns with timing unassessed. Review interval coverage."
        yield "A stream or returned row does not establish audible speech."
        yield "Preparation can still read historical done rows. Verify selection independently."

    def evidence(self, review):
        return {
            "run_id": self.run_id, "normalization_run_id": self.normalization_run_id,
            "dataset": self.dataset, "scope": self.scope, "state": self.state,
            "review": review, "audio_files": self.audio, "participants": self.people,
            "files_available": self.files, "validated": self.validated,
            "visual": [asdict(u) for u in self.visual.values()],
            "turns": [asdict(u) for u in self.intervals],
            "aggregates": [asdict(u) for u in self.speech.values()],
        }


def _private_text(parent, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), encoding="utf-8") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError("Unexpected report")
        return file.read()


def current_review(directory):
    """Recognize only a previous private text backed by its exact run record."""
    with _directory(directory) as parent:
        try:
            text = _private_text(parent, LATEST)
        except FileNotFoundError:
            return None
        match = re.match(r"SIT-KIT extraction \| ([0-9a-f]{32}) \| ", text)
        if not match:
            raise ValueError("Unrecognized report")
        run_id = match.group(1)
        record = json.loads(_private_text(parent, f"extraction-{run_id}.json"))
        if record["run_id"] != run_id or record["review"] != text:
            raise ValueError("Inconsistent report")
        return run_id


def publish_review(directory, run, previous, verify):
    """Keep immutable per-run evidence. Replace only the recognized latest view, last."""
    review = "\n".join(run.private()) + "\n"
    record = json.dumps(run.evidence(review), allow_nan=False)
    tmp = f".{run.run_id}.review"
    with _directory(directory) as parent:
        _publish(parent, f"extraction-{run.run_id}.json", record, verify=verify)
        if previous is None:
            # A file arriving during the first run must never be overwritten.
            _publish(parent, LATEST, review, verify=verify)
            run.saved = True
            return
        _publish(parent, tmp, review)
        try:
            verify()
            if current_review(directory) != previous:
                raise ValueError("Review changed")
            os.replace(tmp, LATEST, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            os.unlink(tmp, dir_fd=parent)
            raise
    run.saved = True
