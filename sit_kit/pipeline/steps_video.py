from dataclasses import dataclass
import errno
from functools import cached_property
import json
import logging
from pathlib import Path
import shutil
import subprocess

from .ledger import Ledger
from .media import _first_video_stream, _safe_ratio, ffprobe_json, needs_normalize, sha1_file
from .normalization_qc import (
    PROFILE, ArtifactWarnings, ClipResult, atomic_destination, frame_count, positive, temporary_sibling,
)
from ..utils.logging import CtxAdapter


class ClipError(Exception):
    """Stable public reason for an isolated file problem."""


def _check_meta(meta):
    if (not isinstance(meta, dict) or not isinstance(meta.get("format", {}), dict)
            or not isinstance(meta.get("streams"), list)
            or not all(isinstance(s, dict) for s in meta["streams"])):
        raise ClipError("invalid_metadata")
    if not _first_video_stream(meta):
        raise ClipError("no_video_stream")
    return meta


def _cache_hit(ledger, key, out, *, missing_policy=None):
    """A stem can outlive several input hashes. Only its last writer owns the file."""
    cached = ledger.get(**key)
    if cached and (not cached[1] or Path(cached[1]).absolute() != out.absolute()):
        raise ClipError("artifact_path_mismatch")
    if out.is_symlink():
        raise ClipError("artifact_path_mismatch")
    if not out.exists():
        if cached and cached[0] == "done" and missing_policy is not None and missing_policy():
            raise ClipError("missing_artifact")
        return False
    if not out.is_file() or not out.stat().st_size:
        raise ClipError("invalid_artifact")
    if cached and cached[0] != "done":
        raise ClipError("artifact_failed_status")

    # Use the indexed key prefix. A changed input can replace its own previous
    # conversion, but never silently overwrite an untracked or relocated file.
    rows = ledger.query(
        """SELECT input_hash, artifact, updated_at FROM tasks
           WHERE dataset=? AND id=? AND clip=? AND stage=? AND tool=? AND version=?
             AND status='done' ORDER BY updated_at DESC LIMIT 2""",
        tuple(key[k] for k in ("dataset", "id", "clip", "stage", "tool", "version")),
    )
    if not rows or not rows[0][1] or Path(rows[0][1]).absolute() != out.absolute():
        raise ClipError("unmatched_artifact")
    if len(rows) == 2 and rows[0][2] == rows[1][2]:
        raise ClipError("ambiguous_artifact")
    return cached is not None and rows[0][0] == key["input_hash"]


def _source_hash(src):
    if not src.is_file():
        raise ClipError("missing_source")
    try:
        return sha1_file(src)
    except (FileNotFoundError, PermissionError) as error:
        raise ClipError("unreadable_source") from error


def _read_probe(path):
    try:
        return _check_meta(json.loads(path.read_text()))
    except (FileNotFoundError, PermissionError) as error:
        raise ClipError("unreadable_probe") from error
    except ValueError as error:
        raise ClipError("invalid_metadata") from error


@dataclass
class _VideoStep:
    out_dir: Path
    ledger: Ledger
    dataset_name: str
    logger: logging.Logger | None = None

    def _log(self, record):
        return CtxAdapter(self.logger or logging.getLogger(__name__), {
            "dataset": self.dataset_name, "id": record.id, "clip": record.clip,
        })

    def _fail(self, record, reason, error=None):
        record.finish("failed", reason)
        if self.logger:
            detail = (error.__cause__ or error) if error else ""
            self._log(record).error("%s: %s %s", reason, detail, getattr(error, "stderr", ""))

    def _diagnostic(self, record, code, detail):
        record.warnings.append(code)
        if self.logger:
            self._log(record).warning("%s: %s", code, detail)

    def _metadata(self, path, record, warning):
        return _check_meta(ffprobe_json(
            path, on_diagnostic=lambda detail: self._diagnostic(record, warning, detail)
        ))


@dataclass
class SourceProbe:
    path: Path
    meta: dict
    key: dict
    pending: bool

    def publish(self, ledger):
        if self.pending:
            with atomic_destination(self.path) as tmp:
                tmp.write_text(json.dumps(self.meta, indent=2))
            ledger.upsert(**self.key, status="done", artifact=str(self.path))
            self.pending = False


class ProbeStep(_VideoStep):
    def run_one(self, id_, clip, src: Path, *, record: ClipResult | None = None) -> Path | None:
        record = record or ClipResult(self.dataset_name, "", id_, clip)
        probe = self.prepare(src, record)
        if probe:
            probe.publish(self.ledger)
            return probe.path

    def prepare(self, src: Path, record: ClipResult) -> SourceProbe | None:
        record.stage = "probe"
        out = self.out_dir / f"{src.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            key = dict(dataset=self.dataset_name, id=record.id, clip=record.clip, stage="probe",
                       tool="ffprobe", version="v1", input_hash=_source_hash(src))
            if _cache_hit(self.ledger, key, out):
                meta = _read_probe(out)
                record.probe_hit = True
                self._log(record).info("probe cached")
                return SourceProbe(out, meta, key, pending=False)
            meta = self._metadata(src, record, "source_probe_warning")
            probe = SourceProbe(out, meta, key, pending=True)
            # An old index may still reference this stem. Defer replacing its
            # probe until we have a validated pair or publish an index without it.
            if not out.exists():
                probe.publish(self.ledger)
            self._log(record).info("ffprobe done")
            return probe
        except ClipError as error:
            self._fail(record, str(error), error)
        except ValueError as error:
            self._fail(record, "invalid_metadata", error)
        except subprocess.CalledProcessError as error:
            self._fail(record, "probe_error", error)


def _ffmpeg_command(src, out):
    return [
        "ffmpeg", "-y", "-fflags", "+genpts+bitexact", "-avoid_negative_ts", "make_zero",
        "-i", str(src), "-vf",
        "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=none",
        "-vsync", "cfr", "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-g", "30", "-keyint_min", "30",
        "-metadata:s:v:0", "fps=30", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1",
        str(out),
    ]


@dataclass
class NormalizeStep(_VideoStep):
    force_normalize: list[tuple[str, str]] | None = None
    history: ArtifactWarnings | None = None

    @cached_property
    def _missing_outputs(self):
        # Consult the ledger only on a missing historical hit. A single missing
        # file can be rebuilt as before. Multiple losses need an operator check.
        rows = self.ledger.query(
            """SELECT DISTINCT artifact FROM tasks WHERE dataset=? AND stage='normalize'
               AND tool='ffmpeg' AND version=? AND status='done'""",
            (self.dataset_name, PROFILE),
        )
        return {p for (name,) in rows if name and (p := Path(name)).parent == self.out_dir
                and not p.exists()}

    def run_one(self, id_, clip, src: Path, probe_json: Path | SourceProbe, *,
                record: ClipResult | None = None) -> Path | None:
        record = record or ClipResult(self.dataset_name, "", id_, clip)
        record.stage = "normalize"
        record.override_configured = (id_, clip) in (self.force_normalize or [])
        log = self._log(record)
        out = self.out_dir / f"{src.stem}.mkv"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            probe = probe_json if isinstance(probe_json, SourceProbe) else None
            meta = probe.meta if probe else _read_probe(Path(probe_json))
            record.measure_source(meta)
            source_hash = probe.key["input_hash"] if probe else _source_hash(src)
            if self.history:
                self.history.match(record, source_hash)
            validator = ValidateStep(self.out_dir, self.ledger, self.dataset_name, self.logger,
                                     self.history, source_hash)
            key = dict(dataset=self.dataset_name, id=id_, clip=clip, stage="normalize",
                       tool="ffmpeg", version=PROFILE, input_hash=source_hash)
            if _cache_hit(self.ledger, key, out, missing_policy=lambda: len(self._missing_outputs) > 1):
                record.route = "cached"
                # Historical ledger rows say nothing about override authorization.
                if record.source_fps is None:
                    record.warnings.append("historical_override_unknown")
                elif record.source_fps < 15:
                    record.warnings.append("cached_low_fps")
                log.info("normalize cached")
                if not validator.run_one(id_, clip, out, record=record):
                    return None
                if probe:
                    probe.publish(self.ledger)
                return out

            copy = not needs_normalize(meta)
            if not copy:
                if record.source_fps is None:
                    if not record.override_configured:
                        record.finish("manual_review", "unknown_fps")
                        log.info("unknown FPS, check source timing")
                        return None
                    record.override_applied = True
                    record.assumed_fps = 30.0
                    record.warnings.append("override_applied")
                elif record.source_fps < 15.0:
                    record.finish("excluded_low_fps", "below_minimum_fps")
                    log.info("source FPS %.3f below 15", record.source_fps)
                    return None

            with temporary_sibling(out) as tmp:
                if copy:
                    record.route = "copy"
                    try:
                        shutil.copyfile(src, tmp)
                    except OSError as error:
                        if error.errno in {errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EIO,
                                           errno.EMFILE, errno.ENFILE}:
                            raise
                        raise ClipError("copy_error") from error
                else:
                    record.route = "encode"
                    result = subprocess.run(_ffmpeg_command(src, tmp), check=True,
                                            capture_output=True, text=True)
                    if "warning" in result.stderr.lower():
                        self._diagnostic(record, "encoder_warning", result.stderr)
                if not tmp.is_file() or not tmp.stat().st_size:
                    raise ClipError("missing_output")
                digest = validator.inspect(tmp, record)
                if record.outcome != "validated":
                    return None
                tmp.replace(out)
            if probe:
                probe.publish(self.ledger)
            self.ledger.upsert(**key, status="done", artifact=str(out))
            validator.save(out, digest, record)
            log.info("normalize %s done", record.route)
            return out
        except ClipError as error:
            self._fail(record, str(error), error)
        except (ValueError, TypeError, AttributeError) as error:
            self._fail(record, "invalid_metadata", error)
        except subprocess.CalledProcessError as error:
            diagnostic = (error.stderr or "").lower()
            if any(message in diagnostic for message in (
                "no space left on device", "disk quota exceeded", "read-only file system",
                "unknown encoder", "no such filter",
            )):
                raise
            self._fail(record, "encode_error", error)


@dataclass
class ValidateStep(_VideoStep):
    history: ArtifactWarnings | None = None
    source_hash: str | None = None

    def _stale(self, id_, clip, path, digest):
        # A decodable replacement can still be the wrong recording. Compare the
        # existing validation hash only if it postdates the last conversion.
        prior = self.ledger.query(
            """SELECT stage, input_hash FROM tasks
               WHERE dataset=? AND id=? AND clip=? AND artifact=? AND (
                 (stage='normalize' AND tool='ffmpeg' AND version=? AND status='done') OR
                 (stage='validate' AND tool='decode' AND version='v1' AND status='ok'))
               ORDER BY updated_at DESC LIMIT 1""",
            (self.dataset_name, id_, clip, str(path), PROFILE),
        )
        return bool(prior and prior[0][0] == "validate" and prior[0][1] != digest)

    def run_one(self, id_, clip, normalized: Path, *, record: ClipResult | None = None) -> bool:
        record = record or ClipResult(self.dataset_name, "", id_, clip)
        digest = self.inspect(normalized, record)
        # A cached failure belongs in this run's QC. Upserting "fail" for the
        # same digest would erase the successful identity used by _stale.
        if digest and (record.route != "cached" or record.outcome == "validated"):
            self.save(normalized, digest, record)
        return record.outcome == "validated"

    def inspect(self, normalized: Path, record: ClipResult) -> str | None:
        """Check candidate bytes without logging a temporary path as a final artifact."""
        record.stage = "validate"
        if not normalized.is_file() or not normalized.stat().st_size:
            self._fail(record, "missing_output")
            return None

        try:
            digest = sha1_file(normalized)
        except (FileNotFoundError, PermissionError) as error:
            self._fail(record, "unreadable_output", error)
            return None
        if record.route == "cached" and self._stale(record.id, record.clip, normalized, digest):
            record.route = "cache_rejected"
            self._fail(record, "stale_artifact")
            return None

        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames", "-of",
                 "default=nokey=1:noprint_wrappers=1", str(normalized)],
                check=True, capture_output=True, text=True,
            )
            if result.stderr.strip():
                self._diagnostic(record, "decode_warning", result.stderr)
            count_text = result.stdout.strip()
            record.output_frames = frame_count(count_text)
            if record.output_frames:
                record.output_frames_origin = "nb_read_frames"
            elif count_text and count_text != "0":
                record.warnings.append("uncertain_output_frames")
            meta = self._metadata(normalized, record, "output_probe_warning")
            video = _first_video_stream(meta)
            record.output_probe_frames = frame_count(video.get("nb_read_frames"))
            if (record.output_frames and record.output_probe_frames
                    and record.output_frames != record.output_probe_frames):
                record.warnings.append("output_frame_count_mismatch")
            for key in ("avg_frame_rate", "r_frame_rate"):
                rate = positive(_safe_ratio(video.get(key)))
                if rate:
                    record.output_fps, record.output_fps_origin = rate, key
                    break
            stream_duration = video.get("duration")
            record.output_duration_s = positive(stream_duration or meta.get("format", {}).get("duration"))
            if record.output_duration_s:
                record.output_duration_origin = "stream" if stream_duration else "format"

            # Preserve the original count gate. Non-numeric values such as N/A
            # are reviewable uncertainty, pending a scientific policy decision.
            if not count_text or count_text == "0":
                raise ClipError("no_output_frames")
            if not record.output_fps:
                raise ClipError("missing_output_fps")
            if not record.output_duration_s:
                raise ClipError("missing_output_duration")
            if not video.get("time_base"):
                raise ClipError("missing_time_base")
            if needs_normalize(meta):
                raise ClipError("noncanonical_output")
            record.finish("validated", "validation_passed")
            self._log(record).info("validate ok")
        except ClipError as error:
            self._fail(record, str(error), error)
        except subprocess.CalledProcessError as error:
            self._fail(record, "decode_error" if not record.output_frames else "output_probe_error", error)
        except (ValueError, TypeError, AttributeError) as error:
            self._fail(record, "invalid_output_metadata", error)

        if not normalized.is_file():
            self._fail(record, "missing_output")
            return None
        if self.history and record.outcome == "validated":
            self.history.match(record, self.source_hash, digest)
        return digest

    def save(self, normalized: Path, digest: str, record: ClipResult):
        self.ledger.upsert(dataset=self.dataset_name, id=record.id, clip=record.clip, stage="validate",
                           tool="decode", version="v1", input_hash=digest,
                           status="ok" if record.outcome == "validated" else "fail",
                           artifact=str(normalized))
