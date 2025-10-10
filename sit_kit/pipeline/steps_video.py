from dataclasses import dataclass
from pathlib import Path
import json, subprocess, logging
from .ledger import Ledger
from .media import ffprobe_json, sha1_file, needs_normalize, fps_from_meta
from ..utils.logging import CtxAdapter


@dataclass
class ProbeStep:
    out_dir: Path
    ledger: Ledger
    dataset_name: str
    logger: logging.Logger | None = None  

    def run_one(self, id_, clip, src: Path):
        log = CtxAdapter(self.logger, {"dataset": self.dataset_name, "id": id_,
                                       "clip": clip}) if self.logger else None
        out = self.out_dir / f"{src.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        h = sha1_file(src)
        row_key = dict(dataset=self.dataset_name, id=id_, clip=clip,
                       stage="probe", tool="ffprobe", version="v1", input_hash=h)
        cached = self.ledger.get(**row_key)
        if cached and Path(cached[1]).exists():
            if log: log.info(f"probe cached → {out.name}")
            return out
        if log: log.info("ffprobe start")
        meta = ffprobe_json(src)
        out.write_text(json.dumps(meta, indent=2))
        self.ledger.upsert(**row_key, status="done", artifact=str(out))
        if log: log.info("ffprobe done")
        return out


@dataclass
class NormalizeStep:
    out_dir: Path
    ledger: Ledger
    dataset_name: str
    logger: logging.Logger | None = None

    def run_one(self, id_, clip, src: Path, probe_json: Path):
        log = CtxAdapter(self.logger, {"dataset": self.dataset_name, "id": id_, "clip": clip}) if self.logger else None
        out = self.out_dir / f"{src.stem}.mkv"
        out.parent.mkdir(parents=True, exist_ok=True)

        h = sha1_file(src)
        version = "mkvcfr_interp_v1"
        row_key = dict(dataset=self.dataset_name, id=id_, clip=clip,
                       stage="normalize", tool="ffmpeg", version=version, input_hash=h)
        cached = self.ledger.get(**row_key)
        if cached and Path(cached[1]).exists():
            if log: log.info(f"normalize cached → {out.name}")
            return out

        meta = json.loads(Path(probe_json).read_text())

        # If already canonical (container/pix_fmt/CFR/fps), just copy into normalized/
        if not needs_normalize(meta):
            if log: log.info("already canonical; copying")
            if not out.exists():
                out.write_bytes(src.read_bytes())
            self.ledger.upsert(**row_key, status="done", artifact=str(out))
            return out

        # Compute robust FPS and decide target
        fps, source = fps_from_meta(meta)
        if log: log.info(f"computed fps={fps:.3f} (source={source})")

        if fps < 15.0:
            if log: log.warning("fps < 15 → skip this clip")
            return None  # caller must drop

        target_fps = 25 if fps < 26.0 else 30

        # Re-encode with motion interpolation → CFR at target_fps, yuv420p, PCM 48k mono
        if log: log.info(f"ffmpeg normalize start (minterpolate → {target_fps} fps)")
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-vf", f"minterpolate=fps={target_fps}",
            "-vsync", "cfr", "-r", str(target_fps),
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1",
            str(out)
        ]
        subprocess.run(cmd, check=True)
        if log: log.info("ffmpeg normalize done")

        self.ledger.upsert(**row_key, status="done", artifact=str(out))
        return out


@dataclass
class ValidateStep:
    out_dir: Path
    ledger: Ledger
    dataset_name: str
    logger: logging.Logger | None = None  

    def run_one(self, id_, clip, normalized: Path):
        log = CtxAdapter(self.logger, {"dataset": self.dataset_name, "id": id_, "clip": clip}) if self.logger else None
        try:
            subprocess.run(
                ["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                 "-show_entries","stream=nb_read_frames",
                 "-of","default=nokey=1:noprint_wrappers=1",
                 str(normalized)],
                check=True, capture_output=True
            )
            ok = True
            if log: log.info("validate ok")
        except Exception as e:
            ok = False
            if log: log.error(f"validate fail: {e}")
        self.ledger.upsert(dataset=self.dataset_name, id=id_, clip=clip, stage="validate",
                           tool="decode", version="v1", input_hash=sha1_file(normalized),
                           status="ok" if ok else "fail", artifact=str(normalized))
        return ok
