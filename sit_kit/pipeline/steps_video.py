from dataclasses import dataclass
from pathlib import Path
import json, subprocess, logging
from .ledger import Ledger
from .media import ffprobe_json, sha1_file, needs_normalize, fps_from_meta, _first_video_stream, _safe_ratio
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
    force_normalize: list[tuple[str, str]] = None  # List of (id, clip) tuples to force normalize (use field(default_factory=list) if needed)

    def run_one(self, id_, clip, src: Path, probe_json: Path):
        log = CtxAdapter(self.logger, {"dataset": self.dataset_name, "id": id_, "clip": clip}) if self.logger else None
        out = self.out_dir / f"{src.stem}.mkv"
        out.parent.mkdir(parents=True, exist_ok=True)

        h = sha1_file(src)
        # Version controls when normalization reruns:
        # - If version changes, all videos will be re-normalized (even if output exists)
        # - If version stays same but file missing, it will be re-normalized
        # - If version stays same and file exists, it will be skipped (cached)
        # To force rerun: change version string or delete the normalized file
        version = "mkvcfr_interp_30"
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

        # Extract FPS: try probe JSON, then direct probe
        fps, source = fps_from_meta(meta)
        
        # If FPS still can't be determined, check if video is in force_normalize whitelist
        if fps == 0.0 or source == "unknown" or source == "failed":
            force_norm = self.force_normalize or []
            if (id_, clip) in force_norm:
                if log: log.warning(f"fps=0 but video is in force_normalize whitelist → using default 30 fps")
                fps = 30.0
                source = "force_normalize_whitelist"
            else:
                # Extract frame count and duration for manual inspection
                if log: log.error("fps=0 after all extraction attempts → extracting frame count and duration for manual inspection")
                v = _first_video_stream(meta)
                nb_frames = v.get("nb_read_frames") or v.get("nb_frames")
                duration = v.get("duration") or meta.get("format", {}).get("duration")
                # If number of frames is in good range, meaning for the given duration it corresponds to FPS >= 15,
                # Add that ID and Clip to whitelist (force_normalize)
                if log: log.error(f"SKIP: {id_}_{clip} | {nb_frames=} | {duration=} | {fps=} | path={src}")
                return None  # Skip this video
        
        # Check if FPS is too low
        if fps < 15.0:
            if log: log.warning(f"fps={fps:.3f} < 15 → skip this clip (too low for interpolation)")
            return None
        
        # Always normalize to 30 fps (simplified - no need to guess original FPS)
        target_fps = 30

        # Re-encode with motion interpolation → CFR at 30 fps, yuv420p, PCM 48k mono
        # Use motion-compensated interpolation (mci) for better quality when upsampling
        if log: log.info(f"ffmpeg normalize start (minterpolate mci → 30 fps, source fps={fps:.3f})")
        
        # Build interpolation filter: use mci (motion-compensated) mode for quality
        # mi_mode=mci: motion-compensated interpolation (best quality)
        # mc_mode=aobmc: adaptive overlapped block motion compensation
        # me_mode=bidir: bidirectional motion estimation
        # scd=none: disable scene change detection (we want smooth interpolation)
        interp_filter = f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=none"
        
        cmd = [
            "ffmpeg", "-y",
            "-fflags", "+genpts+bitexact",  # Generate proper presentation timestamps, reproducible output
            "-avoid_negative_ts", "make_zero",  # Ensure timestamps start at 0
            "-i", str(src),
            "-vf", interp_filter,
            "-vsync", "cfr",  # Constant frame rate
            "-r", str(target_fps),  # Explicit output frame rate
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",  # High quality
            "-g", str(int(target_fps)),  # GOP size = 1 second (helps with seeking)
            "-keyint_min", str(int(target_fps)),  # Minimum keyframe interval
            "-metadata:s:v:0", f"fps={target_fps}",  # Explicit FPS metadata
            "-c:a", "pcm_s16le",
            "-ar", "48000",
            "-ac", "1",
            str(out)
        ]

        result = None
        try:
            result = subprocess.run(cmd,
                                    check=True,
                                    capture_output=True,
                                    text=True)
        except subprocess.CalledProcessError as e:
            if log: log.error(f"ffmpeg normalize fail: {src} {e.stderr}")
        if result:
            if result.stderr and log:
                # Log any warnings (but not errors, as check=True would have raised)
                warnings = [l for l in result.stderr.split('\n') if 'warning' in l.lower()]
                if warnings:
                    log.warning(f"ffmpeg warnings: {'; '.join(warnings[:3])}")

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
        ok = False
        issues = []
        
        try:
            # 1) Check that video can be decoded and has frames
            try:
                result = subprocess.run(
                    ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                     "-show_entries", "stream=nb_read_frames",
                     "-of", "default=nokey=1:noprint_wrappers=1",
                     str(normalized)],
                    check=True, capture_output=True, text=True
                )
                frame_count = result.stdout.strip()
                if not frame_count or frame_count == "0":
                    issues.append("no frames")
            except subprocess.CalledProcessError as e:
                issues.append(f"decode error: {e.stderr[:100]}")
                if log: log.error(f"validate decode fail: {e.stderr[:200]}")
                self.ledger.upsert(dataset=self.dataset_name, id=id_, clip=clip, stage="validate",
                                   tool="decode", version="v1", input_hash=sha1_file(normalized),
                                   status="fail", artifact=str(normalized))
                return False
            
            # 2) Check FPS metadata is present and valid
            try:
                meta = ffprobe_json(normalized)
                v = None
                for s in meta.get("streams", []):
                    if s.get("codec_type") == "video":
                        v = s
                        break
                
                if not v:
                    issues.append("no video stream")
                else:
                    # Check FPS metadata
                    afr = v.get("avg_frame_rate", "0/0")
                    rfr = v.get("r_frame_rate", "0/0")
                    
                    afr_val = _safe_ratio(afr)
                    rfr_val = _safe_ratio(rfr)
                    
                    # FPS should be exactly 30
                    # Use the best available FPS value (prefer avg_frame_rate)
                    fps_val = afr_val if afr_val > 0 else rfr_val
                    
                    if fps_val == 0:
                        issues.append("missing FPS metadata")
                    else:
                        if needs_normalize(meta):
                            issues.append(f"Not canonical or FPS not 30: {fps_val:.3f} (avg={afr_val:.3f}, r={rfr_val:.3f})")
                    
                    # Check duration is present (needed for timestamps)
                    duration = v.get("duration") or meta.get("format", {}).get("duration")
                    if not duration or float(duration or 0) == 0:
                        issues.append("missing duration")
                    
                    # Check time_base is present (needed for proper timestamps)
                    if not v.get("time_base"):
                        issues.append("missing time_base")
                    
            except Exception as e:
                issues.append(f"metadata check error: {str(e)[:100]}")
                if log: log.error(f"validate metadata fail: {e}")
            
            # Validation passes if no issues
            ok = len(issues) == 0
            if ok:
                if log: log.info("validate ok (decodable, FPS and timestamps present)")
            else:
                if log: log.warning(f"validate issues: {', '.join(issues)}")
                
        except Exception as e:
            ok = False
            if log: log.error(f"validate fail: {e}")
        
        self.ledger.upsert(dataset=self.dataset_name, id=id_, clip=clip, stage="validate",
                           tool="decode", version="v1", input_hash=sha1_file(normalized),
                           status="ok" if ok else "fail", artifact=str(normalized))
        return ok
