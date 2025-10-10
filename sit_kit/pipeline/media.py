import hashlib, json, subprocess
from pathlib import Path

def sha1_file(path: Path, chunk=1<<20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

def ffprobe_json(path: Path) -> dict:
    """
        Robust probe: count frames, show all streams + format.
        nb_read_frames requires -count_frames.
        """
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-count_frames",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    out = subprocess.check_output(cmd)
    return json.loads(out)

def _safe_ratio(s: str) -> float:
    if not s:
        return 0.0
    try:
        if "/" in s:
            a, b = s.split("/")
            b = float(b)
            return float(a) / b if b != 0 else 0.0
        return float(s)
    except Exception:
        return 0.0

def _first_video_stream(meta: dict) -> dict:
    for s in meta.get("streams", []):
        if s.get("codec_type") == "video":
            return s
    return {}

def fps_from_meta(meta: dict) -> tuple[float, str]:
    """
    Return (fps, source) where source indicates how we computed it.
    Strategy (in order of trust):
      1) stream.avg_frame_rate (if sane)
      2) nb_frames/nb_read_frames ÷ duration (if present)
      3) stream.r_frame_rate (if sane)
      4) 1 / time_base (if sane)
    We treat values outside (0.1, 300) as junk.
    """
    v = _first_video_stream(meta)
    candidates: list[tuple[str, float]] = []

    # 1) avg_frame_rate (on stream!)
    afr = _safe_ratio(v.get("avg_frame_rate", "0/0"))
    if 0.1 < afr < 300:
        candidates.append(("avg_frame_rate", afr))

    # 2) nb_frames / duration
    nb = v.get("nb_read_frames") or v.get("nb_frames")
    dur = v.get("duration")
    if dur is None:
        dur = meta.get("format", {}).get("duration")
    try:
        nb_val = float(nb) if nb is not None else 0.0
        dur_val = float(dur) if dur is not None else 0.0
        if nb_val > 0 and dur_val > 0:
            est = nb_val / dur_val
            if 0.1 < est < 300:
                candidates.append(("count_over_duration", est))
    except Exception:
        pass

    # 3) r_frame_rate (can be silly like 1000/1; filter)
    rfr = _safe_ratio(v.get("r_frame_rate", "0/0"))
    if 0.1 < rfr < 300:
        candidates.append(("r_frame_rate", rfr))

    # 4) 1 / time_base
    tb = v.get("time_base")
    if tb:
        inv_tb = _safe_ratio(tb)
        inv_tb = 1.0 / inv_tb if inv_tb > 0 else 0.0
        if 0.1 < inv_tb < 300:
            candidates.append(("inv_time_base", inv_tb))

    # Choose best by preference order above
    pref = {"avg_frame_rate": 4, "count_over_duration": 3, "r_frame_rate": 2, "inv_time_base": 1}
    if not candidates:
        return 0.0, "unknown"
    print(candidates)
    candidates.sort(key=lambda kv: pref.get(kv[0], 0), reverse=True)
    src, fps = candidates[0][0], candidates[0][1]
    return fps, src

def needs_normalize(meta: dict) -> bool:
    """
    Your existing logic + make sure we enforce MKV/H.264/yuv420p and not-obviously-VFR.
    Keep it simple here; the main change is FPS detection above.
    """
    v = _first_video_stream(meta)
    fmt = (meta.get("format", {}).get("format_name") or "").lower()
    pix = (v.get("pix_fmt") or "").lower()
    vcodec = (v.get("codec_name") or "").lower()

    if "matroska" not in fmt:
        return True
    if pix != "yuv420p":
        return True
    if vcodec not in {"h264", "mpeg4"}:  # allow h264; tweak as you wish
        return True

    # Treat clearly bogus rates as "needs normalize"
    afr = _safe_ratio(v.get("avg_frame_rate", "0/0"))
    rfr = _safe_ratio(v.get("r_frame_rate", "0/0"))
    if afr == 0 or rfr == 0:
        return True

    # If rates disagree wildly (likely VFR), normalize
    if abs(afr - rfr) > 0.5:
        return True

    # Accept as canonical
    return False

