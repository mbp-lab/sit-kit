import hashlib, json, subprocess
from pathlib import Path

def sha1_file(path: Path, chunk=1<<20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while (b := f.read(chunk)): h.update(b)
    return h.hexdigest()

def ffprobe_json(path: Path) -> dict:
    cmd = ["ffprobe","-v","error","-show_format","-show_streams","-print_format","json", str(path)]
    out = subprocess.check_output(cmd)
    return json.loads(out)

def needs_normalize(meta: dict) -> bool:
    # heuristic: VFR, odd pix_fmt, container not mkv, weird codecs
    fmt = meta.get("format", {})
    streams = meta.get("streams", [])
    v = next((s for s in streams if s.get("codec_type")=="video"), {})
    return any([
        fmt.get("format_name") != "matroska",
        v.get("pix_fmt") not in {"yuv420p","yuvj420p"},
        v.get("r_frame_rate") != v.get("avg_frame_rate"),  # VFR hint
        v.get("codec_name") not in {"h264"},
    ])
