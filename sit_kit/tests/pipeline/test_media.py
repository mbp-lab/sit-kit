import json
import subprocess

from sit_kit.pipeline.media import needs_normalize
from sit_kit.pipeline.media import ffprobe_json

def test_needs_normalize_true_for_non_mkv_or_pixfmt():
    meta = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
        "streams": [{
            "codec_type": "video",
            "pix_fmt": "yuv422p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1",
            "codec_name": "h264",
        }],
    }
    assert needs_normalize(meta) is True

def test_needs_normalize_false_for_clean_h264_mkv_cfr():
    meta = {
        "format": {"format_name": "matroska"},
        "streams": [{
            "codec_type": "video",
            "pix_fmt": "yuv420p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1",
            "codec_name": "h264",
        }],
    }
    assert needs_normalize(meta) is False

def test_ffprobe_json_calls_subprocess(monkeypatch, tmp_path):
    sample = {"format": {"format_name": "mp4"}}
    def fake_check_output(cmd):
        assert cmd[:2] == ["ffprobe", "-v"]
        return json.dumps(sample).encode()
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert ffprobe_json(tmp_path / "x.mp4") == sample
