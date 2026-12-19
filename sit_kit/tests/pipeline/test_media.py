import json
import subprocess

from sit_kit.pipeline.media import ffprobe_json, fps_from_meta, needs_normalize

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
        "format": {"format_name": "matroska", "duration": "1.5"},
        "streams": [{
            "codec_type": "video",
            "pix_fmt": "yuv420p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1",
            "codec_name": "h264",
        }],
    }
    assert needs_normalize(meta) is False
    del meta["format"]["duration"]
    assert needs_normalize(meta) is True


def test_fps_order_and_missing_metadata():
    v = dict(codec_type="video", avg_frame_rate="30/1", nb_read_frames="50", r_frame_rate="20/1")
    meta = {"streams": [v], "format": {"duration": "2"}}
    assert fps_from_meta(meta) == (30, "avg_frame_rate")
    v["avg_frame_rate"] = "0/0"
    assert fps_from_meta(meta) == (25, "count_over_duration")
    v["nb_read_frames"] = "N/A"
    assert fps_from_meta(meta) == (20, "r_frame_rate")
    v["r_frame_rate"] = "1000/1"
    assert fps_from_meta(meta) == (0, "unknown")

def test_ffprobe_json_calls_subprocess(monkeypatch, tmp_path):
    sample = {"format": {"format_name": "mp4"}}
    def fake_run(cmd, *, check, capture_output):
        assert check and capture_output
        assert cmd[:2] == ["ffprobe", "-v"]
        return subprocess.CompletedProcess(cmd, 0, json.dumps(sample).encode(), b"diagnostic")
    monkeypatch.setattr(subprocess, "run", fake_run)
    seen = []
    assert ffprobe_json(tmp_path / "x.mp4", on_diagnostic=seen.append) == sample
    assert seen == ["diagnostic"]
