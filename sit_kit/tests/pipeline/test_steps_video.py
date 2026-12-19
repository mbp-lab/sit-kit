import json
from pathlib import Path
import subprocess

from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.normalization_qc import ClipResult
from sit_kit.pipeline.steps_video import ProbeStep, NormalizeStep, ValidateStep

class DummyLedger(Ledger):
    pass


def _mock_output_validation(monkeypatch, encode=None):
    def run(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            assert encode is not None, "canonical inputs should be copied"
            return encode(cmd, **kwargs)
        assert cmd[0] == "ffprobe" and Path(cmd[-1]).is_file()
        return subprocess.CompletedProcess(cmd, 0, "30", "")

    meta = {
        "format": {"format_name": "matroska", "duration": "1"},
        "streams": [dict(codec_type="video", pix_fmt="yuv420p", codec_name="h264",
                         avg_frame_rate="30/1", r_frame_rate="30/1", time_base="1/1000")],
    }
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("sit_kit.pipeline.steps_video.ffprobe_json", lambda p, **kw: meta)
    return meta


def test_probe_step_writes_sidecar_and_uses_cache(tmp_path, monkeypatch):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"fake-bytes")

    ledger = DummyLedger(tmp_path / "ledger.sqlite")
    out_dir = tmp_path / "probes"

    def fake_ffprobe_json(p: Path, **kwargs):
        return {"format": {"format_name": "mp4"}, "streams": [{"codec_type": "video"}]}
    monkeypatch.setattr("sit_kit.pipeline.steps_video.ffprobe_json", fake_ffprobe_json)

    step = ProbeStep(out_dir=out_dir, ledger=ledger, dataset_name="TEST", logger=None)

    sidecar = step.run_one("ID001", "2", src)
    assert sidecar.exists()
    data = json.loads(sidecar.read_text())
    assert data["format"]["format_name"] == "mp4"

    # second call hits cache
    sidecar2 = step.run_one("ID001", "2", src)
    assert sidecar2 == sidecar

def test_normalize_step_copies_when_already_canonical(tmp_path, monkeypatch):
    _mock_output_validation(monkeypatch)
    src = tmp_path / "in.mkv"; src.write_bytes(b"x")
    probe_json = tmp_path / "probe.json"
    probe_json.write_text(json.dumps({
        "format": {"format_name": "matroska", "duration": "1"},
        "streams": [{
            "codec_type": "video",
            "pix_fmt": "yuv420p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1",
            "codec_name": "h264",
        }]
    }))

    ledger = DummyLedger(tmp_path / "ledger.sqlite")
    out_dir = tmp_path / "normalized"
    step = NormalizeStep(out_dir=out_dir, ledger=ledger, dataset_name="TEST", logger=None)

    out = step.run_one("ID001", "2", src, probe_json)
    assert out.exists()
    assert out.read_bytes() == src.read_bytes()

def test_normalize_step_runs_ffmpeg_when_needed(tmp_path, monkeypatch):
    src = tmp_path / "in.mp4"; src.write_bytes(b"x")
    probe_json = tmp_path / "probe.json"
    probe_json.write_text(json.dumps({
        "format": {"format_name": "mp4"},
        "streams": [{
            "codec_type": "video",
            "pix_fmt": "yuv422p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "28/1",
            "codec_name": "h265",
        }]
    }))

    ledger = DummyLedger(tmp_path / "ledger.sqlite")
    out_dir = tmp_path / "normalized"
    step = NormalizeStep(out_dir=out_dir, ledger=ledger, dataset_name="TEST", logger=None)

    def fake_run(cmd, *, check, capture_output, text):
        assert check and capture_output and text
        assert cmd[:-1] == [
            "ffmpeg", "-y", "-fflags", "+genpts+bitexact", "-avoid_negative_ts", "make_zero",
            "-i", str(src), "-vf",
            "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=none",
            "-vsync", "cfr", "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-g", "30", "-keyint_min", "30",
            "-metadata:s:v:0", "fps=30", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1",
        ]
        assert Path(cmd[-1]).suffix == ".mkv"
        Path(cmd[-1]).write_bytes(b"normalized")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    _mock_output_validation(monkeypatch, fake_run)

    out = step.run_one("ID001", "2", src, probe_json)
    assert out.exists()
    assert out.read_bytes() == b"normalized"

def test_validate_step_ok_and_fail(tmp_path, monkeypatch):
    ledger = DummyLedger(tmp_path / "ledger.sqlite")
    out_dir = tmp_path / "normalized"
    out_dir.mkdir(parents=True)
    step = ValidateStep(out_dir=out_dir, ledger=ledger, dataset_name="TEST", logger=None)

    good = out_dir / "ok.mkv"; good.write_bytes(b"g")
    bad  = out_dir / "bad.mkv"; bad.write_bytes(b"b")

    # ok path
    meta = _mock_output_validation(monkeypatch)
    assert step.run_one("ID001", "2", good) is True
    del meta["format"]["duration"]
    assert step.run_one("ID001", "2", good) is False

    # failing path
    def fail_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="decode error")
    monkeypatch.setattr("subprocess.run", fail_run)
    assert step.run_one("ID002", "2", bad) is False

def test_normalize_copy_is_independent_of_source(tmp_path, monkeypatch):
    _mock_output_validation(monkeypatch)
    src = tmp_path / "in.mkv"; src.write_bytes(b"orig")
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({
        "format": {"format_name": "matroska", "duration": "1"},
        "streams": [{"codec_type":"video","pix_fmt":"yuv420p","r_frame_rate":"30/1","avg_frame_rate":"30/1","codec_name":"h264"}]
    }))

    step = NormalizeStep(out_dir=tmp_path / "normalized",
                         ledger=Ledger(tmp_path / "ledger.sqlite"),
                         dataset_name="TEST", logger=None)
    out = step.run_one("ID001", "2", src, probe)
    assert out.exists()
    src.write_bytes(b"changed")
    assert out.read_bytes() == b"orig"


def test_original_decode_count_gate_and_uncertain_measurement(tmp_path, monkeypatch):
    _mock_output_validation(monkeypatch)
    out = tmp_path / "output.mkv"
    out.write_bytes(b"synthetic")
    step = ValidateStep(tmp_path, Ledger(tmp_path / "ledger.sqlite"), "DEMO")
    for text, accepted in [("", False), ("0", False), ("N/A", True), ("30", True)]:
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, text, ""))
        row = ClipResult("DEMO", "V", "001", "2")
        assert step.run_one(row.id, row.clip, out, record=row) is accepted
        if text == "N/A":
            assert row.output_frames is None and row.review
            assert "uncertain_output_frames" in row.warnings
        elif not accepted:
            assert row.reason == "no_output_frames"


def test_fps_minimum_and_exact_override(tmp_path, monkeypatch):
    calls = []

    def encode(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"converted")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    _mock_output_validation(monkeypatch, encode)
    step = NormalizeStep(tmp_path / "normalized", Ledger(tmp_path / "ledger.sqlite"), "DEMO",
                         force_normalize=[("001", "2"), ("002", "2")])
    for pid, clip, fps, expected in [
        ("001", "2", "1499/100", False),
        ("002", "2", "0/0", True),
        ("002", "02", "0/0", False),
        ("003", "2", "15/1", True),
        ("004", "2", "30/1", True),
    ]:
        src = tmp_path / f"{pid}_{clip}.mp4"
        src.write_bytes(b"input")
        probe = src.with_suffix(".json")
        probe.write_text(json.dumps({"streams": [dict(codec_type="video", avg_frame_rate=fps)]}))
        result = step.run_one(pid, clip, src, probe)
        assert (result is not None) == expected
        if expected:
            assert result.read_bytes() == b"converted"
    assert len(calls) == 3
