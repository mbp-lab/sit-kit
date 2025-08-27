import json
from pathlib import Path
import types

from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.steps_video import ProbeStep, NormalizeStep, ValidateStep

class DummyLedger(Ledger):
    pass

def test_probe_step_writes_sidecar_and_uses_cache(tmp_path, monkeypatch):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"fake-bytes")

    ledger = DummyLedger(tmp_path / "ledger.sqlite")
    out_dir = tmp_path / "probes"

    def fake_ffprobe_json(p: Path):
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

def test_normalize_step_skips_when_already_canonical(tmp_path):
    src = tmp_path / "in.mkv"; src.write_bytes(b"x")
    probe_json = tmp_path / "probe.json"
    probe_json.write_text(json.dumps({
        "format": {"format_name": "matroska"},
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

    def fake_run(cmd, check):
        Path(cmd[-1]).write_bytes(b"normalized")
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr("subprocess.run", fake_run)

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
    monkeypatch.setattr("subprocess.run", lambda *a, **k: None)
    assert step.run_one("ID001","2", good, tmp_path/"probe.json") is True

    # failing path
    def fail_run(*a, **k): raise RuntimeError("decode error")
    monkeypatch.setattr("subprocess.run", fail_run)
    assert step.run_one("ID002","2", bad, tmp_path/"probe.json") is False

def test_normalize_hardlink_falls_back_to_copy(tmp_path, monkeypatch):
    src = tmp_path / "in.mkv"; src.write_bytes(b"orig")
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({
        "format": {"format_name": "matroska"},
        "streams": [{"codec_type":"video","pix_fmt":"yuv420p","r_frame_rate":"30/1","avg_frame_rate":"30/1","codec_name":"h264"}]
    }))

    def boom(self, other): raise OSError("no hardlink here")
    monkeypatch.setattr(Path, "hardlink_to", boom, raising=True)

    step = NormalizeStep(out_dir=tmp_path / "normalized",
                         ledger=Ledger(tmp_path / "ledger.sqlite"),
                         dataset_name="TEST", logger=None)
    out = step.run_one("ID001", "2", src, probe)
    assert out.exists()
    assert out.read_bytes() == b"orig"
