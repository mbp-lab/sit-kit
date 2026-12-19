"""Compatibility with a processed dataset made before normalization QC existed."""

import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pandas as pd

from sit_kit.data.loader import SITDatasetConfig
from sit_kit.data.types import SITVersion


def _metadata(rate, container="mp4"):
    stream = {
        "codec_type": "video", "codec_name": "h264", "pix_fmt": "yuv420p",
        "avg_frame_rate": f"{rate}/1", "r_frame_rate": f"{rate}/1",
        "time_base": "1/1000", "nb_read_frames": str((rate or 25) * 2),
    }
    fmt = {"format_name": container}
    if rate:
        fmt["duration"] = "2"
    return {"streams": [stream], "format": fmt}


def _seed_legacy(cfg):
    """Use literal historical keys and schema, independent of production writers."""
    probes = cfg.processed / "probes"
    normalized = cfg.processed / "normalized"
    probes.mkdir(parents=True)
    normalized.mkdir()
    expected = []
    with sqlite3.connect(cfg.processed / "ledger.sqlite") as db:
        db.execute("""
            CREATE TABLE tasks(
                dataset TEXT, id TEXT, clip TEXT, stage TEXT, tool TEXT, version TEXT,
                input_hash TEXT, status TEXT, artifact TEXT, created_at REAL, updated_at REAL,
                PRIMARY KEY(dataset,id,clip,stage,tool,version,input_hash)
            )
        """)

        def seed(pid, stage, tool, version, source, artifact, status="done"):
            digest = hashlib.sha1(source.read_bytes()).hexdigest()
            now = time.time()
            db.execute("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                cfg.name, pid, "2", stage, tool, version, digest, status, str(artifact), now, now
            ))

        for pid, rate in [("0001", 25), ("0002", 0), ("0003", 24)]:
            src = cfg.raw / f"{pid}_2.mp4"
            src.write_bytes(f"raw {pid}".encode())
            probe = probes / f"{pid}_2.json"
            probe.write_text(json.dumps(_metadata(rate)))
            seed(pid, "probe", "ffprobe", "v1", src, probe)
            if not rate:  # Previously skipped. Only its raw probe exists.
                continue
            out = normalized / f"{pid}_2.mkv"
            out.write_bytes(f"legacy {pid}".encode())
            seed(pid, "normalize", "ffmpeg", "mkvcfr_interp_30", src, out)
            seed(pid, "validate", "decode", "v1", out, out, "ok")
            expected.append((pid, "2", str(src), str(probe), str(out), True))

    index = cfg.processed / "index_normalized_DEMO.parquet"
    columns = ["id", "clip", "path", "probe_json", "norm_path", "ok"]
    pd.DataFrame(expected, columns=columns).to_parquet(index, index=False)
    return index


def test_reuse_pre_qc_ledger_then_authorize_one_and_add_one(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sit_kit.data.datasets", None)
    from sit_kit.pipeline.normalize import normalize_dataset

    cfg = SITDatasetConfig(
        name="DEMO", path=tmp_path, raw=tmp_path / "raw", corrected=tmp_path / "corrected",
        sit_version=SITVersion.PC_ADULT, label_fn=lambda: pd.DataFrame(columns=["id"]),
    )
    cfg.raw.mkdir()
    index = _seed_legacy(cfg)
    previous = pd.read_parquet(index)
    qc = cfg.processed / "qc"
    assert not qc.exists()

    # Supply deterministic file order while still exercising the package loader.
    files = SimpleNamespace(load=lambda: sorted(cfg.raw.glob("*.mp4")))
    monkeypatch.setattr("sit_kit.data.loader.Loader", lambda source_dir, extensions: files)
    raw_probes, output_probes, decodes, encodes = [], [], [], []

    def probe(path, **kwargs):
        if path.parent == cfg.raw:
            raw_probes.append(path)
            return _metadata(25)
        output_probes.append(path)
        return _metadata(30, "matroska")

    def run(cmd, *, check, capture_output, text):
        assert check and capture_output and text
        if cmd[0] == "ffmpeg":
            encodes.append(Path(cmd[cmd.index("-i") + 1]))
            Path(cmd[-1]).write_bytes(b"fresh encoding")
        else:
            assert cmd[0] == "ffprobe" and "-count_frames" in cmd
            decodes.append(Path(cmd[-1]))
        return subprocess.CompletedProcess(cmd, 0, stdout="60\n", stderr="")

    monkeypatch.setattr("sit_kit.pipeline.steps_video.ffprobe_json", probe)
    monkeypatch.setattr(subprocess, "run", run)

    def snapshot():
        return {
            p: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in (cfg.processed / "normalized").glob("*.mkv")
        }

    def cached_rows():
        with sqlite3.connect(cfg.processed / "ledger.sqlite") as db:
            return set(db.execute("SELECT * FROM tasks WHERE stage IN ('probe', 'normalize')"))

    def reports():
        summary = json.loads((qc / "normalization_summary.json").read_text())
        assert summary["state"] == "completed"
        with (qc / "normalization_report.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == sum(summary["outcomes"].values())
        return summary["activity"], {r["id"]: r for r in rows}

    legacy = snapshot()
    seeded = cached_rows()
    assert normalize_dataset(cfg) == index
    pd.testing.assert_frame_equal(pd.read_parquet(index), previous)
    assert snapshot() == legacy
    assert cached_rows() == seeded
    assert raw_probes == encodes == []
    assert sorted(decodes) == sorted(output_probes) == sorted(legacy)
    activity, rows = reports()
    assert activity["probe_hits"] == 3 and activity["normalized_hits"] == 2
    assert activity["encoder_attempts"] == activity["copies"] == 0
    assert rows["0002"]["outcome"] == "manual_review"
    assert rows["0001"]["route"] == rows["0003"]["route"] == "cached"
    with (qc / "manual_review.csv").open(newline="") as stream:
        assert [r["id"] for r in csv.DictReader(stream)] == ["0002"]

    new = cfg.raw / "0004_2.mp4"
    new.write_bytes(b"new noncanonical")
    cfg.force_normalize = [("0002", "2")]
    assert normalize_dataset(cfg) == index
    assert raw_probes == [new]
    assert sorted(encodes) == [cfg.raw / "0002_2.mp4", new]
    assert len(decodes) == len(output_probes) == 6
    activity, rows = reports()
    assert activity["probe_hits"] == 3 and activity["normalized_hits"] == 2
    assert activity["encoder_attempts"] == 2
    assert rows["0002"]["override_applied"].lower() == "true"
    assert rows["0002"]["source_fps"] == ""
    assert list(pd.read_parquet(index)["id"]) == ["0001", "0002", "0003", "0004"]
    updated = snapshot()
    assert {p: updated[p] for p in legacy} == legacy

    # Removing a current override does not invalidate a historical conversion.
    cfg.force_normalize = []
    assert normalize_dataset(cfg) == index
    assert snapshot() == updated
    assert seeded <= cached_rows()
    assert len(encodes) == 2 and raw_probes == [new]
    assert len(decodes) == len(output_probes) == 10
    activity, rows = reports()
    assert activity["probe_hits"] == activity["normalized_hits"] == 4
    cached = rows["0002"]
    assert cached["outcome"] == "validated" and cached["route"] == "cached"
    assert cached["override_configured"].lower() == cached["override_applied"].lower() == "false"
    assert cached["source_fps"] == "" and cached["warnings"]
