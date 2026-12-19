"""Optional end-to-end check with generated video and audio, including a warm rerun."""

import csv
import json
import shutil
import subprocess
import sys
from fractions import Fraction

import pandas as pd
import pytest

from sit_kit.data.loader import SITDatasetConfig
from sit_kit.data.types import SITVersion
from sit_kit.pipeline.media import ffprobe_json


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="requires FFmpeg and FFprobe",
)
def test_real_normalization_and_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sit_kit.data.datasets", None)
    from sit_kit.pipeline.normalize import normalize_dataset

    cfg = SITDatasetConfig(
        name="PATTERN", path=tmp_path, raw=tmp_path / "raw", corrected=tmp_path / "corrected",
        sit_version=SITVersion.PC_ADULT, label_fn=lambda: pd.DataFrame({"id": ["0001"]}),
    )
    cfg.raw.mkdir()
    src = cfg.raw / "0001_2.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
        "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-ac", "2", str(src),
    ], check=True)
    monkeypatch.setattr("sit_kit.data.loader.Loader.load", lambda self: [src])
    out = cfg.processed / "normalized" / src.name
    qc = cfg.processed / "qc"

    for route, hits in [("encode", 0), ("cached", 1)]:
        index = normalize_dataset(cfg)
        assert pd.read_parquet(index)["norm_path"].tolist() == [str(out)]
        summary = json.loads((qc / "normalization_summary.json").read_text())
        assert summary["state"] == "completed" and summary["outcomes"]["validated"] == 1
        assert summary["activity"]["probe_hits"] == summary["activity"]["normalized_hits"] == hits
        assert summary["activity"]["encoder_attempts"] == 1 - hits
        with (qc / "normalization_report.csv").open(newline="") as stream:
            (row,) = csv.DictReader(stream)
        assert row["route"] == route and row["outcome"] == "validated"
        assert int(row["source_frames"]) == 50 and float(row["output_fps"]) == 30
        if not hits:
            original = out.read_bytes(), out.stat().st_mtime_ns
        else:
            assert (out.read_bytes(), out.stat().st_mtime_ns) == original

    meta = ffprobe_json(out)
    assert "matroska" in meta["format"]["format_name"]
    assert float(meta["format"]["duration"]) == pytest.approx(2, abs=0.15)
    streams = {s["codec_type"]: s for s in meta["streams"]}
    video, audio = streams["video"], streams["audio"]
    assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
    assert Fraction(video["avg_frame_rate"]) == Fraction(video["r_frame_rate"]) == 30
    assert int(row["output_frames"]) == int(video["nb_read_frames"])
    assert int(video["nb_read_frames"]) == pytest.approx(60, abs=4)
    assert audio["codec_name"] == "pcm_s16le"
    assert int(audio["sample_rate"]) == 48000 and audio["channels"] == 1
