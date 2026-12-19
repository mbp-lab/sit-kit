"""Synthetic reporting tests. Nothing here needs the ignored experiment or registry."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import TestCase

import pandas as pd

from sit_kit.data.loader import SITDatasetConfig
from sit_kit.data.types import SITVersion
from sit_kit.pipeline.ledger import Ledger
from sit_kit.pipeline.normalization_qc import ClipResult, compare
from sit_kit.pipeline.normalize import normalize_dataset, normalize_dataset_by_key, normalize_datasets


def _config(root, name="DEMO"):
    cfg = SITDatasetConfig(
        name=name, path=root, raw=root / "raw", corrected=root / "corrected",
        sit_version=SITVersion.PC_ADULT, label_fn=lambda: pd.DataFrame({"id": ["001"]}),
    )
    cfg.raw.mkdir(parents=True)
    return cfg


def _metadata(rate=25, frames=50, duration="2", canonical=False):
    video = dict(codec_type="video", codec_name="h264", pix_fmt="yuv420p",
                 time_base="1/1000", nb_read_frames=str(frames))
    if rate:
        video.update(avg_frame_rate=f"{rate}/1", r_frame_rate=f"{rate}/1")
    fmt = {"format_name": "matroska" if canonical else "mp4"}
    if duration is not None:
        fmt["duration"] = duration
    return {"streams": [video], "format": fmt}


def _fake_media(monkeypatch, inputs, *, fail=(), invalid=()):
    """Keys are stems in a synthetic raw directory. Counts distinguish raw from output probes."""
    calls = []
    candidates = {}
    monkeypatch.setattr("sit_kit.data.loader.Loader", lambda src, extensions: SimpleNamespace(
        load=lambda: sorted(src.glob("*.mp4"))))

    def probe(path, **kwargs):
        if path.parent.name == "raw":
            calls.append(("raw", path.stem))
            value = inputs[path.stem]
            if isinstance(value, BaseException):
                raise value
            return value
        stem = candidates.get(path, path.stem)
        if stem not in inputs:  # A staged canonical copy retains the synthetic source bytes.
            stem = path.read_text()
        calls.append(("validate", stem))
        return _metadata(30, 60, duration=None if stem in invalid else "2", canonical=True)

    def run(cmd, *, check, capture_output, text):
        assert check and capture_output and text
        if cmd[0] == "ffmpeg":
            src = Path(cmd[cmd.index("-i") + 1])
            stem = src.stem
            calls.append(("encode", stem))
            candidates[Path(cmd[-1])] = stem
            Path(cmd[-1]).write_bytes(b"partial" if stem in fail else
                                      b"invalid" if stem in invalid else b"encoded:" + src.read_bytes())
            if stem in fail:
                raise subprocess.CalledProcessError(1, cmd, stderr="restricted diagnostics")
        else:
            assert cmd[0] == "ffprobe"
        return subprocess.CompletedProcess(cmd, 0, "60", "")

    monkeypatch.setattr("sit_kit.pipeline.steps_video.ffprobe_json", probe)
    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _populate(cfg, inputs):
    for stem in inputs:
        (cfg.raw / f"{stem}.mp4").write_bytes(stem.encode())


def _reports(cfg):
    qc = cfg.processed / "qc"
    summary = json.loads((qc / "normalization_summary.json").read_text())

    def read(name):
        with (qc / name).open(newline="", encoding="utf-8") as file:
            csv_reader = csv.DictReader(file)
            assert "outcome" in csv_reader.fieldnames
            rows = list(csv_reader)
        assert all(r["run_id"] == summary["run_id"] for r in rows)
        return rows

    return summary, read("normalization_report.csv"), read("manual_review.csv")


def test_ten_eligible_with_skips_failure_and_warning(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    cfg.parts = {"1": [], "2": []}
    inputs = {
        "001_1": _metadata(), "001_2": _metadata(None, 990, None),
        "002_1": _metadata(None, 950, None), "002_2": _metadata(14.99),
        "003_1": _metadata(), "003_2": _metadata(15, 30),
        "004_1": _metadata(30, 60, canonical=True), "004_2": _metadata(duration=None),
        "005_1": _metadata(), "005_2": _metadata(),
    }
    _populate(cfg, inputs)
    (cfg.raw / "006_1.mp4").write_bytes(b"missing second clip")
    calls = _fake_media(monkeypatch, inputs, fail={"003_1"})
    cfg.force_normalize = [("002", "2")]
    indices = normalize_datasets(registry={"DEMO": cfg}, out_name="custom.parquet")
    assert indices == [cfg.processed / "custom.parquet"]
    frame = pd.read_parquet(indices[0])
    assert list(frame.columns) == ["id", "clip", "path", "probe_json", "norm_path", "ok"]
    assert frame["ok"].all()
    good = ["001_1", "003_2", "004_1", "004_2", "005_1", "005_2"]
    assert [f"{r.id}_{r.clip}" for r in frame.itertuples()] == good
    summary, rows, review = _reports(cfg)
    assert summary["outcomes"] == dict(validated=6, manual_review=2, excluded_low_fps=1, failed=1)
    assert summary["eligible"] == 10 and summary["discovered"] == 11
    assert summary["pre_normalization_exclusions"] == 1
    assert summary["newly_incomplete"] == 3 and summary["review_rows"] == 5
    assert summary["activity"] == dict(probe_hits=0, normalized_hits=0, copies=1,
                                       encoder_attempts=6, encoder_failures=1)
    assert [s for kind, s in calls if kind == "raw"] == list(inputs)
    assert [s for kind, s in calls if kind == "validate"] == good
    assert [f"{r['id']}_{r['clip']}" for r in rows] == list(inputs)
    assert [(r["id"], r["clip"], r["outcome"]) for r in review] == [
        ("001", "2", "manual_review"), ("002", "1", "manual_review"),
        ("002", "2", "excluded_low_fps"), ("003", "1", "failed"), ("004", "2", "validated"),
    ]
    assert [r["override_candidate"] for r in review] == ['("001", "2")', '("002", "1")', "", "", ""]
    assert review[2]["override_applied"] == "False" and "low FPS" in review[2]["action"]
    assert review[3]["reason"] == "encode_error" and review[3]["stage"] == "normalize"
    assert review[4]["warnings"] == "missing_source_duration"
    assert review[4]["source_duration_s"] == "" and float(review[4]["output_duration_s"]) == 2
    assert not (cfg.processed / "normalized/003_1.mkv").exists()
    assert len(list((cfg.processed / "normalized").iterdir())) == 6

    console = capsys.readouterr()
    assert "Total" in console.out and "warnings" in console.out and "processed/qc/" in console.out
    assert "Clip failure" in console.err and "Done." not in console.out
    public = console.out + console.err + "".join(p.read_text() for p in (cfg.processed / "qc").iterdir())
    assert "restricted diagnostics" not in public and str(cfg.raw) not in public
    assert ".mp4" not in public and "001" not in console.out + console.err
    assert "restricted diagnostics" in (cfg.processed / "logs/DEMO.log").read_text()


def test_no_input_all_skipped_and_replaced_review(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(None, 50, None)}
    _fake_media(monkeypatch, inputs)
    assert normalize_datasets(registry={"DEMO": cfg}) == []
    assert "empty" in capsys.readouterr().out
    summary, rows, review = _reports(cfg)
    assert summary["state"] == "completed" and summary["eligible"] == 0
    assert not rows and not review
    _populate(cfg, inputs)
    index = cfg.processed / "index_normalized_DEMO.parquet"
    assert normalize_dataset(cfg) == index
    assert pd.read_parquet(index).empty
    assert _reports(cfg)[2][0]["outcome"] == "manual_review"

    inputs["001_2"] = _metadata()
    (cfg.raw / "001_2.mp4").write_bytes(b"new")
    assert normalize_datasets(registry={"DEMO": cfg}) == [index]
    assert "clean" in capsys.readouterr().out
    assert _reports(cfg)[2] == []
    assert list(pd.read_parquet(index)["id"]) == ["001"]

    # A real populated index with an intact ledger must still be refreshed
    # when all selected sources now skip, unlike a detached historical cache.
    inputs["001_2"] = _metadata(None, 42, None)
    (cfg.raw / "001_2.mp4").write_bytes(b"changed again")
    assert normalize_dataset(cfg) == index
    assert pd.read_parquet(index).empty
    summary, _, review = _reports(cfg)
    assert summary["state"] == "completed" and not summary["storage_check_required"]
    assert review[0]["outcome"] == "manual_review"


def test_registry_is_lazy_and_overrides_are_scoped(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sit_kit.data.datasets", None)
    assert normalize_datasets(registry={}) == []
    with TestCase().assertRaises(KeyError):
        normalize_dataset_by_key("NONE", registry={})
    a, b = _config(tmp_path / "a", "ALPHA"), _config(tmp_path / "b", "BETA")
    a.force_normalize = [("001", "2")]
    inputs = {"001_2": _metadata(None, 42, None), "002_2": _metadata()}
    _populate(a, inputs)
    _populate(b, inputs)
    _fake_media(monkeypatch, inputs)
    registry = {"A": a, "B": b}
    calls = []

    def default():
        calls.append(1)
        return registry

    monkeypatch.setitem(sys.modules, "sit_kit.data.datasets",
                        SimpleNamespace(initialize_active_datasets=default))
    capsys.readouterr()
    paths = normalize_datasets(["B", "A"], keep_unlabeled=False, log_level="ERROR")
    assert paths == [b.processed / "index_normalized_BETA.parquet",
                     a.processed / "index_normalized_ALPHA.parquet"]
    console = capsys.readouterr()
    assert not console.err and console.out.count("Total") == 1
    assert "ALPHA" in console.out and "BETA" in console.out
    assert _reports(b)[1][0]["outcome"] == "manual_review"
    s, rows, _ = _reports(a)
    assert len(rows) == 1 and rows[0]["outcome"] == "validated"
    assert rows[0]["source_fps"] == "" and float(rows[0]["assumed_fps"]) == 30
    assert s["overrides"]["applied"] == 1 and calls == [1]
    assert normalize_dataset_by_key("A", registry=registry) == paths[1]
    assert calls == [1]
    cached = _reports(a)[1][0]
    assert cached["override_configured"] == "True" and cached["override_applied"] == "False"
    assert "historical_override_unknown" in cached["warnings"]


def test_isolated_failures_then_interrupted_rerun(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    inputs = {"001_2": subprocess.CalledProcessError(1, "ffprobe"), "002_2": _metadata(),
              "003_2": _metadata(), "004_2": {"streams": [None]}}
    _populate(cfg, inputs)
    _fake_media(monkeypatch, inputs, invalid={"002_2"})
    index = normalize_dataset(cfg)
    assert list(pd.read_parquet(index)["id"]) == ["003"]
    summary, _, review = _reports(cfg)
    assert [r["reason"] for r in review] == ["probe_error", "missing_output_duration", "invalid_metadata"]
    assert review[1]["output_duration_s"] == ""
    before = index.read_bytes()
    inputs["004_2"] = KeyboardInterrupt()
    with TestCase().assertRaises(KeyboardInterrupt):
        normalize_datasets(registry={cfg.name: cfg})
    partial, rows, review = _reports(cfg)
    assert partial["state"] == "interrupted" and partial["run_id"] != summary["run_id"]
    assert not rows and not review
    assert partial["processed"] == 3 and partial["eligible"] == 4
    journal = cfg.processed / "qc/normalization_partial.csv"
    with journal.open() as file:
        progress = list(csv.DictReader(file))
    assert len(progress) == 3 and all(r["run_id"] == partial["run_id"] for r in progress)
    assert index.read_bytes() == before and "incomplete" in capsys.readouterr().out
    inputs["001_2"] = FileNotFoundError("ffprobe")
    with TestCase().assertRaises(FileNotFoundError):
        normalize_dataset(cfg)
    assert _reports(cfg)[0]["state"] == "interrupted"


def test_duplicate_keys_and_colliding_stems(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    calls = _fake_media(monkeypatch, {})
    # Simulate different keys pointing at identical output stems, on any filesystem.
    rows = pd.DataFrame([
        ("001", "2", cfg.raw / "001_2.mp4"), ("001", "2", cfg.raw / "001_extra_2.mp4"),
        ("002", "2", cfg.raw / "same.mp4"), ("003", "2", cfg.raw / "same.mkv"),
    ], columns=["id", "clip", "path"])
    monkeypatch.setattr("sit_kit.pipeline.normalize.DatasetLoader", lambda *args, **kwargs:
                        SimpleNamespace(files=rows["path"].tolist(), load=lambda: rows))
    assert pd.read_parquet(normalize_dataset(cfg)).empty
    assert _reports(cfg)[0]["reasons"] == {"duplicate_key": 2, "output_name_collision": 2}
    assert not calls


def test_encoder_warning_survives_hits_but_not_replacement(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(25, 1000, "40"), "002_2": _metadata(25, 1100, "44"),
              "003_2": _metadata(None, 990, None)}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    run = subprocess.run

    def encode(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if cmd[0] == "ffmpeg" and Path(cmd[cmd.index("-i") + 1]).stem == "002_2":
            result.stderr = "warning: synthetic encoder diagnostic"
            Path(cmd[-1]).write_bytes(b"warned output")
        return result

    monkeypatch.setattr(subprocess, "run", encode)
    for attempts in (2, 0):
        calls.clear()
        normalize_dataset(cfg)
        summary, _, review = _reports(cfg)
        assert sum(kind == "encode" for kind, _ in calls) == attempts
        assert summary["activity"]["encoder_attempts"] == attempts
        assert [r["id"] for r in review] == ["002", "003"]
        warned, target = review
        assert "encoder_warning" in warned["warnings"] and warned["outcome"] == "validated"
        assert warned["historical_warnings"] == ("" if attempts else "encoder_warning")
        assert target["peer_count"] == "1" and float(target["median_frames"]) == 1000
        assert float(target["difference_pct"]) == -1

    # Rebuild the same source with different bytes. Its previous warning must not return.
    (cfg.processed / "normalized/002_2.mkv").rename(tmp_path / "old.mkv")
    monkeypatch.setattr(subprocess, "run", run)
    for attempts in (1, 0):
        normalize_dataset(cfg)
        summary, _, review = _reports(cfg)
        assert summary["activity"]["encoder_attempts"] == attempts
        assert [r["id"] for r in review] == ["003"]
        assert review[0]["peer_count"] == "2" and float(review[0]["median_frames"]) == 1050

    # Identical output bytes from a different source must not inherit the warning either.
    (cfg.raw / "002_2.mp4").write_bytes(b"replacement source")

    def same_bytes(cmd, **kwargs):
        result = run(cmd, **kwargs)
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"warned output")
        return result

    monkeypatch.setattr(subprocess, "run", same_bytes)
    normalize_dataset(cfg)
    assert [r["id"] for r in _reports(cfg)[2]] == ["003"]


def test_successful_probe_diagnostics_are_restricted_and_warned(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    _populate(cfg, ["001_2", "002_2", "003_2", "004_2"])
    monkeypatch.setattr("sit_kit.data.loader.Loader", lambda src, extensions: SimpleNamespace(
        load=lambda: sorted(src.glob("*.mp4"))))

    def metadata(cmd):
        path = Path(cmd[-1])
        stem = path.read_text()  # Canonical copies carry the fixture ID even while staged.
        meta = _metadata(None, 990, None) if stem == "004_2" else _metadata(30, 60, canonical=True)
        raw = path.parent == cfg.raw
        message = b""
        if raw and stem == "001_2":
            message = b"restricted raw diagnostic"
        elif not raw and stem == "002_2":
            message = b"restricted output diagnostic"
        return subprocess.CompletedProcess(cmd, 0, json.dumps(meta).encode(), message)

    def run(cmd, *, check, capture_output, text=False):
        assert cmd[0] == "ffprobe" and check and capture_output
        if "-print_format" in cmd:
            return metadata(cmd)
        assert text and "-count_frames" in cmd
        if Path(cmd[-1]).read_text() == "003_2":
            return subprocess.CompletedProcess(cmd, 0, "3", "restricted decode diagnostic")
        return subprocess.CompletedProcess(cmd, 0, "60", "")

    monkeypatch.setattr(subprocess, "run", run)
    index = normalize_dataset(cfg)
    assert list(pd.read_parquet(index)["id"]) == ["001", "002", "003"]
    _, _, review = _reports(cfg)
    assert [r["id"] for r in review] == ["001", "002", "003", "004"]
    assert review[2]["output_frames"] == "3" and review[2]["output_probe_frames"] == "60"
    assert "output_frame_count_mismatch" in review[2]["warnings"]
    assert review[3]["peer_count"] == "0"
    console = capsys.readouterr()
    public = console.out + console.err + "".join(p.read_text() for p in (cfg.processed / "qc").iterdir())
    log = (cfg.processed / "logs/DEMO.log").read_text()
    for row, warning, stage in zip(review, ("source_probe_warning", "output_probe_warning",
                                            "decode_warning"), ("raw", "output", "decode")):
        assert warning in row["warnings"] and row["action"]
        detail = f"restricted {stage} diagnostic"
        assert detail in log and detail not in public
    normalize_dataset(cfg)
    summary, _, review = _reports(cfg)
    assert summary["activity"]["probe_hits"] == 4
    assert review[0]["historical_warnings"] == "source_probe_warning"
    assert review[3]["peer_count"] == "0"


def _cached_pair(tmp_path, monkeypatch, *, fail_validation):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg)
    outputs = pd.read_parquet(index).set_index("id")["norm_path"]
    a, b = Path(outputs["001"]), Path(outputs["002"])
    assert a.read_bytes() != b.read_bytes()
    if fail_validation:
        run = subprocess.run
        ledger = Ledger(cfg.processed / "ledger.sqlite")
        query = "SELECT input_hash, status FROM tasks WHERE id='001' AND stage='validate'"
        established = ledger.query(query)
        assert len(established) == 1 and established[0][1] == "ok"

        def fail_a(cmd, **kwargs):
            if cmd[0] == "ffprobe" and Path(cmd[-1]) == a:
                raise subprocess.CalledProcessError(1, cmd, stderr="temporary decode failure")
            return run(cmd, **kwargs)

        monkeypatch.setattr(subprocess, "run", fail_a)
        normalize_dataset(cfg)
        monkeypatch.setattr(subprocess, "run", run)
        summary, _, review = _reports(cfg)
        assert summary["activity"]["encoder_attempts"] == 0
        assert [(r["id"], r["reason"]) for r in review] == [("001", "decode_error")]
        assert list(pd.read_parquet(index)["id"]) == ["002"]
        assert ledger.query(query) == established
    calls.clear()
    return cfg, index, a, b, calls


def _check_swapped_output(tmp_path, monkeypatch, *, fail_validation):
    cfg, index, a, b, calls = _cached_pair(tmp_path, monkeypatch, fail_validation=fail_validation)
    a.write_bytes(b.read_bytes())
    assert normalize_dataset(cfg) == index
    summary, _, review = _reports(cfg)
    assert summary["state"] == "completed" and summary["activity"]["encoder_attempts"] == 0
    assert list(pd.read_parquet(index)["id"]) == ["002"]
    assert [(r["id"], r["reason"]) for r in review] == [("001", "stale_artifact")]
    assert calls == [("validate", "002_2")]


def test_swapped_output_rejected_without_prior_failure(tmp_path, monkeypatch):
    _check_swapped_output(tmp_path, monkeypatch, fail_validation=False)


def test_swapped_output_rejected_after_failed_cached_validation(tmp_path, monkeypatch):
    _check_swapped_output(tmp_path, monkeypatch, fail_validation=True)


def test_failed_cached_validation_allows_retry_and_new_conversion(tmp_path, monkeypatch):
    cfg, index, a, b, calls = _cached_pair(tmp_path, monkeypatch, fail_validation=True)
    old_a, old_b = a.read_bytes(), b.read_bytes()
    assert normalize_dataset(cfg) == index
    assert sorted(calls) == [("validate", "001_2"), ("validate", "002_2")]
    assert sorted(pd.read_parquet(index)["id"]) == ["001", "002"]
    assert not _reports(cfg)[2] and a.read_bytes() == old_a

    calls.clear()
    (cfg.raw / "001_2.mp4").write_bytes(b"changed input")
    normalize_dataset(cfg)
    assert [s for kind, s in calls if kind == "encode"] == ["001_2"]
    assert a.read_bytes() != old_a and b.read_bytes() == old_b
    calls.clear()
    normalize_dataset(cfg)
    assert sorted(calls) == [("validate", "001_2"), ("validate", "002_2")]
    assert sorted(pd.read_parquet(index)["id"]) == ["001", "002"]
    assert not _reports(cfg)[2]


def test_comparison_uses_only_suitable_raw_peers():
    target = ClipResult("A", "V", "000", "2", outcome="manual_review", source_frames=990)
    peers = [
        ClipResult("A", "V", str(n), "2", outcome="validated", source_frames=n,
                   source_duration_s=n / 25, source_fps=25, output_frames=1200)
        for n in range(950, 1051, 10)
    ]
    extra = replace(peers[0], id="extra", source_frames=5000)
    others = [
        replace(extra, dataset="B"), replace(extra, sit_version="other"),
        replace(extra, clip="1"), replace(extra, id="forced", override_applied=True),
        replace(extra, id="failed", outcome="failed"), replace(extra, id="bad", warnings=["bad"]),
        replace(extra, id="uncertain", source_fps=None), extra, extra,
    ]
    compare([target, *peers, *others])
    assert target.peer_count == 11 and target.median_duration_s == 40 and target.median_fps == 25
    assert (target.p10_frames, target.median_frames, target.p90_frames) == (960, 1000, 1040)
    assert target.difference_pct == -1 and "target_rate_unknown" in target.comparison
    assert "variable_duration" in target.comparison and target.outcome == "manual_review"
    unknown = ClipResult("A", "V", "001", "2", outcome="manual_review", source_frames=990)
    known = replace(unknown, id="002", source_fps=25, source_frames=None, outcome="failed")
    missing = replace(unknown, clip="3")
    compare([unknown, known, missing, peers[0], replace(extra, source_fps=30)])
    assert unknown.comparison == "inconclusive_multiple_rates" and unknown.median_frames is None
    assert known.peer_count == 1 and known.difference_pct is None
    assert "insufficient_single_peer" in known.comparison
    assert missing.peer_count == 0 and "insufficient" in missing.comparison
    wide = replace(peers[0], source_resolution="1280x720")
    small = replace(peers[1], source_resolution="640x480")
    same_size = replace(unknown, id="003", source_resolution="1280x720")
    compare([wide, small, same_size, unknown])
    assert same_size.peer_count == 1 and same_size.median_frames == wide.source_frames
    assert unknown.comparison == "inconclusive_multiple_resolutions"


def test_report_fallbacks_do_not_change_scientific_fps():
    for value in (None, "0", "N/A", "NaN", "inf", "-1", "2.5", "junk"):
        meta = _metadata(None, value)
        meta["streams"][0].update(nb_frames="70", duration="N/A")
        row = ClipResult("D", "V", "001", "2")
        row.measure_source(meta)
        assert row.source_frames == 70 and row.source_frames_origin == "nb_frames"
        assert row.source_duration_s == 2 and row.source_duration_origin == "format"
        assert row.source_fps is None and "invalid_nb_read_frames" in row.warnings
    row = ClipResult("D", "V", "002", "2")
    row.measure_source(_metadata(None, 60))
    assert row.source_fps == 30 and row.source_fps_origin == "count_over_duration"


def test_mismatched_failed_untracked_and_stale_artifacts(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {f"00{i}_2": _metadata() for i in range(1, 7)}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg)
    ledger = Ledger(cfg.processed / "ledger.sqlite")
    ledger.query("UPDATE tasks SET artifact='different.json' WHERE id='001' AND stage='probe'")
    ledger.query("UPDATE tasks SET status='fail' WHERE id='002' AND stage='normalize'")
    ledger.query("DELETE FROM tasks WHERE id='003' AND stage='normalize'")
    output = cfg.processed / "normalized"
    (output / "004_2.mkv").write_bytes(b"other media")
    (output / "005_2.mkv").write_bytes(b"")
    snapshot = {p: p.read_bytes() for p in output.iterdir()}
    calls.clear()
    normalize_dataset(cfg)
    assert {p: p.read_bytes() for p in output.iterdir()} == snapshot
    assert all(kind == "validate" for kind, _ in calls)
    summary, _, review = _reports(cfg)
    assert [r["reason"] for r in review] == [
        "artifact_path_mismatch", "artifact_failed_status", "unmatched_artifact",
        "stale_artifact", "invalid_artifact",
    ]
    assert summary["activity"]["normalized_hits"] == 1
    assert list(pd.read_parquet(index)["id"]) == ["006"]


def test_partial_encode_cannot_return_previous_output(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata()}
    _populate(cfg, inputs)
    fail = set()
    calls = _fake_media(monkeypatch, inputs, fail=fail)
    index = normalize_dataset(cfg)
    out = cfg.processed / "normalized/001_2.mkv"
    before = out.read_bytes(), out.stat().st_mtime_ns
    (cfg.raw / "001_2.mp4").write_bytes(b"changed")
    fail.add("001_2")
    calls.clear()
    normalize_dataset(cfg)
    assert (out.read_bytes(), out.stat().st_mtime_ns) == before
    assert pd.read_parquet(index).empty
    assert _reports(cfg)[2][0]["reason"] == "encode_error"
    assert calls == [("raw", "001_2"), ("encode", "001_2")]
    fail.clear()
    calls.clear()
    normalize_dataset(cfg)
    assert calls == [("encode", "001_2"), ("validate", "001_2")]


def test_copy_error_is_local_but_disk_full_stops_run(tmp_path, monkeypatch):
    import errno

    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(30, 60, canonical=True), "002_2": _metadata()}
    _populate(cfg, inputs)
    _fake_media(monkeypatch, inputs)

    def fail_copy(*args):
        raise failure

    monkeypatch.setattr("shutil.copyfile", fail_copy)
    failure = OSError("isolated source error")
    index = normalize_dataset(cfg)
    assert list(pd.read_parquet(index)["id"]) == ["002"]
    assert _reports(cfg)[2][0]["reason"] == "copy_error"
    failure = OSError(errno.ENOSPC, "disk full")
    with TestCase().assertRaises(OSError):
        normalize_dataset(cfg)
    assert _reports(cfg)[0]["state"] == "interrupted"


def test_raw_percentiles_in_review_csv(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {f"P{i}_2": _metadata(25, i, str(i / 25)) for i in range(950, 1051, 10)}
    inputs["DEMO01_2"] = _metadata(None, 990, None)
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    normalize_dataset(cfg)
    summary, _, review = _reports(cfg)
    assert summary["outcomes"]["validated"] == 11 and len(review) == 1
    row = review[0]
    assert row["source_frames_origin"] == "nb_read_frames" and row["peer_count"] == "11"
    assert row["override_candidate"] == '("DEMO01", "2")' and not cfg.force_normalize
    assert row["source_fps"] == "" and row["source_duration_s"] == ""
    assert [float(row[k]) for k in ("p10_frames", "median_frames", "p90_frames",
                                    "median_duration_s", "median_fps", "difference_pct")] == [
        960, 1000, 1040, 40, 25, -1,
    ]
    assert len(calls) == 12 + 11 + 11  # raw probes, encodes, output metadata checks
    assert not (cfg.processed / "qc/normalization_partial.csv").exists()


def test_invalid_candidate_preserves_good_output_and_can_retry(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    invalid = set()
    calls = _fake_media(monkeypatch, inputs, invalid=invalid)
    index = normalize_dataset(cfg)
    first = pd.read_parquet(index).iloc[0]
    output = Path(first.norm_path)
    before = output.read_bytes(), output.stat().st_mtime_ns
    inputs["001_2"] = _metadata(20, 40)
    Path(first.path).write_bytes(b"changed")
    invalid.add("001_2")
    normalize_dataset(cfg)
    assert _reports(cfg)[2][0]["reason"] == "missing_output_duration"
    assert list(pd.read_parquet(index)["id"]) == ["002"]
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before
    ledger = Ledger(cfg.processed / "ledger.sqlite")
    assert ledger.query("SELECT COUNT(*) FROM tasks WHERE stage='normalize' AND status='done'") == [(2,)]
    calls.clear()
    invalid.clear()
    normalize_dataset(cfg)
    assert [s for kind, s in calls if kind == "encode"] == ["001_2"]
    assert list(pd.read_parquet(index)["id"]) == ["001", "002"]
    assert json.loads(Path(first.probe_json).read_text()) == inputs["001_2"]
    assert not any("tmp" in Path(p).name for (p,) in ledger.query("SELECT artifact FROM tasks"))


def test_interrupted_after_bad_replacement_preserves_indexed_pair(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    invalid = set()
    _fake_media(monkeypatch, inputs, invalid=invalid)
    index = normalize_dataset(cfg)
    frame = pd.read_parquet(index)
    paths = [index, *map(Path, frame["norm_path"]), *map(Path, frame["probe_json"])]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
    for path in frame["path"]:
        Path(path).write_bytes(b"changed")
    inputs["001_2"] = _metadata(20, 40)
    invalid.add("001_2")
    inputs["002_2"] = KeyboardInterrupt()
    with TestCase().assertRaises(KeyboardInterrupt):
        normalize_dataset(cfg)
    assert _reports(cfg)[0]["state"] == "interrupted"
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths} == before


def test_confirmed_empty_keeps_historical_index_and_returns_none(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg)
    before = index.read_bytes()
    cfg.blacklist = ["001", "002"]
    assert normalize_dataset(cfg) is None
    empty = pd.read_parquet(index)
    assert empty.empty and list(empty.columns) == ["id", "clip", "path", "probe_json", "norm_path", "ok"]
    summary = _reports(cfg)[0]
    assert summary["eligible"] == 0 and summary["index_backup_created"]
    backups = list((cfg.processed / "qc").glob("*.parquet"))
    assert len(backups) == 1 and backups[0].read_bytes() == before
    assert normalize_dataset(cfg) is None
    assert backups[0].read_bytes() == before


def test_missing_or_unexpectedly_empty_source_preserves_index(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata()}
    _populate(cfg, inputs)
    _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg)
    before = index.read_bytes()
    cfg.raw.rename(tmp_path / "detached")
    with TestCase().assertRaises(NotADirectoryError):
        normalize_dataset(cfg)
    assert index.read_bytes() == before and _reports(cfg)[0]["state"] == "interrupted"
    cfg.raw.mkdir()
    with TestCase().assertRaises(RuntimeError):
        normalize_dataset(cfg)
    assert index.read_bytes() == before and _reports(cfg)[0]["state"] == "interrupted"
    assert _reports(cfg)[0]["storage_check_required"]


def test_detached_output_tree_does_not_trigger_bulk_encoding(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg)
    before = index.read_bytes()
    (cfg.processed / "normalized").rename(tmp_path / "detached")
    calls.clear()
    with TestCase().assertRaises(RuntimeError):
        normalize_datasets(registry={cfg.name: cfg})
    summary = _reports(cfg)[0]
    assert not calls and summary["reasons"]["missing_artifact"] >= 1
    assert summary["state"] == "interrupted" and index.read_bytes() == before
    assert summary["storage_check_required"]
    console = capsys.readouterr()
    assert "storage" in console.err.lower() and "incomplete" in console.out
    assert len(list((tmp_path / "detached").glob("*.mkv"))) == 2
    for path in (tmp_path / "detached").glob("*.mkv"):
        path.rename(cfg.processed / "normalized" / path.name)
    assert normalize_dataset(cfg) == index
    assert calls == [("validate", "001_2"), ("validate", "002_2")]
    assert not _reports(cfg)[0]["storage_check_required"]
    # A separate, isolated missing file permits the usual rebuild.
    (cfg.processed / "normalized/001_2.mkv").rename(tmp_path / "detached/001_2.mkv")
    calls.clear()
    normalize_dataset(cfg)
    assert [stem for kind, stem in calls if kind == "encode"] == ["001_2"]
    assert _reports(cfg)[0]["outcomes"]["validated"] == 2


def _assert_storage_interruption(cfg, index, before, capsys, reason):
    with TestCase().assertRaises(RuntimeError):
        normalize_datasets(registry={cfg.name: cfg}, out_name=index.name)
    summary = _reports(cfg)[0]
    assert summary["state"] == "interrupted" and summary["storage_check_required"]
    assert reason in summary["reasons"] or summary.get("storage_reason") == reason
    assert index.read_bytes() == before
    console = capsys.readouterr()
    assert "incomplete" in console.out and "storage" in console.err.lower()
    assert str(cfg.path) not in console.out + console.err


def test_relocated_cache_keeps_historical_index_until_restored(tmp_path, monkeypatch, capsys):
    cfg, index, a, b, calls = _cached_pair(tmp_path / "original", monkeypatch, fail_validation=False)
    before = index.read_bytes()
    original = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (a, b)}
    moved = tmp_path / "moved"
    cfg.path.rename(moved)
    relocated = replace(cfg, path=moved, raw=moved / "raw", corrected=moved / "corrected")
    _assert_storage_interruption(relocated, relocated.processed / index.name, before, capsys,
                                 "artifact_path_mismatch")
    assert not calls
    moved.rename(cfg.path)
    assert normalize_dataset(cfg) == index
    assert sorted(calls) == [("validate", "001_2"), ("validate", "002_2")]
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (a, b)} == original
    assert not _reports(cfg)[0]["storage_check_required"]


def _check_unavailable_ledger(tmp_path, monkeypatch, capsys, *, add_clip):
    cfg, index, a, b, calls = _cached_pair(tmp_path, monkeypatch, fail_validation=False)
    before = index.read_bytes()
    original = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (a, b)}
    ledger = cfg.processed / "ledger.sqlite"
    detached = tmp_path / "detached.sqlite"
    ledger.rename(detached)
    if add_clip:
        _populate(cfg, ["003_2"])
        calls = _fake_media(monkeypatch, {f"00{i}_2": _metadata() for i in range(1, 4)})
    _assert_storage_interruption(cfg, index, before, capsys, "missing_ledger")
    assert not ledger.exists() and not calls
    detached.rename(ledger)
    assert normalize_dataset(cfg) == index
    assert [s for kind, s in calls if kind == "encode"] == (["003_2"] if add_clip else [])
    assert [s for kind, s in calls if kind == "raw"] == (["003_2"] if add_clip else [])
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (a, b)} == original
    expected = ["001", "002", "003"] if add_clip else ["001", "002"]
    assert sorted(pd.read_parquet(index)["id"]) == expected
    assert not _reports(cfg)[0]["storage_check_required"]


def test_missing_ledger_does_not_create_empty_replacement(tmp_path, monkeypatch, capsys):
    _check_unavailable_ledger(tmp_path, monkeypatch, capsys, add_clip=False)


def test_new_source_cannot_mask_missing_ledger(tmp_path, monkeypatch, capsys):
    _check_unavailable_ledger(tmp_path, monkeypatch, capsys, add_clip=True)


def test_new_success_cannot_mask_unmatched_indexed_cache(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata(), "002_2": _metadata()}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    index = normalize_dataset(cfg, out_name="custom.parquet")
    before = index.read_bytes()
    # Simulate unavailable historical probe rows in an otherwise usable
    # ledger, so that a genuine new success reaches the publication guard.
    ledger = Ledger(cfg.processed / "ledger.sqlite")
    ledger.query("UPDATE tasks SET stage='detached_probe' WHERE stage='probe'")
    inputs["003_2"] = _metadata()
    _populate(cfg, ["003_2"])
    calls.clear()
    _assert_storage_interruption(cfg, index, before, capsys, "unmatched_artifact")
    summary = _reports(cfg)[0]
    assert summary["reasons"] == {"unmatched_artifact": 2, "validation_passed": 1}
    assert calls == [("raw", "003_2"), ("encode", "003_2"), ("validate", "003_2")]
    ledger.query("UPDATE tasks SET stage='probe' WHERE stage='detached_probe'")
    calls.clear()
    assert normalize_dataset(cfg, out_name=index.name) == index
    assert sorted(calls) == [("validate", f"00{i}_2") for i in range(1, 4)]
    assert sorted(pd.read_parquet(index)["id"]) == ["001", "002", "003"]


def test_index_destination_preflight_protects_internal_files_and_aliases(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata()}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    root = cfg.processed
    custom = "demo run.v2.parquet"
    assert normalize_dataset(cfg, out_name=custom) == root / custom
    assert list(pd.read_parquet(root / custom)["id"]) == ["001"]
    calls.clear()

    ledger = root / "ledger.sqlite"
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"untouched")
    (root / "link.parquet").symlink_to(ledger)
    (root / "hardlink.parquet").hardlink_to(ledger)
    (root / "redirect").symlink_to(root / "qc", target_is_directory=True)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    for name in (
        "ledger.sqlite", "ledger.sqlite-wal", "ledger.sqlite-shm", "ledger.sqlite-journal",
        "qc/normalization_summary.json", "logs/DEMO.log", "probes/001_2.json",
        "normalized/001_2.mkv", "../outside.parquet", str(outside),
        "link.parquet", "hardlink.parquet", "redirect/normalization_summary.json",
    ):
        with TestCase().assertRaises(ValueError) as caught:
            normalize_dataset(cfg, out_name=name)
        assert str(tmp_path) not in str(caught.exception) and name not in str(caught.exception)
        assert not calls and snapshot() == before
    assert (root / "link.parquet").is_symlink()
    assert (root / "hardlink.parquet").samefile(ledger)
    assert Ledger(ledger).query("PRAGMA integrity_check") == [("ok",)]


def test_later_unknown_key_rejected_before_first_dataset(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    inputs = {"001_2": _metadata()}
    _populate(cfg, inputs)
    calls = _fake_media(monkeypatch, inputs)
    keys = ["PRIVATE_VALID", "PRIVATE_MISSING"]
    with TestCase().assertRaises(KeyError) as caught:
        normalize_datasets(keys, registry={keys[0]: cfg})
    console = capsys.readouterr()
    public = console.out + console.err + str(caught.exception)
    assert all(value not in public for value in [*keys, str(tmp_path), "001_2"])
    assert not calls and not cfg.processed.exists()
