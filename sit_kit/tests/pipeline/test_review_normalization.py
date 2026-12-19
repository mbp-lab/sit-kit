"""Exercise the private reviewer against disposable schema-v2 reports."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sit_kit.pipeline.normalization_qc import ClipResult, RunReport
from sit_kit.pipeline.review_normalization import main


class ReviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.qc = self.root / "qc"
        self.summary = self.qc / "normalization_summary.json"
        self.report = self.qc / "normalization_report.csv"
        self.args = ["--qc-dir", str(self.qc)]

    def publish(self, rows=None):
        cfg = SimpleNamespace(processed=self.root, name="DEMO", parts={"2": []},
                              sit_version=SimpleNamespace(name="PC_ADULT"))
        run = RunReport(cfg)
        if rows is None:
            rows = self.sample_rows()
        run.discovered = run.eligible = len(rows)
        with run.recording() as append:
            for row in rows:
                append(row)
        # A stale review CSV must never be used as evidence.
        (self.qc / "manual_review.csv").write_bytes(b"STALE\xff")

    def sample_rows(self):
        duplicate = ClipResult("DEMO", "PC_ADULT", "FICTIVE", "2",
                               outcome="failed", reason="duplicate_key")
        return [
            ClipResult("DEMO", "PC_ADULT", "LOW\x1b[2J", "2", stage="normalize",
                       outcome="excluded_low_fps", reason="below_minimum_fps",
                       source_frames=20, source_fps=10, source_duration_s=2,
                       source_fps_origin="avg_frame_rate"),
            duplicate, duplicate,
            ClipResult("DEMO", "PC_ADULT", "00071", "2", stage="normalize",
                       outcome="manual_review", reason="unknown_fps", source_frames=87,
                       source_fps_origin="unknown", warnings=["missing_source_duration"]),
            ClipResult("DEMO", "PC_ADULT", "WARNONLY", "2", stage="validate",
                       outcome="validated", reason="validation_passed", route="cached",
                       warnings=["source_probe_warning"]),
        ]

    def invoke(self, *args, tty=True, reject=False):
        stream = StringIO()
        stream.isatty = lambda: tty
        with redirect_stdout(stream), redirect_stderr(StringIO()) as errors:
            status = main([*self.args, *args])
        out, err = stream.getvalue(), errors.getvalue()
        for secret in (str(self.root), "WARNONLY", "STALE", "SENSITIVE", "Traceback", "\x1b"):
            self.assertNotIn(secret, out + err)
        for token in ("00071", "FICTIVE", "LOW"):
            self.assertNotIn(token, err)
            if reject or "--show-ids" not in args:
                self.assertNotIn(token, out)
        if reject:
            self.assertNotEqual(status, 0)
            self.assertEqual(out, "")
            self.assertTrue(err.strip())
        else:
            self.assertEqual(status, 0, err)
        return out

    def test_only_read_the_two_reports_and_group_private_exceptions(self):
        self.publish()

        def inventory():
            return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.root.rglob("*")}

        before = inventory()
        original = Path.open

        def only_pair(path, mode="r", *args, **kwargs):
            self.assertIn(path, (self.report, self.summary))
            self.assertIn(mode, ("r", "rb"))
            return original(path, mode, *args, **kwargs)

        with (
            patch.dict(sys.modules, {"sit_kit.data.datasets": None}),
            patch.object(Path, "open", only_pair),
            patch("os.scandir", side_effect=AssertionError("unexpected scan")),
            patch("subprocess.run", side_effect=AssertionError("unexpected tool call")),
            patch("sqlite3.connect", side_effect=AssertionError("unexpected ledger access")),
        ):
            compact = self.invoke(tty=False)
            self.assertEqual(compact, self.invoke())
            self.assertNotIn("Total", compact)
            self.assertIn("1 held (1 ID), 1 low FPS, 2 failed", compact)
            self.assertIn("3 IDs incomplete after validation", compact)
            self.assertEqual(compact.count("--qc-dir"), 1)
            self.assertLessEqual(len(compact.splitlines()), 6)
            verbose = self.invoke("--verbose", tty=False)
            self.assertIn("Source FPS origins", verbose)
            self.assertIn("5 review CSV rows", verbose)
            self.assertNotIn("cfg.force_normalize", verbose)
            self.invoke("--show-ids", tty=False, reject=True)
            self.invoke("--verbose", "--show-ids", tty=False, reject=True)
            details = self.invoke("--show-ids")
            combined = self.invoke("--show-ids", "--verbose")
            self.assertTrue(combined.startswith(details))
            self.assertEqual(combined.count("Warning code"), 1)
        self.assertEqual(before, inventory())
        self.assertTrue(details.startswith("Manual timing review"))
        self.assertLess(details.index('("00071", "2")'), details.index('ID "FICTIVE"'))
        self.assertLess(details.index('ID "FICTIVE"'), details.index(r'ID "LOW\u001b[2J"'))
        self.assertEqual(details.count('ID "FICTIVE"'), 1)
        self.assertEqual(details.count("duplicate_key"), 2)
        self.assertEqual(details.count('("'), 1)
        for token in ("--qc-dir", "files found", "Warning code", "Total"):
            self.assertNotIn(token, details)
        for evidence in ('clip "2"', "Source FPS unknown", "87", "Strict peers 0",
                         "below_minimum_fps", "no compatible peers", "Check artifact identity"):
            self.assertIn(evidence, details)

    def test_empty_completed_run(self):
        self.publish([])
        out = self.invoke("--show-ids")
        self.assertIn("empty", self.invoke())
        self.assertIn("empty", out.lower())
        self.assertIn("No timing holds remain", out)
        self.assertNotIn('ID "', out)

    def test_summarize_saved_peer_evidence_and_count_historical_warnings_once(self):
        rows = self.sample_rows()
        rows[-1].historical_warnings = ["source_probe_warning"]
        rows[-1].warnings.append("encoder_warning")
        peer = ClipResult("DEMO", "PC_ADULT", "PEER", "2", outcome="validated",
                          reason="validation_passed", stage="validate", source_frames=50,
                          source_duration_s=2, source_fps=25)
        self.publish([*rows, peer])
        single = self.invoke("--verbose")
        self.assertIn("one peer (1)", single)
        self.assertIn("source_probe_warning 1 0 0 0 1", " ".join(single.split()))
        self.assertIn("encoder_warning 1 0 0 0 1", " ".join(single.split()))
        other = ClipResult("DEMO", "PC_ADULT", "OTHER", "2", outcome="validated",
                           reason="validation_passed", stage="validate", source_frames=60,
                           source_duration_s=2, source_fps=30)
        self.publish([*self.sample_rows(), peer, other])
        mixed = self.invoke("--show-ids", "--verbose")
        self.assertIn("mixed profiles (1)", mixed)
        self.assertIn("Strict peers 0 (mixed rates)", mixed)
        self.assertNotIn("PEER", mixed)

    def test_warning_breakdown_is_bounded_even_for_complete_ids(self):
        warned = self.sample_rows()[-1]
        warned.warnings += ["invalid_nb_frames", "invalid_stream_duration", "encoder_warning",
                            "decode_warning", "missing_source_frames", "missing_source_duration"]
        self.publish([warned])
        compact = self.invoke()
        self.assertIn("additional warnings", compact)
        self.assertNotIn("Warning code", compact)
        self.assertLessEqual(len(compact.splitlines()), 6)
        out = self.invoke("--show-ids", "--verbose")
        for warning in warned.warnings:
            self.assertIn(warning + " 1 0 0 0 1", " ".join(out.split()))
        self.assertIn("No timing holds remain", out)
        self.assertNotIn('ID "', out)

    def test_require_one_directory_and_explicit_opt_in(self):
        self.publish()
        self.invoke("--show-id", reject=True)
        self.invoke("--qc-dir", str(self.qc), "--show-ids", reject=True)
        self.args = []
        self.invoke("--show-ids", reject=True)

    def held(self, **changes):
        target = replace(self.sample_rows()[3], id="0007", source_frames=990,
                         source_frames_origin="nb_read_frames")
        return replace(target, **changes)

    def peer(self, name, frames, **changes):
        reference = replace(self.sample_rows()[-1], id=name, warnings=["missing_source_duration"],
                            source_frames=frames, source_frames_origin="nb_read_frames",
                            source_fps=25, source_fps_origin="avg_frame_rate",
                            output_frames=77777, output_probe_frames=88888, output_duration_s=500)
        return replace(reference, **changes)

    @staticmethod
    def timing_rows(out):
        return [" ".join(line.split()) for line in out.splitlines()
                if line.strip().startswith('("')]

    def test_duration_free_raw_counts_are_separate_from_strict_evidence(self):
        self.publish([self.held(), self.peer("A", 900), self.peer("B", 1000), self.peer("C", 1100)])
        before = self.report.read_bytes()
        with self.report.open(newline="") as stream:
            target = next(csv.DictReader(stream))
        self.assertEqual(target["peer_count"], "0")
        self.assertEqual(target["comparison"], "insufficient_no_compatible_peers")
        for field in ("median_frames", "median_duration_s", "p10_frames", "p90_frames",
                      "median_fps", "difference_pct"):
            self.assertEqual(target[field], "")
        out = self.invoke("--show-ids")
        self.assertIn("Strict peers 0", out)
        self.assertIn("cfg.force_normalize key", out)
        self.assertIn("Original frames from validated clips", out)
        self.assertIn("Source FPS", out)
        self.assertIn('("0007", "2") 990 3 1000.0 900 1100 25 FPS / unknown size / nb_read_frames '
                      'Above half',
                      " ".join(out.split()))
        self.assertEqual(out.count("Count check only. Source rate and synchronization still "
                                   "need review."), 1)
        for token in ("77777", "88888", ".mp4", ".mkv", "approved", "safe", "force_normalize ="):
            self.assertNotIn(token, out)
        self.assertEqual(self.report.read_bytes(), before)
        for args in ([], ["--verbose"]):
            aggregate = self.invoke(*args)
            self.assertNotIn("0007", aggregate)
            self.assertNotIn("1000.0", aggregate)

    def test_descriptive_reference_is_per_clip_and_excludes_unreliable_measurements(self):
        # A participant can supply a good reference even if another key failed.
        bad = ClipResult("DEMO", "PC_ADULT", "A", "3", outcome="failed", reason="probe_error")
        excluded = self.peer("EXTRA", 5000)
        warned = ["source_probe_warning"]
        rows = [
            self.held(source_resolution="640x480"),
            self.peer("A", 912, source_resolution="640x480", source_fps_origin="r_frame_rate"),
            bad, replace(bad, id="B", clip="2", source_frames=5000, source_fps=25,
                         source_resolution="640x480", source_frames_origin="nb_read_frames",
                         source_fps_origin="avg_frame_rate"),
            excluded, excluded,
            self.peer("0007", 5000, clip="3"),
            self.peer("HIST", 5000, warnings=warned, historical_warnings=warned),
            self.peer("OLD", 5000, warnings=["historical_override_unknown"]),
            self.peer("FORCED", 5000, override_applied=True, assumed_fps=30),
            self.peer("COUNT", None, source_frames_origin=""),
            self.peer("RATE", 5000, source_fps=None, source_fps_origin="unknown"),
            self.peer("ORIGIN", 5000, source_fps_origin=""),
            self.peer("DECLARED", 5000, source_frames_origin="nb_frames"),
        ]
        for r in rows:
            r.source_resolution = "640x480"
        rows += [self.peer("WIDE", 5000, source_resolution="1280x720"), self.peer("NOSIZE", 5000)]
        self.publish(rows)
        out = self.invoke("--show-ids")
        self.assertIn('("0007", "2") 990 1 912.0 912 912', " ".join(out.split()))
        self.assertIn("single peer", out)
        row, = self.timing_rows(out)
        self.assertTrue(row.endswith("Unknown"), row)
        self.assertNotIn("5000", out)
        self.assertNotIn("nb_frames", out)

    def test_multiple_profiles_are_factored_once_with_no_target_count_or_rate_inference(self):
        self.publish([
            self.held(source_frames=None, source_frames_origin="",
                      warnings=["missing_source_frames"]),
            self.held(id="0012", source_frames_origin="nb_frames"),
            self.peer("A", 900, source_resolution="640x480"),
            self.peer("B", 1000, source_resolution="640x480", source_fps=30),
            self.peer("C", 1100, source_resolution="640x480", source_frames_origin="nb_frames"),
            self.peer("D", 1200, source_resolution="1280x720"),
            self.peer("E", 1300),
        ])
        out = self.invoke("--show-ids")
        compact = " ".join(out.split())
        self.assertIn('("0007", "2") - P1, P2, P3, P4, P5 Unknown', compact)
        declared = next(line for line in out.splitlines() if '("0012", "2")' in line)
        self.assertEqual(" ".join(declared.split()), '("0012", "2") 990 P3 Unknown')
        for size in ("unknown size", "640x480", "1280x720"):
            self.assertIn(size, out)
        self.assertIn("30 FPS", out)
        self.assertEqual(sum("single peer" in line for line in out.splitlines()
                             if line.strip().startswith("P") and "FPS" in line), 5)
        self.assertEqual(out.count("nb_frames"), 1)
        for count in (900, 1000, 1100, 1200, 1300):
            self.assertEqual(out.count(f"{count}.0"), 1)
        self.assertNotIn("difference", out.lower())

    def test_raw_half_mean_uses_unrounded_counts_and_requires_a_known_count_origin(self):
        for frames, expected in ((199, "Low"), (200, "Low"), (201, "Above half")):
            with self.subTest(frames=frames):
                self.publish([self.held(source_frames=frames),
                              self.peer("A", 399), self.peer("B", 401)])
                details = self.invoke("--show-ids")
                header = next(s for s in details.splitlines() if "cfg.force_normalize" in s)
                self.assertTrue(header.rstrip().endswith("≤½ raw mean?"))
                row, = self.timing_rows(details)
                self.assertTrue(row.endswith(expected), row)

        # 399 + 20*400 over 21 rounds to 400.0. Half the actual mean is below 200.
        self.publish([self.held(source_frames=200), self.peer("A", 399),
                      *(self.peer(f"B{i}", 400) for i in range(20))])
        out = self.invoke("--show-ids")
        self.assertIn('("0007", "2") 200 21 400.0 399 400', " ".join(out.split()))
        self.assertIn("Above half", out)
        for frames in (None, 200):
            with self.subTest(frames=frames, origin=""):
                self.publish([self.held(source_frames=frames, source_frames_origin=""),
                              self.peer("A", 400), self.peer("B", 400)])
                out = self.invoke("--show-ids")
                row, = self.timing_rows(out)
                self.assertIn("2 400.0 400 400", row)
                self.assertTrue(row.endswith("Unknown"), row)

    def test_raw_half_mean_is_per_profile_and_ignores_singletons(self):
        self.publish([
            self.held(id="DEMO01", source_frames=200),
            self.held(id="DEMO02", source_frames=300),
            self.held(id="DEMO03", source_frames=301),
            self.peer("A", 400, source_fps=20), self.peer("B", 400, source_fps=20),
            self.peer("C", 600, source_fps=30), self.peer("D", 600, source_fps=30),
            self.peer("E", 800, source_fps=40),
        ])
        out = self.invoke("--show-ids")
        self.assertEqual(self.timing_rows(out), [
            '("DEMO01", "2") 200 P1, P2, P3 Low in all',
            '("DEMO02", "2") 300 P1, P2, P3 Mixed (P2 low)',
            '("DEMO03", "2") 301 P1, P2, P3 Above half in all',
        ])
        self.assertIn("single peer", out)
        self.assertIn("≤½ raw mean?", out)

    def test_original_rates_stay_separate_when_outputs_share_one_rate(self):
        rates = [(15, 300), (20, 400), (20.083, 402), (30.303030303030305, 606)]
        peers = [
            self.peer(f"REF{i}{j}", count, source_fps=rate, output_frames=600,
                      output_frames_origin="nb_read_frames", output_probe_frames=600,
                      output_fps=30, output_fps_origin="avg_frame_rate",
                      output_duration_s=20, output_duration_origin="stream")
            for i, (rate, count) in enumerate(rates) for j in range(2)
        ]
        self.publish([self.held(source_frames=300), *peers])
        raw = self.invoke("--show-ids")
        self.assertIn('("0007", "2") 300 P1, P2, P3, P4 Mixed (P4 low)', " ".join(raw.split()))
        for label in ("15 FPS", "20 FPS", "20.083 FPS", "30.303 FPS"):
            self.assertIn(label, raw)
        self.assertNotIn("30.303030303", raw)
        self.assertIn("8/8 compared, 0 low, 0 high", self.invoke())

        # Changing only the normalized count affects the output check, never the held table.
        peers[0] = replace(peers[0], output_frames=630, output_probe_frames=630)
        self.publish([self.held(source_frames=300), *peers])
        self.assertIn("8/8 compared, 0 low, 1 high", self.invoke())
        self.assertEqual(raw, self.invoke("--show-ids"))

    def test_close_rates_do_not_merge_on_display_rounding(self):
        self.publish([
            self.held(source_frames=300),
            self.peer("A", 598, source_fps=30.30301), self.peer("B", 598, source_fps=30.30301),
            self.peer("C", 602, source_fps=30.30302), self.peer("D", 602, source_fps=30.30302),
        ])
        out = " ".join(self.invoke("--show-ids").split())
        self.assertIn('("0007", "2") 300 P1, P2 Mixed (P2 low)', out)
        self.assertIn('P1 "2" 2 598.0 598 598', out)
        self.assertIn('P2 "2" 2 602.0 602 602', out)

    def test_no_matching_group_and_corrupt_counts_or_rates(self):
        self.publish([self.held(), self.peer("A", 123, source_frames_origin="nb_frames")])
        out = self.invoke("--show-ids")
        self.assertIn('("0007", "2") 990 - - - -', " ".join(out.split()))
        row, = self.timing_rows(out)
        self.assertTrue(row.endswith("Unknown"), row)
        self.assertEqual(out.count("no qualifying profile"), 1)
        for change in (dict(source_frames=0), dict(source_frames=-2), dict(source_fps=-1),
                       dict(source_fps="NaN"), dict(source_resolution="SENSITIVE")):
            with self.subTest(change=change):
                self.publish([self.held(), replace(self.peer("BAD", 100), **change)])
                self.invoke("--show-ids", reject=True)

    def test_missing_and_corrupt_files_are_never_created_or_repaired(self):
        self.invoke("--show-ids", reject=True)
        self.assertFalse(self.qc.exists())
        for path in (self.report, self.summary):
            self.publish()
            path.unlink()
            self.invoke("--show-ids", reject=True)
            self.assertFalse(path.exists())
            path.write_bytes(b"SENSITIVE\xff")
            self.invoke("--show-ids", reject=True)
            self.assertEqual(path.read_bytes(), b"SENSITIVE\xff")

    def test_unsupported_incomplete_or_inconsistent_summary(self):
        self.publish()
        original = json.loads(self.summary.read_text())
        for change in (dict(schema_version=3), dict(state="interrupted"),
                       dict(storage_check_required=True), dict(storage_reason="SENSITIVE"),
                       dict(processed=4), dict(eligible=6),
                       dict(warning_clips=0), dict(review_rows=4),
                       dict(activity={**original["activity"], "normalized_hits": 0}),
                       dict(outcomes={**original["outcomes"], "failed": 1, "validated": 2})):
            with self.subTest(change=change):
                self.summary.write_text(json.dumps(original | change))
                self.invoke("--show-ids", reject=True)

    def test_bad_final_row_or_header_blocks_all_ids(self):
        self.publish()
        with self.report.open(newline="") as stream:
            header, *rows = csv.reader(stream)
        for key in ("run_id", "dataset", "sit_version", "outcome", "id", "shape", "header",
                    "reason", "comparison", "peer_count", "source_frames", "source_fps", "action",
                    "source_fps_origin", "median_frames", "output_duration_s", "path"):
            with self.subTest(key=key):
                fields, last = header.copy(), rows[-1].copy()
                if key == "shape":
                    last.pop()
                elif key == "header":
                    fields[fields.index("id")] = "SENSITIVE"
                elif key == "path":
                    last[header.index("id")] = "/SENSITIVE/source"
                else:
                    last[header.index(key)] = "" if key == "id" else "SENSITIVE"
                with self.report.open("w", newline="") as stream:
                    csv.writer(stream).writerows([fields, *rows[:-1], last])
                self.invoke("--show-ids", reject=True)

    def test_replacement_during_read_blocks_all_ids(self):
        self.publish()
        original = Path.open

        def open_and_change(path, *args, **kwargs):
            if path == self.report:
                self.summary.write_text('{"state":"in_progress"}')
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", open_and_change):
            self.invoke("--show-ids", reject=True)

    def test_replaced_csv_with_unchanged_marker_blocks_all_ids(self):
        self.publish()
        replacement = self.root / "replacement"
        replacement.write_bytes(self.report.read_bytes())
        original = Path.open

        def open_and_replace(path, *args, **kwargs):
            stream = original(path, *args, **kwargs)
            if path == self.report:
                replacement.replace(path)
            return stream

        with patch.object(Path, "open", open_and_replace):
            self.invoke("--show-ids", reject=True)
