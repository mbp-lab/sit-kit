"""Verify copyable keys and strict evidence on disposable v2 writer output."""

import ast
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sit_kit.pipeline.normalization_qc import ClipResult, RunReport
from sit_kit.pipeline.review_normalization import main


class EvidenceTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = SimpleNamespace(processed=root, name="DEMO", parts={"2": []},
                                   sit_version=SimpleNamespace(name="PC_ADULT"))
        self.qc = root / "qc"
        self.report = self.qc / "normalization_report.csv"
        self.hold = ClipResult(
            "DEMO", "PC_ADULT", "0007", "2", stage="normalize", outcome="manual_review",
            reason="unknown_fps", source_fps_origin="unknown", source_frames=990,
            source_frames_origin="nb_read_frames", warnings=["missing_source_duration"],
        )
        self.peer = ClipResult(
            "DEMO", "PC_ADULT", "PEER", "2", stage="validate", outcome="validated",
            reason="validation_passed", route="cached", source_fps=25,
            source_fps_origin="avg_frame_rate", source_resolution="640x480",
            source_frames=1000, source_frames_origin="nb_read_frames",
            source_duration_s=40, source_duration_origin="stream",
        )

    def publish(self, *rows):
        run = RunReport(self.cfg)
        run.discovered = run.eligible = len(rows)
        with run.recording() as append:
            for row in rows:
                append(replace(row))  # Keep the fixture free of previous comparison results.

    def inspect(self, *flags, reject=False, private=True, tty=True):
        out, err = StringIO(), StringIO()
        out.isatty = lambda: tty
        args = ["--qc-dir", str(self.qc), *flags]
        if private:
            args.append("--show-ids")
        with redirect_stdout(out), redirect_stderr(err):
            status = main(args)
        for token in (str(self.cfg.processed), "SENSITIVE", "Traceback", "\x1b"):
            self.assertNotIn(token, out.getvalue() + err.getvalue())
        for token in ("0007", "EARLY", "NEAR_RATE", "REFERENCE", "HELD_ONLY"):
            self.assertNotIn(token, err.getvalue())
            if not private:
                self.assertNotIn(token, out.getvalue())
        if reject:
            self.assertNotEqual(status, 0)
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue().strip())
        else:
            self.assertEqual(status, 0, err.getvalue())
        return out.getvalue()

    def reject_last_row_edits(self, *edits):
        with self.report.open(encoding="utf-8", newline="") as stream:
            *others, last = csv.DictReader(stream)
        for edit in edits:
            with self.subTest(edit=edit):
                with self.report.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=last.keys())
                    writer.writeheader()
                    writer.writerows([*others, last | edit])
                self.inspect(reject=True)
                self.inspect("--output-qc", "--verbose", reject=True)

    def output(self, identifier, frames=600, clip="2", *, seconds=20, origin="stream"):
        return replace(self.peer, id=identifier, clip=clip, output_frames=frames,
                       output_frames_origin="nb_read_frames", output_probe_frames=frames,
                       output_fps=30, output_fps_origin="avg_frame_rate",
                       output_duration_s=seconds, output_duration_origin=origin)

    def test_output_qc_groups_rates_durations_and_private_exceptions_without_writes(self):
        rows = [replace(self.hold, id="HELD_ONLY")]
        for clip, frames in (("2", 570), ("3", 630)):
            rows.extend([
                replace(self.output("0007", frames, clip, seconds=19), source_frames=325),
                self.output("REFERENCE_A", clip=clip),
                self.output("REFERENCE_B", clip=clip, seconds=21, origin="format"),
                self.output("REFERENCE_C", clip=clip, seconds=22, origin="format"),
            ])
        rows.append(replace(self.output('NEAR_RATE"\x1b[2J'), output_fps=29.97,
                            output_fps_origin="r_frame_rate"))
        self.publish(*rows)

        def inventory():
            return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.qc.iterdir()}

        before = inventory()
        original = Path.open

        def only_pair(path, mode="r", *args, **kwargs):
            self.assertIn(path, (self.report, self.qc / "normalization_summary.json"))
            self.assertIn(mode, ("r", "rb"))
            return original(path, mode, *args, **kwargs)

        with (
            patch.object(Path, "open", only_pair),
            patch.dict(sys.modules, {"sit_kit.data.datasets": None}),
            patch("os.scandir", side_effect=AssertionError("unexpected scan")),
            patch("sqlite3.connect", side_effect=AssertionError("unexpected database")),
            patch("subprocess.run", side_effect=AssertionError("unexpected command")),
        ):
            for flags in (["--output-qc"], ["--output-qc", "--verbose"]):
                summary = self.inspect(*flags, private=False, tty=False)
                self.assertIn("8/9 compared, 1 low, 1 high, 1 unassessed", summary)
                self.assertRegex(summary, r"IDs flagged on 2\+ clip keys\D+1\b")
                for value in ("29.97", "592.5", "607.5", "stream", "format", "19.5", "21.5"):
                    self.assertIn(value, summary)
                self.inspect(*flags, tty=False, reject=True)
            private = self.inspect("--output-qc")
            detailed = self.inspect("--output-qc", "--verbose")
        self.assertEqual(inventory(), before)
        self.assertEqual(private.count('ID "0007"'), 1)
        self.assertNotIn("REFERENCE", private)
        self.assertIn("REFERENCE_A", detailed)
        for token in ('clip "2"', 'clip "3"', "570", "630", "325", "600", "-5.00%", "+5.00%",
                      "Low", "High", "insufficient peers", r'NEAR_RATE\"\u001b[2J'):
            self.assertIn(token, private)
        for token in ("HELD_ONLY", "cfg.force_normalize", "Manual timing review"):
            self.assertNotIn(token, private + detailed)

    def test_output_qc_missing_decoded_count_never_uses_probe_or_source(self):
        missing = replace(self.output("0007"), output_frames=None, output_frames_origin="",
                          warnings=["uncertain_output_frames"])
        self.publish(missing, *(self.output(f"REFERENCE{i}") for i in range(4)))
        summary = self.inspect("--output-qc", private=False)
        self.assertIn("4/5 compared, 0 low, 0 high, 1 unassessed", summary)
        self.assertIn('ID "0007"', self.inspect("--output-qc"))
        # Older v2 record missing all output measurements, with a nontrivial clip key.
        self.publish(replace(self.peer, clip='02"\tX'))
        self.assertIn("1 unassessed", self.inspect("--output-qc", private=False))
        self.assertIn(r'02\"\tX', self.inspect("--output-qc"))
        self.publish()
        self.assertIn("no outputs", self.inspect("--output-qc", private=False).lower())

    def test_output_qc_rejects_bad_evidence_before_any_private_rows(self):
        self.publish(self.output("EARLY"), self.output("0007"))
        self.reject_last_row_edits(
            dict(output_frames_origin="nb_frames"), dict(output_fps_origin="count_over_duration"),
            dict(output_duration_origin="SENSITIVE"), dict(output_frames="0"),
            dict(output_probe_frames="1.5"), dict(output_duration_s="NaN"), dict(output_fps="inf"),
        )
        self.publish(self.output("EARLY"), self.output("0007"))
        original = Path.open

        def change_marker(path, *args, **kwargs):
            if path == self.report:
                (self.qc / "normalization_summary.json").write_text('{"state":"in_progress"}')
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", change_marker):
            self.inspect("--output-qc", "--verbose", reject=True)

    def test_candidate_must_match_exact_strings_even_after_an_earlier_valid_hold(self):
        self.publish(replace(self.hold, id="EARLY"), self.hold)
        self.assertIn('("0007", "2")', self.inspect())
        self.reject_last_row_edits(
            dict(id="7"), dict(clip="02"), dict(override_candidate='("7", "2")'),
            dict(override_candidate=""), dict(override_candidate="SENSITIVE"),
            dict(override_candidate="('0007', '2')"),
        )
        self.publish(self.hold, self.peer)
        self.reject_last_row_edits(dict(override_candidate='("PEER", "2")'))

    def test_reject_impossible_or_ambiguous_holds_even_if_totals_agree(self):
        for bad in (replace(self.hold, source_fps=25, source_fps_origin="avg_frame_rate"),
                    replace(self.hold, override_configured=True, override_applied=True,
                            assumed_fps=30, warnings=["override_applied"]),
                    replace(self.hold, stage="validate")):
            self.publish(bad)
            self.inspect(reject=True)
        for collision in (self.hold, replace(self.peer, id=self.hold.id)):
            self.publish(self.hold, collision)
            self.inspect(reject=True)

    def test_recompute_flags_and_statistics_including_failed_probes_and_missing_counts(self):
        failed = ClipResult("DEMO", "PC_ADULT", "FAILED", "2",
                            outcome="failed", reason="probe_error")
        self.publish(failed, self.peer, self.hold)
        self.assertIn('("0007", "2")', self.inspect())
        self.reject_last_row_edits(
            dict(comparison="descriptive|insufficient_single_peer"),
            dict(peer_count="2", comparison="descriptive|target_rate_unknown"),
            *({key: "9999"} for key in ("median_frames", "p10_frames", "p90_frames",
                                       "median_fps", "median_duration_s", "difference_pct")),
            dict(difference_pct=""), dict(source_resolution="320x240"),
        )
        invented = dict(peer_count="1", median_frames="1000", p10_frames="1000",
                        p90_frames="1000", median_fps="25", median_duration_s="40")
        flags = "descriptive|target_rate_unknown|insufficient_single_peer"
        self.publish(failed, self.hold)
        self.inspect()
        self.reject_last_row_edits(dict(invented, comparison=flags, difference_pct="-1"))
        self.publish(self.hold, failed)
        self.reject_last_row_edits(dict(invented, comparison=flags + "|missing_count"))
        self.publish(self.peer, replace(self.peer, id="WIDE", source_resolution="1280x720"),
                     self.hold)
        self.inspect()
        self.reject_last_row_edits(dict(comparison="inconclusive_multiple_rates"))

    def test_strict_fractional_percentiles_and_missing_target_count_round_trip(self):
        other = replace(self.peer, id="OTHER", source_frames=1001, source_duration_s=40.04)
        missing = replace(self.hold, id="MISSING", source_frames=None, source_frames_origin="",
                          warnings=["missing_source_frames", "missing_source_duration"])
        self.publish(self.peer, other, self.hold, missing)
        details = self.inspect()
        self.assertIn("Strict peers 2", details)
        self.assertEqual(details.count("P1"), 3)  # Two holds share one lookup row.
        self.assertEqual(details.count("1000.5"), 1)
        self.assertIn('("MISSING", "2") - P1', " ".join(details.split()))
        self.reject_last_row_edits(dict(median_frames="1000"), dict(p90_frames="1001"),
                                   dict(difference_pct="0"))

    def test_copyable_key_round_trips_as_python_including_non_bmp_and_control_characters(self):
        target = replace(self.hold, id='0007"µ\U0001f52c\x1b[2J\nX', clip="02")
        self.publish(target)
        output = self.inspect()
        self.assertNotIn("\x1b", output)
        keys = re.findall(r'\("(?:\\.|[^"\\])*", "(?:\\.|[^"\\])*"\)', output)
        self.assertEqual(len(keys), 1)
        self.assertEqual(ast.literal_eval(keys[0]), (target.id, target.clip))
