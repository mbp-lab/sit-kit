"""Review synthetic v2 pairs in one command without loading the study registry."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sit_kit.pipeline import review_normalization as reviewer
from sit_kit.pipeline.normalization_qc import ClipResult, RunReport


BATCH = ("--all-active", "--source-qc")
ESCAPED = 'SINGLE"\x1b[2J'


class SourceReviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.destination = self.root / "private"
        self.destination.mkdir(mode=0o700)
        self.export = ("--private-report-dir", str(self.destination))
        self.enterContext(patch.dict(sys.modules, {
            "sit_kit.data.datasets": None, "sit_kit.data.loader": None,
        }))

    def publish(self, name, *sparse, exceptions=False):
        cfg = SimpleNamespace(processed=self.root / name, name=name, parts={"1": []},
                              sit_version=SimpleNamespace(name="TEST"))
        run = RunReport(cfg)
        rows = [ClipResult(
            name, "TEST", identifier, clip, outcome="validated", reason="validation_passed",
            stage="validate", route="cached", warnings=["missing_source_duration"],
            source_frames=160, source_frames_origin="nb_read_frames",
            source_fps=30, source_fps_origin="avg_frame_rate",
            output_frames=600, output_frames_origin="nb_read_frames",
            output_fps=30, output_fps_origin="avg_frame_rate", output_probe_frames=600,
        ) for identifier, clip in sparse]
        if exceptions:
            rows.extend([
                ClipResult(name, "TEST", "HELD_ID", "1", stage="normalize",
                           outcome="manual_review", reason="unknown_fps",
                           source_fps_origin="unknown"),
                ClipResult(name, "TEST", "LOW_ID", "1", stage="normalize",
                           outcome="excluded_low_fps", reason="below_minimum_fps",
                           source_fps=10, source_fps_origin="avg_frame_rate"),
                ClipResult(name, "TEST", "FAIL_ID", "1", outcome="failed", reason="probe_error"),
            ])
        run.eligible = len(rows)
        run.discovered = len(rows) + 2
        with run.recording() as append:
            for row in rows:
                append(row)
        # Review must work on historical v2 pairs without any derived files.
        (run.directory / "manual_review.csv").unlink()
        return cfg

    def invoke(self, registry, *args, tty=False, reject=False):
        out, err = StringIO(), StringIO()
        out.isatty = lambda: tty
        with redirect_stdout(out), redirect_stderr(err):
            status = reviewer.main(list(args), registry=registry)
        text, errors = out.getvalue(), err.getvalue()
        if reject:
            self.assertNotEqual(status, 0)
        else:
            self.assertEqual(status, 0, errors)
        for token in ("SENSITIVE", str(self.root), "\x1b", "Traceback"):
            self.assertNotIn(token, text + errors)
        for token in ("0007", "SINGLE", "HELD_ID", "LOW_ID", "FAIL_ID", "UNVERIFIED"):
            self.assertNotIn(token, errors)
            if not tty or "--show-ids" not in args:
                self.assertNotIn(token, text)
        return text + errors

    def inventory(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in self.root.rglob("*")}

    def report(self):
        folder, = self.destination.iterdir()
        report, = folder.iterdir()
        self.assertEqual(report.name, "review.txt")
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)
        return report.read_text(encoding="utf-8")

    def test_batch_is_read_only_until_export_and_keeps_overlapping_ids_separate(self):
        first = self.publish("ALPHA", (ESCAPED, '02"\tX'), ("0007", "1"), exceptions=True)
        second = self.publish("BETA", ("0007", "1"), ("0007", "3"))
        registry = {"a": first, "b": second}
        before = self.inventory()
        with (
            patch("os.scandir", side_effect=AssertionError("unexpected scan")),
            patch("sqlite3.connect", side_effect=AssertionError("unexpected ledger read")),
            patch("subprocess.run", side_effect=AssertionError("unexpected process")),
            patch.object(RunReport, "__init__", side_effect=AssertionError("unexpected writer")),
        ):
            public = self.invoke(registry, *BATCH)
            self.assertIn("2/2", public)
            for name in ("ALPHA", "BETA"):
                self.assertEqual(public.count(name), 1)
            private = self.invoke(registry, *BATCH, "--show-ids", tty=True)
        self.assertEqual(self.inventory(), before)

        self.invoke(registry, *BATCH, *self.export)
        report = self.report()
        self.assertEqual(report.strip(), private.strip())
        self.assertNotIn(str(self.root), report)
        # Repeated keys come first, even when the single flag was in the first dataset.
        self.assertLess(report.index('"0007"'), report.index("SINGLE"))
        self.assertLess(report.index("SINGLE"), report.index("HELD_ID"))
        for token in (json.dumps(ESCAPED), json.dumps('02"\tX'), "LOW_ID", "FAIL_ID", "8.00",
                      "missing_source_duration", "avg_frame_rate", "cached"):
            self.assertIn(token, report)
        for path, state in before.items():
            if path.is_file():
                self.assertEqual((path.stat().st_mtime_ns, path.read_bytes()), state)

    def test_explicit_directory_does_not_initialize_registry(self):
        cfg = self.publish("ALPHA", ("0007", "1"))
        single = ("--source-qc", "--qc-dir", str(cfg.processed / "qc"))
        with patch.object(reviewer, "_load_registry", return_value={"a": cfg}) as load:
            self.invoke(None, *single)
            private = self.invoke(None, *single, "--show-ids", tty=True)
            self.assertIn('"0007"', private)
            self.invoke(None, *single, *self.export)
            self.assertIn('"0007"', self.report())
            load.assert_not_called()
            self.assertIn("1/1", self.invoke(None, *BATCH))
            load.assert_called_once_with()

    def test_no_implicit_selection_private_output_or_raw_errors(self):
        cfg = self.publish("ALPHA", ("0007", "1"))
        directory = ("--qc-dir", str(cfg.processed / "qc"))
        single = ("--source-qc", *directory)
        before = self.inventory()
        for args in (
            ("--source-qc",), ("--all-active",), (*BATCH, *directory), (*single, *directory),
            (*BATCH, "--output-qc"), (*single, "--output-qc"), (*directory, *self.export),
            (*BATCH, "--show-ids", *self.export), (*single, "--show-ids", *self.export),
            (*single, "--show-ids"), (*BATCH, "--show-ids"), (*BATCH, "--show-id"),
            (*BATCH, "--private-report-dir", str(self.root / "SENSITIVE")),
        ):
            with self.subTest(args=args):
                self.invoke({"a": cfg}, *args, tty="--private-report-dir" in args, reject=True)
        def noisy_initializer():
            print("SENSITIVE")
            raise RuntimeError("SENSITIVE")

        with patch.object(reviewer, "_load_registry", noisy_initializer):
            self.invoke(None, *BATCH, *self.export, reject=True)
        self.assertEqual(self.inventory(), before)

    def test_action_sections_reconcile_without_listing_common_warning_only_rows(self):
        cfg = SimpleNamespace(processed=self.root / "ALPHA", name="ALPHA", parts={"2": []},
                              sit_version=SimpleNamespace(name="TEST"))
        row = ClipResult(
            "ALPHA", "TEST", "0007", "2", outcome="validated", reason="validation_passed",
            stage="validate", route="encode", source_frames=160,
            source_frames_origin="nb_read_frames",
            source_fps_origin="unknown", output_frames=600, output_frames_origin="nb_read_frames",
            output_fps=30, output_fps_origin="avg_frame_rate", warnings=["missing_source_duration"],
        )
        rows = [
            replace(row, override_applied=True, override_configured=True, assumed_fps=30,
                    warnings=["missing_source_duration", "override_applied"]),
            replace(row, id="PREVIOUS", route="cached", warnings=["historical_override_unknown"]),
            replace(row, id="CHECK", warnings=["decode_warning"],
                    historical_warnings=["decode_warning"]),
            replace(row, id="LONG", source_frames=750, output_frames=900, source_fps=25,
                    source_fps_origin="count_over_duration"),
            *(replace(row, id=f"COMMON{i}", source_frames=500, source_fps=25,
                      source_fps_origin="avg_frame_rate") for i in range(4)),
        ]
        run = RunReport(cfg)
        run.discovered, run.eligible = 10, len(rows)
        with run.recording() as append:
            for record in rows:
                append(record)
        before = self.inventory()
        single = ("--qc-dir", str(run.directory), "--source-qc")
        public = self.invoke(None, *single)
        for token in ("PREVIOUS", "CHECK", "LONG", "COMMON"):
            self.assertNotIn(token, public)
        self.assertIn("2 sparse (2 IDs), 1 unassessed", public)
        private = self.invoke(None, *single, "--show-ids", tty=True)
        self.assertNotIn("COMMON", private)
        for token in ("1 unassessed + 7 assessed = 8 validated", "source rate unknown",
                      'ID "0007"', 'ID "PREVIOUS"', "override applied", "historical override",
                      'ID "CHECK"', "decode_warning", "missing_source_duration (6)",
                      'ID "LONG"', "High +50.00%", "estimated 25 (count_over_duration)",
                      "source/output s 25.00", "Filtered before QC | 2"):
            self.assertIn(token, private)
        self.assertEqual(before, self.inventory())

    def test_same_run_in_two_datasets_is_unavailable_even_with_different_paths(self):
        first, second = self.publish("A"), self.publish("B")
        name = "qc/normalization_summary.json"
        marker = second.processed / name
        run_id = json.loads((first.processed / name).read_text())["run_id"]
        marker.write_text(json.dumps(json.loads(marker.read_text()) | {"run_id": run_id}))
        public = self.invoke({"a": first, "b": second}, *BATCH, *self.export, reject=True)
        self.assertIn("0/2", public)
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_unavailable_pairs_do_not_block_or_contaminate_partial_export(self):
        valid = self.publish("ALPHA", ("0007", "1"))
        registry = {"valid": valid}
        for name in ("WRONG", "VERSION", "BROKEN", "STOPPED", "MISSING", "DUP"):
            registry[name] = self.publish(name, ("UNVERIFIED", "1"))
        registry["WRONG"].name = "DIFFERENT"
        registry["VERSION"].sit_version.name = "OTHER"
        (registry["BROKEN"].processed / "qc/normalization_report.csv").write_bytes(b"SENSITIVE")
        marker = registry["STOPPED"].processed / "qc/normalization_summary.json"
        marker.write_text(json.dumps(json.loads(marker.read_text()) | {"state": "interrupted"}))
        registry["MISSING"].processed = self.root / "absent"
        registry["alias"] = registry["DUP"]

        public = self.invoke(registry, *BATCH, *self.export, reject=True)
        self.assertIn("unavailable", public.lower())
        report = self.report()
        for text in (public, report):
            self.assertIn("1/8", text)
            self.assertIn("partial", text.lower())
            self.assertNotIn("UNVERIFIED", text)
        self.assertIn('"0007"', report)
        self.assertFalse(registry["MISSING"].processed.exists())

    def test_recheck_earlier_csv_after_reading_later_dataset_before_disclosure(self):
        first = self.publish("ALPHA", ("UNVERIFIED", "1"))
        second = self.publish("BETA", ("0007", "1"))
        target = first.processed / "qc/normalization_report.csv"
        later = second.processed / "qc/normalization_report.csv"
        original = Path.open

        def replace_earlier(path, *args, **kwargs):
            if path == later:
                replacement = self.root / "replacement"
                replacement.write_bytes(target.read_bytes())
                replacement.replace(target)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", replace_earlier):
            public = self.invoke({"a": first, "b": second}, *BATCH, *self.export, reject=True)
        self.assertIn("1/2", public)
        report = self.report()
        self.assertNotIn("UNVERIFIED", report)
        self.assertIn('"0007"', report)

    def test_change_during_export_rebuilds_without_affected_dataset(self):
        first = self.publish("ALPHA", ("UNVERIFIED", "1"))
        second = self.publish("BETA", ("0007", "1"))
        export = reviewer.export_review
        marker = first.processed / "qc/normalization_summary.json"

        def late_change(directory, text, *, verify):
            def at_publication():
                marker.write_text('{"state":"in_progress"}')
                verify()
            return export(directory, text, verify=at_publication)

        with patch.object(reviewer, "export_review", late_change):
            public = self.invoke({"a": first, "b": second}, *BATCH, *self.export, reject=True)
        self.assertIn("1/2", public)
        report = self.report()
        self.assertNotIn("UNVERIFIED", report)
        self.assertIn('"0007"', report)

    def test_no_verified_results_never_export_but_empty_completed_run_verifies(self):
        none = self.invoke({}, *BATCH, *self.export, reject=True)
        self.assertIn("0/0", none)
        self.assertIn("no active", none.lower())
        cfg = self.publish("EMPTY")
        absent = SimpleNamespace(**vars(cfg))
        absent.processed = self.root / "missing"
        unavailable = self.invoke({"a": absent}, *BATCH, *self.export, reject=True)
        self.assertIn("0/1", unavailable)
        self.assertIn("unavailable", unavailable.lower())
        self.assertEqual(list(self.destination.iterdir()), [])
        empty = self.invoke({"a": cfg}, *BATCH, *self.export)
        self.assertIn("1/1", empty)
        self.assertIn("empty", empty.lower())
        self.assertIn("completed", self.report())
