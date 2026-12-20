"""Exercise automatic review through real normalization and cache paths on synthetic bytes."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
import json
import logging
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from sit_kit.pipeline.normalization_qc import RunReport
from sit_kit.pipeline.review_normalization import main as review


class AutomaticReviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cfg = SimpleNamespace(name="DEMO", processed=self.root / "processed",
                                   sit_version=SimpleNamespace(name="V"), parts={"2": []})
        self.registry = {"chosen": self.cfg}
        self.qc = self.cfg.processed / "qc"
        self.marker = self.qc / "normalization_summary.json"
        self.report = self.qc / "normalization_review.txt"
        self.index = self.cfg.processed / "index_normalized_DEMO.parquet"
        self.raw = self.root / "fictional.mp4"
        self.raw.write_bytes(b"synthetic source")
        row = SimpleNamespace(id="00071", clip="2", path=self.raw)
        self.table = MagicMock(empty=False)
        self.table.__len__.return_value = 1
        self.table.__getitem__.side_effect = lambda key: [getattr(row, key)]
        self.table.itertuples.return_value = [row]
        self.loader = Mock(files=[self.raw])
        self.loader.load.return_value = self.table

        # Load a private copy of the entry points so the scientific suite keeps its real imports.
        self.enterContext(patch.dict(sys.modules, {"sit_kit.data.datasets": None}))
        spec = importlib.util.find_spec("sit_kit.pipeline.normalize")
        self.api = importlib.util.module_from_spec(spec)
        loader = SimpleNamespace(DatasetLoader=Mock(return_value=self.loader),
                                 SITDatasetConfig=SimpleNamespace)
        with patch.dict(sys.modules, {"pandas": SimpleNamespace(), "sit_kit.data.loader": loader}):
            spec.loader.exec_module(self.api)
        self.enterContext(patch.object(self.api, "_write_index"))
        logger = logging.Logger("demo", logging.INFO)
        logger.addHandler(logging.NullHandler())
        self.enterContext(patch.object(self.api, "_logger", return_value=logger))
        self.tools = self.enterContext(patch.object(subprocess, "run", side_effect=self.media))

    def media(self, cmd, **kwargs):
        path = Path(cmd[-1])
        if cmd[0] == "ffmpeg":
            path.write_bytes(b"synthetic output")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        self.assertEqual(cmd[0], "ffprobe")
        if "-show_entries" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "600", "")
        raw = path == self.raw
        video = dict(codec_type="video", codec_name="h264", pix_fmt="yuv420p",
                     time_base="1/1000", avg_frame_rate="30/1", r_frame_rate="30/1",
                     nb_read_frames="160" if raw else "600")
        fmt = dict(format_name="mp4") if raw else dict(format_name="matroska", duration="20")
        data = json.dumps(dict(streams=[video], format=fmt)).encode()
        return subprocess.CompletedProcess(cmd, 0, data, b"")

    def saved(self, private=False):
        stream = StringIO()
        stream.isatty = lambda: private
        args = ["--qc-dir", str(self.qc)]
        if private:
            args.extend(["--source-qc", "--show-ids"])
        with redirect_stdout(stream), redirect_stderr(StringIO()) as err:
            self.assertEqual(review(args), 0, err.getvalue())
        return stream.getvalue()

    def test_completed_entry_points_refresh_private_view_without_extra_probes(self):
        previous = None
        batch = self.api.normalize_datasets
        for invoke, args, kwargs in (
            (batch, (), {"registry": self.registry}),
            (self.api.normalize_dataset, (self.cfg,), {}),
            (self.api.normalize_dataset_by_key, ("chosen",), {"registry": self.registry}),
        ):
            with self.subTest(entry=invoke.__name__):
                self.tools.reset_mock()
                with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                    result = invoke(*args, **kwargs)
                self.assertEqual(result, [self.index] if invoke is batch else self.index)
                console = out.getvalue() + err.getvalue()
                self.assertEqual(console.count("1/1 processed"), 1)
                self.assertIn(self.report.name, console)
                self.assertIn("0/1 compared", console)
                self.assertIn("1 sparse (1 ID)", console)
                for sensitive in ("00071", str(self.root), self.raw.name):
                    self.assertNotIn(sensitive, console)
                if invoke is batch:
                    self.assertLessEqual(len(out.getvalue().splitlines()), 6)
                    self.assertEqual(self.saved(), out.getvalue())
                summary = json.loads(self.marker.read_text())
                self.assertEqual(summary["state"], "completed")
                self.assertEqual(stat.S_IMODE(self.report.stat().st_mode), 0o600)
                text = self.report.read_text()
                self.assertEqual(text.strip(), self.saved(private=True).strip())
                route = "cached" if previous else "encode"
                for token in (summary["run_id"], '"00071"', "8.00", route):
                    self.assertIn(token, text)
                if previous:
                    self.assertNotIn(previous, text)
                self.assertEqual(summary["activity"]["normalized_hits"], int(bool(previous)))
                # Cold adds a source probe and encode. Both paths do two output checks.
                self.assertEqual(self.tools.call_count, 2 if previous else 4)
                previous = summary["run_id"]

    def test_empty_batch_publishes_without_media(self):
        self.table.empty = True
        self.table.__len__.return_value = 0
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            self.assertEqual(self.api.normalize_datasets(registry=self.registry), [])
        self.assertIn("empty", out.getvalue())
        self.assertIn(self.report.name, out.getvalue())
        self.assertEqual(out.getvalue(), self.saved())
        self.assertEqual(self.report.read_text().strip(), self.saved(private=True).strip())
        self.tools.assert_not_called()

    def test_interrupt_retires_old_view_before_loading_and_propagates(self):
        with redirect_stderr(StringIO()):
            self.api.normalize_dataset(self.cfg)
        self.assertTrue(self.report.exists())

        def interrupt():
            self.assertFalse(self.report.exists())
            raise KeyboardInterrupt

        self.loader.load.side_effect = interrupt
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            with self.assertRaises(KeyboardInterrupt):
                self.api.normalize_datasets(registry=self.registry)
        self.assertEqual(json.loads(self.marker.read_text())["state"], "interrupted")
        self.assertFalse(self.report.exists())
        self.assertNotIn(self.report.name, out.getvalue() + err.getvalue())

    def test_interrupted_repeat_in_one_batch_cannot_advertise_superseded_report(self):
        self.loader.load.side_effect = [self.table, KeyboardInterrupt]
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            with self.assertRaises(KeyboardInterrupt):
                self.api.normalize_datasets(["chosen", "chosen"], registry=self.registry)
        self.assertIn("interrupted", out.getvalue())
        self.assertFalse(self.report.exists())
        self.assertNotIn(self.report.name, out.getvalue() + err.getvalue())

    def test_failure_during_derived_checks_does_not_change_success_or_claim_zero_flags(self):
        with (
            patch.object(self.api, "Review", side_effect=RuntimeError("private diagnostic")),
            redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err,
        ):
            self.assertEqual(self.api.normalize_datasets(registry=self.registry), [self.index])
        self.assertIn("completed", out.getvalue())
        self.assertNotIn("sparse", out.getvalue())
        self.assertIn("Frame checks and private review unavailable", err.getvalue())
        self.assertNotIn("private diagnostic", out.getvalue() + err.getvalue())
        self.assertFalse(self.report.exists())
        self.assertIn("8.00", self.saved(private=True))

    def test_derived_write_failure_keeps_completed_pair_and_next_dataset(self):
        with redirect_stderr(StringIO()):
            self.api.normalize_dataset(self.cfg)
        first = json.loads(self.marker.read_text())["run_id"]
        second = SimpleNamespace(**vars(self.cfg))
        second.name, second.processed = "NEXT", self.root / "next"
        publish = self.api.publish_review

        def selective_write(directory, summary, text):
            if directory == self.qc:
                raise OSError("private diagnostic")
            return publish(directory, summary, text)

        with (
            patch.object(self.api, "publish_review", selective_write),
            redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err,
        ):
            results = self.api.normalize_datasets(registry={**self.registry, "other": second})
        self.assertEqual(results, [self.index, second.processed / "index_normalized_NEXT.parquet"])
        self.assertIn("NEXT", (second.processed / "qc" / self.report.name).read_text())
        summary = json.loads(self.marker.read_text())
        self.assertNotEqual(first, summary["run_id"])
        self.assertEqual(summary["state"], "completed")
        self.assertFalse(self.report.exists())
        console = out.getvalue() + err.getvalue()
        self.assertIn("--source-qc", console)
        for sensitive in ("private diagnostic", str(self.root), "00071"):
            self.assertNotIn(sensitive, console)
        self.assertIn('"00071"', self.saved(private=True))

    def test_failed_marker_never_attempts_derived_publication(self):
        original = RunReport.write_summary

        def fail(report, state):
            if state == "completed":
                raise OSError("marker failed")
            original(report, state)

        with (
            patch.object(RunReport, "write_summary", fail),
            patch.object(self.api, "publish_review") as publish,
            redirect_stderr(StringIO()),
            self.assertRaisesRegex(OSError, "marker failed"),
        ):
            self.api.normalize_dataset_by_key("chosen", registry=self.registry)
        publish.assert_not_called()
        self.assertFalse(self.report.exists())
        self.assertEqual(json.loads(self.marker.read_text())["state"], "interrupted")
