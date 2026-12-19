"""Progress tests use fake stderr streams and never need a terminal or media."""

from contextlib import redirect_stderr
from io import StringIO
import logging
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

from sit_kit.pipeline.normalization_progress import ClipProgress
from sit_kit.pipeline.normalization_qc import ClipResult, StorageUnavailable


def clip(outcome="validated", route="", reason=""):
    return ClipResult("DEMO", "V", "SYNTH_ONLY", "2", outcome=outcome, route=route,
                      reason=reason, warnings=["private/path.mp4"])


class ProgressTests(TestCase):
    def setUp(self):
        self.logger = logging.Logger("demo", logging.INFO)
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.tqdm = Mock()
        self.enterContext(patch.dict(sys.modules, {"tqdm": self.tqdm}))

    def test_interactive_updates_include_all_outcomes_and_one_failure_notice(self):
        self.stderr.isatty = lambda: True
        self.logger.setLevel(logging.DEBUG)
        rows = [clip(route="cached"), clip(route="copy"), clip(route="encode"),
                clip("manual_review"), clip("excluded_low_fps"),
                clip("failed", "cache_rejected", "stale_artifact"),
                clip("failed", reason="duplicate_key")]
        with ClipProgress(len(rows), self.logger) as progress:
            for row in rows:
                progress.record(row)
        factory = self.tqdm.tqdm
        factory.assert_called_once()
        args = factory.call_args.kwargs
        self.assertIs(args["file"], self.stderr)
        self.assertEqual(args["total"], len(rows))
        for field in ("{bar}", "{percentage", "{elapsed}", "{remaining}"):
            self.assertIn(field, args["bar_format"])
        bar = factory.return_value
        self.assertEqual(bar.update.call_count, len(rows))
        self.assertEqual(bar.set_postfix_str.call_args.args[0], "ok=3 held=1 failed=2 cached=1")
        bar.write.assert_called_once_with(
            "Clip failure (stale_artifact). See processed/qc/.", file=self.stderr,
        )
        bar.close.assert_called_once()
        self.assertNotIn("SYNTH_ONLY", str(factory.mock_calls))
        self.assertNotIn("path.mp4", str(factory.mock_calls))

    def test_narrow_bar_closes_at_actual_count_on_interrupt_or_error(self):
        self.stderr.isatty = lambda: True
        self.stderr.fileno = lambda: 2
        for error in (KeyboardInterrupt, StorageUnavailable):
            with self.subTest(error=error), patch("os.get_terminal_size") as size:
                size.return_value.columns = 26
                self.tqdm.reset_mock()
                with self.assertRaises(error), ClipProgress(9, self.logger) as progress:
                    progress.record(clip())
                    raise error("sensitive diagnostic")
                factory = self.tqdm.tqdm
                self.assertNotIn("{postfix}", factory.call_args.kwargs["bar_format"])
                factory.return_value.update.assert_called_once_with(1)
                factory.return_value.close.assert_called_once()
                self.assertNotIn("sensitive", self.stderr.getvalue())

    def test_redirected_long_run_is_bounded_and_final_is_not_duplicated(self):
        row = clip(route="cached")
        with ClipProgress(10000, self.logger) as progress:
            for _ in range(10000):
                progress.record(row)
        lines = self.stderr.getvalue().splitlines()
        self.assertTrue(1 < len(lines) <= 10)
        self.assertEqual(sum("10000/10000 processed" in line for line in lines), 1)
        self.assertIn("cached=10000", lines[-1])
        self.assertNotIn("\r", self.stderr.getvalue())
        self.tqdm.tqdm.assert_not_called()

    def test_optional_tqdm_missing_and_redirected_short_run(self):
        with patch.dict(sys.modules, {"tqdm": None}):
            for interactive in (True, False):
                self.stderr.isatty = lambda: interactive
                with ClipProgress(1, self.logger) as progress:
                    progress.record(clip())
        self.assertEqual(self.stderr.getvalue().count("1/1 processed"), 2)

    def test_exception_after_milestone_does_not_repeat_or_finish(self):
        with self.assertRaises(StorageUnavailable), ClipProgress(5, self.logger):
            raise StorageUnavailable("private failure")
        self.assertIn("0/5 processed", self.stderr.getvalue())
        self.assertNotIn("private failure", self.stderr.getvalue())
        with self.assertRaises(KeyboardInterrupt), ClipProgress(1000, self.logger) as progress:
            for _ in range(100):
                progress.record(clip())
            raise KeyboardInterrupt
        self.assertEqual(self.stderr.getvalue().count("100/1000 processed"), 1)
        self.assertNotIn("100%", self.stderr.getvalue())

    def test_empty_and_quiet_runs_keep_only_safe_failure_notice(self):
        self.stderr.isatty = lambda: True
        with ClipProgress(0, self.logger):
            pass
        self.logger.setLevel(logging.WARNING)
        with ClipProgress(3, self.logger) as progress:
            progress.record(clip())
            progress.record(clip("failed", reason="private/path.mp4\nraw diagnostic"))
            progress.record(clip("failed", reason="duplicate_key"))
        self.tqdm.tqdm.assert_not_called()
        self.assertEqual(self.stderr.getvalue(), "Clip failure. See processed/qc/.\n")
