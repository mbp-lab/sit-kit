"""Disposable, end-to-end feature jobs with real QC pairs and SQLite, no MBP."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
import stat
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from sit_kit.features import extraction
from sit_kit.pipeline.ledger import Ledger
from sit_kit.tests.pipeline.test_extraction_inputs import AssessmentFixture, PARTNER, SPEECH


VISUAL = ("frame,timestamp,confidence,success,AU01_r,pose_Rx,gaze_angle_x\n"
          "1,0,0.98,1,1.25,0.1234,-0.01\n2,0.033,0.4,0,0.5,-0.4,0.25\n")
THREE = [PARTNER, SPEECH._replace(end=4), PARTNER, SPEECH._replace(start=6, end=8),
         PARTNER, SPEECH._replace(start=10)]
FIRST, SECOND = "PRIVATE007", "PRIVATE008"


class ExtractionTests(AssessmentFixture, TestCase):
    def setUp(self):
        super().setUp()
        self.cfg.parts = {"02": list(THREE)}
        self.cfg.id_pattern = re.compile(r"^(?P<id>[^_]+)_(?P<clip>\d+)$")
        self.cfg.label_fn = Mock(side_effect=AssertionError)
        self.ledger = Ledger(self.processed / "ledger.sqlite")
        self.qc = self.processed / "qc"
        self.latest = self.qc / "extraction_review.txt"
        self.features = self.processed / "features"
        self.calls = []
        self.failure = None
        self.face = Mock(side_effect=self.make_face)
        self.smile = Mock(side_effect=self.make_smile)
        self.options = dict(index_reader=self.read, audio_probe=self.probe,
                            face_factory=self.face, smile_factory=self.smile)

    def make_face(self, directory, **kwargs):
        def run(path):
            self.calls.append(("face", path.stem))
            out = directory / (path.stem + ".csv")
            out.write_text(VISUAL)
            return out
        return Mock(run=run)

    def make_smile(self, directory):
        def run(path, start, end):
            self.calls.append(("smile", path.stem, start, end))
            print("PRIVATE diagnostics")
            out = directory / (path.stem + ".csv")
            if out.exists():
                raise AssertionError("leftover scratch")
            if self.failure:
                self.failure(path, start, out)
            out.write_text(f"energy,rate\n{start + 0.125},2.75\n")
            return out
        return Mock(run=run)

    def execute(self, *, tty=False, **kwargs):
        stdout, stderr = StringIO(), StringIO()
        stderr.isatty = lambda: tty
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = extraction.extract_features_for_dataset(self.cfg, None, **self.options, **kwargs)
        self.console = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn("PRIVATE", self.console)
        self.assertNotIn(str(self.root), self.console)
        self.assertNotIn("reply", self.console)
        self.assertNotIn("Traceback", self.console)
        self.cfg.label_fn.assert_not_called()
        self.run_tool.assert_not_called()
        self.assertEqual(list(self.processed.glob(".extract-*")), [])
        return result

    def inputs(self):
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in
                [self.index, *self.folder.iterdir(), *self.qc.glob("normalization*")]}

    def tasks(self):
        return self.ledger.query("SELECT * FROM tasks ORDER BY id,tool,clip")

    def test_middle_turn_failure_keeps_visual_and_other_id_and_reports_exact_exception(self):
        self.publish((FIRST, SECOND))
        before = self.inputs()

        def fail(path, start, out):
            if path.stem == FIRST + "_02" and start == 6:
                out.write_text("stale\n999\n")
                raise RuntimeError("PRIVATE")

        self.failure = fail
        result = self.execute()
        self.assertEqual(result.state, "execution errors")
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(self.probe.call_count, 2)
        self.assertEqual(self.smile.call_count, 1)
        self.assertEqual([u.status for u in result.turns[FIRST]],
                         ["successful", "failed", "successful"])
        self.assertEqual([r[1:5] for r in self.tasks()],
                         [(FIRST, "02", "extract", "openface"),
                          (SECOND, "02", "extract", "openface"),
                          (SECOND, "*", "extract", "opensmile")])
        self.assertFalse((self.features / "opensmile" / f"{FIRST}.csv").exists())
        self.assertEqual((self.features / "opensmile" / f"{SECOND}.csv").read_text(),
                         "energy,rate,id,part\n2.125,2.75,PRIVATE008,reply\n"
                         "6.125,2.75,PRIVATE008,reply\n10.125,2.75,PRIVATE008,reply\n")
        for pid in (FIRST, SECOND):
            self.assertEqual((self.features / "openface" / f"{pid}_02.csv").read_text(), VISUAL)
        self.assertEqual(before, self.inputs())
        self.assertIn("5/6 successful", self.console)
        self.assertIn("1/2 complete", self.console)
        self.assertNotIn("\r", self.console)
        text = self.latest.read_text()
        self.assertIn('clip "02" | participant #4 "reply" | 6 to 8 s | failed | tool error', text)
        self.assertIn("2/3 successful", text)
        self.assertNotIn("participant #2", text)
        self.assertIn("frame count mismatch", text)
        self.assertIn("tracking failures", text)
        self.assertLess(text.index(FIRST), text.index("Coverage and warnings"))
        record = self.qc / f"extraction-{result.run_id}.json"
        data = json.loads(record.read_text())
        self.assertEqual(data["review"], text)
        self.assertEqual(data["normalization_run_id"],
                         json.loads((self.qc / "normalization_summary.json").read_text())["run_id"])
        self.assertEqual(len(data["turns"]), 6)
        for file in (self.latest, record):
            self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
        # One explicit later invocation may fill the empty task, leaving all prior work.
        self.failure = None
        self.calls.clear()
        tasks = self.tasks()
        rerun = self.execute()
        self.assertEqual(rerun.speech[FIRST].status, "complete")
        self.assertTrue(all(call[1] == FIRST + "_02" for call in self.calls))
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(set(tasks) <= set(self.tasks()))
        self.assertEqual(json.loads(record.read_text()), data)

    def test_parquet_order_open_bounds_and_warm_run(self):
        self.cfg.parts = {"01": [SPEECH], "09": [SPEECH._replace(start=7, end=12)]}
        self.publish((FIRST,))
        self.rows.reverse()
        first = self.execute(tty=True)
        self.assertEqual(first.exit_code, 0)
        self.assertIn("\rOpenFace", self.console)
        self.assertIn("\ropenSMILE", self.console)
        self.assertEqual(self.calls, [("face", FIRST + "_09"), ("face", FIRST + "_01"),
                                     ("smile", FIRST + "_09", 7, 12),
                                     ("smile", FIRST + "_01", 2, None)])
        self.assertEqual((self.features / "opensmile" / f"{FIRST}.csv").read_text(),
                         "energy,rate,id,part\n7.125,2.75,PRIVATE007,reply\n"
                         "2.125,2.75,PRIVATE007,reply\n")
        prior = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.features.rglob("*.csv")}
        tasks = self.tasks()
        self.calls.clear()
        self.probe.reset_mock()
        second = self.execute()
        self.assertEqual(second.state, "incomplete")
        self.assertIn("coverage unverified", self.console)
        self.assertIn("0/2 successful", self.console)
        self.assertEqual(second.speech[FIRST].status, "existing")
        self.assertEqual(self.calls, [])
        self.probe.assert_not_called()
        self.assertEqual(self.tasks(), tasks)
        self.assertEqual(prior, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in prior})

    def test_lost_partner_and_full_protocol_defer(self):
        self.cfg.parts["01"] = [PARTNER]
        self.publish((FIRST,), held={(FIRST, "01")})
        full = self.execute(full_protocol=True)
        self.assertEqual(full.speech[FIRST].status, "deferred")
        self.assertEqual(len(full.intervals), 3)
        self.assertEqual(self.calls, [])
        self.probe.assert_not_called()
        normal = self.execute()
        self.assertEqual(normal.speech[FIRST].status, "complete")
        self.assertEqual(normal.visual[FIRST, "02"].status, "new")
        self.assertEqual(normal.visual[FIRST, "01"].status, "missing")
        self.assertEqual(len(normal.intervals), 3)
        self.assertEqual(normal.state, "incomplete")

    def test_withheld_and_missing_on_disk_no_speech_reclassification(self):
        self.cfg.parts["03"] = [SPEECH]
        self.publish((FIRST, SECOND), held={(FIRST, "02")})
        (self.folder / f"{SECOND}_02.mkv").unlink()
        full = self.execute(full_protocol=True)
        self.assertEqual(full.people, {"complete": 1, "partial": 1})
        self.assertEqual(self.calls, [])
        self.assertTrue(all(u.status == "deferred" for u in full.speech.values()))
        normal = self.execute()
        self.assertEqual(len(normal.intervals), 8)
        self.assertEqual(sum(u.status == "missing" for u in normal.intervals), 6)
        self.assertEqual(self.probe.call_count, 2)
        self.assertTrue(all(u.status == "partial" for u in normal.speech.values()))
        self.assertFalse((self.features / "opensmile").exists())

    def test_stream_absent_probe_error_timing_uncertain_and_outside(self):
        ids = ["PRIVATE01", "PRIVATE02", "PRIVATE03", "PRIVATE04"]
        self.publish(ids, edits={
            (ids[2], "02"): dict(output_duration_s=None, output_duration_origin=""),
            (ids[3], "02"): dict(output_duration_s=7),
        })
        self.probe.side_effect = [False, OSError("PRIVATE"), True, True]
        result = self.execute()
        self.assertEqual([r.status for r in result.speech.values()],
                         ["missing", "failed", "complete", "partial"])
        self.assertEqual(result.audio, {"absent": 1, "check failed": 1, "present": 2})
        self.assertEqual(result.turns[ids[3]][1].reason, "turn outside reported duration")
        self.assertIn("3 turns with timing unassessed", self.latest.read_text())
        self.assertTrue(all(u.status == "new" for u in result.visual.values()))
        self.assertEqual(sum(c[0] == "smile" for c in self.calls), 4)

    def test_no_scheduled_turns(self):
        self.cfg.parts = {"02": [PARTNER]}
        self.publish((FIRST,))
        run = self.execute()
        self.assertEqual(run.speech[FIRST].status, "no speech")
        self.assertEqual(run.exit_code, 0)
        self.probe.assert_not_called()
        self.smile.assert_not_called()

    def test_visual_dependency_unavailable_does_not_block_speech(self):
        self.publish((FIRST,))
        self.face.side_effect = ImportError("PRIVATE")
        result = self.execute()
        self.assertEqual(result.visual[FIRST, "02"].status, "unavailable")
        self.assertEqual(result.speech[FIRST].status, "complete")
        self.assertEqual(result.state, "execution errors")

    def test_bad_pair_swapped_paths_no_pattern_and_no_plan_do_not_dispatch(self):
        self.publish((FIRST, SECOND))
        a, b = self.rows
        self.rows[:] = [(*a[:2], b[2], True), (*b[:2], a[2], True)]
        self.assertIsNone(self.execute())
        self.publish((FIRST, SECOND))
        pattern = self.cfg.id_pattern
        self.cfg.id_pattern = None
        self.assertIsNone(self.execute())
        self.cfg.id_pattern = pattern
        self.cfg.parts = {}
        self.assertIsNone(self.execute())
        self.cfg.parts = {"02": THREE}
        (self.qc / "normalization_summary.json").write_text("{}")
        self.assertIsNone(self.execute())
        self.face.assert_not_called()
        self.probe.assert_not_called()
        self.assertEqual(self.tasks(), [])
        self.assertFalse(self.latest.exists())

    def test_changed_schedule_stops_publication_and_keeps_old_review(self):
        self.publish((FIRST,))
        self.face.side_effect = ImportError
        self.smile.side_effect = ImportError
        self.execute()
        prior = self.latest.read_bytes()
        self.probe.reset_mock()

        def changed(directory, **kwargs):
            self.cfg.parts["02"].append(SPEECH)
            return self.make_face(directory)

        self.face.side_effect = changed
        result = self.execute()
        self.assertEqual(result.state, "stopped")
        self.assertFalse(result.saved)
        self.assertEqual(self.latest.read_bytes(), prior)
        self.assertFalse(self.features.exists())
        self.assertEqual(self.tasks(), [])
        self.probe.assert_not_called()
        self.assertIn("No new review", self.console)

    def test_header_drift_across_people_cannot_publish_new_speech_columns(self):
        self.cfg.parts = {"02": [SPEECH]}
        self.publish((FIRST, SECOND))

        def fake(directory):
            def run(path, **kwargs):
                out = directory / (path.stem + ".csv")
                out.write_text("rate\n4\n" if FIRST in path.stem else "error\n1\n")
                return out
            return Mock(run=run)

        self.smile.side_effect = fake
        result = self.execute()
        self.assertEqual(result.speech[FIRST].status, "complete")
        self.assertEqual(result.turns[SECOND][0].reason, "incompatible feature columns")
        self.assertFalse((self.features / "opensmile" / f"{SECOND}.csv").exists())

    def test_speech_follows_first_appearance_in_index_and_checks_model_header(self):
        self.cfg.parts = {"02": [SPEECH]}
        self.publish((FIRST, SECOND))
        self.rows.reverse()

        def fake(directory):
            tool = self.make_smile(directory)
            tool._functional_features_setting.feature_names = ["wrong"]
            return tool

        self.smile.side_effect = fake
        result = self.execute()
        self.assertEqual(list(result.turns), [SECOND, FIRST])
        self.assertTrue(all(u.reason == "incompatible feature columns" for u in result.intervals))
        self.assertFalse((self.features / "opensmile").exists())

    def test_visual_file_disappears_during_speech(self):
        self.publish((FIRST,))

        def remove(path, start, out):
            if start == 2:
                (self.features / "openface" / (path.stem + ".csv")).unlink()
        self.failure = remove
        result = self.execute()
        self.assertEqual(result.state, "incomplete")
        self.assertEqual(result.visual[FIRST, "02"].status, "conflict")
        self.assertIn("artifact or task changed", self.latest.read_text())
        self.assertEqual(result.speech[FIRST].status, "complete")

    def test_unrelated_report_arriving_during_verification_is_never_replaced(self):
        self.publish((FIRST,))
        publish = extraction.publish_review

        def race(qc, run, previous, verify):
            def competing_file():
                verify()
                if (qc / f"extraction-{run.run_id}.json").exists():
                    self.latest.write_text("unrelated")
            publish(qc, run, previous, competing_file)

        with patch.object(extraction, "publish_review", race):
            result = self.execute()
        self.assertEqual(result.state, "stopped")
        self.assertFalse(result.saved)
        self.assertNotIn("| complete |", self.console)
        self.assertEqual(self.latest.read_text(), "unrelated")

    def test_replaced_index_before_speech_publication(self):
        self.publish((FIRST,))

        def change(path, start, out):
            if start == 10:
                self.index.write_bytes(b"changed")
        self.failure = change
        result = self.execute()
        self.assertFalse(result.saved)
        self.assertFalse((self.features / "opensmile").exists())
        self.assertEqual([r[4] for r in self.tasks()], ["openface"])

    def test_interruption_reports_only_finished_artifacts_and_cleans_scratch(self):
        self.publish((FIRST,))

        def interrupt(path, start, out):
            out.write_text("unfinished")
            raise KeyboardInterrupt
        self.failure = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.execute()
        self.assertIn("interrupted", self.latest.read_text())
        self.assertEqual(list(self.processed.glob(".extract-*")), [])
        self.assertEqual([r[4] for r in self.tasks()], ["openface"])
        self.assertFalse((self.features / "opensmile").exists())

    def test_report_publication_interruption_and_unrecognized_latest(self):
        self.publish((FIRST,))
        self.execute()
        old = self.latest.read_bytes()
        with patch("sit_kit.features.extraction_review.os.replace", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.execute()
        self.assertEqual(self.latest.read_bytes(), old)
        self.assertEqual(list(self.qc.glob(".*.review")), [])
        self.latest.write_text("personal file")
        self.assertIsNone(self.execute())
        self.assertEqual(self.latest.read_text(), "personal file")

    def test_inaccessible_ledger_is_not_recreated(self):
        self.publish((FIRST,))
        self.ledger.path.unlink()
        result = self.execute()
        self.assertEqual(result.state, "stopped")
        self.assertIn("ledger unavailable", self.console)
        self.assertFalse(self.ledger.path.exists())
        self.assertEqual(self.calls, [])

    def test_failed_ledger_update_and_orphan_rerun(self):
        self.publish((FIRST,))
        with sqlite3.connect(self.ledger.path) as db:
            db.execute("CREATE TRIGGER blocked BEFORE INSERT ON tasks "
                       "BEGIN SELECT RAISE(FAIL,'PRIVATE'); END")
        result = self.execute()
        self.assertEqual(result.state, "stopped")
        self.assertEqual(self.tasks(), [])
        target = self.features / "openface" / f"{FIRST}_02.csv"
        self.assertEqual(target.read_text(), VISUAL)
        self.assertIn("ledger update failed", self.console)
        second = self.execute()
        self.assertEqual(second.visual[FIRST, "02"].reason, "orphan destination")
        self.assertEqual(target.read_text(), VISUAL)
        self.assertEqual(self.face.call_count, 1)

    def test_cli_requires_selection_and_handles_partial_batch_without_registry(self):
        self.publish((FIRST,))
        with (redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out,
              patch.object(extraction, "_load_registry", side_effect=AssertionError) as registry):
            for args in ([], ["-d", "PRIVATE", "--all-active"], ["--unknown"],
                         ["-d", "PRIVATE", "-d", "PRIVATE"]):
                self.assertEqual(extraction.main(args), 2)
            with self.assertRaises(SystemExit) as help_exit:
                extraction.main(["--help"])
            self.assertEqual(help_exit.exception.code, 0)
            batch = {"alias": self.cfg, "bad": SimpleNamespace(name=[])}
            self.assertEqual(extraction.main(["-d", "PRIVATE", "-d", "alias"],
                                             registry=batch, **self.options), 1)
            self.assertEqual(extraction.main(["--all-active", "--full-protocol"],
                                             registry=batch, **self.options), 1)
            self.assertIn("0/2 datasets", out.getvalue())
            self.assertNotIn("PRIVATE", err.getvalue() + out.getvalue())
            self.assertIn("1/2 datasets", out.getvalue())
            registry.assert_not_called()
