"""Fictional schedules and normalized files. No data loader, registry or real media."""

from collections import Counter, namedtuple
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from sit_kit.pipeline.extraction_inputs import Unavailable, assess
from sit_kit.pipeline.normalization_qc import ClipResult, RunReport
from sit_kit.pipeline.review_extraction_inputs import _render


Part = namedtuple("Part", "name speaker start end")
PARTNER = Part("intro", "actress", None, 2)
SPEECH = Part("reply", "participant", 2, None)
PLAN = {str(n): [PARTNER, SPEECH] if n % 2 == 0 else [PARTNER] for n in range(1, 7)}


class AssessmentFixture:
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.processed = self.root / "processed"
        self.folder = self.processed / "normalized"
        self.folder.mkdir(parents=True)
        self.index = self.processed / "index_normalized_DEMO.parquet"
        self.cfg = SimpleNamespace(name="DEMO", sit_version=SimpleNamespace(name="TEST"),
                                   parts=PLAN, processed=self.processed)
        self.rows = []
        self.probe = Mock(return_value=True)
        self.read = Mock(return_value=self.rows)
        self.run_tool = self.enterContext(patch("subprocess.run"))

    def publish(self, ids=("007",), *, held=(), duplicates=(), edits=None):
        self.rows.clear()
        records = []
        for pid in ids:
            for clip in self.cfg.parts:
                key = pid, clip
                row = ClipResult("DEMO", "TEST", *key)
                if key in held:
                    records.append(replace(row, outcome="manual_review", stage="normalize",
                                           reason="unknown_fps", source_fps_origin="unknown"))
                elif key in duplicates:
                    records.extend(replace(row, outcome="failed", reason="duplicate_key")
                                   for _ in range(2))
                else:
                    path = self.folder / f"{pid}_{clip}.mkv"
                    path.write_bytes(b"synthetic stand-in")
                    self.rows.append((pid, clip, str(path), True))
                    valid = replace(row, stage="validate", outcome="validated",
                                    reason="validation_passed", source_frames=500,
                                    source_frames_origin="nb_read_frames", output_frames=600,
                                    output_frames_origin="nb_read_frames", output_fps=30,
                                    output_fps_origin="avg_frame_rate", output_duration_s=20,
                                    output_duration_origin="stream")
                    records.append(replace(valid, **(edits or {}).get(key, {})))
        report = RunReport(self.cfg)
        report.discovered = report.eligible = len(records)
        with report.recording() as append:
            for record in records:
                append(record)
        self.index.write_bytes(b"synthetic index")

    def inspect(self, audio=False):
        return assess(self.cfg, check_audio=audio, index_reader=self.read, audio_probe=self.probe)


class AssessmentTests(AssessmentFixture, TestCase):
    def test_swapped_person_or_clip_stops_before_first_probe(self):
        self.cfg.id_pattern = re.compile(r"^(?P<id>[^_]+)_(?P<clip>\d+)$")
        self.cfg.parts = {"02": [SPEECH], "04": [SPEECH]}
        for other in (2, 1):
            with self.subTest(other=other):
                self.publish(("007", "008"))
                a, b = self.rows[0], self.rows[other]
                self.rows[0] = (*a[:2], b[2], True)
                self.rows[other] = (*b[:2], a[2], True)
                with self.assertRaisesRegex(Unavailable, "stem"):
                    self.inspect(audio=True)
                self.probe.assert_not_called()

    def test_custom_pattern_matches_loader_and_does_not_infer_missing_identity(self):
        self.cfg.parts = {"02": [SPEECH]}
        self.publish()
        self.assertIn("stem identity unverified", _render([self.inspect()], []))
        self.cfg.id_pattern = re.compile(r"subject-(?P<id>[^_]+)_part-(?P<clip>\d+)")
        with self.assertRaisesRegex(Unavailable, "stem"):
            self.inspect(audio=True)
        self.probe.assert_not_called()
        path = self.folder / "subject- 007 _part-02_suffix.mkv"
        Path(self.rows[0][2]).rename(path)
        self.rows[0] = ("007", "02", str(path), True)
        self.assertEqual(self.inspect(audio=True).index.files, {("007", "02"): path})
        self.probe.assert_called_once_with(path)

    def test_ambiguous_participant_spelling_needs_plan_review(self):
        self.cfg.parts = {"2": [SPEECH]}
        self.publish()
        for role in ("participant ", "Participant", " PARTICIPANT"):
            self.cfg.parts["2"] = [SPEECH._replace(speaker=role)]
            with self.assertRaisesRegex(Unavailable, "plan"):
                self.inspect(audio=True)
        self.probe.assert_not_called()

    def test_six_keys_partial_turn_coverage_and_absence(self):
        self.publish(("007", "008", "009"), held={("007", "4")})
        self.probe.side_effect = lambda path: path.name != "008_2.mkv"
        result = self.inspect(audio=True)
        self.assertTrue(result.inspection_ok)
        self.assertEqual(result.participants["007"].missing, ("4",))
        self.assertEqual(Counter(p.status for p in result.participants.values()),
                         {"complete": 2, "partial": 1})
        self.assertEqual(self.probe.call_count, 8)
        self.assertEqual({c.args[0] for c in self.probe.call_args_list},
                         {p for (_, k), p in result.index.files.items() if k in "246"})
        text = _render([result], [])
        for token in ("17 keys match", "17/18 files available", "8/9 indexed", "7 present",
                      "1 absent", "17 unassessed", "0 sparse"):
            self.assertIn(token, text)
        self.assertNotIn("007", text)
        private = _render([result], [], private=True)
        for token in ('ID "007"   clip "4"', "unknown_fps", "audio input missing",
                      'ID "008"   clip "2"', "audio absent"):
            self.assertIn(token, private)

    def test_partner_loss_and_duplicate_failures_count_people_and_turns_once(self):
        self.cfg.parts = {"A": [PARTNER], "B": [SPEECH]}
        self.publish(("007", "008"), held={("007", "A"), ("008", "A")},
                     duplicates={("008", "B")})
        result = self.inspect(audio=True)
        self.assertEqual(result.participants["007"].status, "partial")
        self.assertEqual(result.participants["008"].status, "none")
        self.assertEqual(result.participants["008"].missing, ("A", "B"))
        self.assertEqual(result.pair.summary["newly_incomplete"], 2)
        self.assertEqual(len(result.clips), 4)
        self.assertEqual(sum(len(c.turns) for c in result.clips), 2)
        self.assertIn("1/2 indexed", _render([result], []))
        self.probe.assert_called_once_with(self.folder / "007_B.mkv")

    def test_repeated_labels_boundaries_and_open_end_share_one_file(self):
        self.cfg.parts = {"custom": [PARTNER, SPEECH._replace(start=None, end=10),
                                     SPEECH._replace(start=10, end=20), SPEECH._replace(start=20)]}
        self.publish()
        clip, = self.inspect().clips
        self.assertEqual(clip.audio, "not requested")
        self.assertEqual([t.ordinal for t in clip.turns], [2, 3, 4])
        self.assertEqual([t.label for t in clip.turns], ["reply"] * 3)
        self.assertIsNone(clip.turns[0].start)
        self.assertIsNone(clip.turns[-1].end)
        self.assertEqual(clip.outside, (4,))
        self.probe.assert_not_called()
        self.run_tool.assert_not_called()
        result = self.inspect(audio=True)
        self.assertIn("3/3 indexed across 1/1 files", _render([result], []))
        self.probe.assert_called_once()
        self.publish(held={("007", "custom")})
        result = self.inspect(audio=True)
        self.assertEqual(result.participants["007"].status, "none")
        self.assertIn("0/3 indexed", _render([result], []))
        self.assertIn("3 withheld", _render([result], []))
        self.probe.assert_called_once()

    def test_unknown_plan_is_distinct_from_no_scheduled_turns_or_config_drift(self):
        self.cfg.parts = {"partner": [PARTNER]}
        self.publish()
        known = self.inspect(audio=True)
        self.assertTrue(known.inspection_ok)
        self.assertEqual(known.clips[0].audio, "no scheduled turns")
        self.cfg.parts = {}
        unknown = self.inspect(audio=True)
        self.assertIsNone(unknown.schedule)
        self.assertFalse(unknown.inspection_ok)
        self.assertEqual(unknown.participants["007"].status, "unknown")
        self.assertIn("turns unknown", _render([unknown], []))
        for plan in ({"new": []}, {"partner": [], "extra": []},
                     {"partner": [SPEECH._replace(start=5, end=2)]}):
            self.cfg.parts = plan
            with self.assertRaises(Unavailable):
                self.inspect(audio=True)
        self.probe.assert_not_called()

    def test_stale_newly_incomplete_total_is_not_a_valid_plan(self):
        self.cfg.parts = {"2": [SPEECH]}
        self.publish(held={("007", "2")})
        marker = self.processed / "qc/normalization_summary.json"
        marker.write_text(json.dumps(json.loads(marker.read_text()) | {"newly_incomplete": 0}))
        with self.assertRaises(Unavailable):
            self.inspect(audio=True)
        self.read.assert_not_called()
        self.probe.assert_not_called()

    def test_missing_indexed_media_does_not_change_qc_status(self):
        self.cfg.parts = {"01": [SPEECH], "02": [SPEECH]}
        self.publish()
        (self.folder / "007_01.mkv").unlink()
        (self.folder / "007_02.mkv").write_bytes(b"")
        result = self.inspect(audio=True)
        self.assertEqual(result.participants["007"].status, "complete")
        self.assertEqual(result.review.outputs.validated, 2)
        self.assertFalse(result.inspection_ok)
        self.assertEqual([c.audio for c in result.clips], ["input missing"] * 2)
        self.assertIn("2 missing on disk", _render([result], []))
        self.probe.assert_not_called()

    def test_frame_findings_use_the_whole_run_including_partial_participants(self):
        self.cfg.parts = {"1": [PARTNER], "2": [SPEECH._replace(end=21)]}
        self.publish(["007", "008", "009", "010", "011"], held={("007", "1")}, edits={
            ("007", "2"): dict(source_frames=160),
            ("008", "2"): dict(output_frames=900, output_duration_s=30),
            ("009", "2"): dict(warnings=["output_probe_warning"]),
        })
        result = self.inspect()
        self.assertTrue(result.inspection_ok)
        self.assertEqual(result.review.sources.sparse, 1)
        self.assertEqual(result.review.sources.unassessed, 1)
        self.assertEqual(result.review.outputs.high, 1)
        self.assertEqual(result.review.outputs.validated, 9)
        self.assertEqual(sum(len(c.outside or ()) for c in result.clips), 3)
        self.assertIn("1 timing unassessed", _render([result], []))
        private = _render([result], [], private=True)
        self.assertIn("sparse source", private)
        self.assertIn("high output length", private)
        self.assertIn("source unassessed (output_probe_warning)", private)
        self.probe.assert_not_called()

    def test_missing_duration_is_not_reported_as_a_pass(self):
        self.cfg.parts = {"2": [SPEECH, SPEECH]}
        self.publish(edits={("007", "2"): dict(output_duration_s=None, output_duration_origin="")})
        result = self.inspect()
        self.assertIsNone(result.clips[0].outside)
        text = _render([result], [])
        self.assertIn("2 timing unassessed", text)
        self.assertNotIn("0 outside duration", text)

    def test_partner_only_warning_survives_without_becoming_a_missing_turn(self):
        self.cfg.parts = {"1": [PARTNER]}
        self.publish(("007", "008", "009", "010", "011"), edits={
            ("007", "1"): dict(route="cached", warnings=["cached_low_fps"]),
        })
        result = self.inspect(audio=True)
        self.assertTrue(result.inspection_ok)
        self.assertFalse(result.clips[0].issues)
        self.assertIn('ID "007"   clip "1" | indexed | QC warnings cached_low_fps',
                      _render([result], [], private=True))
        self.assertIn("0 scheduled", _render([result], []))
        self.probe.assert_not_called()

    def test_empty_eligible_run_needs_no_index_but_all_held_does(self):
        self.cfg.parts = {"2": [SPEECH]}
        self.publish(ids=())
        self.index.unlink()
        self.assertIn("empty run, no index", _render([self.inspect(audio=True)], []))
        self.publish(held={("007", "2")})
        self.assertTrue(self.inspect(audio=True).inspection_ok)
        self.index.unlink()
        with self.assertRaises(Unavailable):
            self.inspect(audio=True)
        self.probe.assert_not_called()

    def test_probe_request_and_malformed_metadata(self):
        self.cfg.parts = {"2": [SPEECH, SPEECH, SPEECH]}
        self.publish()
        video, audio = {"codec_type": "video"}, {"codec_type": "audio"}
        for streams, expected in (([video, audio], "present"), ([video], "absent"),
                                  ([audio], "check failed"), ([], "check failed"),
                                  ([video, {}], "check failed"), (None, "check failed")):
            self.run_tool.reset_mock()
            self.run_tool.return_value = subprocess.CompletedProcess(
                [], 0, json.dumps({"streams": streams}).encode(), b"")
            result = assess(self.cfg, check_audio=True, index_reader=self.read)
            self.assertEqual(result.clips[0].audio, expected)
            self.run_tool.assert_called_once()
            cmd, = self.run_tool.call_args.args
            kwargs = self.run_tool.call_args.kwargs
            self.assertEqual(cmd[0], "ffprobe")
            self.assertEqual(cmd[cmd.index("-show_entries") + 1], "stream=codec_type")
            self.assertNotIn("-count_frames", cmd)
            self.assertNotIn("-show_frames", cmd)
            self.assertNotIn(str(self.root), " ".join(cmd))
            self.assertTrue(kwargs["capture_output"] and kwargs["check"])
            self.assertFalse(kwargs.get("shell"))
            self.assertGreater(kwargs["timeout"], 0)
        self.run_tool.return_value = subprocess.CompletedProcess(
            [], 0, json.dumps({"streams": [video]}).encode(), b"broken metadata")
        result = assess(self.cfg, check_audio=True, index_reader=self.read)
        self.assertEqual(result.clips[0].audio, "check failed")
        for error in (subprocess.TimeoutExpired("ffprobe", 15), FileNotFoundError()):
            self.run_tool.side_effect = error
            result = assess(self.cfg, check_audio=True, index_reader=self.read)
            self.assertFalse(result.inspection_ok)
            self.assertEqual(result.clips[0].audio, "check failed")
