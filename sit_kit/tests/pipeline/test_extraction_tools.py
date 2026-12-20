"""Synthetic scratch files only. No MBP, registry or media access."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import logging
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock

from sit_kit.features.extraction_tools import ToolError, Tools
from sit_kit.pipeline.extraction_inputs import Turn


HEADER = "frame,timestamp,confidence,success,AU01_r,pose_Rx,gaze_angle_x\n"
ROW = "1,0.0,0.9,1,1.25000,-0.00000003,0.124\n"
FIRST = Turn("2", 2, "reply", "participant", None, 2)
MIDDLE = Turn("2", 4, "reply", "participant", 4, 6)
LAST = Turn("2", 6, 'same, "label"', "participant", 8, None)


class ToolTests(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.work = self.base / "scratch"
        self.work.mkdir(mode=0o700)
        self.clip = self.base / "007_part_2.mkv"
        self.old = self.base / "007_part_2.csv"
        self.old.write_text("untouched")
        self.factory = Mock()
        self.factory.return_value.run.side_effect = self.fake
        self.tools = Tools(self.work, self.factory, self.factory)
        self.content = HEADER + ROW

    def fake(self, path, **bounds):
        self.assertIsInstance(path, Path)
        self.assertEqual(self.clip, path)
        destination = self.factory.call_args.args[0]
        self.assertEqual(destination.stat().st_mode & 0o777, 0o700)
        out = destination / (path.stem + ".csv")
        self.assertFalse(out.exists())
        if self.content is not None:
            out.write_text(self.content)
        return out

    def tearDown(self):
        self.assertEqual(self.old.read_text(), "untouched")
        self.assertFalse((self.work / "openface").exists())
        self.assertFalse((self.work / "opensmile").exists())

    def test_visual_options_warnings_and_original_bytes(self):
        staged, warnings = self.tools.face(self.clip, 1)
        self.assertEqual(warnings, ())
        self.assertEqual(staged.read_bytes(), self.content.encode())
        self.assertEqual(staged.stat().st_mode & 0o777, 0o600)
        self.factory.assert_called_once_with(
            self.work / "openface", correct_timespan=True, aus=True, au_static=True,
            pose=True, tracked=False, gaze=True,
        )
        self.content += "1,0,0.01,0,0,0,0\n3,0.2,0.2,1,-1.03,0,0\n"
        replacement, warnings = self.tools.face(self.clip, 4)
        self.assertNotEqual(staged, replacement)
        self.assertEqual(staged.read_text(), HEADER + ROW)
        self.assertEqual(replacement.read_bytes(), self.content.encode())
        self.assertEqual(warnings, ("frame count mismatch (3 returned, 4 decoded)",
                                    "irregular frame keys", "irregular timestamps",
                                    "tracking failures (1 of 3 rows)"))

    def test_reject_missing_empty_or_broken_visual(self):
        for text, reason in ((None, "missing result"), ("", "empty result"),
                             (HEADER, "empty result"), ("frame\n1\n", "missing signal columns"),
                             (HEADER + "1,2,3\n", "malformed result"),
                             (HEADER + ROW.replace("1.25000", "oops"), "malformed result"),
                             (HEADER + ROW + "2,0.2,bad,0,0,0,0\n", "malformed result")):
            self.content = text
            with self.subTest(text=text), self.assertRaisesRegex(ToolError, reason):
                self.tools.face(self.clip, None)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_existing_scratch_rejected_before_use_or_cleanup(self):
        scratch = self.work / "openface"
        scratch.mkdir()
        other = scratch / "untouched"
        other.write_text("old")
        with self.assertRaisesRegex(ToolError, "scratch storage error"):
            self.tools.face(self.clip, 1)
        self.assertEqual(other.read_text(), "old")
        self.factory.assert_not_called()
        scratch.rename(self.base / "old")

    def test_reject_external_links_and_old_file(self):
        for link in (Path.symlink_to, Path.hardlink_to):
            def redirect(path):
                target = self.factory.call_args.args[0] / (path.stem + ".csv")
                link(target, self.old)
                return target

            self.factory.return_value.run.side_effect = redirect
            with self.assertRaisesRegex(ToolError, "unsafe result path"):
                self.tools.face(self.clip, None)
        self.factory.return_value.run.side_effect = lambda _: self.old
        with self.assertRaisesRegex(ToolError, "unexpected result path"):
            self.tools.face(self.clip, None)

    def test_dependency_failure_is_remembered_per_modality(self):
        broken = Mock(side_effect=ModuleNotFoundError("SENSITIVE"))
        self.tools = Tools(self.work, broken, self.factory)
        for _ in range(2):
            with self.assertRaisesRegex(ToolError, "^dependency unavailable$"):
                self.tools.face(self.clip, 1)
        broken.assert_called_once()
        self.content = "x\n1\n"
        self.assertEqual(self.tools.turn(self.clip, FIRST).iloc[0, 0], 1)

    def test_one_missing_file_does_not_disable_the_wrapper(self):
        self.factory.return_value.run.side_effect = FileNotFoundError("SENSITIVE")
        with self.assertRaisesRegex(ToolError, "^tool error$"):
            self.tools.face(self.clip, 1)
        self.factory.return_value.run.side_effect = self.fake
        staged, warnings = self.tools.face(self.clip, 1)
        self.assertEqual(staged.read_text(), self.content)
        self.assertEqual(warnings, ())
        self.factory.assert_called_once()

    def test_failure_after_writing_cannot_reuse_stale_turn(self):
        seen = []

        def speech(path, *, start, end):
            seen.append((start, end))
            self.content = f"feature\n{len(seen)}\n"
            output = self.fake(path)
            if start == 4:
                print("SENSITIVE")
                logging.error("SENSITIVE")
                raise RuntimeError("SENSITIVE")
            return output

        sink = StringIO()
        old = logging.getLogger().manager.disable
        self.factory.return_value.run.side_effect = speech
        with redirect_stdout(sink), redirect_stderr(sink):
            first = self.tools.turn(self.clip, FIRST)
            with self.assertRaisesRegex(ToolError, "^tool error$"):
                self.tools.turn(self.clip, MIDDLE)
            last = self.tools.turn(self.clip, LAST)
        self.factory.assert_called_once_with(self.work / "opensmile")
        self.assertEqual(seen, [(None, 2), (4, 6), (8, None)])
        self.assertEqual((first.iloc[0, 0], last.iloc[0, 0]), (1, 3))
        self.assertEqual(sink.getvalue(), "")
        self.assertEqual(logging.getLogger().manager.disable, old)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_functional_csv_baseline_preserves_missing_values_and_repeated_labels(self):
        frames = []
        for turn, row in zip((FIRST, MIDDLE, LAST), ("-1.25,NaN", "3,2.1", "5.5,0")):
            self.content = f"value,other\n{row}\n"
            frames.append((self.tools.turn(self.clip, turn), turn))
        csv = self.tools.aggregate(frames, "007")
        self.assertEqual(csv.read_text(), 'value,other,id,part\n-1.25,,007,reply\n'
                         '3.0,2.1,007,reply\n5.5,0.0,007,"same, ""label"""\n')
        self.assertEqual(csv.stat().st_mode & 0o777, 0o600)
        frames[1][0].columns = ["other", "value"]
        with self.assertRaisesRegex(ToolError, "incompatible feature columns"):
            self.tools.aggregate(frames, "007")

    def test_malformed_and_ambiguous_functionals(self):
        for text, reason in (("x\n", "empty"), ("x\nNaN\n", "empty"),
                             ("x\n1\n2\n", "ambiguous multi-row"),
                             ("part,x\n1,2\n", "malformed"), ("x,x\n2,3\n", "malformed"),
                             ("x,y\n1\n", "malformed"), ("x\n1,2\n", "malformed"),
                             ("x\nnot-a-number\n", "malformed")):
            self.content = text
            with self.subTest(text=text), self.assertRaisesRegex(ToolError, reason):
                self.tools.turn(self.clip, FIRST)

    def test_interrupt_cleans_up_only_this_attempt(self):
        def interrupt(path, **bounds):
            self.fake(path)
            raise KeyboardInterrupt

        self.factory.return_value.run.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.tools.turn(self.clip, MIDDLE)
        self.assertEqual(list(self.work.iterdir()), [])
