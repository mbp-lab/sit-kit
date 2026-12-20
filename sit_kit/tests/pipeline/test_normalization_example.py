"""Exercise the standalone example only in disposable synthetic workspaces."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = "examples/normalize_dataset.py"
spec = importlib.util.spec_from_file_location("normalization_example", ROOT / SCRIPT)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class WorkspaceTests(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(tempfile, "tempdir", str(self.base)))
        self.which = self.enterContext(patch.object(shutil, "which", return_value="available"))

    def rejected(self, message, *args):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            demo.main(list(args))
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_missing_tools_before_creating_workspace(self):
        for missing in ("ffmpeg", "ffprobe"):
            self.which.side_effect = lambda name: None if name == missing else name
            self.rejected(f"Missing {missing}. Put both FFmpeg and FFprobe on PATH.")
        self.assertEqual(list(self.base.iterdir()), [])

    def test_unmarked_directory_is_never_scanned(self):
        root = self.base / "sit-kit-demo-unrelated"
        root.mkdir()
        sentinel = root / "notes"
        sentinel.write_bytes(b"untouched")
        with patch.object(Path, "walk", side_effect=AssertionError("unexpected scan")):
            self.rejected(demo.REFUSAL, "--reuse", str(root))
        self.assertEqual(list(root.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"untouched")

    def marked_workspace(self):
        root = self.base / "sit-kit-demo-test"
        raw = root / "raw"
        raw.mkdir(parents=True)
        for name in ("DEMO01", "DEMO02"):
            (raw / f"{name}_part_2.mp4").write_bytes(b"original")
        output = root / "processed"
        output.mkdir()
        report = output / "report"
        report.write_bytes(b"original")
        (root / demo.MARKER).write_text(json.dumps({
            "workspace": str(root), "entries": demo.inventory(root),
        }))
        demo.check_workspace(root, self.base)
        return root

    def test_refuse_changed_sources_and_extra_files(self):
        root = self.marked_workspace()
        raw = root / "raw"
        source = raw / "DEMO01_part_2.mp4"
        source.write_bytes(b"changed")
        self.rejected(demo.REFUSAL, "--reuse", str(root))
        source.write_bytes(b"original")
        (raw / "EXTRA_part_2.mp4").touch()
        self.rejected(demo.REFUSAL, "--reuse", str(root))

    def test_refuse_linked_directory_before_traversal(self):
        root = self.marked_workspace()
        raw = root / "raw"
        outside = self.base / "outside"
        raw.rename(outside)
        raw.symlink_to(outside, target_is_directory=True)
        self.rejected(demo.REFUSAL, "--reuse", str(root))

    def test_refuse_linked_report_even_with_identical_content(self):
        root = self.marked_workspace()
        report = root / "processed/report"
        outside = self.base / "outside"
        report.rename(outside)
        report.symlink_to(outside)
        self.rejected(demo.REFUSAL, "--reuse", str(root))
        report.unlink()
        report.hardlink_to(outside)
        self.rejected(demo.REFUSAL, "--reuse", str(root))
        self.assertEqual(outside.read_bytes(), b"original")


class ExampleTests(TestCase):
    def test_default_uses_fresh_workspace_and_explicit_config(self):
        import pandas as pd

        with patch.dict(sys.modules, {"sit_kit.data.datasets": None}):
            from sit_kit.pipeline import normalize

            base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
            (base / "existing").mkdir()
            self.enterContext(patch.object(tempfile, "tempdir", str(base)))
            self.enterContext(patch.object(shutil, "which", return_value="available"))
            generate = self.enterContext(patch.object(demo, "generate_sources"))
            run = self.enterContext(patch.object(
                normalize, "normalize_dataset", side_effect=StopIteration,
            ))
            with redirect_stdout(StringIO()), self.assertRaises(StopIteration):
                demo.main([])
            (cfg,) = run.call_args.args
            run.assert_called_once_with(cfg, keep_unlabeled=True)
            generate.assert_called_once_with(cfg.raw)
            self.assertEqual(cfg.path.parent, base)
            self.assertTrue(cfg.path.name.startswith(demo.PREFIX))
            self.assertEqual(cfg.raw, cfg.path / "raw")
            self.assertEqual(list(cfg.path.iterdir()), [])
            expected_labels = pd.DataFrame({"id": ["DEMO01", "DEMO02"]})
            pd.testing.assert_frame_equal(cfg.label_fn(), expected_labels)
            self.assertEqual(set(cfg.parts), {"2"})

    def test_real_command_twice(self):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("requires FFmpeg and FFprobe")
        import pandas as pd

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        command = ["python", SCRIPT]
        for hits, route in enumerate(("encode", "cached")):
            result = subprocess.run(
                [sys.executable, "-B", *command[1:]], cwd=ROOT,
                env={**os.environ, "TMPDIR": str(base)}, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (root,) = base.glob("sit-kit-demo-*")
            command = shlex.split(result.stdout.split("Repeat with ")[-1])
            self.assertEqual(command, ["python", SCRIPT, "--reuse", str(root)])
            processed = root / "processed"
            out = processed / "normalized/DEMO01_part_2.mkv"
            index = processed / "index_normalized_DEMO.parquet"
            qc = processed / "qc"
            for path in (index, qc / "normalization_summary.json",
                         qc / "normalization_report.csv", qc / "manual_review.csv"):
                self.assertIn(str(path), result.stdout)
            frame = pd.read_parquet(index)
            self.assertEqual(frame["id"].tolist(), ["DEMO01"])
            self.assertEqual(frame["norm_path"].tolist(), [str(out)])
            self.assertFalse((out.parent / "DEMO02_part_2.mkv").exists())
            summary = json.loads((qc / "normalization_summary.json").read_text())
            self.assertEqual(summary["state"], "completed")
            private = (qc / "normalization_review.txt").read_text()
            self.assertIn(summary["run_id"], private)
            self.assertIn("DEMO02", private)
            self.assertIn("below_minimum_fps", private)
            self.assertEqual(summary["activity"]["encoder_attempts"], 1 - hits)
            self.assertEqual(summary["activity"]["normalized_hits"], hits)
            self.assertEqual(summary["activity"]["probe_hits"], 2 * hits)
            with (qc / "normalization_report.csv").open(newline="") as stream:
                rows = {r["id"]: r for r in csv.DictReader(stream)}
            self.assertEqual({k: float(r["source_fps"]) for k, r in rows.items()},
                             {"DEMO01": 25, "DEMO02": 10})
            self.assertEqual(rows["DEMO01"]["outcome"], "validated")
            self.assertEqual(rows["DEMO01"]["route"], route)
            self.assertEqual(float(rows["DEMO01"]["output_fps"]), 30)
            self.assertEqual(rows["DEMO02"]["outcome"], "excluded_low_fps")
            with (qc / "manual_review.csv").open(newline="") as stream:
                review = {r["id"]: r for r in csv.DictReader(stream)}
            self.assertEqual(review["DEMO02"]["reason"], "below_minimum_fps")
            self.assertEqual(review["DEMO02"]["override_candidate"], "")
            self.assertEqual("DEMO01" in review, bool(rows["DEMO01"]["warnings"]))
            # Real writer -> projected Parquet read -> stream metadata on the demo tone.
            # Keep the loader's default pattern and protocol without using a registry.
            from sit_kit.data.loader import SITDatasetConfig
            from sit_kit.data.types import SITVersion
            from sit_kit.pipeline.extraction_inputs import assess

            cfg = SITDatasetConfig(name="DEMO", path=root, raw=root / "raw",
                                   corrected=processed / "corrected",
                                   sit_version=SITVersion.PC_ADULT, label_fn=None)
            checked = assess(cfg, check_audio=True)
            indexed, = (c for c in checked.clips if c.indexed)
            self.assertEqual(indexed.audio, "present")
            self.assertEqual(indexed.outside, (2, 4, 6))
            self.assertEqual(sum(len(c.turns) for c in checked.clips if not c.indexed), 3)
            demo.check_workspace(root, base)
            sources = [root / "raw" / f"DEMO0{i}_part_2.mp4" for i in (1, 2)]
            media = [(p.read_bytes(), p.stat().st_mtime_ns) for p in [*sources, out]]
            if hits:
                self.assertEqual(media, original)
            else:
                original = media
