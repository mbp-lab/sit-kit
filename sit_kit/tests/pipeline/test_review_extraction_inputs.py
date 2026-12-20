"""Exercise the preflight command using only synthetic v2 pairs and injected inputs."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from sit_kit.pipeline import review_extraction_inputs as cli
from sit_kit.pipeline.normalization_qc import ClipResult, RunReport


IDENTIFIER = '0007"PRIVATE\x1b[2J'
SPEAKING = '02"\tTURN'


class ExtractionCommandTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.workspace = self.root / "sit-kit-demo-fixture"
        self.workspace.mkdir()
        (self.workspace / ".sit-kit-normalization-v1.json").write_text("unchanged")
        self.destination = self.root / "SENSITIVE"
        self.destination.mkdir(mode=0o700)
        self.export = ("--private-report-dir", str(self.destination))
        self.registry, self.tables = {}, {}
        self.read = Mock(side_effect=self.tables.__getitem__)
        self.probe = Mock(return_value=True)
        self.labels = Mock(side_effect=AssertionError("unexpected label access"))
        self.enterContext(patch.dict(sys.modules, {
            "sit_kit.data.datasets": None, "sit_kit.data.loader": None,
            "sit_kit.features.extraction": None, "sit_kit.pipeline.ledger": None,
        }))

    def publish(self, key, name, identifier=IDENTIFIER, *, held=False):
        plan = {
            "01": [SimpleNamespace(name="still", speaker="actress", start=None, end=None)],
            SPEAKING: [SimpleNamespace(name="talk", speaker="participant", start=1, end=None)],
        }
        cfg = SimpleNamespace(name=name, processed=self.workspace / name / "processed",
                              sit_version=SimpleNamespace(name="TEST"), parts=plan,
                              label_fn=self.labels)
        self.registry[key] = cfg
        run = RunReport(cfg)
        run.eligible = run.discovered = len(plan)
        normalized = cfg.processed / "normalized"
        normalized.mkdir()
        index = cfg.processed / f"index_normalized_{name}.parquet"
        index.write_bytes(b"synthetic index")
        self.tables[index] = []
        with run.recording() as append:
            for n, clip in enumerate(plan):
                if held and clip == SPEAKING:
                    append(ClipResult(name, "TEST", identifier, clip, stage="normalize",
                                      outcome="manual_review", reason="unknown_fps",
                                      source_fps_origin="unknown"))
                    continue
                path = normalized / f"SENSITIVE{n}.mkv"
                path.write_bytes(b"synthetic media")
                self.tables[index].append((identifier, clip, str(path), True))
                append(ClipResult(
                    name, "TEST", identifier, clip, outcome="validated",
                    reason="validation_passed", route="cached", stage="validate",
                    source_frames=160, source_frames_origin="nb_read_frames",
                    output_frames=600, output_frames_origin="nb_read_frames",
                    output_fps=30, output_fps_origin="avg_frame_rate",
                    output_duration_s=20, output_duration_origin="stream",
                ))
        # None of these should be read or modified by the checker.
        (run.directory / "manual_review.csv").write_bytes(b"SENSITIVE\xff")
        (run.directory / "normalization_review.txt").write_bytes(b"SENSITIVE\xff")
        (normalized / "stale.mkv").write_bytes(b"stale")
        features = cfg.processed / "features" / "opensmile"
        features.mkdir(parents=True)
        (features / "stale.csv").write_bytes(b"unchanged")
        return index

    def inventory(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in self.workspace.rglob("*")}

    def invoke(self, *args, status=0, tty=False, lazy=False):
        out, err = StringIO(), StringIO()
        out.isatty = lambda: tty
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args), registry=None if lazy else self.registry,
                            index_reader=self.read, audio_probe=self.probe)
        text, errors = out.getvalue(), err.getvalue()
        self.assertEqual(code, status, text + errors)
        self.labels.assert_not_called()
        for token in ("SENSITIVE", "Traceback", "\x1b", str(self.root), "UNVERIFIED_ID"):
            self.assertNotIn(token, text + errors)
        for token in ("PRIVATE", "TURN"):
            self.assertNotIn(token, errors)
            if not tty or "--show-ids" not in args:
                self.assertNotIn(token, text)
        return text + errors

    def test_explicit_and_batch_selection_are_read_only(self):
        first = self.publish("alias", "ALPHA", held=True)
        second = self.publish("other", "BETA")
        before = self.inventory()
        original = Path.open

        def only_pair(path, mode="r", *args, **kwargs):
            self.assertIn(path.name, ("normalization_summary.json", "normalization_report.csv"))
            self.assertIn(mode, ("r", "rb"))
            return original(path, mode, *args, **kwargs)

        with (
            patch.object(Path, "open", only_pair),
            patch.object(cli, "_load_registry", return_value=self.registry) as load,
            patch.object(RunReport, "__init__", side_effect=AssertionError("writer")),
            patch("os.scandir", side_effect=AssertionError("directory scan")),
            patch("subprocess.run", side_effect=AssertionError("external command")),
            patch("sqlite3.connect", side_effect=AssertionError("database")),
        ):
            single = self.invoke("-d", "alias")
            self.assertIn("ALPHA", single)
            self.assertNotIn("BETA", single)
            self.assertIn("keys match, byte identity unverified", single.lower())
            self.read.assert_called_once_with(first)
            self.read.reset_mock()
            batch = self.invoke("--dataset", "alias", "-d", "other")
            self.assertIn("2/2", batch)
            self.assertCountEqual([c.args[0] for c in self.read.call_args_list], [first, second])
            load.assert_not_called()
            self.assertIn("2/2", self.invoke("--all-active", lazy=True))
            load.assert_called_once_with()
        self.probe.assert_not_called()
        self.assertEqual(before, self.inventory())
        self.assertFalse(list(self.destination.iterdir()))

    def test_selection_and_private_redirect_checks_precede_registry_access(self):
        with patch.object(cli, "_load_registry") as load:
            for args in ((), ("-d", "x", "--all-active"), ("--all-act",),
                         ("--all-active", "--show-ids"),
                         ("--all-active", "--show-ids", *self.export)):
                with self.subTest(args=args):
                    self.invoke(*args, status=2, lazy=True, tty=self.export[0] in args)
            load.assert_not_called()
        self.read.assert_not_called()
        self.assertFalse(list(self.destination.iterdir()))

    def test_audio_absence_and_check_failure_are_different(self):
        first = self.publish("a", "ALPHA")
        self.publish("b", "BETA", held=True)
        before = self.inventory()
        self.probe.return_value = False
        absent = self.invoke("--all-active", "--check-audio")
        self.probe.assert_called_once_with(Path(self.tables[first][1][2]))
        self.assertIn("1 absent", absent.lower())
        self.probe.side_effect = OSError("SENSITIVE")
        self.invoke("-d", "a", "--check-audio", status=1)
        self.assertEqual(before, self.inventory())

    def test_private_terminal_and_explicit_export(self):
        self.publish("a", "ALPHA", held=True)
        before = self.inventory()
        private = self.invoke("-d", "a", "--show-ids", tty=True)
        public = self.invoke("-d", "a", *self.export)
        folder, = self.destination.iterdir()
        report, = folder.iterdir()
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)
        self.assertEqual(report.name, "review.txt")
        self.assertIn(str(report.relative_to(self.destination)), public)
        for text in (private, report.read_text()):
            for key in (IDENTIFIER, SPEAKING):
                self.assertIn(json.dumps(key), text)
            self.assertIn("talk", text)
            self.assertNotIn("\x1b", text)
            self.assertNotIn(str(self.root), text)
        self.invoke("-d", "a", "--private-report-dir", str(self.destination / "absent"),
                    status=2)
        self.assertEqual(list(self.destination.iterdir()), [folder])
        self.assertEqual(before, self.inventory())

    def test_invalid_evidence_never_probed_or_exported(self):
        for name in ("NAME", "VERSION", "BROKEN", "STOPPED", "INDEX"):
            self.publish(name, name, "UNVERIFIED_ID")
        self.registry["NAME"].name = "WRONG"
        self.registry["VERSION"].sit_version.name = "WRONG"
        (self.registry["BROKEN"].processed / "qc/normalization_report.csv").write_bytes(
            b"SENSITIVE\xff")
        marker = self.registry["STOPPED"].processed / "qc/normalization_summary.json"
        marker.write_text(json.dumps(json.loads(marker.read_text()) | {"state": "interrupted"}))
        index = self.registry["INDEX"].processed / "index_normalized_INDEX.parquet"
        _, *values = self.tables[index][-1]
        self.tables[index][-1] = ("DIFFERENT", *values)
        before = self.inventory()
        public = self.invoke("--all-active", "--check-audio", *self.export, status=1)
        self.assertIn("0/5", public)
        self.assertIn("unavailable", public.lower())
        self.read.assert_called_once_with(index)
        self.probe.assert_not_called()
        self.assertFalse(list(self.destination.iterdir()))
        self.assertEqual(before, self.inventory())

    def test_explicit_export_cannot_modify_a_dataset_or_sealed_workspace(self):
        index = self.publish("alias", "ALPHA")
        before = self.inventory()
        for folder in (self.workspace, index.parent / "features", index.parent / "qc"):
            self.invoke("-d", "alias", "--private-report-dir", str(folder), status=2)
        self.assertEqual(self.inventory(), before)
        self.read.assert_not_called()
        self.probe.assert_not_called()

    def test_unavailable_key_does_not_hide_verified_selection(self):
        self.publish("a", "ALPHA", held=True)
        text = self.invoke("-d", "a", "-d", "SENSITIVE", "--show-ids", status=1, tty=True)
        self.assertIn("1/2", text)
        self.assertIn(json.dumps(IDENTIFIER), text)

    def test_malformed_configuration_does_not_block_a_verified_export(self):
        self.publish("alias", "ALPHA")
        self.registry["bad"] = SimpleNamespace(name=[])
        text = self.invoke("--all-active", *self.export, status=1)
        self.assertIn("1/2", text)
        folder, = self.destination.iterdir()
        self.assertIn(json.dumps(IDENTIFIER), (folder / "review.txt").read_text())

    def test_changed_earlier_qc_pair_withheld_before_terminal_disclosure(self):
        first = self.publish("a", "ALPHA", "UNVERIFIED_ID", held=True)
        second = self.publish("b", "BETA", held=True)

        def read(path):
            if path == second:
                target = first.parent / "qc/normalization_report.csv"
                replacement = self.root / "replacement"
                replacement.write_bytes(target.read_bytes())
                replacement.replace(target)
            return self.tables[path]

        self.read.side_effect = read
        text = self.invoke("--all-active", "--show-ids", status=1, tty=True)
        self.assertIn("1/2", text)
        self.assertIn(json.dumps(IDENTIFIER), text)

    def test_index_replacement_during_export_withholds_only_that_dataset(self):
        first = self.publish("a", "ALPHA", "UNVERIFIED_ID", held=True)
        self.publish("b", "BETA", held=True)
        export = cli.export_review

        def late_change(directory, text, *, verify):
            def at_publication():
                replacement = self.root / "replacement"
                replacement.write_bytes(first.read_bytes())
                replacement.replace(first)
                verify()
            return export(directory, text, verify=at_publication)

        with patch.object(cli, "export_review", late_change):
            public = self.invoke("--all-active", *self.export, status=1)
        self.assertIn("1/2", public)
        folder, = self.destination.iterdir()
        report = (folder / "review.txt").read_text()
        self.assertIn("1/2", report)
        self.assertNotIn("UNVERIFIED_ID", report)
        self.assertIn(json.dumps(IDENTIFIER), report)
