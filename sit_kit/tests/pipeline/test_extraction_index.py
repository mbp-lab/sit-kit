"""Synthetic index reconciliation tests, with optional real PyArrow integration."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from sit_kit.pipeline.extraction_index import open_media, read_index, reconcile_index


def record(identifier="007", clip="01", outcome="validated"):
    return SimpleNamespace(id=identifier, clip=clip, outcome=outcome)


class IndexTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "processed"
        self.folder = self.root / "normalized"
        self.folder.mkdir(parents=True)
        self.index = self.root / "index_normalized_DEMO.parquet"
        self.index.write_bytes(b"synthetic index")
        self.output = self.folder / "007_01.mkv"
        self.output.write_bytes(b"synthetic bytes")
        self.entry = ("007", "01", str(self.output), True)

    def check(self, entries, rows=None):
        rows = [record()] if rows is None else rows
        summary = {"eligible": len(rows), "dataset": "DEMO"}
        reader = Mock(return_value=entries)
        result = reconcile_index(self.root, summary, rows, reader)
        if result.exists:
            reader.assert_called_once_with(self.index)
        else:
            reader.assert_not_called()
        return result

    def test_only_matched_files_are_inspected_and_media_is_not_read(self):
        (self.folder / "stale.mkv").symlink_to(self.output)
        with (
            patch("os.scandir", side_effect=AssertionError("unexpected scan")),
            patch("os.fdopen", side_effect=AssertionError("unexpected file read")),
        ):
            result = self.check([self.entry])
            self.assertTrue(result.stable())
        self.assertEqual(result.files, {("007", "01"): self.output})
        self.assertFalse(result.missing)
        with open_media(self.output) as stream:
            self.assertEqual(stream.read(), b"synthetic bytes")

    def test_empty_eligibility_all_held_and_duplicate_failure_rows(self):
        held = [record(outcome="manual_review")]
        self.assertTrue(self.check([], held).exists)
        self.assertTrue(self.check([], [record(outcome="failed")] * 2).stable())
        with self.assertRaises(ValueError):
            self.check([self.entry], [])
        self.index.unlink()
        with self.assertRaises(ValueError):
            self.check([], held)
        result = self.check([], [])
        self.assertFalse(result.exists)
        self.assertTrue(result.stable())
        self.index.write_bytes(b"unexpected new index")
        self.assertFalse(result.stable())

    def test_invalid_key_sets_and_types_are_rejected_before_file_checks(self):
        identifier, clip, path, _ = self.entry
        for entries in (
            [], [self.entry, self.entry], [("7", clip, path, True)],
            [(7, clip, path, True)], [(identifier, 1, path, True)],
            [(identifier, clip, None, True)], [(identifier, clip, path, 1)],
            [(identifier, clip, path, "True")], [(identifier, clip, path, False)],
            [(identifier, clip, path, None)],
        ):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                self.check(entries)
        for outcome in ("validated", "failed", "manual_review"):
            with self.assertRaises(ValueError):
                self.check([self.entry], [record(), record(outcome=outcome)])

    def test_repeated_paths_and_physical_files(self):
        alias = self.folder / "alias.mkv"
        alias.hardlink_to(self.output)
        for value in (str(self.output), str(alias)):
            with self.assertRaises(ValueError):
                self.check([self.entry, ("008", "01", value, True)], [record(), record("008")])

    def test_unsafe_index_and_normalized_paths_are_rejected(self):
        outside = self.root / "outside.mkv"
        outside.write_bytes(b"untouched")
        alias = self.folder / "linked.mkv"
        alias.symlink_to(outside)
        directory = self.folder / "directory.mkv"
        directory.mkdir()
        for value in (str(outside), str(alias), str(directory), str(self.folder / "../outside.mkv"),
                      f"{self.folder}//alias.mkv", f"{self.folder}/./alias.mkv",
                      str(self.folder / "nested/file.mkv"), "https://example.test/clip.mkv",
                      str(self.folder / "file.mp4")):
            with self.subTest(value=value), self.assertRaises((OSError, ValueError)):
                self.check([("007", "01", value, True)])
        self.index.unlink()
        self.index.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.check([self.entry])

    def test_media_replaced_by_symlink_cannot_be_opened_for_audio(self):
        result = self.check([self.entry])
        old = self.root / "old"
        self.folder.rename(old)
        self.folder.symlink_to(old, target_is_directory=True)
        self.assertFalse(result.stable())
        with self.assertRaises(OSError):
            self.check([self.entry])
        with self.assertRaises(OSError), open_media(self.output):
            self.fail("followed a redirected directory")

    def test_missing_and_empty_files_preserve_index_keys_and_detect_recovery(self):
        for state in ("absent", "empty", "no folder"):
            self.output.unlink()
            if state == "empty":
                self.output.touch()
            elif state == "no folder":
                self.folder.rmdir()
            result = self.check([self.entry])
            self.assertEqual(result.missing, {("007", "01")})
            self.assertEqual(result.files, {("007", "01"): self.output})
            self.assertTrue(result.stable())
            self.folder.mkdir(exist_ok=True)
            self.output.write_bytes(b"back")
            self.assertFalse(result.stable())

    def test_change_during_or_after_read_forbids_disclosure(self):
        def replace(path):
            other = path.with_suffix(".tmp")
            other.write_bytes(path.read_bytes())
            other.replace(path)
            return [self.entry]

        summary = {"eligible": 1, "dataset": "DEMO"}
        with self.assertRaises(ValueError):
            reconcile_index(self.root, summary, [record()], replace)
        for path in (self.index, self.output):
            result = self.check([self.entry])
            replace(path)
            self.assertFalse(result.stable())

    def test_parquet_reader_checks_schema_and_projects_only_needed_fields(self):
        class Schema(list):
            @property
            def names(self):
                return [field.name for field in self]

        schema = Schema(SimpleNamespace(name=name, type="bool" if name == "ok" else "string")
                        for name in ("id", "clip", "path", "probe_json", "norm_path", "ok"))
        table = Mock()
        projected = ["id", "clip", "norm_path", "ok"]
        data = dict(zip(projected, self.entry))
        table.column.side_effect = lambda name: SimpleNamespace(to_pylist=lambda: [data[name]])
        reader = Mock(schema_arrow=schema)
        reader.read.return_value = table
        parquet = SimpleNamespace(ParquetFile=Mock(return_value=reader))
        pa = SimpleNamespace(parquet=parquet, types=SimpleNamespace(
            is_boolean=lambda t: t == "bool", is_string=lambda t: t == "string",
            is_large_string=lambda t: t == "large_string",
        ))
        with patch.dict(sys.modules, {"pyarrow": pa, "pyarrow.parquet": parquet}):
            self.assertEqual(list(read_index(self.index)), [self.entry])
            reader.read.assert_called_once_with(columns=projected)
            for column in (0, 2, 5):
                backup = schema[column].type
                schema[column].type = "int"
                with self.assertRaises(ValueError):
                    read_index(self.index)
                schema[column].type = backup
            schema[2].name = "unknown"
            with self.assertRaises(ValueError):
                read_index(self.index)
            self.assertEqual(reader.read.call_count, 1)

    def test_real_parquet_round_trip_when_installed(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ModuleNotFoundError as error:
            if error.name != "pyarrow":
                raise
            self.skipTest("requires installed PyArrow")

        table = pa.table(dict(id=["007"], clip=["01"], path=["unused"],
                              probe_json=["unused"], norm_path=[str(self.output)], ok=[True]))
        summary = {"eligible": 1, "dataset": "DEMO"}
        pq.write_table(table, self.index)
        result = reconcile_index(self.root, summary, [record()])
        self.assertTrue(result.stable())
        self.assertEqual(result.files, {("007", "01"): self.output})
        pq.write_table(table.slice(0, 0), self.index)
        held = [record(outcome="manual_review")]
        self.assertEqual(reconcile_index(self.root, summary, held).files, {})
        for malformed in (table.drop(["probe_json"]), table.append_column("extra", pa.array([1])),
                          table.set_column(0, "id", pa.array([7])),
                          table.set_column(5, "ok", pa.array([1]))):
            pq.write_table(malformed, self.index)
            with self.assertRaises(ValueError):
                reconcile_index(self.root, summary, [record()])
