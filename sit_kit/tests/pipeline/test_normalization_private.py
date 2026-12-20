"""Use disposable fictional QC directories to check private derived view publication."""

import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sit_kit.pipeline.normalization_private import (
    export_review, publish_review, retire_review, review_available, review_header,
)
from sit_kit.pipeline.normalization_qc import RunReport


class PrivateReviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        cfg = SimpleNamespace(processed=self.root, name='D"E\nMO', parts={},
                              sit_version=SimpleNamespace(name="V"))
        run = RunReport(cfg)
        run.discovered = run.eligible = 0
        with run.recording():
            pass
        self.qc = run.directory
        self.summary = run.summary("completed")
        self.marker = self.qc / "normalization_summary.json"
        self.target = self.qc / "normalization_review.txt"
        self.text = review_header(self.summary) + "\nNo validated clips.\n"

    def publish(self):
        return publish_review(self.qc, self.summary, self.text)

    def retire(self):
        retire_review(self.qc, self.summary["dataset"], self.summary["sit_version"])

    def test_retire_only_the_previous_private_view(self):
        original = self.marker.read_bytes()
        self.retire()
        self.assertFalse(review_available(self.qc, self.summary))
        path = self.publish()
        self.assertEqual(path, self.target)
        self.assertEqual(path.read_text().splitlines()[0], review_header(self.summary))
        self.assertIn(json.dumps(self.summary["dataset"]), self.text)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(path.stat().st_nlink, 1)
        self.assertTrue(review_available(self.qc, self.summary))
        self.assertFalse(review_available(self.qc, self.summary | {"run_id": "unrelated"}))
        with self.assertRaises(ValueError):
            retire_review(self.qc, "OTHER", "V")
        self.assertEqual(path.read_text(), self.text)
        self.retire()
        self.assertFalse(path.exists())
        self.assertEqual(self.marker.read_bytes(), original)

    def test_no_overwrite_of_unrelated_linked_or_unprotected_targets(self):
        other = self.root / "other"
        other.write_text(self.text)
        other.chmod(0o600)
        for kind in ("symlink", "hardlink", "unrelated", "public"):
            with self.subTest(kind=kind):
                if kind == "symlink":
                    self.target.symlink_to(other)
                elif kind == "hardlink":
                    self.target.hardlink_to(other)
                else:
                    self.target.write_text("notes" if kind == "unrelated" else self.text)
                    self.target.chmod(0o600 if kind == "unrelated" else 0o644)
                before = self.target.lstat()
                self.assertFalse(review_available(self.qc, self.summary))
                with self.assertRaises((ValueError, OSError)):
                    self.retire()
                with self.assertRaises(FileExistsError):
                    self.publish()
                self.assertTrue(os.path.samestat(before, self.target.lstat()))
                self.assertEqual(other.read_text(), self.text)
                self.target.unlink()

    def test_marker_change_before_and_during_publication(self):
        original = self.marker.read_bytes()
        self.marker.write_text(json.dumps(self.summary | {"state": "interrupted"}))
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.target.exists())
        self.marker.write_bytes(original)
        real_link = os.link

        def change_marker(*args, **kwargs):
            real_link(*args, **kwargs)
            self.marker.write_text(json.dumps(self.summary | {"run_id": "later"}))

        with patch("os.link", side_effect=change_marker), self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.qc.glob("*.tmp")))

    def test_competing_file_wins_and_temporary_bytes_are_removed(self):
        real_link = os.link

        def create_notes(*args, **kwargs):
            self.target.write_text("unrelated")
            real_link(*args, **kwargs)

        with patch("os.link", side_effect=create_notes), self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(self.target.read_text(), "unrelated")
        self.assertFalse(list(self.qc.glob("*.tmp")))

    def test_symlinked_ancestor_and_git_destination_are_rejected(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        for directory in (alias, alias / "qc"):
            with self.assertRaises(OSError):
                export_review(directory, self.text)
        with self.assertRaises(OSError):
            publish_review(alias / "qc", self.summary, self.text)
        self.assertFalse(self.target.exists())
        (self.root / ".git").write_text("gitdir: fictional")
        with self.assertRaises(ValueError):
            export_review(self.qc, self.text)

    def test_new_private_export_each_time_and_cleanup_after_failure(self):
        before = set(self.root.iterdir())
        with patch("os.link", side_effect=OSError), self.assertRaises(OSError):
            export_review(self.root, self.text)
        self.assertEqual(set(self.root.iterdir()), before)
        first = export_review(self.root, self.text)
        second = export_review(self.root, "second")
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(first.read_text(), self.text)
        self.assertEqual(second.read_text(), "second\n")
        for path in (first, second):
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.name, "review.txt")

    def test_change_at_the_last_export_check_leaves_no_private_file(self):
        destination = self.root / "private"
        destination.mkdir()

        def verify():
            folder, = destination.iterdir()
            temporary, = folder.iterdir()
            self.assertNotEqual(temporary.name, "review.txt")
            self.assertEqual(temporary.read_text(), self.text)
            raise ValueError("pair changed")

        with self.assertRaisesRegex(ValueError, "pair changed"):
            export_review(destination, self.text, verify=verify)
        self.assertEqual(list(destination.iterdir()), [])
