"""Disposable SQLite fixtures for preserving prior extraction evidence."""

from pathlib import Path
import sqlite3
import stat
import tempfile
from unittest import TestCase

from sit_kit.features.extraction_store import EXISTING, Store, StoreError
from sit_kit.pipeline.ledger import Ledger


class StoreTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.processed = self.root / "processed"
        self.path = self.processed / "ledger.sqlite"
        self.ledger = Ledger(self.path)
        self.source = self.processed / ".extract-test" / "new.csv"
        self.source.parent.mkdir(mode=0o700)
        self.source.write_bytes(b"synthetic new result\n")
        self.target = self.processed / "features/opensmile/007.csv"
        self.unit = ("opensmile", "007", "*", self.target)
        self.key = dict(dataset="DEMO", id="007", clip="*", stage="extract",
                        tool="opensmile", version="v1", input_hash="N/A")

    def store(self):
        return Store(self.processed, "DEMO")

    def prior(self, **edits):
        row = dict(self.key, status="done", artifact=str(self.target)) | edits
        self.ledger.upsert(**row)

    def occupy(self):
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.target.write_bytes(b"synthetic old result\n")

    def test_cold_publication_and_warm_preservation(self):
        self.prior(stage="normalize", tool="normalizer")
        old, = self.ledger.query("SELECT * FROM tasks")
        with self.store() as store:
            self.assertIsNone(store.history(*self.unit))
            self.assertFalse(self.target.parent.exists())
            store.publish(*self.unit, self.source, lambda: None)
            self.assertFalse(self.source.exists())
            self.assertEqual(self.target.read_bytes(), b"synthetic new result\n")
            self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)
            self.assertEqual(self.ledger.get(**self.key), ("done", str(self.target)))
            self.assertEqual(store.history(*self.unit), EXISTING)
        before = self.ledger.query("SELECT * FROM tasks")
        self.assertIn(old, before)
        with self.store() as store:
            self.assertEqual(store.history(*self.unit), "existing, coverage unverified")
            with self.assertRaises(StoreError):
                store.publish(*self.unit, self.source, lambda: self.fail("cached work"))
        self.assertEqual(self.ledger.query("SELECT * FROM tasks"), before)
        self.assertEqual(self.target.read_bytes(), b"synthetic new result\n")

    def test_stale_failed_or_missing_evidence_is_left_for_review(self):
        self.occupy()
        with self.store() as store:
            self.assertEqual(store.history(*self.unit), "orphan destination")
            self.prior(status="failed")
            self.assertEqual(store.history(*self.unit), "failed task with file")
            self.prior(artifact="elsewhere")
            self.assertEqual(store.history(*self.unit), "conflicting artifact path")
            self.prior()
            self.assertEqual(store.history(*self.unit), EXISTING)
            self.target.write_bytes(b"")
            self.assertEqual(store.history(*self.unit), "missing or empty artifact")
            self.target.unlink()
            self.assertEqual(store.history(*self.unit), "missing or empty artifact")
            self.prior(version="v0")
            self.assertEqual(store.history(*self.unit), "ambiguous task history")
            before = self.ledger.query("SELECT * FROM tasks")
            with self.assertRaises(StoreError):
                store.publish(*self.unit, self.source, lambda: None)
            self.assertFalse(self.target.exists())
            self.assertEqual(self.ledger.query("SELECT * FROM tasks"), before)

    def test_other_version_or_owner_reserves_even_a_missing_file(self):
        self.prior(input_hash="other")
        with self.store() as store:
            self.assertEqual(store.history(*self.unit), "stale task version or inputs")
            self.prior(id="008")
            self.assertEqual(store.history(*self.unit), "conflicting artifact owner")
            self.assertFalse(self.target.exists())

    def test_speech_loader_would_also_read_a_different_clip_key(self):
        self.prior(clip="2", artifact="elsewhere")
        with self.store() as store:
            self.assertEqual(store.history(*self.unit), "conflicting speech task key")
            self.assertFalse(self.target.exists())

    def test_missing_empty_linked_or_invalid_database_is_never_reinitialized(self):
        elsewhere = self.root / "elsewhere"
        self.path.rename(elsewhere)
        original = elsewhere.read_bytes()
        with self.assertRaises(StoreError), self.store():
            self.fail()
        self.assertFalse(self.path.exists())
        self.path.symlink_to(elsewhere)
        with self.assertRaises(StoreError), self.store():
            self.fail()
        self.assertEqual(elsewhere.read_bytes(), original)
        self.path.unlink()
        for data in (b"", b"invalid"):
            self.path.write_bytes(data)
            with self.assertRaises(StoreError), self.store():
                self.fail()
            self.assertEqual(self.path.read_bytes(), data)

    def test_unstable_ledger_and_destination_are_rechecked_before_publication(self):
        with self.store() as store:
            self.assertIsNone(store.history(*self.unit))
            self.prior(status="failed")
            with self.assertRaises(StoreError):
                store.publish(*self.unit, self.source, lambda: None)
            self.assertFalse(self.target.exists())
            self.path.rename(self.root / "moved")
            with self.assertRaisesRegex(StoreError, "ledger changed"):
                store.history(*self.unit)
            self.assertFalse(self.path.exists())

    def test_linked_feature_directory_and_scratch_are_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.processed / "features").symlink_to(outside, target_is_directory=True)
        with self.store() as store:
            self.assertIn("unsafe", store.history(*self.unit))
            with self.assertRaises(StoreError):
                store.publish(*self.unit, self.source, lambda: None)
            self.assertEqual(list(outside.iterdir()), [])
            (self.processed / "features").unlink()
            stale = outside / "stale.csv"
            self.source.rename(stale)
            self.source.symlink_to(stale)
            for source in (self.source, stale):
                with self.assertRaises(StoreError):
                    store.publish(*self.unit, source, lambda: None)
            self.assertFalse(self.target.exists())
            self.assertEqual(stale.read_bytes(), b"synthetic new result\n")
            self.assertIsNone(self.ledger.get(**self.key))

    def test_competing_file_between_validation_and_link_is_never_replaced(self):
        with self.store() as store:
            with self.assertRaisesRegex(StoreError, "publication failed"):
                store.publish(*self.unit, self.source, self.occupy)
            self.assertEqual(self.target.read_bytes(), b"synthetic old result\n")
            self.assertEqual(self.source.read_bytes(), b"synthetic new result\n")
            self.assertIsNone(self.ledger.get(**self.key))

    def test_interruption_and_change_before_publication_leave_no_task(self):
        with self.store() as store:
            for exc in (KeyboardInterrupt, RuntimeError):
                def verify():
                    raise exc

                with self.assertRaises(exc):
                    store.publish(*self.unit, self.source, verify)
                self.assertFalse(self.target.exists())
                self.assertTrue(self.source.exists())
                self.assertIsNone(self.ledger.get(**self.key))
                self.assertFalse(store.db.in_transaction)

    def test_ledger_failure_reports_an_orphan_that_reruns_cannot_adopt(self):
        with sqlite3.connect(self.path) as con:
            con.execute("""CREATE TRIGGER stop BEFORE INSERT ON tasks
                            BEGIN SELECT RAISE(FAIL, 'fictional private message'); END""")
        with self.store() as store:
            with self.assertRaisesRegex(StoreError, "published but ledger update failed") as err:
                store.publish(*self.unit, self.source, lambda: None)
            self.assertNotIn("private", err.exception.reason)
            self.assertEqual(self.target.read_bytes(), b"synthetic new result\n")
            self.assertIsNone(self.ledger.get(**self.key))
        with self.store() as store:
            self.assertEqual(store.history(*self.unit), "orphan destination")
