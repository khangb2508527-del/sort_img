"""Regression tests using synthetic files/embeddings, not personal photos."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import face_system as fs
import gom_cum as gc
import phan_loai as pl


class SortSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.src = self.root / "input"
        self.out = self.root / "output"
        self.src.mkdir()
        self.out.mkdir()

    @contextlib.contextmanager
    def mocked_sort(self):
        det = SimpleNamespace(detect=lambda *args, **kwargs: [])
        with patch.object(pl, "load_gallery_for_sort", return_value=(np.ones((1, 128)), ["test"], {})), \
                patch.object(fs, "YuNet", return_value=det), patch.object(fs, "SFace", return_value=object()), \
                contextlib.redirect_stdout(io.StringIO()):
            yield

    def run_sort(self, *args):
        with self.mocked_sort():
            return pl.main(["-i", str(self.src), "-o", str(self.out), *args])

    def journal(self, src, dest, action, run_id="run1"):
        pl.append_manifest(self.out, {"run_id": run_id, "action": action,
                                      "src": str(src), "dest": str(dest),
                                      "input_root": str(self.src),
                                      "sha256": pl.sha256_file(dest)})

    def test_overlap_rejected(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pl.main(["-i", str(self.src), "-o", str(self.src / "nested")]), 1)
            self.assertEqual(gc.main(["-i", str(self.src), "-o", str(self.src), "--overwrite"]), 1)
        self.assertFalse((self.src / "nested").exists())

    def test_copy_dry_run_collision_and_corrupt_image(self):
        for d, color in [("one", "red"), ("two", "blue")]:
            (self.src / d).mkdir()
            Image.new("RGB", (32, 32), color).save(self.src / d / "same.png")
        (self.src / "broken.jpg").write_bytes(b"not an image")
        self.assertEqual(self.run_sort("--dry-run"), 0)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(self.run_sort(), 0)
        self.assertTrue((self.out / "_no_face" / "same.png").is_file())
        self.assertTrue((self.out / "_no_face" / "same_2.png").is_file())
        self.assertEqual((self.out / "_errors" / "broken.jpg").read_bytes(), b"not an image")
        stats = json.loads((self.out / pl.REPORT_JSON).read_text())["stats"]
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["copied"], 3)
        self.assertEqual(self.run_sort(), 0)
        self.assertEqual(len(list((self.out / "_no_face").iterdir())), 2)
        self.assertEqual(self.run_sort("--undo"), 0)
        self.assertTrue((self.src / "one" / "same.png").is_file())
        self.assertFalse((self.out / "_no_face" / "same.png").exists())

    def test_move_journal_failure_keeps_original(self):
        image = self.src / "file.jpg"
        image.write_bytes(b"original")
        sha = pl.sha256_file(image)
        def fail(_):
            raise OSError("journal disk full")
        with self.assertRaises(OSError):
            pl.place_file(image, self.out, "move", sha, False, before_move=fail)
        self.assertEqual(image.read_bytes(), b"original")
        self.assertFalse((self.out / image.name).exists())

    def test_move_undo_refuses_modified_target(self):
        src = self.src / "x.jpg"
        src.write_bytes(b"original")
        dest, _ = pl.place_file(src, self.out, "move", pl.sha256_file(src), False,
                                before_move=lambda dest: self.journal(src, dest, "moved"))
        self.assertFalse(src.exists())
        dest.write_bytes(b"modified")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pl.undo_last(self.out), 1)
        self.assertEqual(dest.read_bytes(), b"modified")
        self.assertFalse(src.exists())
        dest.write_bytes(b"original")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pl.undo_last(self.out), 0)
            self.assertEqual(pl.undo_last(self.out), 1)
        self.assertEqual(src.read_bytes(), b"original")
        self.assertFalse(dest.exists())

    def test_undo_cannot_delete_outside_output(self):
        victim = self.root / "victim.jpg"
        victim.write_bytes(b"keep")
        self.journal(self.src / "a.jpg", victim, "copied")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pl.undo_last(self.out), 1)
        self.assertEqual(victim.read_bytes(), b"keep")

    def test_partial_manifest_fails_closed(self):
        dest = self.out / "a.jpg"
        dest.write_bytes(b"keep")
        self.journal(self.src / "a.jpg", dest, "copied")
        with (self.out / pl.MANIFEST).open("a") as f:
            f.write("{")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pl.undo_last(self.out), 1)
        self.assertTrue(dest.exists())

    def test_duplicate_dry_run_reserves_collision(self):
        a = self.src / "a.jpg"
        a.write_bytes(b"a")
        other = self.src / "sub"
        other.mkdir()
        b = other / a.name
        b.write_bytes(b"b")
        reserved = {}
        target1, _ = pl.place_file(a, self.out, "copy", pl.sha256_file(a), True, reserved=reserved)
        target2, _ = pl.place_file(b, self.out, "copy", pl.sha256_file(b), True, reserved=reserved)
        self.assertNotEqual(target1, target2)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_cluster_rollback(self):
        old = self.out / "cluster_001"
        old.mkdir()
        (old / "old.jpg").write_bytes(b"old")
        (self.out / "notes.txt").write_text("keep")
        stage = self.root / "stage"
        stage.mkdir()
        (stage / "cum.json").write_text("{}")
        replace = os.replace
        def fail(src, dest):
            if Path(src) == stage / "cum.json":
                raise OSError("disk failure")
            return replace(src, dest)
        with patch.object(gc.os, "replace", side_effect=fail):
            with self.assertRaises(OSError):
                gc.publish_clusters(stage, self.out)
        self.assertEqual((old / "old.jpg").read_bytes(), b"old")
        self.assertEqual((self.out / "notes.txt").read_text(), "keep")

    def test_cluster_promote_deduplicates(self):
        src = self.src / "image.jpg"
        src.write_bytes(b"data")
        a, skip_a = gc.copy_unique(src, self.out)
        b, skip_b = gc.copy_unique(src, self.out)
        self.assertEqual(a, b)
        self.assertFalse(skip_a)
        self.assertTrue(skip_b)


class CoreSafety(unittest.TestCase):
    def test_reserved_names(self):
        for name in ("CON", "NUL.jpg", "_unknown", "COM1"):
            self.assertNotEqual(fs.safe_name(name).casefold(), name.casefold())

    def test_invalid_thresholds(self):
        for values in ((float("nan"), 0.5, 0.1), (0.4, 0.6, 0.1), (1.1, 0.4, 0.1)):
            with self.assertRaises(ValueError):
                fs.validate_thresholds(*values)

    def test_gallery_metadata_is_committed_inside_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(fs, MODEL_DIR=str(root), GALLERY_PATH=str(root / "gallery.npz"),
                                GALLERY_META=str(root / "gallery_meta.json"),
                                BACKUP_DIR=str(root / "backup")):
                emb = np.ones((1, 128), dtype=np.float32) / np.sqrt(128)
                fs.save_gallery(emb, ["fixture"], ["source"], [0.9], np.zeros((1, 4)), {"version": 2})
                (root / "gallery_meta.json").write_text("broken")
                self.assertEqual(fs.load_gallery()[-1], {"version": 2})
                fs.save_gallery(emb * 0, ["fixture"], ["source"], [0.9], np.zeros((1, 4)), {"version": 2})
                with self.assertRaises(RuntimeError):
                    fs.load_gallery()

    def test_model_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_bytes(b"abc")
            self.assertTrue(fs._valid_model(path, 3, pl.sha256_file(path)))
            self.assertFalse(fs._valid_model(path, 3, "0" * 64))


if __name__ == "__main__":
    unittest.main()
