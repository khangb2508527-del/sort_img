"""Real entrypoint smoke tests on Windows and Linux; synthetic images only."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

import face_system as fs
import phan_loai as pl


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
HAS_MODELS = (
    any((MODEL_DIR / name).is_file() for name in fs.DET_CANDIDATES)
    and any((MODEL_DIR / name).is_file() for name in fs.REC_CANDIDATES)
    and (MODEL_DIR / "gallery.npz").is_file()
)


class CLIIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.input = self.root / "ảnh đầu vào"
        self.output = self.root / "kết quả"
        self.input.mkdir()
        self.image = self.input / "ảnh trắng.png"
        self.bad = self.input / "lỗi.jpg"
        Image.new("RGB", (128, 128), "white").save(self.image)
        self.bad.write_bytes(b"invalid image")

    def run_cli(self, script, *args, success=True):
        env = os.environ.copy()
        env["SORT_IMG_MODEL_DIR"] = str(MODEL_DIR)
        result = subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)],
                                cwd=self.root, env=env, capture_output=True,
                                encoding="utf-8", errors="replace", timeout=120)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    @unittest.skipUnless(HAS_MODELS, "thiếu model/gallery fixture")
    def test_real_model_sort_move_undo_unicode_paths(self):
        expected_hash = pl.sha256_file(self.image)
        self.run_cli("phan_loai.py", "-i", self.input, "-o", self.output, "--dry-run")
        self.assertFalse(self.output.exists())
        self.run_cli("phan_loai.py", "-i", self.input, "-o", self.output, "--mode", "move")
        self.assertFalse(self.image.exists())
        self.assertFalse(self.bad.exists())
        self.assertEqual(pl.sha256_file(self.output / "_no_face" / self.image.name), expected_hash)
        self.assertEqual((self.output / "_errors" / self.bad.name).read_bytes(), b"invalid image")
        self.run_cli("phan_loai.py", "-o", self.output, "--undo")
        self.assertEqual(pl.sha256_file(self.image), expected_hash)
        self.assertEqual(self.bad.read_bytes(), b"invalid image")

    def test_debug_refuses_original_before_loading_model(self):
        expected_hash = pl.sha256_file(self.image)
        self.run_cli("face_system.py", "recognize", self.image, "--out", self.image,
                     "--overwrite-debug", success=False)
        self.assertEqual(pl.sha256_file(self.image), expected_hash)
        alias = self.root / "alias.png"
        try:
            os.link(self.image, alias)
        except OSError:
            self.skipTest("filesystem does not support hardlinks")
        self.run_cli("face_system.py", "recognize", self.image, "--out", alias,
                     "--overwrite-debug", success=False)
        self.assertEqual(pl.sha256_file(self.image), expected_hash)

    @unittest.skipUnless(HAS_MODELS, "thiếu model/gallery fixture")
    def test_real_model_debug_requires_explicit_overwrite(self):
        original_hash = pl.sha256_file(self.image)
        debug = self.root / "ảnh kiểm tra.png"
        self.run_cli("face_system.py", "recognize", self.image, "--out", debug)
        self.assertTrue(debug.is_file())
        debug.write_bytes(b"existing debug")
        self.run_cli("face_system.py", "recognize", self.image, "--out", debug, success=False)
        self.assertEqual(debug.read_bytes(), b"existing debug")
        self.run_cli("face_system.py", "recognize", self.image, "--out", debug,
                     "--overwrite-debug")
        self.assertNotEqual(debug.read_bytes(), b"existing debug")
        self.assertEqual(pl.sha256_file(self.image), original_hash)

    def test_csv_formula_strings_are_escaped_json_is_lossless(self):
        self.output.mkdir()
        payload = {"file": "=1+1", "candidate": "  @SUM(A1)", "sim": 0.5,
                   "person": "Tên người", "second": -1, "dest": "+file"}
        pl.write_reports(self.output, "test", {}, [payload], False)
        with open(self.output / pl.REPORT_CSV, encoding="utf-8", newline="") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["file"], "'=1+1")
        self.assertEqual(row["candidate"], "'  @SUM(A1)")
        self.assertEqual(row["dest"], "'+file")
        self.assertEqual(row["second"], "-1.0000")
        self.assertEqual(row["person"], "Tên người")
        self.assertEqual(json.loads((self.output / pl.REPORT_JSON).read_text(encoding="utf-8"))["results"][0], payload)

    def test_platform_launcher_help(self):
        command = (["cmd.exe", "/d", "/c", str(ROOT / "run.bat"), "--help"]
                   if os.name == "nt" else ["bash", str(ROOT / "run.sh"), "--help"])
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True,
                                errors="replace", timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("sort_img", result.stdout)


if __name__ == "__main__":
    unittest.main()
