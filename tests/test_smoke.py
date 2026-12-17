#!/usr/bin/env python3
# Test smoke cho sort_img: các hàm lõi + phát hiện trên ảnh mẫu.
# Chạy: python -m unittest discover -s tests -v

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import face_system as fs  # noqa: E402
import phan_loai as pl  # noqa: E402
import gom_cum as gc  # noqa: E402


class TestCore(unittest.TestCase):
    def test_nms(self):
        boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]]
        scores = [0.9, 0.8, 0.7]
        keep = fs.nms(boxes, scores, 0.3)
        self.assertEqual(keep, [0, 2])

    def test_align_shape_and_dtype(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        face = fs.align_face(img, fs._DST_5.copy())
        self.assertEqual(face.shape, (112, 112, 3))
        self.assertEqual(face.dtype, np.uint8)

    def test_safe_name(self):
        self.assertEqual(fs.safe_name('a/b:c*?'), 'a_b_c__')
        self.assertEqual(fs.safe_name('  ..  '), 'unknown')
        self.assertEqual(fs.safe_name('Nguyễn Văn A'), 'Nguyễn Văn A')

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'a.txt'
            p.write_bytes(b'hello')
            self.assertEqual(
                pl.sha256_file(p),
                '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824',
            )

    def test_unique_dest_dedupes_same_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a = d / 'a.jpg'
            a.write_bytes(b'abc')
            sha = pl.sha256_file(a)
            (d / 'out').mkdir()
            target, same = pl.unique_dest(d / 'out', 'a.jpg', sha, 'copy')
            self.assertFalse(same)
            target.write_bytes(b'abc')
            target2, same2 = pl.unique_dest(d / 'out', 'a.jpg', sha, 'copy')
            self.assertTrue(same2)
            self.assertEqual(target, target2)

    def test_unique_dest_suffix_for_different_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'out').mkdir()
            (d / 'out' / 'a.jpg').write_bytes(b'old')
            target, same = pl.unique_dest(d / 'out', 'a.jpg', 'deadbeef', 'copy')
            self.assertFalse(same)
            self.assertEqual(target.name, 'a_2.jpg')

    def test_cluster_singletons(self):
        rng = np.random.default_rng(0)
        records = []
        for i in range(5):
            v = rng.normal(size=128)
            v /= np.linalg.norm(v)
            records.append({
                'path': Path(f'img{i}.jpg'),
                'emb': v,
                'det_score': 0.9,
                'box': [0, 0, 10, 10],
                'face_px': 10,
            })
        clusters = gc.cluster_records(records, 0.99)
        self.assertEqual(len(clusters), 5)

    def test_cluster_merges_similar(self):
        v = np.ones(128) / np.sqrt(128)
        records = [
            {'path': Path(f'img{i}.jpg'), 'emb': v.copy(), 'det_score': 0.9,
             'box': [0, 0, 10, 10], 'face_px': 10}
            for i in range(3)
        ]
        clusters = gc.cluster_records(records, 0.8)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]['n'], 3)


@unittest.skipUnless(
    (BASE / 'models' / 'yunet_test.onnx').exists()
    or (BASE / 'models' / 'yunet_n_320_320.onnx').exists(),
    'thiếu model YuNet',
)
class TestDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.det = fs.YuNet()

    def _count(self, rel):
        p = BASE / rel
        if not p.exists():
            self.skipTest(f'thiếu ảnh {rel}')
        img = fs.load_image(str(p))
        return len(self.det.detect(img))

    def test_no_face(self):
        self.assertEqual(
            self._count('img_in/Helmeted Rider by the Parked Motorbike.png'), 0
        )

    def test_single_face(self):
        self.assertEqual(self._count('img_in/Screenshot 2026-09-12 213630.png'), 1)

    def test_multi_face(self):
        self.assertEqual(self._count('img_in/Screenshot 2026-11-14 112522.png'), 2)


@unittest.skipUnless((BASE / 'models' / 'gallery.npz').exists(), 'chưa enroll gallery')
class TestGallery(unittest.TestCase):
    def test_gallery_normalized(self):
        embs, names, *_ = fs.load_gallery()
        self.assertGreater(len(names), 0)
        self.assertEqual(embs.shape[0], len(names))
        norms = np.linalg.norm(embs, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))


if __name__ == '__main__':
    unittest.main(verbosity=2)
