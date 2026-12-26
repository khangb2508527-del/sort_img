#!/usr/bin/env python3
# danh_gia.py — Đo cosine trên các ảnh ghép đôi (pairs/) và gợi ý ngưỡng.
#
# Ảnh pairs/p1.jpg ... là ảnh ghép 2 người cạnh nhau. Script tách đôi,
# phát hiện mặt lớn nhất ở mỗi nửa, trích embedding rồi tính cosine.
#
# Nhãn nằm trong pairs/nhan.json:
#   {"p1.jpg": "same", "p5.jpg": "different"}
#
# Chạy:
#   python danh_gia.py
#   python danh_gia.py --labels pairs/nhan.json

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import face_system as fs  # noqa: E402


def best_embedding(det, rec, img):
    faces = det.detect(img)
    if not faces:
        return None
    box, lm, score = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    return rec.embed(img, lm), box, score


def evaluate(pairs_dir, labels):
    det = fs.YuNet()
    rec = fs.SFace()
    rows = []
    for f in sorted(os.listdir(pairs_dir)):
        if not f.lower().endswith(fs.EXTS):
            continue
        label = labels.get(f)
        try:
            img = fs.load_image(os.path.join(pairs_dir, f))
            mid = img.shape[1] // 2
            left = best_embedding(det, rec, img[:, :mid])
            right = best_embedding(det, rec, img[:, mid:])
        except Exception as exc:
            rows.append({"file": f, "label": label, "sim": None, "error": str(exc)})
            continue
        if left is None or right is None:
            rows.append({"file": f, "label": label, "sim": None, "error": "no_face"})
            continue
        sim = float(left[0] @ right[0])
        rows.append({"file": f, "label": label, "sim": sim})
    return rows


def best_threshold(rows):
    valid = [r for r in rows if r["sim"] is not None and r["label"] in ("same", "different")]
    pos = [r for r in valid if r["label"] == "same"]
    neg = [r for r in valid if r["label"] == "different"]
    if not pos or not neg:
        return None
    sims = sorted({r["sim"] for r in valid})
    candidates = [-1.0] + [(a + b) / 2 for a, b in zip(sims, sims[1:])] + [1.0]
    best = None
    for thr in candidates:
        tpr = np.mean([r["sim"] >= thr for r in pos])
        tnr = np.mean([r["sim"] < thr for r in neg])
        bal = float((tpr + tnr) / 2.0)
        if best is None or bal > best[1] + 1e-12:
            best = (thr, bal)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đánh giá cosine trên ảnh ghép đôi.")
    ap.add_argument("--pairs", default=str(BASE / "pairs"))
    ap.add_argument("--labels", default=str(BASE / "pairs" / "nhan.json"))
    args = ap.parse_args(argv)

    labels = {}
    lp = Path(args.labels)
    if lp.exists():
        labels = json.loads(lp.read_text(encoding="utf-8"))
    else:
        print(f"[warn] Không có nhãn: {lp} — chỉ in cosine, không tính accuracy")

    pairs_dir = Path(args.pairs)
    if not pairs_dir.is_dir():
        print(f"[!] Không tìm thấy thư mục: {pairs_dir}")
        return 1

    rows = evaluate(pairs_dir, labels)
    print(f"Ngưỡng 1:1 hiện tại: match={fs.PAIR_MATCH_THR:.2f}, review={fs.PAIR_REVIEW_THR:.2f}")
    print(f"{'file':10s} {'nhãn':10s} {'cosine':>8s}  {'dự đoán @match':>14s}")
    for r in rows:
        if r["sim"] is None:
            print(f"{r['file']:10s} {str(r['label']):10s} {r.get('error', 'no_face')}")
            continue
        pred = "same" if r["sim"] >= fs.PAIR_MATCH_THR else "different"
        ok = "" if r["label"] not in ("same", "different") else (
            " OK" if (pred == r["label"]) else " SAI"
        )
        print(f"{r['file']:10s} {str(r['label']):10s} {r['sim']:8.3f}  {pred:>14s}{ok}")

    best = best_threshold(rows)
    if best:
        print(f"\nNgưỡng tốt nhất trên bộ nhỏ này: {best[0]:.3f} "
              f"(balanced accuracy {best[1]*100:.0f}%)")
        same_sims = [r["sim"] for r in rows if r["label"] == "same" and r["sim"] is not None]
        diff_sims = [r["sim"] for r in rows if r["label"] == "different" and r["sim"] is not None]
        if same_sims and diff_sims and min(same_sims) < max(diff_sims):
            print("[note] Có cặp 'same' thấp hơn cặp 'different' — cosine đơn thuần")
            print("       không tách hoàn toàn được; cần margin và _review trong 1:N.")
        print("Lưu ý: bộ pairs quá nhỏ và có ảnh stylized; không nên chỉnh ngưỡng")
        print("theo vài ảnh này.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
