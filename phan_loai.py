#!/usr/bin/env python3
# phan_loai.py — Phân loại ảnh theo người và copy/move vào thư mục kết quả.
#
# Cách dùng:
#   python phan_loai.py                         # img_in/ -> ket_qua_phan_loai/ (copy)
#   python phan_loai.py -i input_dir -o output_dir
#   python phan_loai.py --dry-run               # xem trước, không ghi file
#   python phan_loai.py --mode move             # di chuyển ảnh gốc
#   python phan_loai.py --policy all            # ảnh nhiều mặt: chỉ gán khi tất cả cùng người
#   python phan_loai.py --undo                  # hoàn tác lần chạy gần nhất

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import face_system as fs  # noqa: E402

GALLERY_PATH = Path(fs.GALLERY_PATH)
GALLERY_META = Path(fs.GALLERY_META)
REPORT_JSON = "bao_cao.json"
REPORT_CSV = "bao_cao.csv"
MANIFEST = "manifest.jsonl"

DIR_UNKNOWN = "_unknown"
DIR_NO_FACE = "_no_face"
DIR_REVIEW = "_review"
DIR_MULTI = "_multi"
DIR_ERRORS = "_errors"
DIR_CROPS = "_crops"


# ---------------------------------------------------------------------------
# Tiện ích file
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_dest(dest_dir, filename, sha, mode):
    """Chọn đích không trùng. Trả (path, skip) — skip=True nếu file y hệt đã có."""
    target = dest_dir / filename
    if not target.exists():
        return target, False
    try:
        if sha256_file(target) == sha:
            return target, True
    except OSError:
        pass
    stem, suffix = os.path.splitext(filename)
    for i in range(2, 1000):
        target = dest_dir / f"{stem}_{i}{suffix}"
        if not target.exists():
            return target, False
        try:
            if sha256_file(target) == sha:
                return target, True
        except OSError:
            pass
    raise RuntimeError(f"quá nhiều file trùng tên trong {dest_dir}")


def place_file(src, dest_dir, mode, sha, dry_run):
    """Copy/move/hardlink; trả (dest, action). action = copied|moved|hardlinked|skipped."""
    target, same = unique_dest(dest_dir, src.name, sha, mode)
    if same:
        return target, "skipped"
    if dry_run:
        return target, "would_" + ("move" if mode == "move" else mode)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if mode == "move":
        shutil.move(str(src), str(target))
        return target, "moved"
    if mode == "hardlink":
        try:
            os.link(src, target)
            return target, "hardlinked"
        except OSError:
            shutil.copy2(src, target)
            return target, "copied"
    shutil.copy2(src, target)
    return target, "copied"


def remove_empty_dirs(root):
    root = Path(root)
    if not root.is_dir():
        return
    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Gallery / phân loại
# ---------------------------------------------------------------------------

def load_gallery_for_sort():
    if not GALLERY_PATH.exists():
        raise RuntimeError(
            f"Chưa có thư viện khuôn mặt: {GALLERY_PATH}\n"
            f"Chạy: python face_system.py enroll people"
        )
    embs, names, _sources, _scores, _boxes, meta = fs.load_gallery()
    return embs, names, meta


def detect_and_match(det, rec, img, embs, names, args):
    faces = det.detect(
        img,
        score_th=args.score_th,
        nms_th=args.nms_th,
        min_face_px=args.min_face_px,
    )
    faces.sort(key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]), reverse=True)
    matches = []
    for box, lm, score in faces:
        try:
            emb = rec.embed(img, lm)
            m = fs.match_embedding(
                emb, embs, names,
                match_thr=args.thr,
                review_thr=args.review_thr,
                margin=args.margin,
            )
        except Exception as e:
            matches.append({
                "box": [float(v) for v in box],
                "score": float(score),
                "status": "error",
                "name": None,
                "candidate": None,
                "sim": -1.0,
                "second": -1.0,
                "per_name": {},
                "error": str(e),
            })
            continue
        matches.append({
            "box": [float(v) for v in box],
            "score": float(score),
            "status": m["status"],
            "name": m["name"],
            "candidate": m["candidate"],
            "sim": m["sim"],
            "second": m["second"],
            "per_name": {k: round(v, 4) for k, v in m["per_name"].items()},
        })
    return matches


def choose_outcome(matches, policy):
    """Trả (decision, person, candidate, target_subdir)."""
    if not matches:
        return "no_face", None, None, Path(DIR_NO_FACE)
    if len(matches) > 1 and policy == "skip":
        return "multi", None, None, Path(DIR_MULTI)

    def subdir_for(m):
        if m["status"] == "match":
            return "match", m["name"], Path(fs.safe_name(m["name"]))
        if m["status"] == "review" and m["candidate"]:
            return "review", None, Path(DIR_REVIEW) / fs.safe_name(m["candidate"])
        if m["status"] == "error":
            return "error", None, Path(DIR_ERRORS)
        return "unknown", None, Path(DIR_UNKNOWN)

    if len(matches) == 1 or policy == "largest":
        decision, person, sub = subdir_for(matches[0])
        candidate = matches[0]["candidate"]
        return decision, person, candidate, sub

    # policy == "all": chỉ gán vào thư mục người khi mọi mặt đều match cùng người.
    decisions = [subdir_for(m) for m in matches]
    names = {d[1] for d in decisions if d[0] == "match"}
    if all(d[0] == "match" for d in decisions) and len(names) == 1:
        return "match", next(iter(names)), None, Path(fs.safe_name(next(iter(names))))
    return "multi", None, None, Path(DIR_MULTI)


# ---------------------------------------------------------------------------
# Manifest / báo cáo
# ---------------------------------------------------------------------------

def append_manifest(out_dir, record):
    with open(out_dir / MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_reports(out_dir, run_id, stats, rows, dry_run):
    if dry_run:
        return None, None
    payload = {
        "run_id": run_id,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "stats": stats,
        "results": rows,
    }
    json_path = out_dir / REPORT_JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = out_dir / REPORT_CSV
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decision", "person", "candidate", "sim", "second",
                    "faces", "action", "dest", "error"])
        for r in rows:
            w.writerow([
                r.get("file", ""),
                r.get("decision", ""),
                r.get("person") or "",
                r.get("candidate") or "",
                f"{r.get('sim', 0.0):.4f}",
                f"{r.get('second', -1.0):.4f}",
                r.get("faces_count", 0),
                r.get("action", ""),
                r.get("dest", ""),
                r.get("error", ""),
            ])
    return json_path, csv_path


def undo_last(out_dir, run_id=None, dry_run=False):
    manifest = out_dir / MANIFEST
    if not manifest.exists():
        print(f"[!] Không có manifest: {manifest}")
        return 1
    records = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not records:
        print("[!] Manifest rỗng")
        return 1
    if run_id in (None, "last"):
        placed_actions = ("copied", "moved", "hardlinked")
        placed = [r for r in records if r.get("action") in placed_actions]
        if not placed:
            print("[!] Không có lần chạy nào đã copy/move file")
            return 1
        run_id = placed[-1].get("run_id")
    picked = [r for r in records if r.get("run_id") == run_id]
    if not picked:
        print(f"[!] Không tìm thấy run_id: {run_id}")
        return 1

    undone = skipped = 0
    for r in reversed(picked):
        action = r.get("action")
        if action not in ("copied", "moved", "hardlinked"):
            continue
        src = Path(r["src"])
        dest = Path(r["dest"])
        if not dest.exists():
            skipped += 1
            continue
        try:
            if action == "moved":
                if src.exists():
                    print(f"[skip] nguồn đã tồn tại: {src}")
                    skipped += 1
                    continue
                if dry_run:
                    print(f"[dry] move back {dest} -> {src}")
                else:
                    src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dest), str(src))
                undone += 1
            else:
                if r.get("sha256") and sha256_file(dest) != r["sha256"]:
                    print(f"[skip] file đã bị sửa: {dest}")
                    skipped += 1
                    continue
                if dry_run:
                    print(f"[dry] xóa {dest}")
                else:
                    dest.unlink()
                undone += 1
        except OSError as e:
            print(f"[warn] không hoàn tác được {dest}: {e}")
            skipped += 1
    if not dry_run:
        remove_empty_dirs(out_dir)
    print(f"[undo] run={run_id}: {undone} đã hoàn tác, {skipped} bỏ qua")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Phân loại ảnh theo thư viện khuôn mặt và copy/move vào thư mục."
    )
    ap.add_argument("-i", "--input", default=str(BASE / "img_in"), help="thư mục ảnh đầu vào")
    ap.add_argument("-o", "--output", default=str(BASE / "ket_qua_phan_loai"), help="thư mục kết quả")
    ap.add_argument("--mode", choices=("copy", "move", "hardlink"), default="copy",
                    help="cách đưa file vào thư mục kết quả (mặc định: copy)")
    ap.add_argument("--policy", choices=("largest", "all", "skip"), default="largest",
                    help="xử lý ảnh nhiều mặt: largest (mặc định), all, skip")
    ap.add_argument("--dry-run", action="store_true", help="xem trước, không ghi/xóa file")
    ap.add_argument("--undo", nargs="?", const="last", default=None,
                    help="hoàn tác lần chạy gần nhất (hoặc run_id cụ thể)")
    ap.add_argument("--save-crops", action="store_true", help="lưu mặt đã align để kiểm tra")
    ap.add_argument("--thr", type=float, default=fs.MATCH_THR, help="ngưỡng cosine để gán tên")
    ap.add_argument("--review-thr", type=float, default=fs.REVIEW_THR,
                    help="ngưỡng cosine để đưa vào _review")
    ap.add_argument("--margin", type=float, default=fs.MARGIN_THR,
                    help="chênh lệch tối thiểu giữa người 1 và người 2")
    ap.add_argument("--min-face-px", type=float, default=fs.MIN_FACE_PX,
                    help="cạnh nhỏ nhất của mặt (pixel ảnh gốc)")
    ap.add_argument("--score-th", type=float, default=fs.SCORE_TH, help="ngưỡng phát hiện YuNet")
    ap.add_argument("--nms-th", type=float, default=fs.NMS_TH, help="ngưỡng NMS")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    in_dir = Path(args.input)
    out_dir = Path(args.output)

    if args.undo:
        return undo_last(out_dir, args.undo, args.dry_run)

    if not in_dir.is_dir():
        print(f"[!] Không tìm thấy thư mục đầu vào: {in_dir}")
        return 1

    try:
        embs, names, meta = load_gallery_for_sort()
    except Exception as e:
        print(f"[!] {e}")
        return 1

    det = fs.YuNet()
    rec = fs.SFace()
    files = [Path(p) for p in fs.list_images(str(in_dir))]
    if not files:
        print("[!] Không có ảnh nào trong thư mục đầu vào")
        return 1

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Input:  {in_dir}")
    print(f"[info] Output: {out_dir}  (mode={args.mode}, policy={args.policy})")
    print(f"[info] Gallery: {len(names)} embedding / {len(set(names))} người")
    print(f"[info] Ngưỡng: match>={args.thr:.2f}, review>={args.review_thr:.2f}, "
          f"margin>={args.margin:.2f}, score>={args.score_th:.2f}")

    stats = {
        "total": len(files), "processed": 0, "duplicates": 0,
        "match": 0, "review": 0, "unknown": 0, "no_face": 0, "multi": 0,
        "errors": 0, "copied": 0, "moved": 0, "hardlinked": 0, "skipped": 0,
    }
    rows = []
    seen_hashes = {}

    for idx, path in enumerate(files, 1):
        rel = os.path.relpath(path, in_dir)
        print(f"[{idx}/{len(files)}] {rel}", end=" ... ", flush=True)
        row = {
            "file": rel, "sha256": None, "width": None, "height": None,
            "faces_count": 0, "decision": "error", "person": None,
            "candidate": None, "sim": -1.0, "second": -1.0, "action": "",
            "dest": "", "faces": [], "error": "",
        }
        try:
            sha = sha256_file(path)
            row["sha256"] = sha
            if sha in seen_hashes:
                row.update(decision="duplicate", action="skipped_duplicate",
                           dest=str(seen_hashes[sha]))
                stats["duplicates"] += 1
                stats["skipped"] += 1
                rows.append(row)
                print("DUPLICATE")
                continue

            img = fs.load_image(str(path))
            h, w = img.shape[:2]
            row["width"], row["height"] = w, h
            matches = detect_and_match(det, rec, img, embs, names, args)
            row["faces_count"] = len(matches)
            row["faces"] = matches
            if matches:
                row["sim"] = matches[0]["sim"]
                row["second"] = matches[0]["second"]

            decision, person, candidate, subdir = choose_outcome(matches, args.policy)
            row.update(decision=decision, person=person, candidate=candidate)

            dest, action = place_file(path, out_dir / subdir, args.mode, sha, args.dry_run)
            row["dest"] = os.path.relpath(dest, out_dir)
            row["action"] = action

            if decision == "no_face":
                stats["no_face"] += 1
            elif decision == "multi":
                stats["multi"] += 1
            elif decision == "review":
                stats["review"] += 1
            elif decision == "unknown":
                stats["unknown"] += 1
            elif decision == "match":
                stats["match"] += 1
            elif decision == "error":
                stats["errors"] += 1
            if action in stats:
                stats[action] += 1

            if args.save_crops and not args.dry_run and matches:
                crop_dir = out_dir / DIR_CROPS
                crop_dir.mkdir(parents=True, exist_ok=True)
                for fi, m in enumerate(matches):
                    box = m["box"]
                    lm_img = None
                    # lấy lại landmark từ detect để align chính xác
                    for b, lm, _s in det.detect(img, score_th=args.score_th,
                                                nms_th=args.nms_th,
                                                min_face_px=args.min_face_px):
                        if np.allclose(b, box, atol=1.0):
                            lm_img = lm
                            break
                    if lm_img is None:
                        continue
                    face = fs.align_face(img, lm_img)
                    from PIL import Image
                    Image.fromarray(face).save(
                        crop_dir / f"{path.stem}_face{fi}_{decision}.jpg", quality=92
                    )

            if not args.dry_run:
                append_manifest(out_dir, {
                    "run_id": run_id,
                    "ts": dt.datetime.now().isoformat(timespec="seconds"),
                    "mode": args.mode,
                    "action": action,
                    "src": str(path.resolve()),
                    "dest": str(dest.resolve()),
                    "sha256": sha,
                    "decision": decision,
                    "person": person,
                    "sim": row["sim"],
                })
            seen_hashes[sha] = dest
            stats["processed"] += 1
            rows.append(row)

            extra = f" [{person or candidate}]" if (person or candidate) else ""
            print(f"{decision.upper()}{extra} sim={row['sim']:.3f} "
                  f"faces={len(matches)} -> {row['dest']} ({action})")
        except Exception as e:
            row.update(decision="error", error=str(e))
            stats["errors"] += 1
            rows.append(row)
            print(f"ERROR: {e}")
            if not args.dry_run:
                try:
                    append_manifest(out_dir, {
                        "run_id": run_id,
                        "ts": dt.datetime.now().isoformat(timespec="seconds"),
                        "mode": args.mode,
                        "action": "error",
                        "src": str(path.resolve()),
                        "dest": "",
                        "sha256": row.get("sha256"),
                        "decision": "error",
                        "person": None,
                        "sim": -1.0,
                    })
                except OSError:
                    pass

    json_path, csv_path = write_reports(out_dir, run_id, stats, rows, args.dry_run)

    print("\n=== THỐNG KÊ ===")
    print(f"Tổng ảnh:            {stats['total']}")
    print(f"Đã xử lý:            {stats['processed']}")
    print(f"Trùng lặp (bỏ qua):  {stats['duplicates']}")
    print(f"Match:               {stats['match']}")
    print(f"Review:              {stats['review']}")
    print(f"Unknown:             {stats['unknown']}")
    print(f"Không có mặt:        {stats['no_face']}")
    print(f"Nhiều mặt (multi):   {stats['multi']}")
    print(f"Lỗi:                 {stats['errors']}")
    print(f"Đã copy/move/link:   {stats['copied']}/{stats['moved']}/{stats['hardlinked']}")
    print(f"Bỏ qua (đã có):      {stats['skipped']}")
    if args.dry_run:
        print("\n[dry-run] Không ghi file nào.")
    else:
        print(f"\n[saved] JSON: {json_path}")
        print(f"[saved] CSV:  {csv_path}")
        print(f"[saved] Manifest: {out_dir / MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
