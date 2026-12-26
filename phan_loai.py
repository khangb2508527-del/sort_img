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
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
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


def path_exists(path):
    """Treat dangling symlinks as occupied paths, too."""
    return os.path.lexists(path)


def ensure_within(path, root):
    """Reject traversal and output paths redirected by symlinks."""
    path = Path(path)
    root = Path(root).resolve()
    try:
        rel = path.absolute().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Đường dẫn ngoài thư mục kết quả: {path}") from exc
    current = root
    for part in rel.parts:
        if part == "..":
            raise ValueError(f"Đường dẫn không hợp lệ: {path}")
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Không sử dụng đường dẫn liên kết: {current}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Đường dẫn ngoài thư mục kết quả: {path}")
    return path


def disjoint_dirs(first, second):
    first, second = Path(first).resolve(), Path(second).resolve()
    return not (first.is_relative_to(second) or second.is_relative_to(first))


def unique_dest(dest_dir, filename, sha, mode, reserved=None):
    """Choose an unused destination; never follow a symlink or replace a file."""
    dest_dir = Path(dest_dir)
    stem, suffix = os.path.splitext(filename)
    for i in range(1, 10000):
        target = dest_dir / (filename if i == 1 else f"{stem}_{i}{suffix}")
        if reserved is not None and target in reserved:
            if reserved[target] == sha:
                return target, True
            continue
        if not path_exists(target):
            return target, False
        if target.is_symlink() or not target.is_file():
            continue
        try:
            if sha256_file(target) == sha:
                return target, True
        except OSError:
            pass
    raise RuntimeError(f"quá nhiều file trùng tên trong {dest_dir}")


def copy_verified(src, dest, sha):
    """Stage and verify bytes; publish without overwriting an existing file."""
    fd, name = tempfile.mkstemp(prefix=".sort-", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        with src.open("rb") as source, tmp.open("wb") as staged:
            shutil.copyfileobj(source, staged)
            staged.flush()
            os.fsync(staged.fileno())
        if sha256_file(tmp) != sha:
            raise RuntimeError(f"Nội dung nguồn thay đổi trong lúc copy: {src}")
        # Preserve timestamps without making a temporary link read-only on Windows.
        stat = src.stat()
        os.utime(tmp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        try:
            os.link(tmp, dest)
        except FileExistsError:
            raise
        except OSError:
            # Filesystems without hardlinks still get exclusive creation.
            owned = False
            try:
                with dest.open("xb") as target, tmp.open("rb") as source:
                    owned = True
                    shutil.copyfileobj(source, target)
                    target.flush()
                    os.fsync(target.fileno())
                shutil.copystat(tmp, dest)
            except BaseException:
                if owned:
                    dest.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)


def place_file(src, dest_dir, mode, sha, dry_run, *, reserved=None, before_move=None):
    """Copy/move/link without overwriting; journal before removing the source."""
    src, dest_dir = Path(src), Path(dest_dir)
    if src.is_symlink():
        raise ValueError(f"Không di chuyển/copy liên kết nguồn: {src}")
    target, same = unique_dest(dest_dir, src.name, sha, mode, reserved)
    if same:
        return target, "skipped"
    if dry_run:
        if reserved is not None:
            reserved[target] = sha
        return target, "would_" + mode
    dest_dir.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(src, target)
        except FileExistsError:
            raise
        except OSError:
            pass
        else:
            try:
                if sha256_file(target) != sha:
                    raise RuntimeError(f"Nội dung nguồn đã thay đổi: {src}")
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            return target, "hardlinked"
    copy_verified(src, target, sha)
    if mode == "move":
        # A failed journal write must not remove the only source.
        try:
            if before_move is not None:
                before_move(target)
            if sha256_file(src) != sha:
                raise RuntimeError(f"Nội dung nguồn đã thay đổi: {src}")
            src.unlink()
        except BaseException:
            # If the journal was written, an undo will see that the dest is absent.
            if target.is_file() and sha256_file(target) == sha:
                target.unlink()
            raise
        return target, "moved"
    return target, "copied"


@contextmanager
def exclusive_output(out_dir, dry_run=False):
    if dry_run:
        yield
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / ".sort.lock"
    try:
        with lock.open("x", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except FileExistsError as exc:
        raise RuntimeError(f"Thư mục đang được sử dụng: {lock}") from exc
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def atomic_text(path, **kwargs):
    fd, name = tempfile.mkstemp(prefix=".report-", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", **kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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
    # Distinct gallery labels must not collide after Windows-safe normalization.
    by_dir = {}
    for name in set(names):
        key = fs.safe_name(name).casefold()
        if key in by_dir and by_dir[key] != name:
            raise RuntimeError(f"Tên người trùng thư mục: {by_dir[key]!r}, {name!r}")
        by_dir[key] = name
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
            "landmarks": np.asarray(lm).tolist(),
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
        f.flush()
        os.fsync(f.fileno())


def csv_text(value):
    """Prevent filenames or labels from becoming formulas in spreadsheet apps."""
    value = str(value) if value is not None else ""
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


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
    with atomic_text(json_path) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = out_dir / REPORT_CSV
    with atomic_text(csv_path, newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decision", "person", "candidate", "sim", "second",
                    "faces", "action", "dest", "error"])
        for r in rows:
            w.writerow([
                csv_text(r.get("file", "")),
                csv_text(r.get("decision", "")),
                csv_text(r.get("person")),
                csv_text(r.get("candidate")),
                f"{r.get('sim', 0.0):.4f}",
                f"{r.get('second', -1.0):.4f}",
                r.get("faces_count", 0),
                csv_text(r.get("action", "")),
                csv_text(r.get("dest", "")),
                csv_text(r.get("error", "")),
            ])
    return json_path, csv_path


def undo_last(out_dir, run_id=None, dry_run=False):
    out_dir = Path(out_dir).resolve()
    manifest = ensure_within(out_dir / MANIFEST, out_dir)
    if not manifest.is_file():
        print(f"[!] Không có manifest: {manifest}")
        return 1
    records = []
    with manifest.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record is not an object")
                records.append(row)
            except (ValueError, json.JSONDecodeError):
                # Do not act on an incomplete/untrusted journal.
                print(f"[!] Manifest lỗi tại dòng {line_number}; chưa hoàn tác")
                return 1
    def key(r):
        return (r.get("run_id"), r.get("src"), r.get("dest"))
    already = {key(r) for r in records if r.get("action") == "undone"}
    placed = [r for r in records if r.get("action") in ("copied", "moved", "hardlinked")
              and key(r) not in already]
    if run_id in (None, "last"):
        if not placed:
            print("[!] Không có lần chạy nào còn cần hoàn tác")
            return 1
        run_id = placed[-1].get("run_id")
    picked = [r for r in placed if r.get("run_id") == run_id]
    if not picked:
        print(f"[!] Không tìm thấy run_id cần hoàn tác: {run_id}")
        return 1

    undone = skipped = 0
    for r in reversed(picked):
        try:
            action = r["action"]
            src, dest = Path(r["src"]), Path(r["dest"])
            # Manifest data must not grant permission to remove arbitrary files.
            if not src.is_absolute() or not dest.is_absolute() or src == dest:
                raise ValueError("đường dẫn manifest không hợp lệ")
            ensure_within(dest, out_dir)
            sha = r.get("sha256")
            if not isinstance(sha, str) or len(sha) != 64:
                raise ValueError("thiếu checksum")
            if not path_exists(dest):
                # A prior undo may have finished before its journal append.
                if action == "moved" and (not src.is_file() or sha256_file(src) != sha):
                    raise ValueError("không thấy bản nguồn hoặc đích nguyên vẹn")
                if not dry_run:
                    append_manifest(out_dir, {"run_id": run_id, "action": "undone",
                                               "src": str(src), "dest": str(dest)})
                undone += 1
                continue
            if sha256_file(dest) != sha:
                raise ValueError("file đích đã bị sửa")
            if action == "moved":
                root = Path(r["input_root"]) if r.get("input_root") else None
                if root is not None:
                    ensure_within(src, root)
                if src.is_symlink() or any(p.is_symlink() for p in src.parents):
                    raise ValueError("đường dẫn nguồn là liên kết")
                if path_exists(src):
                    # A move may have stopped after its journal entry, before unlink.
                    if not src.is_file() or sha256_file(src) != sha:
                        raise ValueError("nguồn đã tồn tại với nội dung khác")
                elif not dry_run:
                    src.parent.mkdir(parents=True, exist_ok=True)
                    copy_verified(dest, src, sha)
            if dry_run:
                print(f"[dry] undo {action}: {dest}")
            else:
                dest.unlink()
                append_manifest(out_dir, {"run_id": run_id, "action": "undone",
                                           "src": str(src), "dest": str(dest)})
            undone += 1
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as e:
            print(f"[skip] {r.get('dest')}: {e}")
            skipped += 1
    print(f"[undo] run={run_id}: {undone} đã hoàn tác, {skipped} bỏ qua")
    return int(skipped > 0)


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
    args = ap.parse_args(argv)
    try:
        fs.validate_thresholds(args.thr, args.review_thr, args.margin)
        if not (0 <= args.score_th <= 1 and 0 <= args.nms_th <= 1 and
                np.isfinite(args.min_face_px) and args.min_face_px > 0):
            raise ValueError("Ngưỡng detect/NMS phải trong [0,1], kích thước mặt phải > 0")
    except ValueError as exc:
        ap.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    in_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    if not args.undo and not disjoint_dirs(in_dir, out_dir):
        print("[!] Thư mục đầu vào và kết quả không được trùng hoặc chứa nhau")
        return 1
    if not args.undo and not in_dir.is_dir():
        print(f"[!] Không tìm thấy thư mục đầu vào: {in_dir}")
        return 1
    if args.undo and not out_dir.is_dir():
        print(f"[!] Không tìm thấy thư mục kết quả: {out_dir}")
        return 1
    try:
        with exclusive_output(out_dir, args.dry_run):
            if args.undo:
                return undo_last(out_dir, args.undo, args.dry_run)
            return run_sort(args, in_dir, out_dir)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[!] {exc}")
        return 1


def run_sort(args, in_dir, out_dir):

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

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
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
        "would_copy": 0, "would_move": 0, "would_hardlink": 0,
    }
    rows = []
    seen_hashes = {}
    reserved = {}
    if not args.dry_run:
        for leaf in (MANIFEST, REPORT_JSON, REPORT_CSV):
            ensure_within(out_dir / leaf, out_dir)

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
                           dest=os.path.relpath(seen_hashes[sha], out_dir))
                stats["duplicates"] += 1
                stats["skipped"] += 1
                rows.append(row)
                print("DUPLICATE")
                continue

            try:
                img = fs.load_image(str(path))
                h, w = img.shape[:2]
                row["width"], row["height"] = w, h
                matches = detect_and_match(det, rec, img, embs, names, args)
            except Exception as exc:
                # Corrupt or undecodable input is itself a useful review artifact.
                img, matches = None, []
                row["error"] = str(exc)
            row["faces_count"] = len(matches)
            row["faces"] = matches
            if matches:
                row["sim"] = matches[0]["sim"]
                row["second"] = matches[0]["second"]

            if img is None:
                decision, person, candidate, subdir = "error", None, None, Path(DIR_ERRORS)
            else:
                decision, person, candidate, subdir = choose_outcome(matches, args.policy)
            row.update(decision=decision, person=person, candidate=candidate)

            def journal(dest, action):
                append_manifest(out_dir, {
                    "run_id": run_id, "ts": dt.datetime.now().isoformat(timespec="seconds"),
                    "mode": args.mode, "action": action,
                    "input_root": str(in_dir), "src": str(path.absolute()),
                    "dest": str(dest.absolute()), "sha256": sha,
                    "decision": decision, "person": person, "sim": row["sim"],
                })
            dest_dir = ensure_within(out_dir / subdir, out_dir)
            dest, action = place_file(path, dest_dir, args.mode, sha, args.dry_run,
                                      reserved=reserved, before_move=lambda target: journal(target, "moved"))
            if not args.dry_run and action != "moved":
                try:
                    journal(dest, action)
                except BaseException:
                    if action in ("copied", "hardlinked") and sha256_file(dest) == sha:
                        dest.unlink()
                    raise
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
                try:
                    crop_dir = ensure_within(out_dir / DIR_CROPS, out_dir)
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    from PIL import Image
                    for fi, m in enumerate(matches):
                        if "landmarks" not in m:
                            continue
                        face = fs.align_face(img, np.asarray(m["landmarks"]))
                        crop = crop_dir / f"{fs.safe_name(path.stem)}_{sha[:12]}_face{fi}.jpg"
                        if not path_exists(crop):
                            with crop.open("xb") as f:
                                Image.fromarray(face).save(f, format="JPEG", quality=92)
                except Exception as exc:
                    row["crop_error"] = str(exc)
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
        print(f"Copy/move/link dự kiến: {stats['would_copy']}/{stats['would_move']}/{stats['would_hardlink']}")
        print("\n[dry-run] Không ghi file nào.")
    else:
        print(f"\n[saved] JSON: {json_path}")
        print(f"[saved] CSV:  {csv_path}")
        print(f"[saved] Manifest: {out_dir / MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
