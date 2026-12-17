#!/usr/bin/env python3
# gom_cum.py — Gom các ảnh chưa biết thành từng cụm người (dựa trên SFace).
#
# Cách dùng:
#   python gom_cum.py                              # gom ket_qua_phan_loai/_unknown
#   python gom_cum.py -i thu_muc_anh -o cum_nguoi
#   python gom_cum.py --thr 0.50 --overwrite
#   python gom_cum.py promote --cluster cum_nguoi/cluster_001 --name "Tên người"
#
# Kết quả:
#   cum_nguoi/cluster_001/*.jpg
#   cum_nguoi/cum.json, cum.csv, contact_sheet.html
#
# Lưu ý: đây chỉ là gợi ý. Cụm có thể sai với ảnh mờ/nghiêng/khác phong cách;
# hãy mở contact_sheet.html để kiểm tra trước khi promote.

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import face_system as fs  # noqa: E402

DEFAULT_INPUT = BASE / "ket_qua_phan_loai" / "_unknown"
DEFAULT_OUTPUT = BASE / "cum_nguoi"


def copy_unique(src, dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / src.name
    if not target.exists():
        shutil.copy2(src, target)
        return target, False
    stem, suffix = os.path.splitext(src.name)
    for i in range(2, 1000):
        target = dest_dir / f"{stem}_{i}{suffix}"
        if not target.exists():
            shutil.copy2(src, target)
            return target, False
    raise RuntimeError(f"quá nhiều file trùng tên trong {dest_dir}")


def build_records(det, rec, files, min_face_px):
    records = []
    skipped = []
    for path in files:
        try:
            img = fs.load_image(str(path))
            faces = det.detect(img, min_face_px=min_face_px)
            if not faces:
                skipped.append({"file": str(path), "reason": "no_face"})
                continue
            box, lm, score = max(
                faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])
            )
            emb = rec.embed(img, lm)
            records.append({
                "path": Path(path),
                "emb": emb,
                "det_score": float(score),
                "box": [float(v) for v in box],
                "face_px": float(min(box[2] - box[0], box[3] - box[1])),
            })
        except Exception as e:
            skipped.append({"file": str(path), "reason": f"error: {e}"})
    return records, skipped


def cluster_records(records, threshold):
    """Greedy centroid clustering; ưu tiên ảnh mặt lớn/rõ trước."""
    clusters = []
    for r in sorted(records, key=lambda x: (x["face_px"], x["det_score"]), reverse=True):
        best_i, best_s = None, -1.0
        for i, c in enumerate(clusters):
            centroid = c["sum"] / max(c["n"], 1)
            norm = np.linalg.norm(centroid)
            if norm <= 1e-12:
                continue
            s = float(centroid @ r["emb"] / norm)
            if s > best_s:
                best_i, best_s = i, s
        if best_i is not None and best_s >= threshold:
            c = clusters[best_i]
            c["sum"] += r["emb"]
            c["n"] += 1
            c["members"].append((r, best_s))
        else:
            clusters.append({"sum": r["emb"].copy(), "n": 1, "members": [(r, 1.0)]})
    clusters.sort(key=lambda c: c["n"], reverse=True)
    return clusters


def contact_sheet(output_dir, clusters):
    rows = []
    for ci, c in enumerate(clusters, 1):
        cards = []
        for r, s in c["members"]:
            rel = r.get("_dest_rel") or os.path.relpath(r["path"], output_dir)
            rel = rel.replace("\\", "/")
            cards.append(
                f'<figure><img src="{html.escape(rel)}" loading="lazy">'
                f'<figcaption>{html.escape(r["path"].name)}<br>'
                f'sim={s:.3f} det={r["det_score"]:.2f}</figcaption></figure>'
            )
        rows.append(
            f'<section><h2>cluster_{ci:03d} ({c["n"]} ảnh)</h2>'
            f'<div class="grid">{"".join(cards)}</div></section>'
        )
    doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>Contact sheet - cụm người</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px;background:#111;color:#eee}}
h1{{margin:0 0 8px}} h2{{margin:28px 0 10px;color:#9fd}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}}
figure{{margin:0;background:#222;border-radius:8px;overflow:hidden}}
figure img{{width:100%;height:150px;object-fit:cover;display:block}}
figcaption{{font-size:11px;padding:6px;color:#bbb;word-break:break-all}}
</style></head><body>
<h1>Contact sheet - cụm người</h1>
<p>Tạo lúc {dt.datetime.now().isoformat(timespec="seconds")}. Ảnh trong mỗi cụm chỉ là gợi ý.</p>
{"".join(rows)}
</body></html>"""
    path = output_dir / "contact_sheet.html"
    path.write_text(doc, encoding="utf-8")
    return path


def cmd_cluster(args):
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    if not in_dir.is_dir():
        print(f"[!] Không tìm thấy thư mục đầu vào: {in_dir}")
        return 1

    files = [Path(p) for p in fs.list_images(str(in_dir))]
    if not files:
        print(f"[!] Không có ảnh nào trong {in_dir}")
        return 1

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            print(f"[!] Thư mục kết quả đã tồn tại: {out_dir}")
            print("    Dùng --overwrite để ghi đè các cụm cũ, hoặc chọn -o khác.")
            return 1
        for p in out_dir.iterdir():
            if p.is_dir() and p.name.startswith("cluster_"):
                shutil.rmtree(p)
        for name in ("cum.json", "cum.csv", "contact_sheet.html"):
            f = out_dir / name
            if f.exists():
                f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    det = fs.YuNet()
    rec = fs.SFace()
    print(f"[info] Đang trích embedding {len(files)} ảnh ...")
    records, skipped = build_records(det, rec, files, args.min_face_px)
    if not records:
        print("[!] Không có khuôn mặt nào dùng được")
        return 1

    clusters = cluster_records(records, args.thr)
    print(f"[info] {len(records)} mặt -> {len(clusters)} cụm (thr={args.thr:.2f})")

    report = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "input": str(in_dir),
        "threshold": args.thr,
        "total_images": len(files),
        "embedded": len(records),
        "skipped": skipped,
        "clusters": [],
    }
    for ci, c in enumerate(clusters, 1):
        cname = f"cluster_{ci:03d}"
        cdir = out_dir / cname
        members = []
        sims = [s for _, s in c["members"]]
        for r, s in sorted(c["members"], key=lambda x: x[0]["path"].name):
            dest, _ = copy_unique(r["path"], cdir)
            r["_dest_rel"] = os.path.relpath(dest, out_dir)
            members.append({
                "file": r["path"].name,
                "source": str(r["path"]),
                "dest": os.path.relpath(dest, out_dir),
                "det_score": round(r["det_score"], 4),
                "sim_to_centroid": round(float(s), 4),
                "box": [round(v, 1) for v in r["box"]],
            })
        report["clusters"].append({
            "name": cname,
            "count": c["n"],
            "sim_min": round(float(min(sims)), 4),
            "sim_mean": round(float(np.mean(sims)), 4),
            "members": members,
        })

    with open(out_dir / "cum.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(out_dir / "cum.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "file", "det_score", "sim_to_centroid", "source"])
        for c in report["clusters"]:
            for m in c["members"]:
                w.writerow([c["name"], m["file"], f"{m['det_score']:.4f}",
                            f"{m['sim_to_centroid']:.4f}", m["source"]])
    sheet = contact_sheet(out_dir, clusters)

    print("\n=== CỤM ===")
    for c in report["clusters"]:
        print(f"  {c['name']}: {c['count']} ảnh, sim {c['sim_min']:.2f}-{c['sim_mean']:.2f}")
    if skipped:
        print(f"  Bỏ qua: {len(skipped)} ảnh (không mặt/lỗi)")
    print(f"\n[saved] {out_dir / 'cum.json'}")
    print(f"[saved] {out_dir / 'cum.csv'}")
    print(f"[saved] {sheet}")
    print("\nKiểm tra contact_sheet.html, sau đó có thể thêm một cụm vào people:")
    if report["clusters"]:
        print(f'  python gom_cum.py promote --cluster "{out_dir / report["clusters"][0]["name"]}" --name "Tên người"')
    return 0


def cmd_promote(args):
    src = Path(args.cluster)
    if not src.is_dir():
        print(f"[!] Không tìm thấy cụm: {src}")
        return 1
    name = fs.safe_name(args.name)
    if not name or name == "unknown":
        print("[!] Tên người không hợp lệ")
        return 1
    people = Path(args.people)
    dest_dir = people / name
    dest_dir.mkdir(parents=True, exist_ok=True)

    images = [Path(p) for p in fs.list_images(str(src))]
    if not images:
        print(f"[!] Cụm không có ảnh: {src}")
        return 1
    copied = 0
    for p in images:
        _dest, _ = copy_unique(p, dest_dir)
        copied += 1
    print(f"[ok] Đã thêm {copied} ảnh vào {dest_dir}")
    print("[next] Cập nhật gallery:")
    print(f"  python face_system.py enroll \"{people}\" --append")
    return 0


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if not argv or argv[0] not in ("cluster", "promote"):
        argv = ["cluster"] + argv

    ap = argparse.ArgumentParser(description="Gom ảnh chưa biết thành cụm người.")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("cluster", help="gom cụm (mặc định)")
    p.add_argument("-i", "--input", default=str(DEFAULT_INPUT), help="thư mục ảnh cần gom")
    p.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT), help="thư mục kết quả")
    p.add_argument("--thr", type=float, default=0.50, help="ngưỡng cosine để cùng cụm")
    p.add_argument("--min-face-px", type=float, default=fs.MIN_FACE_PX)
    p.add_argument("--overwrite", action="store_true", help="xóa các cụm cũ trong thư mục kết quả")
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("promote", help="copy một cụm vào people/<tên>")
    p.add_argument("--cluster", required=True, help="thư mục cụm, ví dụ cum_nguoi/cluster_001")
    p.add_argument("--name", required=True, help="tên người")
    p.add_argument("--people", default=str(BASE / "people"))
    p.set_defaults(func=cmd_promote)

    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        args = ap.parse_args(["cluster"] + (argv or []))
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("\n[!] Đã dừng")
        return 130
    except Exception as e:
        print(f"[!] {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
