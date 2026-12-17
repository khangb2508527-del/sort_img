#!/usr/bin/env python3
# face_system.py — Lõi nhận diện khuôn mặt (numpy + onnxruntime)
#
# Model:
#   - YuNet 2023mar: phát hiện khuôn mặt + 5 landmark
#   - SFace 2021dec: trích embedding, so sánh cosine
#
# Cách dùng:
#   python face_system.py download
#   python face_system.py enroll <thu_muc_nguoi>
#   python face_system.py gallery
#   python face_system.py recognize <anh> [--out debug.jpg]
#   python face_system.py verify <anh_a> <anh_b>

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import urllib.request

import numpy as np
import onnxruntime as ort

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False


def _enable_utf8_console():
    """Tránh lỗi UnicodeEncodeError khi console Windows dùng code page cũ."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_enable_utf8_console()


BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

GALLERY_PATH = os.path.join(MODEL_DIR, "gallery.npz")
GALLERY_META = os.path.join(MODEL_DIR, "gallery_meta.json")
BACKUP_DIR = os.path.join(MODEL_DIR, "backup")

# Thứ tự ưu tiên model. File "yunet_test.onnx" trong máy là bản official
# 2023mar (SHA256 8f2383...), giữ lại để không phải tải lại.
DET_CANDIDATES = ("yunet_2023mar.onnx", "yunet_test.onnx", "yunet_n_320_320.onnx")
REC_CANDIDATES = ("sface_2021dec.onnx", "sface.onnx")

DET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
)
REC_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
)
DET_MIN_SIZE = 150_000
REC_MIN_SIZE = 20_000_000
DET_EXPECTED_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

REC_SIZE = (112, 112)       # w, h của SFace
SCORE_TH = 0.60             # ngưỡng score = sqrt(cls * obj)
NMS_TH = 0.35
MIN_FACE_PX = 24            # cạnh nhỏ nhất của mặt (pixel ảnh gốc)
MIN_FACE_RATIO = 0.0004     # diện tích mặt / diện tích ảnh
MAX_FACE_RATIO = 0.98       # loại box gần như phủ toàn ảnh

# Ngưỡng cosine hiệu chỉnh trên chính dữ liệu này.
# - 1:N (sort) cần thận trọng: khác người có thể lên tới ~0.7 nếu gallery
#   có nhiều ảnh cùng phong cách, nên match phải cao + margin.
# - 1:1 (verify) dùng ngưỡng thấp hơn vì chỉ so hai mặt.
MATCH_THR = 0.62            # cosine để gán tên khi sort/recognize
REVIEW_THR = 0.40           # cosine để đưa vào _review
MARGIN_THR = 0.05           # chênh lệch tối thiểu giữa người 1 và người 2
PAIR_MATCH_THR = 0.52       # cosine để kết luận cùng người khi verify
PAIR_REVIEW_THR = 0.36      # cosine để kết luận cần xem lại khi verify

# Giữ tên cũ để code/CLI cũ không bị vỡ.
COSINE_THR = 0.363
UNKNOWN_THR = REVIEW_THR
MIN_FACE = MIN_FACE_PX
MAX_FACE = MAX_FACE_RATIO

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------

def providers():
    p = ort.get_available_providers()
    if "CUDAExecutionProvider" in p:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _session_options():
    so = ort.SessionOptions()
    # 3 = error: giảm warning "initializer appears in graph inputs" của SFace
    so.log_severity_level = 3
    return so


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_model(path, min_size):
    return os.path.isfile(path) and os.path.getsize(path) >= min_size


def find_det_path():
    for name in DET_CANDIDATES:
        p = os.path.join(MODEL_DIR, name)
        if _valid_model(p, DET_MIN_SIZE):
            return p
    return os.path.join(MODEL_DIR, DET_CANDIDATES[0])


def find_rec_path():
    for name in REC_CANDIDATES:
        p = os.path.join(MODEL_DIR, name)
        if _valid_model(p, REC_MIN_SIZE):
            return p
    return os.path.join(MODEL_DIR, REC_CANDIDATES[0])


def _download(url, dst, min_size):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "sort_img/2.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 16)
    size = os.path.getsize(tmp)
    if size < min_size:
        os.remove(tmp)
        raise RuntimeError(f"file tải về quá nhỏ ({size} byte), có thể là LFS pointer/HTML")
    shutil.move(tmp, dst)


def ensure_models():
    det = find_det_path()
    if not _valid_model(det, DET_MIN_SIZE):
        print(f"[down] YuNet -> {det}")
        last = None
        for url in DET_URLS:
            try:
                _download(url, det, DET_MIN_SIZE)
                break
            except Exception as e:
                last = e
                print(f"[warn] {url}: {e}")
        else:
            raise RuntimeError(f"Không tải được YuNet: {last}")
        got = _sha256_file(det)
        if got != DET_EXPECTED_SHA256:
            print(f"[warn] SHA256 YuNet không khớp official: {got}")
        else:
            print("[ok] YuNet official (SHA256 khớp)")
    else:
        print(f"[skip] YuNet: {os.path.basename(det)}")

    rec = find_rec_path()
    if not _valid_model(rec, REC_MIN_SIZE):
        print(f"[down] SFace -> {rec}")
        last = None
        for url in REC_URLS:
            try:
                _download(url, rec, REC_MIN_SIZE)
                break
            except Exception as e:
                last = e
                print(f"[warn] {url}: {e}")
        else:
            raise RuntimeError(f"Không tải được SFace: {last}")
    else:
        print(f"[skip] SFace: {os.path.basename(rec)}")

    return det, rec


def load_image(path):
    """Đọc ảnh -> RGB uint8, xử lý EXIF/RGBA."""
    if not HAS_PIL:
        raise RuntimeError("Cần Pillow: pip install pillow")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return np.array(bg, dtype=np.uint8)
        return np.array(im.convert("RGB"), dtype=np.uint8)


def resize_np(img, size):
    """Resize bilinear bằng Pillow; size = (w, h)."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.array(
        Image.fromarray(img).resize((int(size[0]), int(size[1])), Image.BILINEAR)
    )


def nms(boxes, scores, thresh):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[rest] - inter + 1e-12)
        order = rest[ovr <= thresh]
    return keep


def list_images(folder):
    files = []
    for root, _, fs in os.walk(folder):
        for f in fs:
            if f.lower().endswith(EXTS):
                files.append(os.path.join(root, f))
    return sorted(files)


def label_of(path, root):
    rel = os.path.relpath(path, root)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) > 1:
        return parts[0]          # thư mục con = tên người
    return os.path.splitext(parts[0])[0]


def safe_name(name):
    name = str(name).strip() or "unknown"
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")
    name = name.strip(". ")
    return name[:80] or "unknown"


# ---------------------------------------------------------------------------
# Alignment / SFace
# ---------------------------------------------------------------------------

_DST_5 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def _umeyama(src):
    """Similarity transform src(5x2) -> canonical 112x112, giống OpenCV."""
    src = np.asarray(src, dtype=np.float64)
    dst = _DST_5
    sm, dm = src.mean(0), dst.mean(0)
    sd, dd = src - sm, dst - dm
    A = dd.T @ sd / 5.0
    U, S, Vt = np.linalg.svd(A)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[1] = -1.0
    R = U @ np.diag(d) @ Vt
    var = float((sd ** 2).sum() / 5.0)
    if var <= 1e-12:
        raise ValueError("landmark suy biến")
    scale = float((S[0] * d[0] + S[1] * d[1]) / var)
    t = dm - scale * (R @ sm)
    return np.hstack([scale * R, t[:, None]])


def align_face(img, landmarks):
    """Warp ảnh về 112x112 theo 5 landmark."""
    if not HAS_PIL:
        raise RuntimeError("Cần Pillow: pip install pillow")
    M = _umeyama(landmarks)
    Mi = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
    pil = Image.fromarray(np.asarray(img, dtype=np.uint8))
    out = pil.transform(
        (112, 112),
        Image.AFFINE,
        tuple(float(v) for v in Mi.reshape(-1)),
        resample=Image.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    return np.array(out.convert("RGB"), dtype=np.uint8)


def crop_face(img, box, pad=0.25):
    """Crop vuông quanh box, dùng khi không có landmark."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(bw, bh) * (0.5 + pad)
    x1 = max(0, int(cx - half))
    y1 = max(0, int(cy - half))
    x2 = min(w, int(cx + half))
    y2 = min(h, int(cy + half))
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# YuNet
# ---------------------------------------------------------------------------

class YuNet:
    def __init__(self, path=None):
        self.path = path or find_det_path()
        if not os.path.isfile(self.path):
            raise RuntimeError(
                f"Không thấy model YuNet: {self.path}\n"
                f"Chạy: python face_system.py download"
            )
        try:
            self.sess = ort.InferenceSession(
                self.path, sess_options=_session_options(), providers=providers()
            )
        except Exception as e:
            raise RuntimeError(f"Không nạp được YuNet ({self.path}): {e}") from e
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        shp = list(inp.shape)
        if len(shp) != 4 or not isinstance(shp[2], int) or not isinstance(shp[3], int):
            raise RuntimeError(f"YuNet input shape không hợp lệ: {shp}")
        self.in_h, self.in_w = int(shp[2]), int(shp[3])
        self.output_names = [o.name for o in self.sess.get_outputs()]
        need = [f"{k}_{lv}" for lv in ("8", "16", "32") for k in ("cls", "obj", "bbox", "kps")]
        missing = [n for n in need if n not in self.output_names]
        if missing:
            raise RuntimeError(f"YuNet thiếu output: {missing}")

    def detect(
        self,
        img,
        score_th=SCORE_TH,
        nms_th=NMS_TH,
        min_face_px=MIN_FACE_PX,
        max_face_ratio=MAX_FACE_RATIO,
    ):
        """Trả về list (box[x1,y1,x2,y2], landmarks(5,2), score)."""
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return []

        scale = min(self.in_w / float(w), self.in_h / float(h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))

        # Model YuNet nhận BGR 0..255, không chia 255.
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        resized = resize_np(bgr, (nw, nh)).astype(np.float32)
        canvas = np.zeros((self.in_h, self.in_w, 3), dtype=np.float32)
        canvas[:nh, :nw] = resized

        inp = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        names = self.output_names
        outs = dict(zip(names, self.sess.run(names, {self.in_name: inp})))

        boxes, scores, kpss = [], [], []
        img_area = float(w * h)
        for lv in ("8", "16", "32"):
            stride = float(lv)
            cols = int(round(self.in_w / stride))
            rows = int(round(self.in_h / stride))
            cls = np.clip(outs[f"cls_{lv}"][0][:, 0], 0.0, 1.0).astype(np.float32)
            obj = np.clip(outs[f"obj_{lv}"][0][:, 0], 0.0, 1.0).astype(np.float32)
            bbox = outs[f"bbox_{lv}"][0].astype(np.float32)
            kps = outs[f"kps_{lv}"][0].astype(np.float32)
            score = np.sqrt(cls * obj)

            for i in np.where(score >= score_th)[0]:
                i = int(i)
                r, c = divmod(i, cols)
                if r >= rows:
                    continue
                # Decode đúng theo OpenCV:
                # cx=(col+dx)*stride, cy=(row+dy)*stride
                # w=exp(dw)*stride, h=exp(dh)*stride
                cx = (c + float(bbox[i, 0])) * stride
                cy = (r + float(bbox[i, 1])) * stride
                bw = float(np.exp(np.clip(bbox[i, 2], -10.0, 10.0))) * stride
                bh = float(np.exp(np.clip(bbox[i, 3], -10.0, 10.0))) * stride
                if bw <= 1 or bh <= 1:
                    continue

                x1 = (cx - bw / 2.0) / scale
                y1 = (cy - bh / 2.0) / scale
                x2 = (cx + bw / 2.0) / scale
                y2 = (cy + bh / 2.0) / scale
                x1, x2 = max(0.0, x1), min(float(w - 1), x2)
                y1, y2 = max(0.0, y1), min(float(h - 1), y2)
                fw, fh = x2 - x1, y2 - y1
                if fw < min_face_px or fh < min_face_px:
                    continue
                ratio = (fw * fh) / img_area
                if ratio < MIN_FACE_RATIO or ratio > max_face_ratio:
                    continue

                pts = kps[i].reshape(5, 2).astype(np.float32)
                pts[:, 0] = (pts[:, 0] + c) * stride / scale
                pts[:, 1] = (pts[:, 1] + r) * stride / scale
                pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

                boxes.append([x1, y1, x2, y2])
                scores.append(float(score[i]))
                kpss.append(pts)

        if not boxes:
            return []

        keep = nms(boxes, scores, nms_th)
        result = []
        for i in keep:
            result.append(
                (
                    np.asarray(boxes[i], dtype=np.float32),
                    kpss[i],
                    float(scores[i]),
                )
            )
        result.sort(key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]), reverse=True)
        return result


# ---------------------------------------------------------------------------
# SFace
# ---------------------------------------------------------------------------

class SFace:
    def __init__(self, path=None):
        self.path = path or find_rec_path()
        if not os.path.isfile(self.path):
            raise RuntimeError(
                f"Không thấy model SFace: {self.path}\n"
                f"Chạy: python face_system.py download"
            )
        try:
            self.sess = ort.InferenceSession(
                self.path, sess_options=_session_options(), providers=providers()
            )
        except Exception as e:
            raise RuntimeError(f"Không nạp được SFace ({self.path}): {e}") from e
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        shp = list(self.sess.get_inputs()[0].shape)
        self.in_w = int(shp[3]) if len(shp) == 4 and isinstance(shp[3], int) else 112
        self.in_h = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) else 112

    def embed(self, img_rgb, landmarks):
        """Trả về vector đơn vị; bắt buộc có 5 landmark để align chuẩn 112x112."""
        if landmarks is None:
            raise ValueError("SFace.embed cần 5 landmark của khuôn mặt")
        face = align_face(img_rgb, landmarks)
        if face.shape[:2] != (self.in_h, self.in_w):
            face = resize_np(face, (self.in_w, self.in_h))
        # SFace nhận RGB 0..255 (OpenCV: blobFromImage(scale=1, swapRB=true)).
        f = np.ascontiguousarray(face.astype(np.float32).transpose(2, 0, 1)[None])
        try:
            raw = self.sess.run([self.out_name], {self.in_name: f})[0][0]
        except Exception as e:
            raise RuntimeError(f"Lỗi inference SFace: {e}") from e
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(vec))
        if n <= 1e-12:
            raise RuntimeError("SFace trả vector 0")
        return vec / n


# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------

def backup_gallery():
    if not (os.path.exists(GALLERY_PATH) or os.path.exists(GALLERY_META)):
        return
    os.makedirs(BACKUP_DIR, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if os.path.exists(GALLERY_PATH):
        shutil.copy2(GALLERY_PATH, os.path.join(BACKUP_DIR, f"gallery_{ts}.npz"))
    if os.path.exists(GALLERY_META):
        shutil.copy2(GALLERY_META, os.path.join(BACKUP_DIR, f"gallery_meta_{ts}.json"))


def load_gallery():
    if not os.path.exists(GALLERY_PATH):
        raise RuntimeError(
            f"Chưa có thư viện khuôn mặt: {GALLERY_PATH}\n"
            f"Chạy: python face_system.py enroll <thu_muc_nguoi>"
        )
    data = np.load(GALLERY_PATH, allow_pickle=False)
    embs = np.asarray(data["embeddings"], dtype=np.float64)
    names = [str(n) for n in data["names"]]
    sources = [str(s) for s in data["sources"]] if "sources" in data else [""] * len(names)
    scores = [float(s) for s in data["scores"]] if "scores" in data else [0.0] * len(names)
    boxes = np.asarray(data["boxes"], dtype=np.float32) if "boxes" in data else np.zeros((len(names), 4), np.float32)
    meta = {}
    if os.path.exists(GALLERY_META):
        try:
            with open(GALLERY_META, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    if embs.ndim != 2 or len(embs) == 0:
        raise RuntimeError("Gallery rỗng hoặc hỏng")
    return embs, names, sources, scores, boxes, meta


def match_embedding(
    emb,
    embeddings,
    names,
    match_thr=MATCH_THR,
    review_thr=REVIEW_THR,
    margin=MARGIN_THR,
):
    """Trả về dict status/name/candidate/sim/second/per_name."""
    sims = np.asarray(embeddings, dtype=np.float64) @ np.asarray(emb, dtype=np.float64)
    per_name = {}
    for n, s in zip(names, sims):
        if n not in per_name or float(s) > per_name[n]:
            per_name[n] = float(s)
    ranked = sorted(per_name.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return {
            "status": "unknown", "name": None, "candidate": None,
            "sim": -1.0, "second": -1.0, "per_name": {},
        }
    best_name, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    if best >= match_thr and (best - second) >= margin:
        status = "match"
        name = best_name
        candidate = best_name
    elif best >= review_thr:
        status = "review"
        name = None
        candidate = best_name
    else:
        status = "unknown"
        name = None
        candidate = None
    return {
        "status": status,
        "name": name,
        "candidate": candidate,
        "sim": float(best),
        "second": float(second),
        "per_name": per_name,
    }


def best_embedding(det, rec, img):
    faces = det.detect(img)
    if not faces:
        return None
    box, lm, score = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    return rec.embed(img, lm), box, score


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_download(_args):
    det, rec = ensure_models()
    print(f"[ok] YuNet: {det}")
    print(f"[ok] SFace: {rec}")


def cmd_enroll(args):
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        print(f"[!] Không tìm thấy thư mục: {folder}")
        return 1

    det = YuNet()
    rec = SFace()

    person_images = {}
    for path in list_images(folder):
        name = label_of(path, folder)
        person_images.setdefault(name, []).append(path)

    if not person_images:
        print("[!] Không có ảnh nào")
        return 1

    records = []
    embs = []
    total_ok = 0
    for name, paths in sorted(person_images.items()):
        ok = 0
        for path in paths:
            try:
                img = load_image(path)
            except Exception as e:
                print(f"[skip] {os.path.basename(path)}: không đọc được ({e})")
                continue
            faces = det.detect(img)
            if not faces:
                print(f"[skip] {os.path.basename(path)}: không phát hiện mặt")
                continue
            if len(faces) > 1:
                print(f"[warn] {os.path.basename(path)}: có {len(faces)} mặt, "
                      f"chỉ enroll mặt lớn nhất")
            box, lm, score = max(
                faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])
            )
            fw, fh = float(box[2] - box[0]), float(box[3] - box[1])
            if min(fw, fh) < 64:
                print(f"[warn] {os.path.basename(path)}: mặt nhỏ ({fw:.0f}x{fh:.0f}px), "
                      f"nên thêm ảnh cận mặt rõ hơn")
            try:
                emb = rec.embed(img, lm)
            except Exception as e:
                print(f"[skip] {os.path.basename(path)}: lỗi embedding ({e})")
                continue
            src = os.path.relpath(path, BASE)
            records.append(
                {
                    "name": name,
                    "source": src,
                    "score": float(score),
                    "box": [float(v) for v in box],
                    "face_px": [fw, fh],
                }
            )
            embs.append(emb)
            ok += 1
            total_ok += 1
            print(f"[ok] {os.path.basename(path):40s} -> {name:24s} det={score:.3f} {fw:.0f}x{fh:.0f}")
        if ok:
            print(f"[avg] {name:24s}: {ok} ảnh")
        else:
            print(f"[warn] {name}: không có ảnh dùng được")

    if not embs:
        print("[!] Không có embedding nào để lưu")
        return 1

    # Append nếu được yêu cầu và gallery cũ đúng version 2.
    if args.append and os.path.exists(GALLERY_PATH):
        try:
            old_embs, old_names, old_sources, old_scores, old_boxes, old_meta = load_gallery()
            if old_meta.get("version") == 2:
                # Chỉ giữ các bản ghi cũ chưa có trong lần enroll này.
                new_keys = set((r["name"], r["source"]) for r in records)
                add_old = [
                    i for i, (n, s) in enumerate(zip(old_names, old_sources))
                    if (n, s) not in new_keys
                ]
                all_embs = np.vstack([old_embs[add_old], np.stack(embs)])
                all_names = [old_names[i] for i in add_old] + [r["name"] for r in records]
                all_sources = [old_sources[i] for i in add_old] + [r["source"] for r in records]
                all_scores = [old_scores[i] for i in add_old] + [r["score"] for r in records]
                all_boxes = np.vstack([old_boxes[add_old], np.array([r["box"] for r in records], np.float32)])
                print(f"[append] giữ {len(add_old)} embedding cũ + {len(records)} mới")
                old_records = old_meta.get("records", [])
                records = [
                    r for r in old_records
                    if (r.get("name"), r.get("source")) not in new_keys
                ] + records
                embs = list(all_embs)
                names = all_names
                sources = all_sources
                scores = all_scores
                boxes = all_boxes
            else:
                print("[warn] gallery cũ không phải version 2, bỏ qua append và tạo lại")
                names = [r["name"] for r in records]
                sources = [r["source"] for r in records]
                scores = [r["score"] for r in records]
                boxes = np.array([r["box"] for r in records], np.float32)
        except Exception as e:
            print(f"[warn] không append được gallery cũ ({e}), tạo mới")
            names = [r["name"] for r in records]
            sources = [r["source"] for r in records]
            scores = [r["score"] for r in records]
            boxes = np.array([r["box"] for r in records], np.float32)
    else:
        names = [r["name"] for r in records]
        sources = [r["source"] for r in records]
        scores = [r["score"] for r in records]
        boxes = np.array([r["box"] for r in records], np.float32)

    embs_arr = np.asarray(embs, dtype=np.float32)
    names = [str(n) for n in names]
    sources = [str(s) for s in sources]
    scores = [float(s) for s in scores]
    boxes = np.asarray(boxes, dtype=np.float32)

    backup_gallery()
    np.savez(
        GALLERY_PATH,
        embeddings=embs_arr,
        names=np.array(names),
        sources=np.array(sources),
        scores=np.array(scores, dtype=np.float32),
        boxes=boxes,
    )
    counts = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    meta = {
        "version": 2,
        "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "detector": os.path.basename(find_det_path()),
        "recognizer": os.path.basename(find_rec_path()),
        "match_threshold": MATCH_THR,
        "review_threshold": REVIEW_THR,
        "unknown_threshold": REVIEW_THR,
        "margin_threshold": MARGIN_THR,
        "pair_match_threshold": PAIR_MATCH_THR,
        "pair_review_threshold": PAIR_REVIEW_THR,
        "counts": counts,
        "records": records,
    }
    with open(GALLERY_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[saved] {GALLERY_PATH}")
    print(f"[saved] {GALLERY_META}")
    print(f"[info] {len(names)} embedding, {len(counts)} người: {counts}")
    print(f"[info] match>={MATCH_THR}, review>={REVIEW_THR}, margin>={MARGIN_THR}")
    return 0


def cmd_gallery(_args):
    embs, names, sources, scores, boxes, meta = load_gallery()
    counts = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    print(f"[info] {len(names)} embedding, {len(counts)} người")
    print(f"[info] match={meta.get('match_threshold', MATCH_THR)}, "
          f"review={meta.get('review_threshold', REVIEW_THR)}")
    for n in sorted(counts):
        print(f"  {n:30s} {counts[n]} ảnh")
    return 0


def draw_results(img, results, out_path):
    pil = Image.fromarray(np.asarray(img, dtype=np.uint8))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    for box, _lm, score, name, sim, status in results:
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (0, 255, 0) if status == "match" else (255, 165, 0) if status == "review" else (255, 0, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        txt = f"{name} ({sim:.2f})" if name else f"unknown ({sim:.2f})"
        tw = draw.textlength(txt, font=font)
        draw.rectangle([x1, max(0, y1 - 22), x1 + tw + 6, y1], fill=color)
        draw.text((x1 + 3, max(0, y1 - 20)), txt, fill=(0, 0, 0), font=font)
        draw.text((x1 + 3, y2 + 4), f"det={score:.2f}", fill=(255, 255, 255), font=font)
    pil.save(out_path)


def cmd_recognize(args):
    embs, names, sources, scores, boxes, meta = load_gallery()
    match_thr = args.thr if args.thr is not None else float(meta.get("match_threshold", MATCH_THR))
    review_thr = args.review_thr if args.review_thr is not None else float(meta.get("review_threshold", REVIEW_THR))
    margin = args.margin if args.margin is not None else float(meta.get("margin_threshold", MARGIN_THR))

    det = YuNet()
    rec = SFace()
    img = load_image(args.image)
    faces = det.detect(img)
    print(f"phát hiện {len(faces)} khuôn mặt trong {os.path.basename(args.image)}")
    results = []
    for box, lm, score in faces:
        emb = rec.embed(img, lm)
        m = match_embedding(emb, embs, names, match_thr, review_thr, margin)
        shown = m["name"] or (f"?{m['candidate']}" if m["candidate"] else "unknown")
        results.append((box, lm, score, shown, m["sim"], m["status"]))
        print(f"  {m['status']:7s} {shown:24s} sim={m['sim']:.3f} det={score:.3f} "
              f"box={[int(v) for v in box]}")
    if args.out:
        draw_results(img, results, args.out)
        print(f"[saved] {args.out}")
    return 0


def cmd_verify(args):
    match_thr = args.thr if args.thr is not None else PAIR_MATCH_THR
    review_thr = args.review_thr if args.review_thr is not None else PAIR_REVIEW_THR

    det = YuNet()
    rec = SFace()
    ea = best_embedding(det, rec, load_image(args.a))
    eb = best_embedding(det, rec, load_image(args.b))
    if ea is None or eb is None:
        print("[!] Không phát hiện khuôn mặt trong một trong hai ảnh")
        return 1
    sim = float(ea[0] @ eb[0])
    if sim >= match_thr:
        verdict = "CÙNG NGƯỜI"
    elif sim >= review_thr:
        verdict = "CẦN XEM LẠI"
    else:
        verdict = "KHÁC NGƯỜI"
    print(f"cosine = {sim:.4f} | {verdict} (match>={match_thr:.2f}, review>={review_thr:.2f})")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Nhận diện khuôn mặt (YuNet + SFace)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="tải model YuNet/SFace")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("enroll", help="tạo gallery từ people/<tên người>/*.jpg")
    p.add_argument("folder")
    p.add_argument("--append", action="store_true", help="thêm vào gallery cũ thay vì tạo lại")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("gallery", help="xem thông tin gallery")
    p.set_defaults(func=cmd_gallery)

    p = sub.add_parser("recognize", help="nhận diện người trong 1 ảnh")
    p.add_argument("image")
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--review-thr", type=float, default=None)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--out", default=None, help="ảnh debug có box (tuỳ chọn)")
    p.set_defaults(func=cmd_recognize)

    p = sub.add_parser("verify", help="so sánh 2 ảnh")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--review-thr", type=float, default=None)
    p.set_defaults(func=cmd_verify)

    args = ap.parse_args()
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
