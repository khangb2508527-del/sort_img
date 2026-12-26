# Kế hoạch hoàn thiện `sort_img`

## Mục tiêu

Phân loại ảnh theo **người** và copy ảnh vào đúng thư mục.
Không chỉnh sửa, không vẽ box lên ảnh gốc. Ảnh debug chỉ là tuỳ chọn.

## Hiện trạng / lỗi gốc

- YuNet đang resize méo ảnh, chia `/255`, bỏ qua `obj`, decode bbox sai và map index sai sau khi mask.
- SFace đang crop chữ nhật, không align 5 landmark, chia `/255` trong khi model nhận RGB `0..255`.
- Enroll gộp 1 ảnh/người thành 1 vector trung bình; gallery hiện tại không dùng được.
- `phan_loai.py` chỉ ghi CSV/JSON, chưa copy ảnh ra thư mục.
- Model có file rác: `yunet_official.onnx` (LFS pointer 131 byte), file test trùng.

## Các giai đoạn

### P0 — Sửa lõi nhận diện

- [x] YuNet: letterbox giữ tỉ lệ, BGR `0..255`, pad đúng, decode `sqrt(cls*obj)`, bbox `exp`, landmark đúng.
- [x] NMS, lọc mặt quá nhỏ/quá lớn, kẹp toạ độ vào ảnh.
- [x] SFace: align 5 landmark về canonical 112x112 bằng similarity transform; input RGB `0..255`.
- [x] Bỏ fallback pixel embedding; thiếu model thì báo lỗi rõ.
- [x] `load_image`: EXIF orientation, RGBA, ảnh lỗi.
- [x] Gallery lưu nhiều embedding/người, kèm ảnh nguồn, score, box.
- [x] Threshold match/review/unknown rõ ràng, lưu vào `gallery_meta.json`.

### P1 — Sort ảnh thật sự

- [x] `phan_loai.py` copy/move ảnh ra:
  - `<Tên người>/`
  - `_unknown/`
  - `_no_face/`
  - `_review/<candidate>/`
  - `_multi/` (nếu chọn policy `all` hoặc `skip`)
- [x] Chống trùng bằng SHA256; chạy lại không copy lặp.
- [x] Manifest + báo cáo JSON/CSV; `--dry-run`; `--undo`.
- [x] Xử lý ảnh nhiều mặt: `largest` (mặc định), `all`, `skip`.
- [x] Thống kê đúng: total, matched, review, unknown, no_face, multi, copied, skipped, errors.

### P2 — Kiểm tra trên dữ liệu thật

- [x] Enroll lại gallery từ `people/`.
- [x] Sort `img_in/` và kiểm tra kết quả.
- [x] Xác nhận:
  - `Helmeted Rider` → `_no_face`.
  - `10-27 215819` và `215827` cùng người.
  - Ảnh nam `10-11`, anime `10-10` không bị gán bừa.
  - Không còn crop nền/UI.

### P3 — Mở rộng

- [x] Cluster ảnh `_unknown` theo cosine để gợi ý nhóm người mới.
- [x] Lệnh promote cluster thành tên người.
- [x] README, requirements, `run.bat`, test smoke.
- [x] `danh_gia.py` + `pairs/nhan.json` để đo cosine và gợi ý ngưỡng.

## Lệnh sử dụng

```bat
python face_system.py download
python face_system.py enroll people
python phan_loai.py -i img_in -o ket_qua_phan_loai
python phan_loai.py -i img_in -o ket_qua_phan_loai --dry-run
python gom_cum.py --overwrite
python danh_gia.py
python -m unittest discover -s tests -v
```

## Tiêu chí nghiệm thu

- Ảnh chân dung detect đúng 1 mặt; ảnh `11-14` đúng 2 mặt; ảnh đội mũ 0 mặt.
- Box nằm trên mặt, không rơi vào nền/UI.
- Ảnh trùng ảnh gallery tự khớp đúng người.
- Ảnh không có trong gallery vào `_unknown` hoặc `_review`, không bị gán bừa.
- Chạy sort 2 lần không tạo file trùng.
- Có báo cáo JSON/CSV và manifest.

## Kết quả triển khai

- Đã sửa `face_system.py`: YuNet letterbox/BGR/decode đúng, SFace align 5 landmark + RGB `0..255`; gallery lưu nhiều embedding/người.
- Đã viết `phan_loai.py`: copy/move/hardlink, `_unknown`, `_review`, `_no_face`, `_multi`, `_errors`; SHA256 chống trùng; `--dry-run`, `--undo`; báo cáo JSON/CSV + manifest.
- Đã thêm `gom_cum.py`: gom cụm `_unknown`, contact sheet HTML, promote vào `people/`.
- Đã thêm `danh_gia.py` + `pairs/nhan.json` để đo cosine và gợi ý ngưỡng.
- Đã thêm `requirements.txt`, `README.md`, `run.bat`, `tests/test_smoke.py`.
- Đã archive `models/yunet_official.onnx`, `yunet_test2.onnx`, `ket_qua.jpg` vào `models/_old/`; archive kết quả cũ vào `archive/ket_qua_cu/`.
- Đã thêm 3 ảnh rõ hơn vào gallery: `223303` (blonde), `215827` (dark_hair), `215640` (pink_hair); gallery hiện có 7 embedding / 4 người.
- Ngưỡng sort: match `0.62`, review `0.40`, margin `0.05`; verify 1:1: `0.52`/`0.36`; score detect `0.60`.
- Kết quả trên `img_in/`: 15 ảnh -> 7 match, 2 review, 5 unknown, 1 no_face, 0 lỗi; `Helmeted Rider` = no_face; `11-14` = 2 mặt.
- Hạn chế dữ liệu: ảnh `Nu_pink_hair` selfie toàn thân vẫn là mẫu yếu; nên thêm 2–3 ảnh cận mặt/người và enroll lại.

## Việc còn lại (tuỳ chọn)

- Thêm ảnh cận mặt cho từng người trong `people/` để tăng độ chính xác.
- Duyệt `_review` và `cum_nguoi/contact_sheet.html`, promote các cụm đúng.
- GUI Tkinter và đóng gói `.exe` nếu cần dùng thường xuyên.

## P4 — An toàn dữ liệu, đa nền tảng và CI

- [x] Move ghi journal trước khi xóa nguồn, copy tạm + SHA256, undo kiểm checksum và không ghi đè nguồn.
- [x] Từ chối nguồn/đích chồng lấn, symlink đích, tên người xung đột, ngưỡng không hợp lệ.
- [x] Gom cụm tạo kết quả tạm rồi thay thế có rollback; không xóa cụm cũ trước khi inference thành công.
- [x] Model xác minh checksum; gallery NPZ có metadata nội bộ, append lỗi không xóa gallery.
- [x] Menu Windows/Linux, venv, UTF-8, đường dẫn trên ổ đĩa khác và tùy chọn thư mục model riêng.
- [x] Test hồi quy lỗi file/giao dịch, test model và workflow Windows + Ubuntu.
- [x] Kiểm thử CLI trên Linux với ảnh trắng, ảnh hỏng và tên đường dẫn tiếng Việt.

Cần xác minh Windows qua CI và chạy thực tế trên máy Zorin của người dùng khi
có môi trường đó. Chất lượng nhận diện phụ thuộc ảnh mẫu đã được người dùng
duyệt và ngưỡng; không thể coi vài ảnh mẫu là kiểm chứng độ chính xác tổng quát.
