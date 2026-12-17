# sort_img — Phân loại ảnh theo người

Công cụ nhỏ (Python + ONNX Runtime) phát hiện khuôn mặt bằng **YuNet**, trích đặc trưng bằng **SFace**, rồi copy ảnh vào đúng thư mục người. Ảnh gốc **không bị chỉnh sửa**; mặc định chỉ copy.

## Cài đặt

Yêu cầu Python 3.9+ (đã kiểm tra với 3.13).

```bat
pip install -r requirements.txt
python face_system.py download
```

`download` sẽ dùng model có sẵn trong `models/` nếu hợp lệ, ngược lại tải YuNet 2023mar và SFace 2021dec từ OpenCV Zoo.

## Chuẩn bị gallery

Tạo thư mục `people/<Tên người>/` và bỏ ảnh của người đó vào. Nên có **nhiều ảnh/người** (3–10 ảnh): chính diện, hơi nghiêng, ánh sáng khác nhau, không đeo khẩu trang/kính râm.

```
people/
  Chu_3_Duy/
    anh1.png
    anh2.png
  Nu_blonde_cardigan/
    ...
```

Tên thư mục chính là tên sẽ xuất hiện trong kết quả. Sau khi thêm ảnh:

```bat
python face_system.py enroll people
```

Lệnh này tạo `models/gallery.npz` + `models/gallery_meta.json` (tự backup bản cũ vào `models/backup/`). Dùng `--append` nếu muốn giữ embedding cũ và chỉ thêm ảnh mới:

```bat
python face_system.py enroll people --append
```

## Phân loại ảnh

```bat
python phan_loai.py --dry-run
python phan_loai.py
```

Mặc định đọc `img_in/`, ghi vào `ket_qua_phan_loai/`:

```
ket_qua_phan_loai/
  Chu_3_Duy/                  # match chắc chắn
  Nu_blonde_cardigan/
  _unknown/                   # không giống ai trong gallery
  _review/
    Nu_dark_hair.../          # gần giống, cần người xem lại
  _no_face/                   # không phát hiện khuôn mặt
  _multi/                     # ảnh nhiều mặt (với --policy all/skip)
  _errors/                    # ảnh lỗi đọc/giải mã
  bao_cao.json                # chi tiết từng ảnh + từng mặt
  bao_cao.csv                 # bảng tóm tắt
  manifest.jsonl              # lịch sử copy/move để hoàn tác
```

Các tuỳ chọn chính:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `-i`, `-o` | thư mục vào/ra |
| `--mode copy` | copy (mặc định), `move` = di chuyển, `hardlink` = link cứng |
| `--policy largest` | chỉ xét mặt lớn nhất (mặc định) |
| `--policy all` | chỉ gán khi mọi mặt đều match cùng một người; ngược lại vào `_multi` |
| `--policy skip` | ảnh có từ 2 mặt trở lên vào `_multi` |
| `--dry-run` | xem trước, không ghi/xoá gì |
| `--undo` | hoàn tác lần chạy gần nhất có copy/move |
| `--save-crops` | lưu mặt đã align vào `_crops/` để kiểm tra |

Ví dụ:

```bat
python phan_loai.py -i "D:\Anh" -o "D:\Anh_da_phan_loai"
python phan_loai.py -i "D:\Anh" -o "D:\Anh_da_phan_loai" --policy all
python phan_loai.py -o "D:\Anh_da_phan_loai" --undo
```

Chạy lại nhiều lần không tạo file trùng: ảnh đã có (cùng SHA256) sẽ được bỏ qua.

## Ngưỡng nhận diện

Mặc định trong `face_system.py`:

- `MATCH_THR = 0.62` — cosine tối thiểu để gán tên khi sort 1:N (thận trọng vì gallery có nhiều ảnh cùng phong cách).
- `REVIEW_THR = 0.40` — dưới ngưỡng này vào `_unknown`.
- `MARGIN_THR = 0.05` — người thứ nhất phải hơn người thứ hai ít nhất 0.05; nếu không, vào `_review`.
- `PAIR_MATCH_THR = 0.52`, `PAIR_REVIEW_THR = 0.36` — dùng riêng cho `verify` (so 1:1).

Có thể ghi đè khi chạy:

```bat
python phan_loai.py --thr 0.65 --review-thr 0.42 --margin 0.06
python face_system.py verify anh_a.jpg anh_b.jpg
```

Ngưỡng được hiệu chỉnh trên dữ liệu hiện có. Với ảnh AI/stylized, ảnh mờ hoặc gallery có nhiều ảnh cùng phong cách, cosine giữa hai người khác nhau có thể lên tới ~0.7, nên đừng hạ `MATCH_THR` xuống quá thấp; hãy xem `_review` trước.

## Gom cụm người lạ

Các ảnh `_unknown` có thể được gom thành cụm để tìm người mới:

```bat
python gom_cum.py --overwrite
```

Kết quả ở `cum_nguoi/`:

```
cum_nguoi/
  cluster_001/
  cluster_002/
  cum.json
  cum.csv
  contact_sheet.html   # mở bằng trình duyệt để duyệt ảnh
```

Nếu một cụm đúng là một người, thêm vào gallery:

```bat
python gom_cum.py promote --cluster "cum_nguoi/cluster_001" --name "Tên người"
python face_system.py enroll people --append
```

Sau đó chạy lại `python phan_loai.py` để các ảnh đó được nhận đúng.

## Kiểm tra nhanh

```bat
python -m unittest discover -s tests -v
python danh_gia.py
```

Test sẽ kiểm tra NMS, align, tên file an toàn, và (nếu có model/ảnh mẫu) số mặt phát hiện trên vài ảnh. `danh_gia.py` in cosine của `pairs/p1..p5` và gợi ý ngưỡng; nhãn nằm trong `pairs/nhan.json`.

## Ghi chú kỹ thuật

- YuNet nhận **BGR 0–255**, ảnh được letterbox giữ tỉ lệ rồi pad; box/landmark được decode đúng theo OpenCV (`exp` cho w/h, score `sqrt(cls*obj)`).
- SFace nhận **RGB 0–255**, mặt được align 5 landmark về template 112×112 bằng similarity transform.
- Không cần OpenCV; chỉ dùng `numpy`, `onnxruntime`, `Pillow`.
- Ảnh RGBA/EXIF orientation được xử lý khi đọc; ảnh lỗi được ghi vào `_errors` và không làm dừng cả batch.
- `models/yunet_official.onnx` chỉ là LFS pointer 131 byte, không dùng được; file này cùng bản trùng `yunet_test2.onnx` và ảnh rác `ket_qua.jpg` đã được chuyển vào `models/_old/`. Code ưu tiên `yunet_2023mar.onnx`, sau đó `yunet_test.onnx` (bản official 640×640), rồi `yunet_n_320_320.onnx`.
- `classified/` là nhãn nội dung cũ, **không phải** ground truth danh tính; không dùng để đánh giá.
- Gallery hiện có 4 người / 7 ảnh. Ngoài ảnh gốc trong `people/`, đã thêm 3 ảnh rõ hơn từ `img_in/` cho `Nu_blonde_cardigan`, `Nu_dark_hair_bangs_nose_piercing` và `Nu_pink_hair`; ảnh `Nu_pink_hair` selfie toàn thân vẫn được giữ làm mẫu. Nên thêm 2–3 ảnh cận mặt/người để tăng độ chính xác.

## Cấu trúc mã

| File | Chức năng |
|---|---|
| `face_system.py` | lõi YuNet/SFace, gallery, các lệnh `download/enroll/gallery/recognize/verify` |
| `phan_loai.py` | phân loại hàng loạt, copy/move, báo cáo, undo |
| `gom_cum.py` | gom cụm `_unknown`, promote vào `people/` |
| `danh_gia.py` | đo cosine trên `pairs/`, gợi ý ngưỡng |
| `plan.md` | kế hoạch triển khai |
| `run.bat` | menu tiện dụng trên Windows |
