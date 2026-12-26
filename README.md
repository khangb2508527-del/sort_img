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

Chạy lại cùng bộ ảnh với phân loại không đổi sẽ bỏ qua ảnh đã có cùng tên/nội dung SHA256. Ảnh trùng SHA256 trong một lần chạy cũng được bỏ qua; nếu đổi gallery, kết quả cũ ở thư mục phân loại khác vẫn được giữ để tránh xóa nhầm.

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

## Cài đặt và chạy trên Linux / Zorin OS

Công cụ Python dùng cùng mã nguồn trên Windows và Linux, không gọi DLL/EXE riêng
của Windows. Trên Zorin OS (nền Ubuntu), cài Python 3 và venv nếu chưa có:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip git
git clone https://github.com/khangb2508527-del/sort_img.git
cd sort_img
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python face_system.py download
python -m unittest discover -s tests -v
python phan_loai.py -i "/đường/dẫn/ảnh" -o "/đường/dẫn/kết quả" --dry-run
bash run.sh
```

Trên Windows PowerShell, tương đương:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe face_system.py download
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\run.bat
```

Menu tự chọn Python trong `.venv` nếu có. Trên Linux có thể đặt
`SORT_IMG_PYTHON=/đường/dẫn/python`. Có thể đặt biến môi trường
`SORT_IMG_MODEL_DIR` (cả hai hệ điều hành) để lưu model/gallery ở ngoài checkout,
ví dụ `export SORT_IMG_MODEL_DIR="$HOME/.local/share/sort_img/models"`. Khi đổi
thư mục model, tải model và enroll lại gallery trong thư mục mới.

Sử dụng UTF-8, đặt đường dẫn có dấu cách trong dấu ngoặc kép. Không dùng chung
thư mục kết quả Windows/Linux cho lệnh undo: manifest dùng đường dẫn tuyệt đối
của máy đã tạo nó. Model, gallery và ảnh đầu vào có thể chuyển hệ máy; nên
enroll lại sau khi chuyển nếu đổi model hoặc cấu trúc nguồn.

## Bảo toàn dữ liệu và kiểm thử

- Đầu vào và đầu ra không được trùng hoặc nằm trong nhau. Liên kết tượng trưng
  không được quét như ảnh; các đích bị chuyển hướng qua symlink bị từ chối.
- Copy/move xác minh SHA256; move ghi manifest trước khi xóa nguồn. File trùng
  được giữ, không xóa bản nguồn; hardlink chia sẻ nội dung với nguồn nên **không
  sửa** một trong hai file nếu muốn giữ nguyên bản còn lại.
- `--undo` kiểm tra checksum cả move/copy/link, không ghi đè nguồn đã thay đổi,
  và báo lỗi nếu manifest bị hỏng. Báo cáo và crop chẩn đoán được giữ lại.
  Khóa `.sort.lock` ngăn hai tiến trình ghi cùng đầu ra; chỉ xóa khóa cũ sau
  khi chắc chắn không còn tiến trình chạy.
- `--overwrite` của gom cụm chỉ thay thế cụm/báo cáo sau khi tạo kết quả mới;
  các file khác trong thư mục đầu ra được giữ. Nếu mất điện hoặc lỗi rollback, thư mục tạm `.cluster-backup-*` giữ bản cũ để khôi phục. Promote cùng ảnh/tên nhiều lần
  không tạo thêm bản sao.
- Model có checksum xác minh, gallery NPZ chứa metadata cùng embedding; append
  lỗi giữ nguyên gallery cũ thay vì ghi đè. Ảnh lỗi được đưa vào `_errors/`.
- Các mẫu hiện có vẫn được giữ để tái hiện test; dữ liệu mới trong thư mục ảnh,
  kết quả và gallery đã được thêm vào `.gitignore`. Các file đã được Git theo
  dõi trước đó vẫn có thể xuất hiện trong diff; không commit ảnh hoặc embedding
  riêng tư lên repo công khai. Chỉ xử lý ảnh đã được phép sử dụng.
- Workflow `Tests` kiểm thử Windows và Ubuntu. Các test dữ liệu/đường dẫn dùng
  file tổng hợp trong thư mục tạm.

- Lệnh `python face_system.py recognize "ảnh.jpg" --out "debug.jpg"` từ chối
  ghi đè ảnh nguồn (kể cả hardlink/symlink). Nếu ảnh debug đã tồn tại, chỉ
  dùng `--overwrite-debug` khi muốn thay chính ảnh debug đó.
- CSV bảo vệ trường văn bản bắt đầu bằng ký tự công thức của Excel/LibreOffice;
  JSON vẫn giữ tên/nhãn gốc nguyên vẹn.
