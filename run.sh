#!/usr/bin/env bash
# Menu Linux/Zorin OS. Does not install or change system packages.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
if [[ -n "${SORT_IMG_PYTHON:-}" ]]; then
    PY="$SORT_IMG_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
else
    PY=python3
fi
if ! command -v "$PY" >/dev/null 2>&1; then
    printf 'Không tìm thấy Python. Xem hướng dẫn cài đặt trong README.md.\n' >&2
    exit 1
fi
if [[ "${1:-}" == "--help" ]]; then
    printf 'Menu sort_img: bash run.sh [--help]\n'
    exit 0
fi
while true; do
    cat <<'MENU'

============================================
 SORT IMG - phân loại ảnh theo khuôn mặt
============================================
 1. Tải / kiểm tra model
 2. Enroll lại gallery từ people/
 3. Xem gallery
 4. Sort thử (dry-run)
 5. Sort và copy ảnh
 6. Mở thư mục kết quả
 7. Gom cụm ảnh _unknown
 8. Hoàn tác lần sort gần nhất
 0. Thoát
MENU
    read -rp "Chọn: " choice || exit 0
    case "$choice" in
        1) "$PY" -B face_system.py download ;;
        2) "$PY" -B face_system.py enroll people ;;
        3) "$PY" -B face_system.py gallery ;;
        4) "$PY" -B phan_loai.py --dry-run ;;
        5) "$PY" -B phan_loai.py ;;
        6) if command -v xdg-open >/dev/null && [[ -d ket_qua_phan_loai ]]; then
                xdg-open ket_qua_phan_loai
            else
                printf 'Thư mục kết quả: %s/ket_qua_phan_loai\n' "$PWD"
            fi ;;
        7) "$PY" -B gom_cum.py ;;
        8) "$PY" -B phan_loai.py --undo ;;
        0) exit 0 ;;
        *) printf 'Lựa chọn không hợp lệ.\n' ;;
    esac
done
