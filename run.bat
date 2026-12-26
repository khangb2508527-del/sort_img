@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="--help" (
  echo Menu sort_img: run.bat [--help]
  exit /b 0
)
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

:menu
echo.
echo ============================================
echo   SORT IMG - phan loai anh theo khuon mat
echo ============================================
echo   1. Tai / kiem tra model
echo   2. Enroll lai gallery tu people\
echo   3. Xem gallery hien tai
echo   4. Sort thu (dry-run, khong ghi file)
echo   5. Sort va copy anh vao ket_qua_phan_loai\
echo   6. Mo thu muc ket qua
echo   7. Gom cum anh _unknown
echo   8. Hoan tac lan sort gan nhat
echo   0. Thoat
echo.
set "choice="
set /p choice=Chon: 

if "%choice%"=="1" (
  "%PY%" face_system.py download
  goto menu
)
if "%choice%"=="2" (
  "%PY%" face_system.py enroll people
  goto menu
)
if "%choice%"=="3" (
  "%PY%" face_system.py gallery
  goto menu
)
if "%choice%"=="4" (
  "%PY%" phan_loai.py --dry-run
  goto menu
)
if "%choice%"=="5" (
  "%PY%" phan_loai.py
  goto menu
)
if "%choice%"=="6" (
  start "" "ket_qua_phan_loai"
  goto menu
)
if "%choice%"=="7" (
  "%PY%" gom_cum.py
  goto menu
)
if "%choice%"=="8" (
  "%PY%" phan_loai.py --undo
  goto menu
)
if "%choice%"=="0" exit /b 0
echo Lua chon khong hop le.
goto menu
