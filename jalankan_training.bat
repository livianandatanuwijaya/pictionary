@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================
echo   Pictionary AI - install, download dataset, training
echo ===================================================
echo.

echo [1/4] Cek Python ...
python --version
if errorlevel 1 (
    echo Python tidak ditemukan. Install Python dari python.org dan centang "Add Python to PATH".
    goto selesai
)

echo.
echo [2/4] Install library ...
python -m pip install -r requirements.txt
if errorlevel 1 goto gagal

echo.
echo [3/4] Download dataset dari Kaggle ...
python download_data.py
if errorlevel 1 (
    echo.
    echo Download gagal. Kemungkinan belum login Kaggle atau belum Join Competition.
    echo Pastikan sudah klik "Join Competition" di:
    echo   https://www.kaggle.com/competitions/quickdraw-doodle-recognition/rules
    echo Sekarang kita coba login Kaggle lewat browser ...
    python -m kaggle auth login
    python download_data.py
    if errorlevel 1 goto gagal
)

echo.
echo [4/4] Training (bisa belasan menit, jangan ditutup) ...
python train.py --eksperimen
if errorlevel 1 goto gagal

echo.
echo SELESAI. Hasil untuk laporan ada di folder "hasil", model di folder "models".
goto selesai

:gagal
echo.
echo Ada langkah yang gagal. Screenshot pesan error di atas lalu kirim ke Claude.

:selesai
echo.
pause
