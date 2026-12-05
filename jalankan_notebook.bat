@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================
echo   Menjalankan notebook UAS_Pictionary_AI.ipynb
echo   (output dan grafik akan tersimpan di file notebook)
echo ===================================================
echo.
python -m pip install -q jupyter nbconvert ipykernel
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 UAS_Pictionary_AI.ipynb
if errorlevel 1 (
    echo.
    echo Ada error. Screenshot pesan di atas lalu kirim ke Claude.
) else (
    echo.
    echo SELESAI. Notebook sudah berisi output, siap dikumpulkan.
)
echo.
pause
