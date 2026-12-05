"""
download_data.py - download CSV per kategori dari Kaggle secara otomatis.

Syarat (sekali saja):
1. Punya akun Kaggle, buka halaman kompetisi
   https://www.kaggle.com/competitions/quickdraw-doodle-recognition
   lalu klik "Join Competition" / setujui rules (tanpa ini download ditolak).
2. Login Kaggle dari terminal (paling gampang, lewat browser):  python -m kaggle auth login
   Atau pakai token lama: Kaggle -> Settings -> API -> Create New Token -> taruh kaggle.json di
   C:\\Users\\<nama>\\.kaggle\\kaggle.json
3. pip install kaggle

Lalu jalankan:  python download_data.py
"""
import subprocess
import sys

import config
from data_loader import cari_file


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kat in config.CATEGORIES:
        if cari_file(kat):
            print(f"[sudah ada] {kat}")
            continue
        print(f"[download] {kat} ...")
        perintah = [sys.executable, "-m", "kaggle", "competitions", "download",
                    "-c", config.KAGGLE_COMPETITION,
                    "-f", f"train_simplified/{kat}.csv",
                    "-p", str(config.RAW_DIR)]
        hasil = subprocess.run(perintah)
        if hasil.returncode != 0:
            print("\nGagal download. Cek: sudah join kompetisi di Kaggle? kaggle.json sudah di tempatnya?")
            print("Alternatif: download manual file CSV-nya dari tab Data di Kaggle, taruh di", config.RAW_DIR)
            sys.exit(1)
    print("\nSemua file siap di", config.RAW_DIR)


if __name__ == "__main__":
    main()
