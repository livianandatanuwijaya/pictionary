"""
download_quickdraw_gcs.py - alternatif download dataset TANPA Kaggle.

Mengambil data Quick, Draw! dari server resmi Google (publik, tidak perlu login),
mengambil ROWS_PER_CLASS baris pertama tiap kategori, lalu menyimpannya sebagai
data/raw/<kategori>.csv dengan kolom yang sama seperti CSV Kaggle (drawing, recognized, ...).

Jalankan:  python download_quickdraw_gcs.py
Setelah itu lanjut:  python train.py
"""
import csv
import json
import urllib.request

import config
from data_loader import cari_file

URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{nama}.ndjson"
KOLOM = ["countrycode", "drawing", "key_id", "recognized", "timestamp", "word"]


def unduh(kategori):
    tujuan = config.RAW_DIR / f"{kategori}.csv"
    url = URL.format(nama=kategori.replace(" ", "%20"))
    n = 0
    with urllib.request.urlopen(url, timeout=60) as resp, open(tujuan, "w", newline="", encoding="utf-8") as f:
        tulis = csv.writer(f)
        tulis.writerow(KOLOM)
        for baris in resp:                      # dibaca per baris, berhenti setelah cukup
            d = json.loads(baris)
            tulis.writerow([d.get("countrycode", ""), json.dumps(d["drawing"]), d.get("key_id", ""),
                            d.get("recognized", True), d.get("timestamp", ""), d.get("word", kategori)])
            n += 1
            if n >= config.ROWS_PER_CLASS:
                break
    return n


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kat in config.CATEGORIES:
        if cari_file(kat):
            print(f"[sudah ada] {kat}")
            continue
        print(f"[download] {kat} ...", end=" ", flush=True)
        try:
            print(f"{unduh(kat)} baris")
        except Exception as e:
            print(f"\nGagal untuk '{kat}': {e}")
            return
    print("\nSemua file siap di", config.RAW_DIR)


if __name__ == "__main__":
    main()
