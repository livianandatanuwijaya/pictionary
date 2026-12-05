"""
data_loader.py - membaca file CSV dari Kaggle (Quick, Draw! Doodle Recognition Challenge).

Taruh file CSV di folder data/raw, contoh: data/raw/cat.csv, data/raw/apple.csv, ...
(file .csv.zip juga bisa langsung dibaca).
"""
import json
import numpy as np
import pandas as pd

import config
from fitur import gambar_dari_goresan


def cari_file(kategori):
    # Kaggle kadang menyimpan file di subfolder data/raw/train_simplified/, jadi dua-duanya dicek
    for folder in (config.RAW_DIR, config.RAW_DIR / "train_simplified"):
        for nama in (f"{kategori}.csv", f"{kategori}.csv.zip", f"{kategori.replace(' ', '_')}.csv"):
            path = folder / nama
            if path.exists():
                return path
    return None


def muat_kategori(kategori, jumlah=config.ROWS_PER_CLASS):
    """
    Baca satu kategori -> (gambar, recognized, info).
    info = jumlah goresan & jumlah titik per gambar (dipakai untuk EDA).
    Hasil disimpan di cache supaya cepat saat dijalankan ulang.
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = config.CACHE_DIR / f"{kategori}_{jumlah}_v2.npz"
    if cache.exists():
        isi = np.load(cache)
        return isi["gambar"], isi["recognized"], {"n_goresan": isi["n_goresan"], "n_titik": isi["n_titik"]}

    path = cari_file(kategori)
    if path is None:
        raise FileNotFoundError(
            f"File untuk kategori '{kategori}' belum ada. Download '{kategori}.csv' dari folder "
            f"train_simplified di Kaggle lalu taruh di {config.RAW_DIR}"
        )

    df = pd.read_csv(path, nrows=jumlah)
    if "drawing" not in df.columns:
        raise ValueError(f"Kolom 'drawing' tidak ditemukan di {path.name}. Kolom yang ada: {list(df.columns)}")

    semua_goresan = [json.loads(d) for d in df["drawing"]]
    gambar = np.stack([gambar_dari_goresan(g) for g in semua_goresan])
    n_goresan = np.array([len(g) for g in semua_goresan], dtype=np.int32)
    n_titik = np.array([sum(len(s[0]) for s in g) for g in semua_goresan], dtype=np.int32)
    if "recognized" in df.columns:
        recognized = df["recognized"].astype(str).str.lower().eq("true").to_numpy()
    else:
        recognized = np.ones(len(df), dtype=bool)

    np.savez_compressed(cache, gambar=gambar, recognized=recognized, n_goresan=n_goresan, n_titik=n_titik)
    return gambar, recognized, {"n_goresan": n_goresan, "n_titik": n_titik}


def muat_semua(kategori_list=config.CATEGORIES):
    """Gabungkan semua kategori -> X (N,28,28), y (N,), recognized (N,), info (dict berisi array (N,))."""
    X, y, rec, n_gor, n_tit = [], [], [], [], []
    for idx, kat in enumerate(kategori_list):
        g, r, info = muat_kategori(kat)
        X.append(g)
        y.append(np.full(len(g), idx))
        rec.append(r)
        n_gor.append(info["n_goresan"])
        n_tit.append(info["n_titik"])
        print(f"  {kat:<10} {len(g):>6} gambar")
    info = {"n_goresan": np.concatenate(n_gor), "n_titik": np.concatenate(n_tit)}
    return np.concatenate(X), np.concatenate(y), np.concatenate(rec), info
