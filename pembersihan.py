"""
pembersihan.py - membersihkan data latih sebelum training.

Langkah:
1. buang gambar yang 'recognized = False' (gagal ditebak di game aslinya)
2. buang gambar kosong / hampir kosong
3. buang gambar duplikat
4. buang outlier per kategori dengan Isolation Forest
"""
import numpy as np
from sklearn.ensemble import IsolationForest

import config


def bersihkan(X_img, X_fitur, y, recognized):
    """
    X_img    : gambar (N, 28, 28)
    X_fitur  : fitur HOG (N, F) - dipakai Isolation Forest
    y        : label
    recognized: boolean dari dataset
    Return: mask (True = dipakai) dan ringkasan jumlah data yang dibuang.
    """
    n = len(y)
    mask = np.ones(n, dtype=bool)
    ringkasan = {"awal": n}

    # 1. recognized
    buang = ~recognized & mask
    mask &= recognized
    ringkasan["tidak_recognized"] = int(buang.sum())

    # 2. gambar kosong (piksel menyala < 2%) atau terlalu penuh (> 60%)
    terisi = (X_img > 50).mean(axis=(1, 2))
    kosong = ((terisi < 0.02) | (terisi > 0.60)) & mask
    mask &= ~kosong
    ringkasan["kosong_atau_penuh"] = int(kosong.sum())

    # 3. duplikat (gambar persis sama)
    _, idx_unik = np.unique(X_img.reshape(n, -1), axis=0, return_index=True)
    unik = np.zeros(n, dtype=bool)
    unik[idx_unik] = True
    dup = ~unik & mask
    mask &= unik
    ringkasan["duplikat"] = int(dup.sum())

    # 4. Isolation Forest per kategori
    outlier_total = 0
    for kelas in np.unique(y):
        idx = np.where((y == kelas) & mask)[0]
        if len(idx) < 50:
            continue
        iso = IsolationForest(
            contamination=config.ISOLATION_CONTAMINATION,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        hasil = iso.fit_predict(X_fitur[idx])   # -1 = outlier, 1 = normal
        idx_outlier = idx[hasil == -1]
        mask[idx_outlier] = False
        outlier_total += len(idx_outlier)
    ringkasan["outlier_isolation_forest"] = outlier_total
    ringkasan["akhir"] = int(mask.sum())
    return mask, ringkasan
