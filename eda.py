"""
eda.py - Exploratory Data Analysis (EDA) untuk dataset Quick, Draw!.

Isi:
- statistik_deskriptif()  : tabel statistik per kategori
- grafik_distribusi_kelas(): jumlah data per kategori (awal vs setelah dibersihkan)
- grafik_recognized()      : persentase gambar recognized=False per kategori
- grafik_jumlah_goresan()  : boxplot jumlah goresan per kategori
- grafik_rasio_terisi()    : boxplot persentase piksel yang terisi per kategori
- grafik_gambar_rata2()    : "gambar rata-rata" tiap kategori
- insight_otomatis()       : kalimat ringkas temuan utama (bantuan untuk menulis laporan)

Semua fungsi grafik mengembalikan figure dan (kalau path diisi) menyimpannya sebagai PNG.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def rasio_terisi(X_img, ambang=50):
    """Persentase piksel yang 'menyala' (bagian gambar yang berisi garis) per gambar."""
    return (X_img > ambang).mean(axis=(1, 2))


def statistik_deskriptif(X_img, y, recognized, info, kategori=config.CATEGORIES):
    """Tabel statistik per kategori."""
    df = pd.DataFrame({
        "kategori": [kategori[i] for i in y],
        "recognized": recognized,
        "jumlah_goresan": info["n_goresan"],
        "jumlah_titik": info["n_titik"],
        "rasio_terisi_persen": rasio_terisi(X_img) * 100,
    })
    tabel = df.groupby("kategori").agg(
        jumlah_data=("recognized", "size"),
        persen_recognized=("recognized", lambda s: round(s.mean() * 100, 2)),
        goresan_rata2=("jumlah_goresan", "mean"),
        goresan_median=("jumlah_goresan", "median"),
        goresan_std=("jumlah_goresan", "std"),
        titik_rata2=("jumlah_titik", "mean"),
        terisi_rata2_persen=("rasio_terisi_persen", "mean"),
    ).round(2)
    return tabel.reindex(kategori), df


def _simpan(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def grafik_distribusi_kelas(y_awal, y_bersih=None, kategori=config.CATEGORIES, path=None):
    x = np.arange(len(kategori))
    awal = np.bincount(y_awal, minlength=len(kategori))
    fig, ax = plt.subplots(figsize=(10, 4))
    if y_bersih is None:
        ax.bar(x, awal, color="#4C72B0")
    else:
        bersih = np.bincount(y_bersih, minlength=len(kategori))
        ax.bar(x - 0.2, awal, 0.4, label="Data latih awal", color="#4C72B0")
        ax.bar(x + 0.2, bersih, 0.4, label="Data latih setelah dibersihkan", color="#DD8452")
        ax.set_ylim(0, awal.max() * 1.2)
        ax.legend(loc="upper center", ncol=2)
    ax.set_xticks(x, kategori, rotation=45)
    ax.set_ylabel("Jumlah gambar")
    ax.set_title("Distribusi jumlah data per kategori")
    return _simpan(fig, path)


def grafik_recognized(y, recognized, kategori=config.CATEGORIES, path=None):
    persen_gagal = [100 * (~recognized[y == i]).mean() for i in range(len(kategori))]
    urut = np.argsort(persen_gagal)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([kategori[i] for i in urut], [persen_gagal[i] for i in urut], color="#C44E52")
    ax.set_ylabel("% recognized = False")
    ax.set_title("Persentase gambar yang gagal ditebak di game asli (recognized = False)")
    ax.tick_params(axis="x", rotation=45)
    return _simpan(fig, path)


def grafik_jumlah_goresan(y, n_goresan, kategori=config.CATEGORIES, path=None, batas_atas=20):
    data = [np.clip(n_goresan[y == i], 0, batas_atas) for i in range(len(kategori))]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(kategori) + 1), kategori, rotation=45)
    ax.set_ylabel("Jumlah goresan")
    ax.set_title("Jumlah goresan per gambar untuk tiap kategori")
    return _simpan(fig, path)


def grafik_rasio_terisi(X_img, y, kategori=config.CATEGORIES, path=None):
    r = rasio_terisi(X_img) * 100
    data = [r[y == i] for i in range(len(kategori))]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(kategori) + 1), kategori, rotation=45)
    ax.set_ylabel("% piksel terisi")
    ax.set_title("Seberapa 'penuh' gambar (persentase piksel terisi) per kategori")
    return _simpan(fig, path)


def grafik_gambar_rata2(X_img, y, kategori=config.CATEGORIES, path=None):
    kolom = 5
    baris = int(np.ceil(len(kategori) / kolom))
    fig, axes = plt.subplots(baris, kolom, figsize=(kolom * 2, baris * 2.2))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(kategori):
            ax.imshow(X_img[y == i].mean(axis=0), cmap="magma")
            ax.set_title(kategori[i], fontsize=9)
    fig.suptitle("Gambar rata-rata tiap kategori")
    return _simpan(fig, path)


def insight_otomatis(tabel):
    """Kalimat ringkas dari tabel statistik (tetap perlu dibaca & diolah lagi untuk laporan)."""
    t = tabel
    baris = [
        f"- Jumlah data per kategori: min {int(t.jumlah_data.min())}, maks {int(t.jumlah_data.max())} "
        f"-> {'seimbang' if t.jumlah_data.max() - t.jumlah_data.min() <= 0.05 * t.jumlah_data.max() else 'tidak seimbang'}.",
        f"- Recognized paling rendah: {t.persen_recognized.idxmin()} ({t.persen_recognized.min():.1f}%), "
        f"paling tinggi: {t.persen_recognized.idxmax()} ({t.persen_recognized.max():.1f}%).",
        f"- Goresan rata-rata terbanyak: {t.goresan_rata2.idxmax()} ({t.goresan_rata2.max():.1f}), "
        f"tersedikit: {t.goresan_rata2.idxmin()} ({t.goresan_rata2.min():.1f}).",
        f"- Gambar paling 'penuh': {t.terisi_rata2_persen.idxmax()} ({t.terisi_rata2_persen.max():.1f}% piksel terisi), "
        f"paling 'kosong': {t.terisi_rata2_persen.idxmin()} ({t.terisi_rata2_persen.min():.1f}%).",
    ]
    return "\n".join(baris)


def simpan_semua(X_img, y, recognized, info, folder, y_latih_awal=None, y_latih_bersih=None):
    """Dipakai train.py: simpan tabel + semua grafik EDA ke folder hasil/."""
    tabel, _ = statistik_deskriptif(X_img, y, recognized, info)
    tabel.to_csv(folder / "eda_statistik_per_kategori.csv", encoding="utf-8")
    if y_latih_awal is not None:
        grafik_distribusi_kelas(y_latih_awal, y_latih_bersih, path=folder / "eda_distribusi_kelas.png")
    else:
        grafik_distribusi_kelas(y, path=folder / "eda_distribusi_kelas.png")
    grafik_recognized(y, recognized, path=folder / "eda_recognized.png")
    grafik_jumlah_goresan(y, info["n_goresan"], path=folder / "eda_jumlah_goresan.png")
    grafik_rasio_terisi(X_img, y, path=folder / "eda_rasio_terisi.png")
    grafik_gambar_rata2(X_img, y, path=folder / "eda_gambar_rata2.png")
    plt.close("all")
    teks = insight_otomatis(tabel)
    (folder / "eda_insight.txt").write_text(teks, encoding="utf-8")
    return tabel, teks
