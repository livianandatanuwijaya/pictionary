"""
fitur.py - mengubah goresan jadi gambar 28x28, lalu mengekstraksi fitur HOG.

Fungsi gambar_dari_goresan() dipakai untuk DATA KAGGLE dan untuk GAMBAR PEMAIN di game,
supaya dua-duanya diproses dengan cara yang persis sama.
"""
import numpy as np
from PIL import Image, ImageDraw
from skimage.feature import hog

import config

KANVAS = 256      # ukuran kanvas gambar ulang (sama dengan skala data Quick, Draw!)
PADDING = 16      # jarak tepi
TEBAL_GARIS = 16  # ketebalan garis saat digambar ulang


def normalisasi_goresan(goresan):
    """
    Geser & skala goresan supaya muat di kotak 0-255 dan posisinya di tengah.
    goresan = [[xs, ys], [xs, ys], ...]
    """
    semua_x = np.concatenate([np.asarray(g[0], dtype=float) for g in goresan if len(g[0]) > 0])
    semua_y = np.concatenate([np.asarray(g[1], dtype=float) for g in goresan if len(g[1]) > 0])
    min_x, max_x = semua_x.min(), semua_x.max()
    min_y, max_y = semua_y.min(), semua_y.max()
    lebar, tinggi = max_x - min_x, max_y - min_y
    skala = 255.0 / max(lebar, tinggi, 1.0)
    # posisikan di tengah kotak 255x255
    geser_x = (255.0 - lebar * skala) / 2
    geser_y = (255.0 - tinggi * skala) / 2

    hasil = []
    for xs, ys in goresan:
        xs = (np.asarray(xs, dtype=float) - min_x) * skala + geser_x
        ys = (np.asarray(ys, dtype=float) - min_y) * skala + geser_y
        hasil.append((xs, ys))
    return hasil


def gambar_dari_goresan(goresan, ukuran=config.IMG_SIZE):
    """Goresan -> array numpy ukuran (28, 28), nilai 0-255, garis putih di latar hitam."""
    goresan = [g for g in goresan if len(g) >= 2 and len(g[0]) > 0]
    if not goresan:
        return np.zeros((ukuran, ukuran), dtype=np.uint8)

    sisi = KANVAS + 2 * PADDING
    img = Image.new("L", (sisi, sisi), 0)
    draw = ImageDraw.Draw(img)
    for xs, ys in normalisasi_goresan(goresan):
        titik = [(x + PADDING, y + PADDING) for x, y in zip(xs, ys)]
        if len(titik) == 1:
            x, y = titik[0]
            r = TEBAL_GARIS / 2
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        else:
            draw.line(titik, fill=255, width=TEBAL_GARIS, joint="curve")
    img = img.resize((ukuran, ukuran), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def ekstrak_hog(gambar):
    """Satu gambar (28x28) -> vektor fitur HOG."""
    return hog(
        gambar.astype(np.float32) / 255.0,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_PER_CELL,
        cells_per_block=config.HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
    )


def ekstrak_hog_banyak(kumpulan_gambar):
    """Banyak gambar (N, 28, 28) -> matriks fitur (N, jumlah_fitur)."""
    return np.array([ekstrak_hog(g) for g in kumpulan_gambar], dtype=np.float32)
