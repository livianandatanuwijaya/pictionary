"""
server.py - back-end Pictionary AI (Flask).

Alur:
  front-end kirim goresan -> POST /api/tebak -> Penebak.tebak() (28x28 -> HOG -> scaler+PCA -> KNN & RF)
  -> hasil dikirim balik sebagai JSON.

Jalankan (setelah train.py selesai):
    pip install flask
    python server.py
Lalu buka http://127.0.0.1:5000
"""
import math

from flask import Flask, jsonify, request

import config
from prediksi import Penebak

MAKS_GORESAN = 200       # batas jumlah goresan per permintaan
MAKS_TITIK = 5000        # batas total titik per permintaan

app = Flask(__name__, static_folder="static", static_url_path="/static")

# Model dimuat SEKALI saat server start, bukan tiap permintaan.
penebak = Penebak()


def validasi_goresan(data):
    """
    Pastikan format: [[xs, ys], [xs, ys], ...] dengan len(xs) == len(ys) dan semua angka valid.
    Return (goresan_bersih, pesan_error). Kalau valid, pesan_error = None.
    """
    if not isinstance(data, list) or not data:
        return None, "Goresan kosong."
    if len(data) > MAKS_GORESAN:
        return None, f"Terlalu banyak goresan (maks {MAKS_GORESAN})."

    bersih, total = [], 0
    for g in data:
        if not (isinstance(g, list) and len(g) == 2):
            return None, "Setiap goresan harus berformat [xs, ys]."
        xs, ys = g
        if not (isinstance(xs, list) and isinstance(ys, list)) or len(xs) != len(ys) or not xs:
            return None, "xs dan ys harus berupa list berukuran sama dan tidak kosong."
        total += len(xs)
        if total > MAKS_TITIK:
            return None, f"Terlalu banyak titik (maks {MAKS_TITIK})."
        try:
            xs = [float(v) for v in xs]
            ys = [float(v) for v in ys]
        except (TypeError, ValueError):
            return None, "Koordinat harus berupa angka."
        if not all(math.isfinite(v) for v in xs + ys):
            return None, "Koordinat tidak valid."
        bersih.append([xs, ys])
    return bersih, None


@app.get("/")
def beranda():
    return app.send_static_file("index.html")


@app.get("/api/info")
def info():
    """Daftar kategori, nama Indonesia, dan model terbaik (dipakai front-end untuk memilih soal & mengecek jawaban)."""
    return jsonify({
        "kategori": penebak.kategori,
        "nama_indonesia": {k: config.NAMA_INDONESIA.get(k, k) for k in penebak.kategori},
        "model_terbaik": penebak.model_terbaik,
    })


@app.post("/api/tebak")
def tebak():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Body harus JSON: {\"goresan\": [[xs, ys], ...]}"}), 400

    goresan, error = validasi_goresan(payload.get("goresan"))
    if error:
        return jsonify({"error": error}), 400

    hasil = penebak.tebak(goresan, top=3)
    return jsonify({
        "model_terbaik": penebak.model_terbaik,
        "hasil": {
            nama: [{"kategori": kat, "nama": config.NAMA_INDONESIA.get(kat, kat), "peluang": p}
                   for kat, p in daftar]
            for nama, daftar in hasil.items()
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
