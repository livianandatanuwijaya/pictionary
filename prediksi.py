"""
prediksi.py - memakai model yang sudah dilatih untuk menebak gambar.
Bagian back-end / game cukup import kelas Penebak dari file ini.

Contoh:
    from prediksi import Penebak
    p = Penebak()
    hasil = p.tebak(goresan)   # goresan = [[xs, ys], [xs, ys], ...]
    print(hasil["Random Forest"][0])   # ('cat', 0.82)
"""
import json

import joblib
import numpy as np

import config
from fitur import ekstrak_hog, gambar_dari_goresan


class Penebak:
    def __init__(self):
        info = json.loads((config.MODEL_DIR / "info.json").read_text(encoding="utf-8"))
        self.kategori = info["kategori"]
        self.model_terbaik = info["model_terbaik"]
        self.pipe_fitur = joblib.load(config.MODEL_DIR / "pipeline_fitur.joblib")
        self.model = {
            "KNN": joblib.load(config.MODEL_DIR / "knn.joblib"),
            "Random Forest": joblib.load(config.MODEL_DIR / "random_forest.joblib"),
        }

    def fitur(self, gambar):
        return self.pipe_fitur.transform(ekstrak_hog(gambar).reshape(1, -1))

    def tebak_gambar(self, gambar, top=3):
        """gambar (28x28) -> {nama_model: [(kategori, peluang), ...]}"""
        f = self.fitur(gambar)
        hasil = {}
        for nama, model in self.model.items():
            prob = model.predict_proba(f)[0]
            urut = np.argsort(prob)[::-1][:top]
            hasil[nama] = [(self.kategori[i], float(prob[i])) for i in urut]
        return hasil

    def tebak(self, goresan, top=3):
        """goresan dari kanvas -> hasil tebakan kedua model"""
        return self.tebak_gambar(gambar_dari_goresan(goresan), top=top)
