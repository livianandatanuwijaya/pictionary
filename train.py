"""
train.py - alur lengkap: muat data -> pembersihan -> ekstraksi fitur -> training KNN & Random Forest -> evaluasi.

Cara pakai:
    python train.py                 # training utama
    python train.py --eksperimen    # + perbandingan tanpa pembersihan / tanpa HOG (untuk laporan)

Isi alurnya sama dengan notebook UAS_Pictionary_AI.ipynb (notebook = versi yang dikumpulkan,
file ini = versi cepat lewat terminal). Fungsi-fungsi di sini juga dipakai oleh notebook.
"""
import argparse
import json
import time

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from data_loader import muat_semua
from eda import simpan_semua as simpan_eda
from fitur import ekstrak_hog_banyak
from pembersihan import bersihkan


def buat_pipeline_fitur(n_komponen=config.PCA_COMPONENTS):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_komponen, random_state=config.RANDOM_STATE)),
    ])


def bagi_validasi(X_latih, y_latih):
    """Sisihkan 20% data latih sebagai data validasi untuk tuning (data uji tidak disentuh)."""
    return train_test_split(X_latih, y_latih, test_size=0.2, stratify=y_latih, random_state=config.RANDOM_STATE)


def pilih_k_terbaik(X_latih, y_latih):
    """Tuning KNN: pilih k dengan data validasi (20% dari data latih)."""
    X_a, X_v, y_a, y_v = bagi_validasi(X_latih, y_latih)
    hasil = {}
    for k in config.KNN_K_CANDIDATES:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1).fit(X_a, y_a)
        hasil[k] = accuracy_score(y_v, knn.predict(X_v))
        print(f"    k={k:<3} akurasi validasi = {hasil[k]:.4f}")
    k_terbaik = max(hasil, key=hasil.get)
    return k_terbaik, hasil


def buat_rf(n_estimators, max_depth):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  n_jobs=-1, random_state=config.RANDOM_STATE)


def tuning_rf(X_latih, y_latih):
    """Tuning Random Forest: coba semua kombinasi n_estimators x max_depth di data validasi."""
    X_a, X_v, y_a, y_v = bagi_validasi(X_latih, y_latih)
    hasil = {}
    for n in config.RF_N_ESTIMATORS_CANDIDATES:
        for d in config.RF_MAX_DEPTH_CANDIDATES:
            rf = buat_rf(n, d).fit(X_a, y_a)
            akurasi = accuracy_score(y_v, rf.predict(X_v))
            hasil[(n, d)] = akurasi
            print(f"    n_estimators={n:<4} max_depth={str(d):<5} akurasi validasi = {akurasi:.4f}")
    terbaik = max(hasil, key=hasil.get)
    return {"n_estimators": terbaik[0], "max_depth": terbaik[1]}, hasil


def latih_dan_uji(nama, model, X_latih, y_latih, X_uji, y_uji):
    t0 = time.time()
    model.fit(X_latih, y_latih)
    t_latih = time.time() - t0
    t0 = time.time()
    pred = model.predict(X_uji)
    t_prediksi = time.time() - t0
    akurasi = accuracy_score(y_uji, pred)
    f1 = f1_score(y_uji, pred, average="macro")
    print(f"  {nama:<14} akurasi = {akurasi:.4f}  F1-macro = {f1:.4f}  "
          f"(training {t_latih:.1f} dtk, prediksi {t_prediksi:.1f} dtk)")
    return model, pred, {"akurasi": round(float(akurasi), 4),
                         "f1_macro": round(float(f1), 4),
                         "waktu_training_detik": round(t_latih, 2),
                         "waktu_prediksi_detik": round(t_prediksi, 2)}


def simpan_confusion(y_uji, pred, judul, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    cm = confusion_matrix(y_uji, pred, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=config.CATEGORIES).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False, xticks_rotation=45)
    ax.set_title(judul)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def simpan_contoh(X_img, y, path, judul, per_kelas=6):
    k = len(config.CATEGORIES)
    fig, axes = plt.subplots(k, per_kelas, figsize=(per_kelas * 1.1, k * 1.1))
    for i, kat in enumerate(config.CATEGORIES):
        idx = np.where(y == i)[0][:per_kelas]
        for j in range(per_kelas):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(idx):
                ax.imshow(X_img[idx[j]], cmap="gray")
        axes[i, 0].set_title(kat, fontsize=7, loc="left")
    fig.suptitle(judul, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eksperimen", action="store_true",
                        help="bandingkan juga tanpa pembersihan dan tanpa HOG")
    args = parser.parse_args()

    config.MODEL_DIR.mkdir(exist_ok=True)
    config.REPORT_DIR.mkdir(exist_ok=True)
    ringkasan = {"kategori": config.CATEGORIES}

    print("1) Memuat data dari Kaggle CSV ...")
    X_img, y, recognized, info = muat_semua()
    print(f"   total {len(y)} gambar")
    ringkasan["jumlah_data_awal"] = int(len(y))
    simpan_contoh(X_img, y, config.REPORT_DIR / "contoh_dataset.png", "Contoh gambar per kategori")

    print("2) Membagi data latih 80% dan data uji 20% ...")
    idx_latih, idx_uji = train_test_split(
        np.arange(len(y)), test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)

    print("3) Ekstraksi fitur HOG ...")
    t0 = time.time()
    X_hog = ekstrak_hog_banyak(X_img)
    print(f"   {X_hog.shape[1]} fitur per gambar ({time.time() - t0:.1f} dtk)")
    ringkasan["jumlah_fitur_hog"] = int(X_hog.shape[1])

    print("4) Pembersihan data latih ...")
    mask, info_bersih = bersihkan(X_img[idx_latih], X_hog[idx_latih], y[idx_latih], recognized[idx_latih])
    for k, v in info_bersih.items():
        print(f"   {k:<26} {v}")
    ringkasan["pembersihan"] = info_bersih
    idx_bersih = idx_latih[mask]
    idx_dibuang = idx_latih[~mask]

    print("   EDA: statistik deskriptif + grafik ...")
    _, teks_insight = simpan_eda(X_img, y, recognized, info, config.REPORT_DIR,
                                 y_latih_awal=y[idx_latih], y_latih_bersih=y[idx_bersih])
    print(teks_insight)
    simpan_contoh(X_img[idx_dibuang], y[idx_dibuang], config.REPORT_DIR / "contoh_data_dibuang.png",
                  "Contoh gambar yang dibuang saat pembersihan")

    print("5) Standardisasi + PCA ...")
    pipe_fitur = buat_pipeline_fitur()
    X_latih = pipe_fitur.fit_transform(X_hog[idx_bersih])
    X_uji = pipe_fitur.transform(X_hog[idx_uji])
    y_latih, y_uji = y[idx_bersih], y[idx_uji]
    var = float(pipe_fitur.named_steps["pca"].explained_variance_ratio_.sum())
    print(f"   {config.PCA_COMPONENTS} komponen menyimpan {var:.1%} variasi data")
    ringkasan["pca_variasi_tersimpan"] = round(var, 4)

    print("6) Memilih k terbaik untuk KNN ...")
    k_terbaik, hasil_k = pilih_k_terbaik(X_latih, y_latih)
    print(f"   k terbaik = {k_terbaik}")
    ringkasan["knn_validasi_k"] = {str(k): round(v, 4) for k, v in hasil_k.items()}
    ringkasan["knn_k_terbaik"] = int(k_terbaik)

    print("7) Tuning Random Forest ...")
    rf_terbaik, hasil_rf = tuning_rf(X_latih, y_latih)
    print(f"   parameter terbaik = {rf_terbaik}")
    ringkasan["rf_validasi"] = {f"n_estimators={n}, max_depth={d}": round(v, 4) for (n, d), v in hasil_rf.items()}
    ringkasan["rf_parameter_terbaik"] = rf_terbaik

    print("8) Training akhir dan evaluasi di data uji ...")
    knn = KNeighborsClassifier(n_neighbors=k_terbaik, weights="distance", n_jobs=-1)
    rf = buat_rf(**rf_terbaik)
    knn, pred_knn, h_knn = latih_dan_uji("KNN", knn, X_latih, y_latih, X_uji, y_uji)
    rf, pred_rf, h_rf = latih_dan_uji("Random Forest", rf, X_latih, y_latih, X_uji, y_uji)
    ringkasan["hasil"] = {"KNN": h_knn, "Random Forest": h_rf}
    ringkasan["jumlah_data"] = {"latih_setelah_bersih": int(len(y_latih)), "uji": int(len(y_uji))}

    for nama, pred, file in (("KNN", pred_knn, "knn"), ("Random Forest", pred_rf, "rf")):
        teks = classification_report(y_uji, pred, target_names=config.CATEGORIES, digits=4, zero_division=0)
        (config.REPORT_DIR / f"laporan_{file}.txt").write_text(teks, encoding="utf-8")
        simpan_confusion(y_uji, pred, f"Confusion matrix {nama}", config.REPORT_DIR / f"confusion_{file}.png")

    if args.eksperimen:
        print("9) Eksperimen pembanding ...")
        eksperimen = {}
        # a) piksel mentah, tanpa pembersihan
        pipe_px = buat_pipeline_fitur()
        Xa = pipe_px.fit_transform(X_img[idx_latih].reshape(len(idx_latih), -1).astype(np.float32))
        Xb = pipe_px.transform(X_img[idx_uji].reshape(len(idx_uji), -1).astype(np.float32))
        # b) HOG, tanpa pembersihan
        pipe_h = buat_pipeline_fitur()
        Xc = pipe_h.fit_transform(X_hog[idx_latih])
        Xd = pipe_h.transform(X_hog[idx_uji])
        skenario = {
            "Piksel mentah, tanpa pembersihan": (Xa, y[idx_latih], Xb),
            "HOG + PCA, tanpa pembersihan": (Xc, y[idx_latih], Xd),
        }
        for nama_s, (Xl, yl, Xu) in skenario.items():
            print(f"  [{nama_s}]")
            _, _, hk = latih_dan_uji("KNN", KNeighborsClassifier(n_neighbors=k_terbaik, weights="distance", n_jobs=-1), Xl, yl, Xu, y_uji)
            _, _, hr = latih_dan_uji("Random Forest", buat_rf(**rf_terbaik), Xl, yl, Xu, y_uji)
            eksperimen[nama_s] = {"KNN": hk["akurasi"], "Random Forest": hr["akurasi"],
                                  "KNN_f1_macro": hk["f1_macro"], "Random Forest_f1_macro": hr["f1_macro"]}
        eksperimen["HOG + PCA + pembersihan (utama)"] = {"KNN": h_knn["akurasi"], "Random Forest": h_rf["akurasi"],
                                                         "KNN_f1_macro": h_knn["f1_macro"], "Random Forest_f1_macro": h_rf["f1_macro"]}
        ringkasan["eksperimen"] = eksperimen

        nama_s = list(eksperimen)
        x = np.arange(len(nama_s))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(x - 0.2, [eksperimen[s]["KNN"] for s in nama_s], 0.4, label="KNN")
        ax.bar(x + 0.2, [eksperimen[s]["Random Forest"] for s in nama_s], 0.4, label="Random Forest")
        ax.set_xticks(x, nama_s, fontsize=8)
        ax.set_ylabel("Akurasi data uji")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title("Pengaruh ekstraksi fitur dan pembersihan data")
        fig.tight_layout()
        fig.savefig(config.REPORT_DIR / "perbandingan_eksperimen.png", dpi=150)
        plt.close(fig)

    terbaik = "KNN" if h_knn["f1_macro"] >= h_rf["f1_macro"] else "Random Forest"
    ringkasan["model_terbaik"] = terbaik
    joblib.dump(pipe_fitur, config.MODEL_DIR / "pipeline_fitur.joblib")
    joblib.dump(knn, config.MODEL_DIR / "knn.joblib")
    joblib.dump(rf, config.MODEL_DIR / "random_forest.joblib", compress=3)
    (config.MODEL_DIR / "info.json").write_text(json.dumps(
        {"kategori": config.CATEGORIES, "model_terbaik": terbaik}, indent=2), encoding="utf-8")
    (config.REPORT_DIR / "ringkasan.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSelesai. Model terbaik: {terbaik}")
    print(f"Model disimpan di  : {config.MODEL_DIR}")
    print(f"Hasil untuk laporan: {config.REPORT_DIR}")


if __name__ == "__main__":
    matplotlib.use("Agg")   # simpan grafik ke file saja, tanpa membuka jendela
    main()
