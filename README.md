# Pictionary AI (UAS Kecerdasan Buatan)

Game tebak gambar: kamu menggambar, AI menebak. Model: **KNN** dan **Random Forest**.
Pembersihan data: **Isolation Forest**. Ekstraksi fitur: **HOG + PCA**.
Dataset: Kaggle **Quick, Draw! Doodle Recognition Challenge**.

## Isi folder

| File | Fungsi |
| --- | --- |
| `UAS_Pictionary_AI.ipynb` | **Notebook untuk dikumpulkan**: rumusan masalah, prapemrosesan, EDA, modeling, evaluasi |
| `jalankan_training.bat` | Double-click: install library, download dataset, training (Windows) |
| `config.py` | Semua pengaturan (kategori, jumlah data, parameter model) |
| `download_data.py` | Download CSV dari Kaggle otomatis |
| `data_loader.py` | Membaca CSV dan mengubah goresan jadi gambar 28x28 |
| `pembersihan.py` | Pembersihan data (recognized, gambar kosong, duplikat, Isolation Forest) |
| `eda.py` | Statistik deskriptif + grafik EDA |
| `fitur.py` | Gambar ulang goresan + ekstraksi fitur HOG |
| `train.py` | Tuning + training KNN & Random Forest + evaluasi + grafik (versi terminal dari notebook) |
| `prediksi.py` | Kelas `Penebak` untuk dipakai back-end / game |
| `game.py` | Game sederhana (tkinter) untuk mencoba model |
| `server.py` | **Back-end web** (Flask): menerima goresan, memanggil `Penebak`, mengirim tebakan sebagai JSON |
| `static/index.html` | **Front-end web**: kanvas gambar, timer, skor, tampilan tebakan AI |

## Cara paling cepat (Windows)

1. Buka https://www.kaggle.com/competitions/quickdraw-doodle-recognition lalu klik **Join Competition** (setujui rules).
2. Double-click `jalankan_training.bat`. Kalau diminta login Kaggle, ikuti yang muncul di browser.
3. Setelah selesai, buka `UAS_Pictionary_AI.ipynb` (`jupyter notebook`) lalu **Kernel > Restart & Run All** supaya output notebook terisi.

## Langkah pakai (manual)

### 1. Install library
```
pip install -r requirements.txt
```

### 2. Siapkan dataset (pilih salah satu)

**Cara A, otomatis (disarankan):**
1. Login Kaggle, buka https://www.kaggle.com/competitions/quickdraw-doodle-recognition lalu klik **Join Competition** (setujui rules).
2. Login Kaggle dari terminal: `python -m kaggle auth login` (lewat browser).
   Atau pakai token: Kaggle > Settings > API > **Create New Token**, taruh `kaggle.json` di `C:\Users\<nama-kamu>\.kaggle\`
3. Jalankan `python download_data.py`

**Cara B, manual:** di tab **Data** kompetisi, buka folder `train_simplified`, download file CSV sesuai daftar kategori di `config.py` (apple.csv, banana.csv, ...), taruh semuanya di folder `data/raw/`. File `.zip` tidak perlu diekstrak.

### 3. Training
```
python train.py --eksperimen
```
Hasil:
- `models/` : model yang sudah dilatih
- `hasil/`  : untuk laporan. `ringkasan.json` (semua angka: akurasi, F1-macro, hasil tuning), `laporan_knn.txt`, `laporan_rf.txt` (precision/recall/F1), `confusion_knn.png`, `confusion_rf.png`, `contoh_dataset.png`, `contoh_data_dibuang.png`, `perbandingan_eksperimen.png`, dan file EDA `eda_*.png`, `eda_statistik_per_kategori.csv`, `eda_insight.txt`

Tanpa `--eksperimen` lebih cepat, tapi grafik perbandingan tidak dibuat.

### 4. Coba main
```
python game.py
```

## Game versi web (front-end + back-end)

Setelah `python train.py` selesai (folder `models/` sudah ada):
```
python server.py
```
Buka http://127.0.0.1:5000 di browser.

Alur permainan:
1. Front-end merekam goresan dari kanvas sebagai `[[xs, ys], ...]`.
2. Setiap satu goresan selesai, goresan dikirim ke back-end lewat `POST /api/tebak`.
3. Back-end memanggil `Penebak` (`prediksi.py`): gambar diubah ke 28x28, diambil fitur HOG, lalu scaler + PCA, sama seperti data latih.
4. KNN dan Random Forest menebak, 3 teratas dikirim balik sebagai JSON dan ditampilkan.
5. Front-end mencocokkan tebakan teratas dari `model_terbaik` dengan soal, lalu memperbarui skor.

### API
| Endpoint | Fungsi |
| --- | --- |
| `GET /api/info` | Daftar kategori, nama Indonesia, dan `model_terbaik` |
| `POST /api/tebak` | Body: `{"goresan": [[xs, ys], ...]}`. Balasan: `{"model_terbaik": "...", "hasil": {"KNN": [{"kategori", "nama", "peluang"}, ...], "Random Forest": [...]}}` |

Contoh:
```
curl -X POST http://127.0.0.1:5000/api/tebak -H "Content-Type: application/json" -d "{\"goresan\": [[[10,50,90],[10,60,10]]]}"
```

## Upload ke GitHub
Folder `data/` dan `models/` sengaja tidak ikut di-commit (ada di `.gitignore`) karena ukurannya besar. Siapa pun yang clone repo ini cukup menjalankan `jalankan_training.bat` (atau `python download_data.py` lalu `python train.py`) untuk membuatnya. Kalau model ingin ikut di-upload, pakai Git LFS karena batas GitHub 100 MB per file.

## Untuk teman back-end / front-end
```python
from prediksi import Penebak
ai = Penebak()
hasil = ai.tebak(goresan)   # goresan = [[xs, ys], [xs, ys], ...] koordinat dari kanvas
# {'KNN': [('cat', 0.8), ...], 'Random Forest': [('cat', 0.6), ...]}
```
Goresan boleh dalam ukuran kanvas berapa pun, nanti otomatis dinormalisasi sama seperti data latih.
