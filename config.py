"""
Pengaturan utama proyek Pictionary AI.
Ubah nilai di sini kalau mau ganti kategori, jumlah data, atau parameter model.
"""
from pathlib import Path

# Folder-folder proyek
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"          # file CSV asli dari Kaggle
CACHE_DIR = BASE_DIR / "data" / "cache"      # gambar 28x28 hasil konversi (biar nggak konversi ulang)
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "hasil"              # grafik & angka untuk laporan

# Dataset Kaggle: "Quick, Draw! Doodle Recognition Challenge"
KAGGLE_COMPETITION = "quickdraw-doodle-recognition"

# Kategori yang dipakai (nama harus sama persis dengan nama file di Kaggle: train_simplified/<nama>.csv)
# Sengaja dipilih yang bentuknya cukup beda-beda supaya KNN & Random Forest bisa membedakan.
CATEGORIES = [
    "apple", "banana", "bicycle", "car", "cat",
    "clock", "cup", "fish", "house", "ladder",
    "moon", "star", "sun", "tree", "umbrella",
]

# Nama Indonesia untuk ditampilkan di game
NAMA_INDONESIA = {
    "apple": "apel", "banana": "pisang", "bicycle": "sepeda", "car": "mobil",
    "cat": "kucing", "clock": "jam", "cup": "cangkir", "fish": "ikan",
    "house": "rumah", "ladder": "tangga", "moon": "bulan", "star": "bintang",
    "sun": "matahari", "tree": "pohon", "umbrella": "payung",
}

# Jumlah baris yang dibaca dari tiap CSV (sebelum dibersihkan)
ROWS_PER_CLASS = 4000

# Ukuran gambar (sama seperti versi bitmap resmi Quick, Draw!)
IMG_SIZE = 28

# Ekstraksi fitur HOG
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (4, 4)
HOG_CELLS_PER_BLOCK = (2, 2)

# PCA: jumlah komponen hasil ringkasan fitur
PCA_COMPONENTS = 100

# Pembersihan data dengan Isolation Forest: perkiraan persentase data "aneh" per kelas
ISOLATION_CONTAMINATION = 0.05

# Model
KNN_K_CANDIDATES = [3, 5, 7, 9, 11]
# Tuning Random Forest: semua kombinasi dicoba di data validasi, yang terbaik dipakai
RF_N_ESTIMATORS_CANDIDATES = [100, 200]
RF_MAX_DEPTH_CANDIDATES = [None, 15, 25]

TEST_SIZE = 0.2
RANDOM_STATE = 42
