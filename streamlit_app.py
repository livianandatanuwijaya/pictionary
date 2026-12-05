"""
streamlit_app.py - versi Streamlit dari Pictionary AI.

Alur sama seperti versi web Flask, tapi front-end dan back-end jadi satu aplikasi Python:
  kanvas Streamlit -> goresan -> Penebak (28x28 -> HOG -> scaler+PCA -> KNN & RF) -> tampil -> cek soal -> skor

Jalankan lokal (setelah train.py selesai):
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""
import random
import time

import streamlit as st
from streamlit_drawable_canvas import st_canvas

import config
from prediksi import Penebak

WAKTU = 20
UKURAN = 400

st.set_page_config(page_title="Pictionary AI", layout="wide")


@st.cache_resource(show_spinner="Memuat model ...")
def muat_ai():
    return Penebak()


try:
    ai = muat_ai()
except FileNotFoundError:
    st.error("Folder models/ belum ada. Jalankan `python train.py` dulu, lalu buka ulang aplikasi ini.")
    st.stop()


def goresan_dari_json(objek):
    """
    Ubah objek kanvas (Fabric.js) jadi [[xs, ys], ...] yang dibaca Penebak.
    Tiap goresan bebas berupa 'path' berisi perintah M/L/Q; titik akhir tiap perintah diambil.
    """
    hasil = []
    for o in objek or []:
        if str(o.get("type", "")).lower() != "path":
            continue
        sx, sy = o.get("scaleX", 1) or 1, o.get("scaleY", 1) or 1
        w, h = o.get("width", 0), o.get("height", 0)
        left, top = o.get("left", 0), o.get("top", 0)
        # pusat objek di kanvas (tergantung titik acuan left/top atau center)
        cx = left if o.get("originX", "left") == "center" else left + w * sx / 2
        cy = top if o.get("originY", "top") == "center" else top + h * sy / 2
        po = o.get("pathOffset") or {}
        ox, oy = po.get("x", w / 2), po.get("y", h / 2)
        xs, ys = [], []
        for cmd in o.get("path") or []:
            if len(cmd) < 3:
                continue
            xs.append(cx + (cmd[-2] - ox) * sx)
            ys.append(cy + (cmd[-1] - oy) * sy)
        if xs:
            hasil.append([xs, ys])
    return hasil


# ---------- state permainan ----------
S = st.session_state
S.setdefault("ronde", 0)
S.setdefault("skor", 0)
S.setdefault("soal", None)
S.setdefault("deadline", 0.0)
S.setdefault("selesai", True)
S.setdefault("kanvas_id", 0)
S.setdefault("status", ("", ""))


def ronde_baru():
    S.ronde += 1
    S.soal = random.choice(config.CATEGORIES)
    S.deadline = time.time() + WAKTU
    S.selesai = False
    S.kanvas_id += 1
    S.status = ("", "")


def hapus():
    S.kanvas_id += 1


# ---------- tampilan ----------
st.title("Pictionary AI")
atas_kiri, atas_kanan = st.columns([3, 2])
with atas_kiri:
    if S.soal:
        st.header(f"Gambar: {config.NAMA_INDONESIA.get(S.soal, S.soal)}")
    else:
        st.header("Tekan 'Mulai' untuk main")
with atas_kanan:
    st.metric("Skor", f"{S.skor}/{S.ronde}")


@st.fragment(run_every=1)
def pewaktu():
    if S.selesai or not S.soal:
        st.caption("Waktu: -")
        return
    sisa = int(S.deadline - time.time())
    if sisa <= 0:
        S.selesai = True
        S.status = ("kalah", f"Waktu habis! AI belum bisa menebak '{config.NAMA_INDONESIA.get(S.soal, S.soal)}'.")
        st.rerun()
    st.caption(f"Waktu: {sisa} dtk")


pewaktu()

kiri, kanan = st.columns([1, 1])
with kiri:
    b1, b2 = st.columns(2)
    b1.button("Mulai / Soal baru", on_click=ronde_baru, type="primary", use_container_width=True)
    b2.button("Hapus gambar", on_click=hapus, use_container_width=True)
    tempat_status = st.empty()
    kanvas = st_canvas(
        stroke_width=6, stroke_color="#14213d", background_color="#ffffff",
        height=UKURAN, width=UKURAN, drawing_mode="freedraw",
        update_streamlit=True, key=f"kanvas_{S.kanvas_id}",
    )

goresan = goresan_dari_json((kanvas.json_data or {}).get("objects"))
hasil = ai.tebak(goresan) if goresan else None

# cek tebakan terhadap soal, update skor
if hasil and not S.selesai and S.soal and time.time() <= S.deadline:
    if hasil[ai.model_terbaik][0][0] == S.soal:
        S.selesai = True
        S.skor += 1
        S.status = ("menang", f"Yeay! AI ({ai.model_terbaik}) menebak: {config.NAMA_INDONESIA.get(S.soal, S.soal)}")
        st.rerun()

jenis, teks = S.status
if jenis == "menang":
    tempat_status.success(teks)
elif jenis == "kalah":
    tempat_status.error(teks)

with kanan:
    st.subheader("Tebakan AI")
    if not hasil:
        st.caption("Mulai menggambar, AI menebak setiap kali satu goresan selesai.")
    else:
        for nama, daftar in hasil.items():
            tanda = " (dipakai untuk menilai)" if nama == ai.model_terbaik else ""
            st.markdown(f"**{nama}**{tanda}")
            for kat, p in daftar:
                st.progress(min(max(p, 0.0), 1.0), text=f"{config.NAMA_INDONESIA.get(kat, kat)}  {p:.0%}")
