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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;600;800&display=swap');
html, body, [class*="st-"], .stApp { font-family: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif; }
.stApp {
  background-color: #eef2f6;
  background-image: linear-gradient(#d5dde7 1px, transparent 1px), linear-gradient(90deg, #d5dde7 1px, transparent 1px);
  background-size: 24px 24px;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 1020px; padding-top: 2rem; }
.judul { font-size: 1rem; font-weight: 600; color: #55627a; margin: 0; }
.soal { font-size: clamp(2.2rem, 6vw, 3.6rem); font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; color: #14213d; margin: .1em 0 .3em; }
.soal mark { background: #ffd23f; color: #14213d; padding: 0 .2em; border-radius: 3px; }
.skor { text-align: right; line-height: 1; }
.skor b { display: block; font-size: 2.6rem; font-weight: 800; color: #14213d; }
.skor span { color: #55627a; font-size: .95rem; }
.waktu { font-variant-numeric: tabular-nums; font-weight: 600; color: #14213d; }
.waktu .bar { height: 10px; background: #d5dde7; border-radius: 99px; overflow: hidden; margin-top: 6px; }
.waktu .bar i { display: block; height: 100%; background: #2f5bff; transition: width 1s linear; }
.waktu.genting { color: #c4332b; }
.waktu.genting .bar i { background: #c4332b; }
.banner { border: 2px solid #14213d; border-radius: 6px; padding: 12px 16px; font-weight: 600; margin: 10px 0; }
.banner.menang { background: #dff5ea; color: #136b46; border-color: #1b8a5a; }
.banner.kalah { background: #fde8e6; color: #9c2a24; border-color: #c4332b; }
.kartu { background: #ffffff; border: 2px solid #14213d; border-radius: 6px; padding: 16px 18px; }
.kartu h3 { margin: 0 0 10px; font-size: 1.1rem; font-weight: 800; }
.kosong { color: #55627a; margin: 0; }
.model + .model { margin-top: 18px; }
.model-nama { font-weight: 600; margin-bottom: 6px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.lencana { font-size: .75rem; background: #ffd23f; padding: 1px 8px; border-radius: 99px; font-weight: 600; }
.baris { display: grid; grid-template-columns: 5.5em 1fr 3em; gap: 8px; align-items: center; margin: 6px 0; font-size: .95rem; }
.baris span:last-child { text-align: right; color: #55627a; font-variant-numeric: tabular-nums; }
.batang { height: 14px; background: #d5dde7; border-radius: 3px; overflow: hidden; }
.batang i { display: block; height: 100%; background: #2f5bff; }
.baris.cocok span:first-child { font-weight: 800; }
.baris.cocok .batang i { background: #1b8a5a; }
div[data-testid="stVerticalBlockBorderWrapper"] { border: 2px solid #14213d !important; border-radius: 6px; background: #ffffff; box-shadow: 6px 6px 0 #14213d; }
.stButton > button { font-weight: 600; border: 2px solid #14213d; border-radius: 6px; }
.stButton > button[kind="primary"] { border-color: #2f5bff; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html_model(nama, daftar, terbaik, soal):
    """Satu blok model: nama + 3 bar tebakan. Tebakan yang cocok dengan soal diberi warna hijau."""
    lencana = '<span class="lencana">dipakai untuk menilai</span>' if nama == terbaik else ""
    isi = "".join(
        f'<div class="baris{" cocok" if kat == soal else ""}"><span>{config.NAMA_INDONESIA.get(kat, kat)}</span>'
        f'<div class="batang"><i style="width:{min(max(p, 0.0), 1.0) * 100:.0f}%"></i></div><span>{p:.0%}</span></div>'
        for kat, p in daftar)
    return f'<div class="model"><div class="model-nama">{nama}{lencana}</div>{isi}</div>'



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
st.markdown('<p class="judul">Pictionary AI</p>', unsafe_allow_html=True)
atas_kiri, atas_kanan = st.columns([4, 1])
with atas_kiri:
    if S.soal:
        nama_soal = config.NAMA_INDONESIA.get(S.soal, S.soal)
        st.markdown(f'<div class="soal">Gambar: <mark>{nama_soal}</mark></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="soal">Siap main?</div>', unsafe_allow_html=True)

    @st.fragment(run_every=1)
    def pewaktu():
        if S.selesai or not S.soal:
            return
        sisa = int(S.deadline - time.time())
        if sisa <= 0:
            S.selesai = True
            S.status = ("kalah", f"Waktu habis! AI belum bisa menebak '{config.NAMA_INDONESIA.get(S.soal, S.soal)}'.")
            st.rerun()
        genting = " genting" if sisa <= 5 else ""
        persen = max(0, min(100, sisa / WAKTU * 100))
        st.markdown(f'<div class="waktu{genting}">Sisa waktu {sisa} dtk<div class="bar"><i style="width:{persen:.0f}%"></i></div></div>',
                    unsafe_allow_html=True)

    pewaktu()
with atas_kanan:
    st.markdown(f'<div class="skor"><b>{S.skor}/{S.ronde}</b><span>skor</span></div>', unsafe_allow_html=True)

kiri, kanan = st.columns([1, 1])
with kiri:
    b1, b2 = st.columns(2)
    b1.button("Mulai / Soal baru", on_click=ronde_baru, type="primary", use_container_width=True)
    b2.button("Hapus gambar", on_click=hapus, use_container_width=True)
    tempat_status = st.empty()
    with st.container(border=True):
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
if jenis:
    tempat_status.markdown(f'<div class="banner {jenis}">{teks}</div>', unsafe_allow_html=True)

with kanan:
    if not hasil:
        isi = '<p class="kosong">Mulai menggambar. AI menebak setiap kali satu goresan selesai.</p>'
    else:
        isi = "".join(html_model(n, d, ai.model_terbaik, S.soal) for n, d in hasil.items())
    st.markdown(f'<div class="kartu"><h3>Tebakan AI</h3>{isi}</div>', unsafe_allow_html=True)
