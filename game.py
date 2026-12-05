"""
game.py - game Pictionary sederhana (tkinter) untuk MENCOBA model.
Pemain menggambar objek yang diminta, AI menebak sambil kamu menggambar.

Jalankan:  python game.py   (setelah train.py selesai)
"""
import random
import tkinter as tk

import config
from prediksi import Penebak

WAKTU = 20          # detik per ronde
UKURAN_KANVAS = 400


class Game:
    def __init__(self, root):
        self.root = root
        self.ai = Penebak()
        self.goresan = []
        self.goresan_aktif = None
        self.skor = 0
        self.ronde = 0
        self.sisa = WAKTU
        self.timer = None
        self.selesai = True

        root.title("Pictionary AI")
        atas = tk.Frame(root, padx=10, pady=8)
        atas.pack(fill="x")
        self.lbl_soal = tk.Label(atas, text="Tekan 'Mulai' untuk main", font=("Arial", 18, "bold"))
        self.lbl_soal.pack(side="left")
        self.lbl_info = tk.Label(atas, text="", font=("Arial", 12))
        self.lbl_info.pack(side="right")

        tengah = tk.Frame(root, padx=10)
        tengah.pack()
        self.kanvas = tk.Canvas(tengah, width=UKURAN_KANVAS, height=UKURAN_KANVAS, bg="white",
                                highlightthickness=1, highlightbackground="#999")
        self.kanvas.pack(side="left")
        self.kanvas.bind("<ButtonPress-1>", self.mulai_garis)
        self.kanvas.bind("<B1-Motion>", self.gambar_garis)
        self.kanvas.bind("<ButtonRelease-1>", self.akhir_garis)

        kanan = tk.Frame(tengah, padx=12)
        kanan.pack(side="left", fill="y")
        tk.Label(kanan, text="Tebakan AI", font=("Arial", 13, "bold")).pack(anchor="w")
        self.lbl_tebakan = tk.Label(kanan, text="-", font=("Consolas", 11), justify="left", anchor="w")
        self.lbl_tebakan.pack(anchor="w", pady=6)
        self.lbl_status = tk.Label(kanan, text="", font=("Arial", 13, "bold"), fg="#0a7d3b", wraplength=220)
        self.lbl_status.pack(anchor="w", pady=10)

        bawah = tk.Frame(root, pady=10)
        bawah.pack()
        tk.Button(bawah, text="Mulai / Soal baru", command=self.ronde_baru, width=16).pack(side="left", padx=4)
        tk.Button(bawah, text="Hapus gambar", command=self.hapus, width=14).pack(side="left", padx=4)
        tk.Button(bawah, text="Tebak sekarang", command=self.tebak, width=14).pack(side="left", padx=4)

    # ---------- menggambar ----------
    def mulai_garis(self, e):
        self.goresan_aktif = [[e.x], [e.y]]

    def gambar_garis(self, e):
        if self.goresan_aktif is None:
            return
        x0, y0 = self.goresan_aktif[0][-1], self.goresan_aktif[1][-1]
        self.kanvas.create_line(x0, y0, e.x, e.y, width=6, capstyle="round", smooth=True)
        self.goresan_aktif[0].append(e.x)
        self.goresan_aktif[1].append(e.y)

    def akhir_garis(self, e):
        if self.goresan_aktif:
            self.goresan.append(self.goresan_aktif)
        self.goresan_aktif = None
        self.tebak()

    def hapus(self):
        self.kanvas.delete("all")
        self.goresan = []
        self.lbl_tebakan.config(text="-")

    # ---------- game ----------
    def ronde_baru(self):
        self.hapus()
        self.ronde += 1
        self.soal = random.choice(config.CATEGORIES)
        self.sisa = WAKTU
        self.selesai = False
        self.lbl_soal.config(text=f"Gambar: {config.NAMA_INDONESIA.get(self.soal, self.soal).upper()}")
        self.lbl_status.config(text="")
        if self.timer:
            self.root.after_cancel(self.timer)
        self.hitung_mundur()

    def hitung_mundur(self):
        self.lbl_info.config(text=f"Waktu: {self.sisa} dtk   Skor: {self.skor}/{self.ronde}")
        if self.selesai:
            return
        if self.sisa <= 0:
            self.selesai = True
            self.lbl_status.config(text=f"Waktu habis! AI belum bisa menebak '{self.soal}'.", fg="#b3261e")
            return
        self.sisa -= 1
        self.timer = self.root.after(1000, self.hitung_mundur)

    def tebak(self):
        if not self.goresan:
            return
        hasil = self.ai.tebak(self.goresan)
        baris = []
        for nama, daftar in hasil.items():
            baris.append(nama)
            for kat, p in daftar:
                baris.append(f"  {config.NAMA_INDONESIA.get(kat, kat):<10} {p:5.0%}")
        self.lbl_tebakan.config(text="\n".join(baris))

        if self.selesai:
            return
        tebakan_utama = hasil[self.ai.model_terbaik][0][0]
        if tebakan_utama == self.soal:
            self.selesai = True
            self.skor += 1
            self.lbl_status.config(
                text=f"Yeay! AI ({self.ai.model_terbaik}) menebak: {config.NAMA_INDONESIA.get(self.soal, self.soal)}",
                fg="#0a7d3b")
            self.lbl_info.config(text=f"Waktu: {self.sisa} dtk   Skor: {self.skor}/{self.ronde}")


if __name__ == "__main__":
    root = tk.Tk()
    Game(root)
    root.mainloop()
