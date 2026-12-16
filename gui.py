"""
GUI RAG Dalkarhutla: tkinter + CustomTkinter (kartu membulat, tema terang).

Jalankan (setelah `python ingest.py` minimal sekali):
    python gui.py
"""
import queue
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

import customtkinter as ctk
import numpy as np
import tkintermapview
from PIL import Image, ImageColor, ImageDraw, ImageTk

from rag.config import CHAT_MODEL, FILE_ENV, FOLDER_PROJEK, Pengaturan
from rag.exceptions import RagError
from rag.hotspot import DataHotspot, medan_api_asap
from rag.koneksi import buat_asisten
from rag.models import FilterCari
from rag.peta import AMBANG_ZONA, DataPeta, medan_risiko
from rag.riwayat import FILE_RIWAYAT, PenyimpanRiwayat, Sesi

ASET = Path(__file__).parent / "assets"
FONT = "Segoe UI"
LATAR, KARTU, SUB, GARIS = "#e9eef7", "#fafbfe", "#f0f4fb", "#dde4f0"
BIRU, BIRU_GELAP, NAVY, TEKS, REDUP = "#2f6fe4", "#2459c2", "#34528a", "#1f2a44", "#6b7a99"
HIJAU, KUNING, MERAH = "#22b455", "#f5a524", "#d93025"
CONTOH = [
    "Siapa yang bertanggung jawab atas karhutla di tingkat kabupaten/kota?",
    "Provinsi mana yang diprediksi paling berisiko karhutla pada 2028?",
    "Mitigasi untuk provinsi berisiko tertinggi 2027, beserta dasar hukumnya?",
]
NAMA_TAMPIL = {"prediksi_xgboost": "Prediksi XGBoost", "cluster_hdbscan": "Cluster HDBSCAN"}
IKON_JENIS = {"lampiran": "folder", "pasal": "doc", "pembukaan": "book", "penutup": "flag",
              "prediksi_xgboost": "chart", "cluster_hdbscan": "layers"}

WARNA_RISIKO = {"Rendah": "#22b455", "Sedang": "#f2d024", "Tinggi": "#ef6c00", "Sangat Tinggi": "#d93025"}
WARNA_ZONA = ["#3a9d2f", "#7ac70c", "#fadc00", "#ff9500", "#ff4500", "#cc0000"]  # sama banyak dengan AMBANG_ZONA
TEMBUS = [90, 120, 140, 160, 175, 190]  # per lapis, 0 transparan penuh dan 255 padat; makin panas makin pekat
# baris 0 = di bawah ambang pertama (transparan), baris berikutnya = warna tiap lapis
WARNA_RGBA = np.array([(0, 0, 0, 0)] + [(*ImageColor.getrgb(w), a) for w, a in zip(WARNA_ZONA, TEMBUS)], dtype=np.uint8)

# tampilan "kebakaran" untuk mode hotspot (titik panas harian): nyala api dari merah tua ke putih-kuning,
# asap satu warna abu-kecoklatan yang makin pekat (alpha) kalau medannya makin tebal
API_UNGKAP = [0.0, 0.25, 0.5, 0.72, 0.88, 1.0]
API_WARNA_RGB = np.array([ImageColor.getrgb(w) for w in
                          ("#1a0000", "#5c0f00", "#c23b00", "#ff8c00", "#ffd400", "#fff3b0")])
ASAP_RGB = ImageColor.getrgb("#443c35")


def warnai_api(api):
    """Medan nyala (0..1) -> gambar RGBA: merah tua di tepi, makin menyala (jingga-kuning-putih) di inti."""
    r = np.interp(api, API_UNGKAP, API_WARNA_RGB[:, 0])
    g = np.interp(api, API_UNGKAP, API_WARNA_RGB[:, 1])
    b = np.interp(api, API_UNGKAP, API_WARNA_RGB[:, 2])
    alfa = np.clip(api, 0, 1) ** 0.6 * 255  # pangkat < 1 supaya nyala kecil tetap kelihatan
    return np.stack([r, g, b, alfa], axis=-1).astype(np.uint8)


def warnai_asap(asap):
    """Medan asap (0..1) -> gambar RGBA: satu warna, makin tebal (parah) makin pekat/tidak tembus."""
    rgba = np.empty((*asap.shape, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = ASAP_RGB
    rgba[..., 3] = (np.clip(asap, 0, 1) * 200).astype(np.uint8)
    return rgba
TILE = {
    # nama: (alamat tile, zoom terbesar yang tersedia)
    "Satelit": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", 17),
    "Topografi": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}", 17),
    "Peta": ("https://a.tile.openstreetmap.org/{z}/{x}/{y}.png", 19),
}
NAMA_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September",
              "Oktober", "November", "Desember"]
BULAN_PERTAMA = 10  # data prediksi dimulai November 2026 (indeks bulan 10, tahun 2026)
JUMLAH_BULAN = 120
TAHUN_AWAL_DATA = 2026
TAHUN_AKHIR_DATA = TAHUN_AWAL_DATA + (BULAN_PERTAMA + JUMLAH_BULAN - 1) // 12

BATAS_HIASAN = 690  # tinggi sidebar minimal agar hiasan muat

ctk.set_appearance_mode("light")


def titik_api(cincin, inti):
    """Ikon bulat: cincin dan inti dengan warna masing-masing."""
    besar = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    gambar = ImageDraw.Draw(besar)
    gambar.ellipse((4, 4, 92, 92), outline=cincin, width=12)
    gambar.ellipse((28, 28, 68, 68), fill=inti)
    return ImageTk.PhotoImage(besar.resize((22, 22), Image.LANCZOS))


def ikon(nama, warna, ukuran):
    return ctk.CTkImage(Image.open(ASET / "ikon" / f"{nama}_{warna}.png"), size=(ukuran, ukuran))


class RagApp(ctk.CTk):
    """Jendela utama. Pekerjaan lambat dijalankan di thread agar jendela tidak macet."""

    def __init__(self):
        super().__init__(fg_color=LATAR)
        self.pengaturan = Pengaturan(FILE_ENV)
        self.asisten = None
        self.antrean = queue.Queue()  # pesan dari thread kerja ke jendela
        self.sibuk = False
        self.var_jenis = {}
        self.jawaban = None  # CTkTextbox jawaban yang sedang diisi
        self.jawaban_kosong = False
        self.welcome = None
        self.sumber_terbuka = True
        self.teks_jawaban = []  # potongan jawaban giliran ini, disimpan ke riwayat saat selesai
        self.sumber_jawaban = ""
        try:
            self.penyimpan = PenyimpanRiwayat(FILE_RIWAYAT)
        except RagError as error:
            messagebox.showwarning("Riwayat", f"{error}\nRiwayat tidak akan disimpan.")
            self.penyimpan = PenyimpanRiwayat(None)
        self.sesi = Sesi.baru()
        try:
            self.data_peta = DataPeta(FOLDER_PROJEK)
        except RagError as error:
            messagebox.showwarning("Peta", str(error))
            self.data_peta = None
        try:
            self.data_hotspot = DataHotspot(FOLDER_PROJEK)
        except RagError as error:
            messagebox.showwarning("Hotspot", f"{error}\nTitik panas harian tidak akan tersedia.")
            self.data_hotspot = None
        self.titik_terpilih = None
        self.titik_provinsi = []
        self.mode_peta = "agregat"  # "agregat" (JSON per provinsi/klaster) atau "hotspot" (titik panas harian)
        self.hotspot_mentah = (np.empty(0), np.empty(0), np.empty(0))
        self.tampilan_terakhir = None
        self.waktu_peta = (TAHUN_AWAL_DATA, BULAN_PERTAMA + 1)
        self.font_isi = ctk.CTkFont(FONT, 14)
        self.font_tebal = ctk.CTkFont(FONT, 14, "bold")
        self.tinggi_baris = self.font_isi.metrics("linespace")

        self.title("RAG Dalkarhutla")
        tinggi = min(820, self.winfo_screenheight() - 80)
        lebar = min(1440, self.winfo_screenwidth() - 40)
        self.geometry(f"{lebar}x{tinggi}")
        self.minsize(1280, min(740, tinggi))
        self.siapkan_gaya_ttk()
        self.buat_header()
        isi = ctk.CTkFrame(self, fg_color="transparent")
        isi.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.buat_sidebar(isi)
        self.buat_utama(isi)
        self.buat_peta(isi)
        self.pantau_peta()
        self.tampilkan_selamat_datang()
        self.gambar_peta_sekarang()
        self.muat_daftar()
        self.hubungkan()
        self.after(50, self.baca_antrean)
        self.after(300, self.pasang_ikon_jendela)  # CTk memasang ikon bawaannya di 200 ms pertama

    # ---------- susunan jendela ----------

    def siapkan_gaya_ttk(self):
        """Spinbox dan Combobox memakai ttk yang dikustomisasi agar senada dengan kartu."""
        gaya = ttk.Style(self)
        gaya.theme_use("clam")
        umum = dict(fieldbackground="white", background="white", bordercolor="#d3dbea", lightcolor="white",
                    darkcolor="white", arrowcolor="#3b5b92", foreground=TEKS, padding=5)
        gaya.configure("Modern.TSpinbox", arrowsize=14, **umum)
        gaya.configure("Modern.TCombobox", arrowsize=16, selectbackground="white", selectforeground=TEKS, **umum)
        gaya.map("Modern.TCombobox", fieldbackground=[("readonly", "white")], bordercolor=[("focus", "#3b82f6")])
        gaya.map("Modern.TSpinbox", bordercolor=[("focus", "#3b82f6")])
        self.option_add("*TCombobox*Listbox.font", (FONT, 11))

    def pasang_ikon_jendela(self):
        self.ikon_jendela = tk.PhotoImage(file=str(ASET / "ikon" / "bot.png"))
        self.iconphoto(False, self.ikon_jendela)

    def buat_header(self):
        header = ctk.CTkFrame(self, fg_color=LATAR, corner_radius=0, height=104)
        header.pack(fill="x")
        header.pack_propagate(False)
        seni = ctk.CTkImage(Image.open(ASET / "header.png"), size=(1100, 104))
        ctk.CTkLabel(header, image=seni, text="", fg_color=LATAR).place(relx=1.0, rely=0, anchor="ne")
        ctk.CTkLabel(header, text="Sistem RAG untuk Mitigasi Karhutla di Indonesia", text_color=NAVY,
                     font=ctk.CTkFont(FONT, 19, "bold", slant="italic")).place(x=30, y=24)
        ctk.CTkLabel(header, text="Peta prediksi risiko karhutla dan tanya jawab dengan bantuan AI.", text_color=REDUP,
                     font=ctk.CTkFont(FONT, 13, slant="italic")).place(x=30, y=58)

    def kartu_kecil(self, induk, judul, nama_ikon):
        kartu = ctk.CTkFrame(induk, corner_radius=14, fg_color=SUB)
        kartu.pack(fill="x", padx=4, pady=3)
        baris = ctk.CTkFrame(kartu, fg_color="transparent")
        baris.pack(fill="x", padx=12, pady=(6, 0))
        ctk.CTkLabel(baris, text="", image=ikon(nama_ikon, "gelap", 20), width=22).pack(side="left")
        ctk.CTkLabel(baris, text=judul, text_color=TEKS, font=ctk.CTkFont(FONT, 13, "bold")).pack(side="left", padx=6)
        return kartu

    def baris_info(self, kartu, judul, nama_ikon, isi, warna_pil, warna_teks):
        baris = ctk.CTkFrame(kartu, fg_color="transparent")
        baris.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(baris, text="", image=ikon(nama_ikon, "gelap", 20), width=22).pack(side="left")
        ctk.CTkLabel(baris, text=judul, text_color=TEKS, font=ctk.CTkFont(FONT, 13)).pack(side="left", padx=6)
        pil = ctk.CTkLabel(baris, text=isi, corner_radius=10, height=24, fg_color=warna_pil, text_color=warna_teks,
                           font=ctk.CTkFont(FONT, 12, "bold"))
        pil.pack(side="right")
        return pil

    def buat_sidebar(self, induk):
        samping = ctk.CTkFrame(induk, width=340, corner_radius=22, fg_color=KARTU, border_width=1, border_color=GARIS)
        samping.pack(side="left", fill="y", padx=(0, 14))
        samping.pack_propagate(False)

        # dipasang dari bawah: hiasan paling bawah, lalu tombol API key
        hiasan = ctk.CTkImage(Image.open(ASET / "hiasan.png"), size=(290, 56))
        self.hiasan = ctk.CTkLabel(samping, image=hiasan, text="")
        self.hiasan.pack(side="bottom", pady=(0, 6))
        self.hiasan_tampil = True
        self.tombol_key = ctk.CTkButton(samping, text="Pengaturan API Key", image=ikon("kunci", "putih", 20),
                                        compound="left", height=40, corner_radius=14, fg_color=BIRU,
                                        hover_color=BIRU_GELAP, font=ctk.CTkFont(FONT, 13, "bold"),
                                        command=self.ubah_key)
        self.tombol_key.pack(side="bottom", fill="x", padx=16, pady=(4, 6))

        samping.bind("<Configure>", self.atur_hiasan)
        tab = self.tabview = ctk.CTkTabview(samping, corner_radius=16, fg_color=KARTU, border_width=0, height=100,
                             segmented_button_fg_color=SUB, segmented_button_selected_color="#cfdcf3",
                             segmented_button_selected_hover_color="#c2d2ee", segmented_button_unselected_color=SUB,
                             segmented_button_unselected_hover_color="#e3ebf8", text_color=TEKS)
        tab.pack(fill="both", expand=True, padx=6, pady=(8, 0))
        self.buat_tab_filter(tab.add("Filter"))
        self.buat_tab_riwayat(tab.add("Riwayat"))

    def buat_tab_filter(self, tab):
        self.frame_jenis = ctk.CTkFrame(tab, fg_color="transparent")
        self.frame_jenis.pack(fill="x", padx=8, pady=(4, 4))

        self.tahun_awal = tk.IntVar(value=2000)
        self.tahun_akhir = tk.IntVar(value=2100)
        kartu = self.kartu_kecil(tab, "Rentang Tahun (data prediksi)", "calendar")
        baris = ctk.CTkFrame(kartu, fg_color="transparent")
        baris.pack(anchor="w", padx=12, pady=(0, 8))
        ttk.Spinbox(baris, from_=1900, to=2200, width=7, textvariable=self.tahun_awal,
                    style="Modern.TSpinbox").pack(side="left")
        ctk.CTkLabel(baris, text="  s/d  ", text_color=REDUP).pack(side="left")
        ttk.Spinbox(baris, from_=1900, to=2200, width=7, textvariable=self.tahun_akhir,
                    style="Modern.TSpinbox").pack(side="left")

        self.k = tk.IntVar(value=4)
        kartu = self.kartu_kecil(tab, "Chunk per Pencarian (Top-K)", "layers")
        ttk.Spinbox(kartu, from_=1, to=20, width=7, textvariable=self.k,
                    style="Modern.TSpinbox").pack(anchor="w", padx=12, pady=(0, 8))

        self.strategi = tk.StringVar()
        kartu = self.kartu_kecil(tab, "Strategi Pencarian", "target")
        self.combo_strategi = ttk.Combobox(kartu, textvariable=self.strategi, state="readonly",
                                           style="Modern.TCombobox")
        self.combo_strategi.pack(fill="x", padx=12, pady=(0, 8))

        info = ctk.CTkFrame(tab, corner_radius=14, fg_color=SUB)
        info.pack(fill="x", padx=4, pady=3)
        self.label_total = self.baris_info(info, "Total Chunk", "chart", "-", "#d4e4fd", "#2457a6")
        self.baris_info(info, "Model", "layers", CHAT_MODEL, "#e6dcfb", "#5b3ea8")
        ctk.CTkFrame(info, fg_color="transparent", height=2).pack()

    def buat_tab_riwayat(self, tab):
        ctk.CTkButton(tab, text="+  Chat Baru", height=40, corner_radius=14, fg_color=BIRU, hover_color=BIRU_GELAP,
                      font=ctk.CTkFont(FONT, 13, "bold"), command=self.chat_baru).pack(fill="x", padx=4, pady=(4, 8))
        self.daftar_sesi = ctk.CTkScrollableFrame(tab, fg_color="transparent", corner_radius=0)
        self.daftar_sesi.pack(fill="both", expand=True)

    def atur_hiasan(self, event):
        """Hiasan pohon hanya tampil jika sidebar cukup tinggi."""
        tampil = event.height >= BATAS_HIASAN
        if tampil and not self.hiasan_tampil:
            self.hiasan.pack(side="bottom", before=self.tombol_key, pady=(0, 6))
        elif not tampil and self.hiasan_tampil:
            self.hiasan.pack_forget()
        self.hiasan_tampil = tampil

    def buat_utama(self, induk):
        utama = ctk.CTkFrame(induk, width=380, corner_radius=22, fg_color="#f7f9fd", border_width=1,
                             border_color=GARIS)
        utama.pack(side="right", fill="y")
        utama.pack_propagate(False)

        # bagian bawah dipasang dulu (dari paling bawah): status, input, panel sumber
        status = ctk.CTkFrame(utama, fg_color="transparent")
        status.pack(side="bottom", fill="x", padx=24, pady=(0, 12))
        self.titik = ctk.CTkLabel(status, text="●", text_color=KUNING, font=ctk.CTkFont(FONT, 14), width=18)
        self.titik.pack(side="left")
        self.status = ctk.CTkLabel(status, text="", text_color=REDUP, font=ctk.CTkFont(FONT, 13))
        self.status.pack(side="left", padx=4)

        baris_input = ctk.CTkFrame(utama, fg_color="transparent")
        baris_input.pack(side="bottom", fill="x", padx=20, pady=(10, 6))
        kotak = ctk.CTkFrame(baris_input, corner_radius=26, fg_color="white", border_width=1,
                             border_color="#d3dbea", height=52)
        kotak.pack(side="left", fill="x", expand=True)
        kotak.pack_propagate(False)
        ctk.CTkLabel(kotak, text="", image=ikon("chat", "gelap", 22)).pack(side="left", padx=(16, 4))
        self.entry = ctk.CTkEntry(kotak, placeholder_text="Tulis pertanyaan Anda di sini...", border_width=0,
                                  fg_color="white", height=40, font=ctk.CTkFont(FONT, 14))
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 14))
        self.entry.bind("<Return>", lambda event: self.kirim())
        self.kirim_btn = ctk.CTkButton(baris_input, text="", image=ikon("send", "putih", 20), width=52, height=52, corner_radius=26,
                                       fg_color=BIRU, hover_color=BIRU_GELAP, command=self.kirim)
        self.kirim_btn.pack(side="left", padx=(10, 0))

        self.panel_sumber = ctk.CTkFrame(utama, corner_radius=16, fg_color="white", border_width=1, border_color=GARIS)
        self.panel_sumber.pack(side="bottom", fill="x", padx=20, pady=(10, 0))
        kepala = ctk.CTkFrame(self.panel_sumber, corner_radius=12, fg_color="#e6edf9", height=38)
        kepala.pack(fill="x", padx=6, pady=6)
        kepala.pack_propagate(False)
        judul = ctk.CTkLabel(kepala, text="  Sumber", image=ikon("doc", "gelap", 20), compound="left", text_color=TEKS,
                             font=ctk.CTkFont(FONT, 14, "bold"))
        judul.pack(side="left", padx=12)
        self.panah = ctk.CTkLabel(kepala, text="", image=ikon("bawah", "gelap", 20))
        self.panah.pack(side="right", padx=12)
        for widget in (kepala, judul, self.panah):
            widget.bind("<Button-1>", lambda e: self.ganti_sumber())
        self.kotak_sumber = ctk.CTkTextbox(self.panel_sumber, height=88, corner_radius=10, fg_color="#f6f8fc",
                                           text_color="#44506b", font=ctk.CTkFont(FONT, 13), wrap="word")
        self.kotak_sumber.pack(fill="x", padx=10, pady=(0, 10))
        self.kotak_sumber.configure(state="disabled")

        self.riwayat = ctk.CTkScrollableFrame(utama, fg_color="white", corner_radius=18, border_width=1,
                                              border_color=GARIS, scrollbar_button_color="#cfd8ea",
                                              scrollbar_button_hover_color="#b9c6e2")
        self.riwayat.pack(fill="both", expand=True, padx=20, pady=(20, 0))

    def buat_kolom_waktu(self, induk, label, nilai_awal, lebar):
        """Satu kolom label + dropdown (kotak "scroll down") untuk Tahun/Bulan/Hari."""
        kolom = ctk.CTkFrame(induk, fg_color="transparent")
        kolom.pack(side="left", padx=(0, 10))
        ctk.CTkLabel(kolom, text=label, text_color=REDUP, font=ctk.CTkFont(FONT, 11)).pack(anchor="w")
        var = tk.StringVar(value=nilai_awal)
        combo = ctk.CTkOptionMenu(kolom, variable=var, width=lebar, height=30, corner_radius=10,
                                  fg_color="white", text_color=TEKS, button_color=BIRU,
                                  button_hover_color=BIRU_GELAP, dropdown_fg_color="white",
                                  dropdown_text_color=TEKS, dropdown_hover_color="#e3ebf8",
                                  font=ctk.CTkFont(FONT, 13))
        combo.pack()
        return var, combo

    def buat_peta(self, induk):
        kartu = ctk.CTkFrame(induk, corner_radius=22, fg_color=KARTU, border_width=1, border_color=GARIS)
        kartu.pack(side="left", fill="both", expand=True, padx=(0, 14))

        bawah = ctk.CTkFrame(kartu, fg_color="transparent")
        bawah.pack(side="bottom", fill="x", padx=16, pady=(0, 12))
        baris_detail = ctk.CTkFrame(bawah, fg_color="transparent")
        baris_detail.pack(side="bottom", fill="x", pady=(8, 0))
        self.label_detail = ctk.CTkLabel(baris_detail, text="Klik titik provinsi atau klaster di peta.",
                                         text_color=TEKS, font=ctk.CTkFont(FONT, 13), anchor="w",
                                         justify="left", wraplength=420)
        self.label_detail.pack(side="left", fill="x", expand=True)
        self.tombol_tanya = ctk.CTkButton(baris_detail, text="Tanya asisten", width=130, height=36,
                                          corner_radius=18, fg_color=BIRU, hover_color=BIRU_GELAP,
                                          font=ctk.CTkFont(FONT, 13, "bold"), command=self.tanya_titik)
        self.tombol_tanya.pack(side="right")

        # Tahun / Bulan / Hari: tiga kotak dropdown ("scroll down") menggantikan slider lama.
        baris_waktu = ctk.CTkFrame(bawah, fg_color="transparent")
        baris_waktu.pack(side="bottom", fill="x", pady=(10, 0))
        opsi_tahun = [str(t) for t in range(TAHUN_AWAL_DATA, TAHUN_AKHIR_DATA + 1)]
        self.var_tahun, self.combo_tahun = self.buat_kolom_waktu(baris_waktu, "Tahun", str(TAHUN_AWAL_DATA), 90)
        self.var_bulan, self.combo_bulan = self.buat_kolom_waktu(baris_waktu, "Bulan",
                                                                 NAMA_BULAN[BULAN_PERTAMA], 130)
        self.combo_tahun.configure(values=opsi_tahun, command=lambda _: self.gambar_peta_sekarang())
        self.combo_bulan.configure(values=NAMA_BULAN, command=lambda _: self.gambar_peta_sekarang())
        ctk.CTkLabel(baris_waktu, text="Pilih bulan dan tahun",
                     text_color=REDUP, font=ctk.CTkFont(FONT, 11)).pack(side="left", padx=(4, 0))

        atas = ctk.CTkFrame(kartu, fg_color="transparent")
        atas.pack(side="top", fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(atas, text="Peta Risiko Karhutla", text_color=NAVY,
                     font=ctk.CTkFont(FONT, 16, "bold")).pack(side="left")
        for tingkat in reversed(list(WARNA_RISIKO)):
            ctk.CTkLabel(atas, text=tingkat, text_color=REDUP, font=ctk.CTkFont(FONT, 12)).pack(side="right",
                                                                                              padx=(0, 8))
            ctk.CTkLabel(atas, text="\u25cf", text_color=WARNA_RISIKO[tingkat],
                         font=ctk.CTkFont(FONT, 14)).pack(side="right")

        self.ikon_provinsi = {tingkat: titik_api("white", warna) for tingkat, warna in WARNA_RISIKO.items()}
        self.ikon_klaster = {tingkat: titik_api(warna, "white") for tingkat, warna in WARNA_RISIKO.items()}
        pilih_tile = ctk.CTkSegmentedButton(atas, values=list(TILE), command=self.ganti_tile)
        pilih_tile.set("Satelit")
        pilih_tile.pack(side="left", padx=16)

        self.peta = tkintermapview.TkinterMapView(kartu, corner_radius=16)
        self.peta.pack(fill="both", expand=True, padx=10, pady=10)
        self.ganti_tile("Satelit")
        self.peta.set_position(0.0, 114.0)  # Kalimantan
        self.peta.set_zoom(5)

    def gambar_zona(self):
        """Warnai peta sesuai medan risiko pada tampilan peta saat ini, setengah tembus supaya peta terlihat.

        Hanya dipakai untuk data agregat per provinsi (JSON); mode titik mikro (hotspot harian)
        tidak memakai interpolasi ini, karena titiknya sudah berupa lokasi asli.
        """
        kanvas = self.peta.canvas
        kanvas.delete("zona")
        self.tampilan_terakhir = self.tampilan_peta()
        if not self.titik_provinsi:
            return
        lebar, tinggi = kanvas.winfo_width(), kanvas.winfo_height()
        kolom = range(0, lebar, 2)  # dihitung setengah resolusi lalu diperbesar, supaya cepat
        baris = range(0, tinggi, 2)
        bujur = np.array([self.peta.convert_canvas_coords_to_decimal_coords(x, 0)[1] for x in kolom])
        lintang = np.array([self.peta.convert_canvas_coords_to_decimal_coords(0, y)[0] for y in baris])
        lapis = np.digitize(medan_risiko(self.titik_provinsi, lintang, bujur), AMBANG_ZONA)
        gambar = Image.fromarray(WARNA_RGBA[lapis], "RGBA").resize((lebar, tinggi), Image.BILINEAR)
        self.gambar_zona_tk = ImageTk.PhotoImage(gambar)
        # tag "polygon" membuat peta menaruhnya di atas tile dan di bawah penanda
        kanvas.create_image(0, 0, anchor="nw", image=self.gambar_zona_tk, tags=("zona", "polygon"))

    def tampilan_peta(self):
        return (self.peta.zoom, self.peta.upper_left_tile_pos, self.peta.canvas.winfo_width())

    def pantau_peta(self):
        """Peta digeser atau di-zoom lewat library, jadi lapisan (zona atau api/asap) digambar ulang
        kalau tampilannya berubah."""
        if self.tampilan_peta() != self.tampilan_terakhir:
            if self.mode_peta == "hotspot":
                self.gambar_zona_hotspot(*self.hotspot_mentah)
            else:
                self.gambar_zona()
        self.after(150, self.pantau_peta)

    def gambar_zona_hotspot(self, lat_titik, lon_titik, frp_titik):
        """Seperti gambar_zona(), tapi medannya digambar sebagai nyala api + gumpalan asap (bukan
        gradasi warna risiko): titik-titik yang berdekatan menyatu jadi satu alur api, makin banyak/
        besar FRP di sekitarnya makin menyala dan makin tebal asapnya."""
        kanvas = self.peta.canvas
        kanvas.delete("zona")
        self.tampilan_terakhir = self.tampilan_peta()
        if len(lat_titik) == 0:
            return
        lebar, tinggi = kanvas.winfo_width(), kanvas.winfo_height()
        kolom = range(0, lebar, 2)
        baris = range(0, tinggi, 2)
        bujur = np.array([self.peta.convert_canvas_coords_to_decimal_coords(x, 0)[1] for x in kolom])
        lintang = np.array([self.peta.convert_canvas_coords_to_decimal_coords(0, y)[0] for y in baris])
        api, asap = medan_api_asap(lat_titik, lon_titik, frp_titik, lintang, bujur)
        lapisan_asap = Image.fromarray(warnai_asap(asap), "RGBA")
        lapisan_api = Image.fromarray(warnai_api(api), "RGBA")
        gabungan = Image.alpha_composite(lapisan_asap, lapisan_api).resize((lebar, tinggi), Image.BILINEAR)
        self.gambar_zona_tk = ImageTk.PhotoImage(gabungan)
        kanvas.create_image(0, 0, anchor="nw", image=self.gambar_zona_tk, tags=("zona", "polygon"))

    def ganti_tile(self, nama):
        alamat, zoom_terbesar = TILE[nama]
        self.peta.set_tile_server(alamat, 256, zoom_terbesar)

    def gambar_peta_sekarang(self):
        tahun, bulan = int(self.var_tahun.get()), NAMA_BULAN.index(self.var_bulan.get()) + 1
        self.gambar_peta(tahun, bulan)

    def gambar_peta(self, tahun, bulan):
        self.peta.delete_all_polygon()
        self.peta.delete_all_marker()
        self.titik_terpilih = None
        self.waktu_peta = (tahun, bulan)

        if self.data_hotspot is not None and self.data_hotspot.ada(tahun, bulan):
            # titik panas harian (lat/lon asli) dari hotspots.parquet: confidence high/nominal,
            # FRP 1% teratas (indikasi kebakaran besar), seluruh tanggal di bulan ini ditumpuk dan
            # digambar sebagai medan api + asap, bukan titik berwarna
            self.mode_peta = "hotspot"
            lat, lon, frp = self.data_hotspot.titik_mentah(tahun, bulan)
            self.hotspot_mentah = (lat, lon, frp)
            self.titik_provinsi = []
            self.label_detail.configure(
                text=f"Sebaran titik panas kebakaran besar FRP 5% teratas {NAMA_BULAN[bulan - 1]} {tahun}: "
                     f"{len(lat)} titik. "
                     )
            self.gambar_zona_hotspot(lat, lon, frp)
        elif self.data_peta is not None:
            # data agregat per provinsi/klaster dari JSON (mis. Desember 2026 dan seterusnya)
            self.mode_peta = "agregat"
            self.hotspot_mentah = (np.empty(0), np.empty(0), np.empty(0))
            semua = self.data_peta.titik(tahun, bulan)
            self.titik_provinsi = [t for t in semua if t.jenis == "prediksi_xgboost"]
            self.label_detail.configure(text="Klik titik provinsi atau klaster di peta.")
            self.gambar_zona()
            for titik in semua:
                ikon_titik = self.ikon_provinsi if titik.jenis == "prediksi_xgboost" else self.ikon_klaster
                self.peta.set_marker(titik.lat, titik.lon, None, icon=ikon_titik[titik.tingkat],
                                     icon_anchor="center", command=self.pilih_penanda, data=titik)
        else:
            self.mode_peta = "agregat"
            self.titik_provinsi = []
            self.hotspot_mentah = (np.empty(0), np.empty(0), np.empty(0))
            self.label_detail.configure(text="Klik titik provinsi atau klaster di peta.")
            self.gambar_zona()

    def pilih_penanda(self, penanda):
        self.pilih_titik(penanda.data)

    def pilih_titik(self, titik):
        self.titik_terpilih = titik
        self.label_detail.configure(text=f"{titik.nama}: {titik.tingkat}. {titik.keterangan}.")

    def tanya_titik(self):
        tahun, bulan = self.waktu_peta
        if self.mode_peta == "hotspot":
            self.kirim_contoh(f"Bagaimana mitigasi karhutla untuk sebaran titik panas pada "
                              f"{NAMA_BULAN[bulan - 1]} {tahun}, beserta dasar hukumnya?")
            return
        if self.titik_terpilih is None:
            self.atur_status("Pilih dulu titik di peta.", KUNING)
            return
        self.kirim_contoh(f"Bagaimana mitigasi karhutla untuk {self.titik_terpilih.nama} pada "
                          f"{NAMA_BULAN[bulan - 1]} {tahun}, beserta dasar hukumnya?")

    def ganti_sumber(self):
        self.sumber_terbuka = not self.sumber_terbuka
        if self.sumber_terbuka:
            self.kotak_sumber.pack(fill="x", padx=10, pady=(0, 10))
        else:
            self.kotak_sumber.pack_forget()
        self.panah.configure(image=ikon("bawah" if self.sumber_terbuka else "atas", "gelap", 20))

    def tampilkan_selamat_datang(self):
        self.welcome = ctk.CTkFrame(self.riwayat, fg_color="transparent")
        self.welcome.pack(fill="x", pady=(20, 0))
        bot = ctk.CTkImage(Image.open(ASET / "ikon" / "bot.png"), size=(48, 48))
        ctk.CTkLabel(self.welcome, text="", image=bot).pack()
        ctk.CTkLabel(self.welcome, text="Halo, mau tanya apa soal karhutla?", text_color=NAVY,
                     font=ctk.CTkFont(FONT, 18, "bold"), wraplength=290).pack(pady=(6, 2))
        ctk.CTkLabel(self.welcome, text="Jawaban berasal dari Permen LHK P.32/2016 dan data prediksi XGBoost.",
                     text_color=REDUP, font=ctk.CTkFont(FONT, 13), wraplength=290).pack(pady=(0, 16))
        for contoh in CONTOH:
            tombol = ctk.CTkButton(self.welcome, text=contoh, anchor="w", height=56, corner_radius=14,
                                   fg_color="#f1f5fb", hover_color="#e3ebf8", text_color=TEKS,
                                   font=ctk.CTkFont(FONT, 13), command=lambda c=contoh: self.kirim_contoh(c))
            tombol._text_label.configure(wraplength=240, justify="left")  # CTkButton tidak punya wraplength
            tombol.pack(fill="x", padx=12, pady=4)

    # ---------- pesan di layar ----------

    def kotak_teks(self, induk, **opsi):
        """CTkTextbox read-only yang tingginya mengikuti jumlah baris."""
        kotak = ctk.CTkTextbox(induk, wrap="word", activate_scrollbars=False, font=self.font_isi,
                               height=self.tinggi_baris + 18, **opsi)
        kotak.bind("<Configure>", lambda e, k=kotak: self.after_idle(self.sesuaikan, k))
        return kotak

    def sesuaikan(self, kotak):
        try:
            jumlah = kotak._textbox.count("1.0", "end", "displaylines")  # CTkTextbox tidak punya count sendiri
        except tk.TclError:  # widget sudah dihapus
            return
        tinggi = (jumlah[0] if jumlah else 1) * self.tinggi_baris + 18
        if int(kotak.cget("height")) != tinggi:
            kotak.configure(height=tinggi)

    def gulir_bawah(self):
        self.update_idletasks()
        self.riwayat._parent_canvas.yview_moveto(1.0)

    def tambah_pesan_user(self, teks):
        gelembung = ctk.CTkLabel(self.riwayat, text=teks, wraplength=270, justify="left", anchor="w",
                                 fg_color="#e8eefb", text_color=TEKS, corner_radius=16, font=self.font_isi)
        gelembung.pack(anchor="e", padx=8, pady=(12, 4), ipadx=8, ipady=6)

    def tambah_pesan_asisten(self):
        baris = ctk.CTkFrame(self.riwayat, fg_color="transparent")
        baris.pack(fill="x", padx=8, pady=(8, 10))
        bot = ctk.CTkImage(Image.open(ASET / "ikon" / "bot.png"), size=(28, 28))
        ctk.CTkLabel(baris, text="", image=bot).pack(side="left", anchor="n", pady=2)
        self.jawaban = self.kotak_teks(baris, fg_color="transparent", text_color=TEKS)
        self.jawaban.pack(side="left", fill="x", expand=True, padx=(10, 0))
        self.jawaban.tag_config("redup", foreground="#8a96b0")
        self.jawaban.tag_config("error", foreground=MERAH)
        self.jawaban._textbox.tag_config("tebal", font=self.font_tebal)  # CTkTextbox melarang font lewat tag_config biasa
        self.jawaban.insert("1.0", "Mencari jawaban...", "redup")
        self.jawaban.configure(state="disabled")
        self.jawaban_kosong = True
        self.jawaban_mentah = ""

    def tulis_jawaban(self, potongan, tag):
        kotak = self.jawaban
        kotak.configure(state="normal")
        if self.jawaban_kosong:
            kotak.delete("1.0", "end")
            self.jawaban_kosong = False
        if tag is None:
            # jawaban datang berpotongan, jadi seluruh teks yang sudah ada digambar ulang supaya tanda ** yang terbelah tetap benar
            self.jawaban_mentah += potongan
            kotak.delete("1.0", "end")
            self.sisipkan_markdown(kotak, self.jawaban_mentah)
        else:
            kotak.insert("end", potongan, tag)
        kotak.configure(state="disabled")
        self.sesuaikan(kotak)
        self.gulir_bawah()

    def sisipkan_markdown(self, kotak, teks):
        """Mengubah tanda markdown dari Gemini (###, **tebal**, daftar * dan -) jadi tampilan biasa."""
        for nomor, baris in enumerate(teks.split("\n")):
            if nomor > 0:
                kotak.insert("end", "\n")
            judul = re.match(r"\s*#{1,6}\s+(.*)", baris)
            if judul:
                kotak.insert("end", judul.group(1).replace("**", ""), "tebal")
                continue
            baris = re.sub(r"^(\s*)[*-]\s+", lambda cocok: cocok.group(1) + "\u2022 ", baris)
            for bagian in re.split(r"(\*\*.+?\*\*)", baris):
                if bagian.startswith("**") and bagian.endswith("**") and len(bagian) > 4:
                    kotak.insert("end", bagian[2:-2], "tebal")
                else:
                    kotak.insert("end", bagian)

    def tulis_sumber(self, daftar):
        self.kotak_sumber.configure(state="normal")
        self.kotak_sumber.delete("1.0", "end")
        self.kotak_sumber.insert("1.0", daftar.rstrip())
        self.kotak_sumber.configure(state="disabled")

    # ---------- aksi pengguna ----------

    def atur_status(self, teks, warna):
        self.titik.configure(text_color=warna)
        self.status.configure(text=teks)

    def atur_tombol(self, aktif):
        self.kirim_btn.configure(state="normal" if aktif else "disabled", fg_color=BIRU if aktif else "#b3c3e3")

    def hubungkan(self):
        self.atur_tombol(False)
        self.atur_status("Menghubungkan ke vector store...", KUNING)
        threading.Thread(target=self.kerja_hubungkan, daemon=True).start()

    def kerja_hubungkan(self):
        try:
            asisten = buat_asisten(self.pengaturan.api_key)
            jenis, tahun = asisten.jenis_dan_tahun()
            self.antrean.put(("siap", (asisten, asisten.jumlah_chunk(), jenis, tahun)))
        except Exception as error:
            self.antrean.put(("gagal_hubung", str(error)))

    def kerja_tanya(self, pertanyaan, filter_cari, nama_strategi, riwayat):
        try:
            hasil = self.asisten.cari(pertanyaan, filter_cari, nama_strategi, riwayat)
            if not hasil:
                self.antrean.put(("jawab", "Tidak ditemukan chunk relevan. Coba ubah filter."))
            else:
                daftar = ""
                for nomor, item in enumerate(hasil, start=1):
                    daftar += f"[{nomor}] {item.label()}\n"
                self.antrean.put(("sumber", daftar))
                for potongan in self.asisten.jawab(pertanyaan, hasil, self.lapor_coba_ulang, riwayat):
                    self.antrean.put(("jawab", potongan))
        except RagError as error:
            self.antrean.put(("error", str(error)))
        except Exception as error:
            self.antrean.put(("error", f"Error tak terduga: {error}"))
        self.antrean.put(("selesai", None))

    def lapor_coba_ulang(self, ke, total):
        self.antrean.put(("status", f"Server sibuk, mencoba lagi ({ke}/{total})..."))

    def kirim_contoh(self, teks):
        self.entry.delete(0, "end")
        self.entry.insert(0, teks)
        self.kirim()

    def kirim(self):
        pertanyaan = self.entry.get().strip()
        if not pertanyaan or self.sibuk or self.asisten is None:
            return
        jenis = []
        for nama, var in self.var_jenis.items():
            if var.get():
                jenis.append(nama)
        try:
            filter_cari = FilterCari(jenis, self.tahun_awal.get(), self.tahun_akhir.get(), self.k.get())
            filter_cari.validasi()
        except tk.TclError:
            messagebox.showwarning("Filter", "Tahun dan top-k harus berupa angka.")
            return
        except RagError as error:
            messagebox.showwarning("Filter", str(error))
            return

        self.entry.delete(0, "end")
        if self.welcome:
            self.welcome.destroy()
            self.welcome = None
        riwayat = list(self.sesi.pesan)  # percakapan sebelum pertanyaan ini
        self.sesi.tambah("user", pertanyaan, "")
        self.teks_jawaban = []
        self.sumber_jawaban = ""
        self.tambah_pesan_user(pertanyaan)
        self.tambah_pesan_asisten()
        self.tulis_sumber("")
        self.gulir_bawah()
        self.sibuk = True
        self.atur_tombol(False)
        self.atur_status("Mencari chunk dan menyusun jawaban...", KUNING)
        threading.Thread(target=self.kerja_tanya, args=(pertanyaan, filter_cari, self.strategi.get(), riwayat),
                         daemon=True).start()

    def ubah_key(self):
        key = simpledialog.askstring("API key Gemini", "Tempel GOOGLE_API_KEY:", show="*", parent=self)
        if key and key.strip():
            self.pengaturan.api_key = key
            self.hubungkan()

    def muat_daftar(self):
        for widget in self.daftar_sesi.winfo_children():
            widget.destroy()
        semua = self.penyimpan.daftar()
        if not semua:
            ctk.CTkLabel(self.daftar_sesi, text="Belum ada riwayat.", text_color=REDUP,
                         font=ctk.CTkFont(FONT, 12)).pack(pady=16)
        for sesi in semua:
            baris = ctk.CTkFrame(self.daftar_sesi, corner_radius=12,
                                 fg_color="#cfe0fb" if sesi.id == self.sesi.id else SUB)
            baris.pack(fill="x", pady=2)
            ctk.CTkButton(baris, text=sesi.judul, anchor="w", height=34, corner_radius=12, fg_color="transparent",
                          hover_color="#e3ebf8", text_color=TEKS, font=ctk.CTkFont(FONT, 13),
                          command=lambda i=sesi.id: self.buka_sesi(i)).pack(side="left", fill="x", expand=True)
            ctk.CTkButton(baris, text="\u00d7", width=30, height=34, corner_radius=12, fg_color="transparent",
                          hover_color="#f7d9d6", text_color=REDUP, font=ctk.CTkFont(FONT, 16, "bold"),
                          command=lambda i=sesi.id: self.hapus_sesi(i)).pack(side="right")

    def tampilkan_sesi(self):
        """Menggambar ulang area chat dari self.sesi."""
        for widget in self.riwayat.winfo_children():
            widget.destroy()
        self.welcome = None
        self.jawaban = None
        sumber = ""
        for pesan in self.sesi.pesan:
            if pesan.peran == "user":
                self.tambah_pesan_user(pesan.teks)
            else:
                self.tambah_pesan_asisten()
                self.tulis_jawaban(pesan.teks, None)
                sumber = pesan.sumber
        self.tulis_sumber(sumber)
        if not self.sesi.pesan:
            self.tampilkan_selamat_datang()
        self.gulir_bawah()

    def sedang_sibuk(self):
        if self.sibuk:  # jawaban masih ditulis ke widget yang akan dihapus
            self.atur_status("Tunggu jawaban selesai dulu.", KUNING)
        return self.sibuk

    def chat_baru(self):
        if self.sedang_sibuk():
            return
        self.sesi = Sesi.baru()
        self.tampilkan_sesi()
        self.muat_daftar()
        self.entry.focus_set()

    def buka_sesi(self, id_sesi):
        sesi = self.penyimpan.ambil(id_sesi)
        if self.sedang_sibuk() or sesi is None or sesi.id == self.sesi.id:
            return
        self.sesi = sesi
        self.tampilkan_sesi()
        self.muat_daftar()

    def hapus_sesi(self, id_sesi):
        if self.sedang_sibuk() or not messagebox.askyesno("Hapus chat", "Hapus chat ini dari riwayat?"):
            return
        try:
            self.penyimpan.hapus(id_sesi)
        except RagError as error:
            messagebox.showwarning("Riwayat", str(error))
        if id_sesi == self.sesi.id:
            self.chat_baru()
        else:
            self.muat_daftar()

    def simpan_giliran(self):
        """Dipanggil saat jawaban selesai: pertanyaan dan jawaban masuk ke riwayat."""
        jawaban = "".join(self.teks_jawaban)
        if not jawaban:
            self.sesi.pesan.pop()  # pertanyaan tanpa jawaban tidak disimpan
            return
        self.sesi.tambah("asisten", jawaban, self.sumber_jawaban)
        try:
            self.penyimpan.simpan_sesi(self.sesi)
        except RagError as error:
            self.atur_status(str(error), MERAH)
        self.muat_daftar()

    def tampilkan_filter(self, jenis, tahun):
        for widget in self.frame_jenis.winfo_children():
            widget.destroy()
        self.var_jenis = {}
        for nama in jenis:
            var = tk.BooleanVar(value=True)
            self.var_jenis[nama] = var
            baris = ctk.CTkFrame(self.frame_jenis, fg_color="transparent")
            baris.pack(fill="x", pady=0)
            ctk.CTkCheckBox(baris, text="", variable=var, width=28, checkbox_width=22, checkbox_height=22,
                            corner_radius=6, border_width=2, fg_color=BIRU, hover_color=BIRU_GELAP,
                            border_color="#9fb3d6").pack(side="left")
            label = ctk.CTkLabel(baris, text="  " + NAMA_TAMPIL.get(nama, nama.capitalize()), compound="left",
                                 image=ikon(IKON_JENIS.get(nama, "doc"), "gelap", 20), text_color=TEKS, cursor="hand2",
                                 font=ctk.CTkFont(FONT, 14))
            label.pack(side="left")
            label.bind("<Button-1>", lambda e, v=var: v.set(not v.get()))
        if tahun:
            self.tahun_awal.set(tahun[0])
            self.tahun_akhir.set(tahun[-1])
        self.combo_strategi.configure(values=self.asisten.nama_strategi)
        self.strategi.set(self.asisten.nama_strategi[0])

    def baca_antrean(self):
        while not self.antrean.empty():
            jenis_pesan, isi = self.antrean.get()
            if jenis_pesan == "siap":
                self.asisten, jumlah, jenis, tahun = isi
                self.tampilkan_filter(jenis, tahun)
                self.label_total.configure(text=str(jumlah))
                self.atur_tombol(True)
                self.atur_status("Siap.", HIJAU)
            elif jenis_pesan == "gagal_hubung":
                self.atur_status("Gagal terhubung.", MERAH)
                if self.welcome:
                    self.welcome.destroy()
                    self.welcome = None
                self.tambah_pesan_asisten()
                self.tulis_jawaban(isi, "error")
                if not self.pengaturan.api_key:
                    self.ubah_key()
            elif jenis_pesan == "jawab":
                self.teks_jawaban.append(isi)
                self.tulis_jawaban(isi, None)
            elif jenis_pesan == "sumber":
                self.sumber_jawaban = isi
                self.tulis_sumber(isi)
            elif jenis_pesan == "status":
                self.atur_status(isi, KUNING)
            elif jenis_pesan == "error":
                self.tulis_jawaban(isi, "error")
            elif jenis_pesan == "selesai":
                self.sibuk = False
                self.atur_tombol(True)
                self.atur_status("Siap.", HIJAU)
                self.simpan_giliran()
        self.after(50, self.baca_antrean)


if __name__ == "__main__":
    RagApp().mainloop()