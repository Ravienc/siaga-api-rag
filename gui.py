"""
GUI tkinter RAG Dalkarhutla.

Jalankan (setelah `python ingest.py` minimal sekali):
    python gui.py
"""
import queue
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, simpledialog, ttk

from rag.config import CHAT_MODEL, Pengaturan
from rag.exceptions import RagError
from rag.koneksi import buat_asisten
from rag.models import FilterCari


class RagApp:
    """Jendela utama. Pekerjaan lambat dijalankan di thread agar jendela tidak macet."""

    def __init__(self, root):
        self.root = root
        self.pengaturan = Pengaturan()
        self.asisten = None
        self.antrean = queue.Queue()  # pesan dari thread kerja ke jendela
        self.sibuk = False
        self.var_jenis = {}

        root.title("RAG Dalkarhutla")
        root.geometry("1000x680")
        self.buat_sidebar()
        self.buat_chat()
        self.hubungkan()
        root.after(50, self.baca_antrean)

    # ---------- tampilan ----------
    def buat_sidebar(self):
        samping = ttk.Frame(self.root, padding=10)
        samping.pack(side="left", fill="y")
        ttk.Label(samping, text="Filter sumber data", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.frame_jenis = ttk.Frame(samping)
        self.frame_jenis.pack(anchor="w", pady=(6, 10))

        ttk.Label(samping, text="Rentang tahun (XGBoost/HDBSCAN)").pack(anchor="w")
        baris = ttk.Frame(samping)
        baris.pack(anchor="w", pady=(2, 10))
        self.tahun_awal = tk.IntVar(value=2000)
        self.tahun_akhir = tk.IntVar(value=2100)
        ttk.Spinbox(baris, from_=1900, to=2200, width=6, textvariable=self.tahun_awal).pack(side="left")
        ttk.Label(baris, text=" s/d ").pack(side="left")
        ttk.Spinbox(baris, from_=1900, to=2200, width=6, textvariable=self.tahun_akhir).pack(side="left")

        ttk.Label(samping, text="Chunk per pencarian (top-k)").pack(anchor="w")
        self.k = tk.IntVar(value=4)
        ttk.Spinbox(samping, from_=1, to=20, width=6, textvariable=self.k).pack(anchor="w", pady=(2, 10))

        ttk.Label(samping, text="Strategi pencarian").pack(anchor="w")
        self.strategi = tk.StringVar()
        self.combo_strategi = ttk.Combobox(samping, textvariable=self.strategi, state="readonly", width=18)
        self.combo_strategi.pack(anchor="w", pady=(2, 10))

        self.label_total = ttk.Label(samping, text="")
        self.label_total.pack(anchor="w")
        ttk.Label(samping, text=f"Model: {CHAT_MODEL}").pack(anchor="w")
        ttk.Button(samping, text="Reset riwayat chat", command=self.reset_chat).pack(anchor="w", pady=(10, 4))
        ttk.Button(samping, text="Pengaturan API key", command=self.ubah_key).pack(anchor="w")

    def buat_chat(self):
        kanan = ttk.Frame(self.root, padding=10)
        kanan.pack(side="left", fill="both", expand=True)

        self.chat = scrolledtext.ScrolledText(kanan, wrap="word", state="disabled", height=20)
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_config("user", foreground="#0b5394", font=("Segoe UI", 10, "bold"))
        self.chat.tag_config("error", foreground="#b00020")

        ttk.Label(kanan, text="Sumber").pack(anchor="w", pady=(8, 0))
        self.sumber = scrolledtext.ScrolledText(kanan, wrap="word", state="disabled", height=7)
        self.sumber.pack(fill="x")

        bawah = ttk.Frame(kanan)
        bawah.pack(fill="x", pady=(8, 0))
        self.entry = ttk.Entry(bawah)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.kirim)
        self.kirim_btn = ttk.Button(bawah, text="Kirim", command=self.kirim)
        self.kirim_btn.pack(side="left", padx=(6, 0))

        self.status = ttk.Label(kanan, text="")
        self.status.pack(anchor="w", pady=(4, 0))

    def tulis(self, widget, teks, tag=None):
        widget.config(state="normal")
        widget.insert("end", teks, tag)
        widget.see("end")
        widget.config(state="disabled")

    def kosongkan(self, widget):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.config(state="disabled")

    # ---------- kerja di thread ----------
    def hubungkan(self):
        self.kirim_btn.config(state="disabled")
        self.status.config(text="Menghubungkan ke vector store...")
        threading.Thread(target=self.kerja_hubungkan, daemon=True).start()

    def kerja_hubungkan(self):
        try:
            asisten = buat_asisten(self.pengaturan.api_key)
            jenis, tahun = asisten.jenis_dan_tahun()
            self.antrean.put(("siap", (asisten, asisten.jumlah_chunk(), jenis, tahun)))
        except Exception as error:
            self.antrean.put(("gagal_hubung", str(error)))

    def kerja_tanya(self, pertanyaan, filter_cari, nama_strategi):
        try:
            hasil = self.asisten.cari(pertanyaan, filter_cari, nama_strategi)
            if not hasil:
                self.antrean.put(("jawab", "Tidak ditemukan chunk relevan. Coba ubah filter."))
            else:
                daftar = ""
                for nomor, item in enumerate(hasil, start=1):
                    daftar += f"[{nomor}] {item.label()}\n"
                self.antrean.put(("sumber", daftar))
                for potongan in self.asisten.jawab(pertanyaan, hasil, self.lapor_coba_ulang):
                    self.antrean.put(("jawab", potongan))
        except RagError as error:
            self.antrean.put(("error", str(error)))
        except Exception as error:
            self.antrean.put(("error", f"Error tak terduga: {error}"))
        self.antrean.put(("selesai", None))

    def lapor_coba_ulang(self, ke, total):
        self.antrean.put(("status", f"Server sibuk, mencoba lagi ({ke}/{total})..."))

    # ---------- event dari pengguna ----------
    def kirim(self, event=None):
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
        self.tulis(self.chat, f"Kamu: {pertanyaan}\n", "user")
        self.tulis(self.chat, "Asisten: ")
        self.kosongkan(self.sumber)
        self.sibuk = True
        self.kirim_btn.config(state="disabled")
        self.status.config(text="Mencari chunk dan menyusun jawaban...")
        threading.Thread(target=self.kerja_tanya, args=(pertanyaan, filter_cari, self.strategi.get()),
                         daemon=True).start()

    def ubah_key(self):
        key = simpledialog.askstring("API key Gemini", "Tempel GOOGLE_API_KEY:", show="*", parent=self.root)
        if key and key.strip():
            self.pengaturan.api_key = key
            self.hubungkan()

    def reset_chat(self):
        self.kosongkan(self.chat)
        self.kosongkan(self.sumber)

    def tampilkan_filter(self, jenis, tahun):
        for widget in self.frame_jenis.winfo_children():
            widget.destroy()
        self.var_jenis = {}
        for nama in jenis:
            var = tk.BooleanVar(value=True)
            self.var_jenis[nama] = var
            ttk.Checkbutton(self.frame_jenis, text=nama, variable=var).pack(anchor="w")
        if tahun:
            self.tahun_awal.set(tahun[0])
            self.tahun_akhir.set(tahun[-1])
        self.combo_strategi.config(values=self.asisten.nama_strategi)
        self.strategi.set(self.asisten.nama_strategi[0])

    def baca_antrean(self):
        while not self.antrean.empty():
            jenis_pesan, isi = self.antrean.get()
            if jenis_pesan == "siap":
                self.asisten, jumlah, jenis, tahun = isi
                self.tampilkan_filter(jenis, tahun)
                self.label_total.config(text=f"Total chunk: {jumlah}")
                self.kirim_btn.config(state="normal")
                self.status.config(text="Siap.")
            elif jenis_pesan == "gagal_hubung":
                self.status.config(text="Gagal terhubung.")
                self.tulis(self.chat, isi + "\n", "error")
                if not self.pengaturan.api_key:
                    self.ubah_key()
            elif jenis_pesan == "jawab":
                self.tulis(self.chat, isi)
            elif jenis_pesan == "sumber":
                self.tulis(self.sumber, isi)
            elif jenis_pesan == "status":
                self.status.config(text=isi)
            elif jenis_pesan == "error":
                self.tulis(self.chat, isi, "error")
            elif jenis_pesan == "selesai":
                self.tulis(self.chat, "\n\n")
                self.sibuk = False
                self.kirim_btn.config(state="normal")
                self.status.config(text="Siap.")
        self.root.after(50, self.baca_antrean)


if __name__ == "__main__":
    jendela = tk.Tk()
    RagApp(jendela)
    jendela.mainloop()
