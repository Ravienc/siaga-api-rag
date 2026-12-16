"""Riwayat chat: sesi dan pesan disimpan di satu file JSON."""
import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime

from .config import FOLDER_PROJEK
from .exceptions import RiwayatError

FILE_RIWAYAT = os.path.join(FOLDER_PROJEK, "riwayat.json")
PANJANG_JUDUL = 30


def sekarang():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Pesan:
    peran: str  # "user" atau "asisten"
    teks: str
    sumber: str  # daftar chunk yang dipakai, hanya untuk jawaban asisten


@dataclass
class Sesi:
    """Satu percakapan. Judulnya diambil dari pertanyaan pertama."""
    id: str
    judul: str
    diperbarui: str
    pesan: list

    @classmethod
    def baru(cls):
        return cls(uuid.uuid4().hex[:8], "Chat baru", sekarang(), [])

    def tambah(self, peran, teks, sumber):
        self.pesan.append(Pesan(peran, teks, sumber))
        self.diperbarui = sekarang()
        if len(self.pesan) == 1:
            self.judul = teks if len(teks) <= PANJANG_JUDUL else teks[:PANJANG_JUDUL].rstrip() + "..."


class PenyimpanRiwayat:
    """Membaca dan menulis semua sesi. path=None hanya menyimpan di memori."""

    def __init__(self, path):
        self._path = path
        self._sesi = {}
        self.muat()

    def muat(self):
        self._sesi = {}
        if self._path is None or not os.path.exists(self._path):
            return
        try:
            with open(self._path, encoding="utf-8") as file:
                for data in json.load(file):
                    pesan = [Pesan(**p) for p in data.pop("pesan")]
                    self._sesi[data["id"]] = Sesi(**data, pesan=pesan)
        except (ValueError, KeyError, TypeError, AttributeError):
            # isi file rusak: simpan salinannya dan mulai dari kosong
            self._sesi = {}
            os.replace(self._path, self._path + ".rusak")
        except OSError as error:
            raise RiwayatError(f"Riwayat gagal dibaca: {error}")

    def simpan(self):
        if self._path is None:
            return
        sementara = self._path + ".tmp"  # tulis dulu ke file sementara agar file lama tidak setengah tertimpa
        try:
            with open(sementara, "w", encoding="utf-8") as file:
                json.dump([asdict(s) for s in self._sesi.values()], file, ensure_ascii=False, indent=2)
            os.replace(sementara, self._path)
        except OSError as error:
            raise RiwayatError(f"Riwayat gagal disimpan: {error}")

    def daftar(self):
        """Sesi terbaru lebih dulu."""
        return sorted(self._sesi.values(), key=lambda s: s.diperbarui, reverse=True)

    def ambil(self, id_sesi):
        return self._sesi.get(id_sesi)

    def simpan_sesi(self, sesi):
        self._sesi[sesi.id] = sesi
        self.simpan()

    def hapus(self, id_sesi):
        self._sesi.pop(id_sesi, None)
        self.simpan()
