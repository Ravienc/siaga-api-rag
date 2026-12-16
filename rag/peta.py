"""Titik risiko karhutla untuk peta, dibaca langsung dari file JSON (tanpa Chroma dan tanpa API)."""
import json
import os
from dataclasses import dataclass

import contourpy
import numpy as np

from .exceptions import DataPetaError

# Titik tengah kasar tiap provinsi (lintang, bujur), memakai nama seperti di data.
PUSAT_PROVINSI = {
    "Aceh": (4.7, 96.7),
    "North Sumatra": (2.1, 99.0),
    "West Sumatra": (-0.9, 100.4),
    "Riau": (0.5, 101.8),
    "Riau Islands": (1.0, 104.5),
    "Jambi": (-1.6, 103.6),
    "South Sumatra": (-3.1, 104.2),
    "Bangka-Belitung Islands": (-2.7, 106.4),
    "Bengkulu": (-3.8, 102.3),
    "Lampung": (-4.9, 105.0),
    "Banten": (-6.4, 106.1),
    "Jakarta Special Capital Region": (-6.2, 106.8),
    "West Java": (-6.9, 107.6),
    "Central Java": (-7.2, 110.0),
    "Special Region of Yogyakarta": (-7.9, 110.4),
    "East Java": (-7.9, 112.6),
    "Bali": (-8.4, 115.2),
    "West Nusa Tenggara": (-8.6, 117.4),
    "East Nusa Tenggara": (-9.5, 121.0),
    "West Kalimantan": (0.1, 110.5),
    "Central Kalimantan": (-1.7, 113.4),
    "South Kalimantan": (-3.0, 115.3),
    "East Kalimantan": (0.5, 116.4),
    "North Kalimantan": (3.0, 116.4),
    "North Sulawesi": (1.0, 124.5),
    "Gorontalo": (0.7, 122.4),
    "Central Sulawesi": (-1.4, 121.4),
    "West Sulawesi": (-2.5, 119.4),
    "South Sulawesi": (-3.7, 120.0),
    "Southeast Sulawesi": (-4.0, 122.1),
    "Maluku": (-3.2, 128.0),
    "North Maluku": (1.6, 127.8),
    "West Papua": (-1.3, 132.5),
    "Papua": (-4.0, 138.0),
}


@dataclass
class TitikRisiko:
    jenis: str  # "prediksi_xgboost" atau "cluster_hdbscan"
    nama: str
    lat: float
    lon: float
    tingkat: str
    keterangan: str


class DataPeta:
    """Membaca file prediksi XGBoost dan klaster HDBSCAN sekali, lalu mengelompokkannya per bulan."""

    def __init__(self, folder):
        self._per_bulan = {}
        for chunk in self._baca(os.path.join(folder, "rag_chunks_xgboost.json")):
            self._simpan(chunk, self._dari_xgboost(chunk))
        for chunk in self._baca(os.path.join(folder, "rag_chunks_hdbscan.json")):
            self._simpan(chunk, self._dari_hdbscan(chunk))

    def _baca(self, path):
        try:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
        except OSError as error:
            raise DataPetaError(f"File data peta tidak terbaca: {error}")
        except ValueError:
            raise DataPetaError(f"File data peta rusak: {path}")

    def _simpan(self, chunk, titik):
        bulan = int(chunk["chunk_id"].split("-")[-1])
        kunci = (chunk["tahun"], bulan)
        if kunci not in self._per_bulan:
            self._per_bulan[kunci] = []
        self._per_bulan[kunci].append(titik)

    def _dari_xgboost(self, chunk):
        data = chunk["entitas"]
        lat, lon = PUSAT_PROVINSI[data["provinsi"]]
        peluang = (data["prob_tinggi"] + data["prob_sangat_tinggi"]) * 100
        keterangan = f"Peluang tingkat Tinggi atau Sangat Tinggi {peluang:.0f}%, skor keparahan {data['skor_keparahan_ekspektasi']}"
        return TitikRisiko("prediksi_xgboost", data["provinsi"], lat, lon, data["label_prediksi"], keterangan)

    def _dari_hdbscan(self, chunk):
        data = chunk["entitas"]
        nama = f"Klaster {data['cluster']} ({data['provinsi_dominan']})"
        keterangan = f"Skor risiko klaster {data['skor_risiko']}"
        return TitikRisiko("cluster_hdbscan", nama, data["lat_pusat"], data["lon_pusat"],
                           data["tingkat_risiko"], keterangan)

    def titik(self, tahun, bulan):
        kunci = (tahun, bulan)
        if kunci in self._per_bulan:
            return self._per_bulan[kunci]
        return []


BOBOT_RISIKO = {"Rendah": 0.2, "Sedang": 0.5, "Tinggi": 0.8, "Sangat Tinggi": 1.0}
AMBANG_ZONA = [0.12, 0.25, 0.4, 0.55, 0.7, 0.85]  # tiap ambang jadi satu lapis warna di peta
SEBARAN = 1.6  # derajat, seberapa jauh pengaruh satu provinsi menyebar
LINTANG = np.arange(-14.5, 9.51, 0.25)
BUJUR = np.arange(91.0, 145.01, 0.25)


def zona_risiko(titik_provinsi):
    """Gabungkan semua provinsi jadi lapisan zona. Hasilnya satu daftar poligon per ambang, dari rendah ke tinggi."""
    bujur, lintang = np.meshgrid(BUJUR, LINTANG)
    medan = np.zeros_like(bujur)
    for titik in titik_provinsi:
        jarak2 = (lintang - titik.lat) ** 2 + (bujur - titik.lon) ** 2
        medan += BOBOT_RISIKO[titik.tingkat] * np.exp(-jarak2 / (2 * SEBARAN ** 2))
    pembuat = contourpy.contour_generator(BUJUR, LINTANG, medan)
    hasil = []
    for ambang in AMBANG_ZONA:
        # contourpy memberi (bujur, lintang); peta butuh (lintang, bujur)
        hasil.append([[(y, x) for x, y in garis] for garis in pembuat.lines(ambang)])
    return hasil
