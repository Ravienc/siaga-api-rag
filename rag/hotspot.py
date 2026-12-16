"""Titik panas (hotspot) harian, dibaca langsung dari dataset_parquet/hotspots.parquet.

Dipakai khusus untuk tanggal yang datanya tersedia (per rencana data: November 2026),
karena sumber ini dianggap lebih bisa dipertanggungjawabkan daripada ringkasan JSON
bulanan. Hanya baris dengan confidence "high" atau "nominal" yang dipakai, dan di antara
itu hanya 1% dengan FRP tertinggi yang diambil - ini mengindikasikan kebakaran besar,
bukan asap tipis atau titik panas kecil yang kurang berarti untuk mitigasi.
"""
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .exceptions import DataPetaError
from .peta import TitikRisiko

KOLOM = ["acq_date", "latitude", "longitude", "province", "confidence", "frp", "satellite", "daynight"]
CONFIDENCE_DIPAKAI = ["high", "nominal"]
PERSENTIL_FRP = 0.95  # ambil 1% titik dengan FRP tertinggi saja (indikasi kebakaran besar)

# seberapa jauh (derajat) pengaruh satu titik panas menyebar: nyala api sempit mengikuti persis
# lokasi titik, asap jauh lebih lebar sehingga titik-titik yang berdekatan tampak menyatu jadi gumpalan
SIGMA_API = 0.015   # kira-kira 1.5 km
SIGMA_ASAP = 0.09   # kira-kira 9 km
# skala "kejenuhan": makin kecil nilainya, makin cepat medan menyala/menebal penuh (nilai mendekati 1)
SKALA_API = 20.0
SKALA_ASAP = 60.0


def _tingkat_dari_frp(frp):
    """Mengelompokkan kekuatan titik panas (FRP, dalam MW) ke 4 tingkat yang sama dengan peta risiko."""
    if frp < 5:
        return "Rendah"
    if frp < 15:
        return "Sedang"
    if frp < 40:
        return "Tinggi"
    return "Sangat Tinggi"


class DataHotspot:
    """Mengelompokkan titik panas kebakaran besar (confidence high/nominal, FRP 1% teratas) per
    (tahun, bulan); semua tanggal dalam satu bulan ditumpuk jadi satu tampilan (tidak dipisah per hari)."""

    def __init__(self, folder):
        path = os.path.join(folder, "dataset_parquet", "hotspots.parquet")
        try:
            df = pd.read_parquet(path, columns=KOLOM)
        except (OSError, ValueError) as error:
            raise DataPetaError(f"File hotspot tidak terbaca: {error}")
        except ImportError as error:
            raise DataPetaError(f"Pustaka pembaca parquet belum terpasang: {error}")

        df = df[df["confidence"].astype(str).str.lower().isin(CONFIDENCE_DIPAKAI)].copy()
        self.ambang_frp = float(df["frp"].quantile(PERSENTIL_FRP)) if not df.empty else 0.0
        df = df[df["frp"] >= self.ambang_frp]
        tanggal = pd.to_datetime(df["acq_date"])
        df["kunci"] = list(zip(tanggal.dt.year, tanggal.dt.month))
        self._per_bulan = {kunci: sub for kunci, sub in df.groupby("kunci")}

    def bulan_tersedia(self):
        """Semua (tahun, bulan) yang punya data (confidence high/nominal, FRP 1% teratas), terurut."""
        return sorted(self._per_bulan)

    def ada(self, tahun, bulan):
        return (tahun, bulan) in self._per_bulan

    def titik(self, tahun, bulan):
        """Daftar TitikRisiko (satu per baris data, seluruh bulan ditumpuk). [] jika tidak ada data."""
        sub = self._per_bulan.get((tahun, bulan))
        if sub is None:
            return []
        hasil = []
        for _, baris in sub.iterrows():
            keterangan = (f"Titik panas terdeteksi, FRP {baris['frp']:.1f} MW, satelit {baris['satellite']}, "
                         f"{baris['daynight']}, kepercayaan {baris['confidence']}")
            hasil.append(TitikRisiko("hotspot", str(baris["province"]), float(baris["latitude"]),
                                     float(baris["longitude"]), _tingkat_dari_frp(baris["frp"]), keterangan))
        return hasil

    def titik_mentah(self, tahun, bulan):
        """lat, lon, frp (array numpy polos) satu bulan, dipakai untuk menggambar medan api/asap."""
        sub = self._per_bulan.get((tahun, bulan))
        if sub is None:
            return np.empty(0), np.empty(0), np.empty(0)
        return (sub["latitude"].to_numpy(dtype=float), sub["longitude"].to_numpy(dtype=float),
                sub["frp"].to_numpy(dtype=float))


def medan_api_asap(lat_titik, lon_titik, frp_titik, lintang, bujur):
    """Dua medan skalar 0..1 pada grid (baris=lintang, kolom=bujur): inti nyala (sempit) dan
    sebaran asap (lebar), dibobot FRP lalu dijenuhkan. Titik-titik yang berdekatan saling menumpuk
    bobotnya, jadi garis titik panas yang rapat tampak sebagai satu alur nyala menyatu dengan asap
    yang makin tebal, bukan titik-titik terpisah."""
    bentuk = (len(lintang), len(bujur))
    if len(lat_titik) == 0 or len(lintang) < 2 or len(bujur) < 2:
        kosong = np.zeros(bentuk)
        return kosong, kosong

    # baris (lintang) menurun dari atas ke bawah kanvas; kolom (bujur) menaik dari kiri ke kanan
    baris = np.searchsorted(-lintang, -lat_titik)
    kolom = np.searchsorted(bujur, lon_titik)
    dalam_batas = (baris > 0) & (baris < len(lintang)) & (kolom > 0) & (kolom < len(bujur))
    baris, kolom, bobot = baris[dalam_batas], kolom[dalam_batas], frp_titik[dalam_batas]

    tumpuk = np.zeros(bentuk)
    np.add.at(tumpuk, (baris, kolom), bobot)

    dy = abs(lintang[1] - lintang[0]) or 1e-6
    dx = abs(bujur[1] - bujur[0]) or 1e-6
    mentah_api = gaussian_filter(tumpuk, sigma=(SIGMA_API / dy, SIGMA_API / dx))
    mentah_asap = gaussian_filter(tumpuk, sigma=(SIGMA_ASAP / dy, SIGMA_ASAP / dx))
    api = 1 - np.exp(-mentah_api / SKALA_API)
    asap = 1 - np.exp(-mentah_asap / SKALA_ASAP)
    return api, asap