"""Data yang dipertukarkan antar-class."""
from dataclasses import dataclass, field

from .exceptions import FilterError

TIPE_BERTAHUN = ["prediksi_xgboost", "cluster_hdbscan"]


@dataclass
class FilterCari:
    """Pilihan pengguna di sidebar."""
    jenis: list = field(default_factory=list)
    tahun_awal: int = 2000
    tahun_akhir: int = 2100
    k: int = 4

    def validasi(self):
        if not self.jenis:
            raise FilterError("Centang minimal satu jenis sumber.")
        if self.tahun_awal > self.tahun_akhir:
            raise FilterError("Tahun awal tidak boleh lebih besar dari tahun akhir.")
        if self.k < 1 or self.k > 20:
            raise FilterError("Top-k harus antara 1 dan 20.")

    def untuk_chroma(self, jenis):
        """Filter Chroma untuk satu jenis. Hanya data prediksi yang punya tahun."""
        if jenis in TIPE_BERTAHUN:
            return {"$and": [{"jenis": jenis},
                             {"tahun": {"$gte": self.tahun_awal}},
                             {"tahun": {"$lte": self.tahun_akhir}}]}
        return {"jenis": jenis}


@dataclass
class HasilCari:
    """Satu chunk hasil pencarian beserta skornya."""
    chunk_id: str
    jenis: str
    konteks: str
    teks: str
    skor: float

    def label(self):
        return f"{self.jenis} - {self.konteks} (skor {self.skor:.3f})"

    def untuk_prompt(self, nomor):
        return (f"[{nomor}] jenis={self.jenis} | {self.konteks} | "
                f"skor_relevansi={self.skor:.3f}\n{self.teks}")
