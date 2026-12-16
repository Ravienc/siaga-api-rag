"""Custom exception aplikasi RAG Dalkarhutla."""


class RagError(Exception):
    """Induk semua error aplikasi, supaya GUI cukup menangkap satu jenis."""


class ApiKeyError(RagError):
    """GOOGLE_API_KEY belum diisi."""

    def __init__(self):
        super().__init__("GOOGLE_API_KEY belum diisi. Klik tombol Pengaturan API key.")


class VectorStoreKosongError(RagError):
    """Chroma belum berisi chunk."""

    def __init__(self, folder):
        super().__init__(f"Vector store di '{folder}' kosong. Jalankan `python ingest.py` dulu.")
        self.folder = folder


class FilterError(RagError):
    """Isian filter dari pengguna tidak valid."""


class LLMError(RagError):
    """Gagal memanggil model bahasa."""


class RiwayatError(RagError):
    """Riwayat chat gagal dibaca atau disimpan."""


class DataPetaError(RagError):
    """File data peta tidak terbaca atau rusak."""
