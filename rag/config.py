"""Konstanta dan pengaturan yang disimpan di file .env."""
import os

FOLDER_PROJEK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(FOLDER_PROJEK, "chroma_db")
COLLECTION_NAME = "rag_dalkarhutla"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
FILE_ENV = os.path.join(FOLDER_PROJEK, ".env")


class Pengaturan:
    """Membaca dan menulis pasangan KUNCI=nilai di file .env."""

    def __init__(self, path):
        self._path = path
        self._data = {}
        self.muat()

    def muat(self):
        self._data = {}
        if not os.path.exists(self._path):
            return
        with open(self._path, encoding="utf-8") as file:
            for baris in file:
                baris = baris.strip()
                if baris and not baris.startswith("#") and "=" in baris:
                    kunci, nilai = baris.split("=", 1)
                    self._data[kunci.strip()] = nilai.strip().strip('"').strip("'")

    def simpan(self):
        with open(self._path, "w", encoding="utf-8") as file:
            for kunci, nilai in self._data.items():
                file.write(f"{kunci}={nilai}\n")

    @property
    def api_key(self):
        return self._data.get("GOOGLE_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

    @api_key.setter
    def api_key(self, nilai):
        self._data["GOOGLE_API_KEY"] = nilai.strip()
        self.simpan()
