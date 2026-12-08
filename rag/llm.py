"""Pembungkus model bahasa (Gemini)."""
import time

from .exceptions import LLMError


def teks_dari(content):
    """Isi potongan jawaban bisa berupa str atau list of blocks."""
    if isinstance(content, str):
        return content
    hasil = ""
    if isinstance(content, list):
        for bagian in content:
            if isinstance(bagian, dict):
                hasil += bagian.get("text", "")
            else:
                hasil += str(bagian)
    return hasil


class GeminiLLM:
    """Mengirim prompt dan menerima jawaban bertahap, dengan coba ulang saat server sibuk."""

    def __init__(self, chat_model, max_coba=4, jeda=5):
        self._chat_model = chat_model
        self._max_coba = max_coba
        self._jeda = jeda

    def stream(self, prompt, saat_coba_ulang=None):
        """Hasilkan potongan teks satu per satu."""
        for percobaan in range(1, self._max_coba + 1):
            sudah_mulai = False
            try:
                for potongan in self._chat_model.stream(prompt):
                    sudah_mulai = True
                    yield teks_dari(potongan.content)
                return
            except Exception as error:
                pesan = str(error)
                sibuk = "503" in pesan or "429" in pesan
                # tidak diulang kalau teks sudah tampil, agar jawaban tidak dobel
                if sudah_mulai or not sibuk or percobaan == self._max_coba:
                    raise LLMError(f"Gagal memanggil LLM: {pesan}")
                if saat_coba_ulang is not None:
                    saat_coba_ulang(percobaan, self._max_coba - 1)
                time.sleep(self._jeda)
