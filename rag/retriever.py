"""Strategi pencarian chunk di Chroma."""
from abc import ABC, abstractmethod

from .models import HasilCari


def ambil_skor(hasil):
    return hasil.skor


class BaseRetriever(ABC):
    """Kontrak semua strategi pencarian."""

    nama = "Dasar"

    def __init__(self, vectorstore):
        self._vectorstore = vectorstore

    @abstractmethod
    def cari(self, pertanyaan, filter_cari):
        """Kembalikan list HasilCari, skor tertinggi di depan."""

    def _ubah(self, pasangan_doc_skor):
        """Ubah hasil (Document, skor) dari langchain menjadi HasilCari."""
        hasil = []
        for doc, skor in pasangan_doc_skor:
            meta = doc.metadata
            hasil.append(HasilCari(str(meta.get("chunk_id", "")), meta.get("jenis", ""),
                                   meta.get("konteks", ""), doc.page_content, skor))
        return hasil


class PerJenisRetriever(BaseRetriever):
    """Cari top-k untuk tiap jenis, lalu gabungkan.

    Chunk prediksi jauh lebih banyak dari pasal, jadi cara ini menjamin
    pasal tetap mendapat tempat di konteks.
    """

    nama = "Per jenis sumber"

    def cari(self, pertanyaan, filter_cari):
        hasil = []
        # pertanyaan cukup di-embed sekali, lalu vektornya dipakai untuk tiap jenis (hemat kuota)
        vektor = self._vectorstore.embeddings.embed_query(pertanyaan)
        ubah_skor = self._vectorstore._select_relevance_score_fn()
        for jenis in filter_cari.jenis:
            pasangan = self._vectorstore.similarity_search_by_vector_with_relevance_scores(
                vektor, k=filter_cari.k, filter=filter_cari.untuk_chroma(jenis))
            dengan_skor = []
            for doc, jarak in pasangan:
                dengan_skor.append((doc, ubah_skor(jarak)))
            hasil.extend(self._ubah(dengan_skor))
        hasil.sort(key=ambil_skor, reverse=True)
        return hasil


class GlobalRetriever(BaseRetriever):
    """Cari top-k dari semua jenis sekaligus, lalu buang jenis yang tidak dicentang."""

    nama = "Global"

    def cari(self, pertanyaan, filter_cari):
        # ambil lebih banyak supaya masih cukup setelah disaring
        pasangan = self._vectorstore.similarity_search_with_relevance_scores(
            pertanyaan, k=filter_cari.k * 3, filter=None)
        hasil = []
        for item in self._ubah(pasangan):
            if item.jenis in filter_cari.jenis:
                hasil.append(item)
        return hasil[:filter_cari.k]
