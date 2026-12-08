"""Tes tanpa internet: Chroma dan Gemini diganti objek palsu.

Jalankan: python -m unittest
"""
import os
import tempfile
import unittest

from rag.asisten import AsistenRag
from rag.config import Pengaturan
from rag.exceptions import FilterError, LLMError, RagError
from rag.llm import GeminiLLM
from rag.models import FilterCari
from rag.retriever import GlobalRetriever, PerJenisRetriever


class DocPalsu:
    def __init__(self, chunk_id, jenis):
        self.page_content = f"isi {chunk_id}"
        self.metadata = {"chunk_id": chunk_id, "jenis": jenis, "konteks": f"konteks {chunk_id}"}


class VectorstorePalsu:
    """Meniru similarity_search_with_relevance_scores milik Chroma."""

    def __init__(self):
        self.data = [(DocPalsu("p1", "pasal"), 0.6), (DocPalsu("p2", "pasal"), 0.4),
                     (DocPalsu("x1", "prediksi_xgboost"), 0.9), (DocPalsu("x2", "prediksi_xgboost"), 0.8)]
        self.filter_dipakai = []

        self.embeddings = self
        self.jumlah_embed = 0

    def embed_query(self, teks):
        self.jumlah_embed += 1
        return [0.0]

    def _select_relevance_score_fn(self):
        return lambda jarak: 1 - jarak

    def similarity_search_by_vector_with_relevance_scores(self, vektor, k, filter=None):
        hasil = []
        for doc, skor in self.similarity_search_with_relevance_scores("", k, filter):
            hasil.append((doc, 1 - skor))  # Chroma memberi jarak, bukan skor
        return hasil

    def similarity_search_with_relevance_scores(self, pertanyaan, k, filter=None):
        self.filter_dipakai.append(filter)
        hasil = []
        for doc, skor in self.data:
            if filter is None or doc.metadata["jenis"] in str(filter):
                hasil.append((doc, skor))
        return hasil[:k]


class Potongan:
    def __init__(self, content):
        self.content = content


class ChatPalsu:
    """Gagal sejumlah kali dengan pesan tertentu, lalu menjawab."""

    def __init__(self, gagal=0, pesan="503 UNAVAILABLE"):
        self.gagal = gagal
        self.pesan = pesan
        self.dipanggil = 0

    def stream(self, prompt):
        self.dipanggil += 1
        if self.dipanggil <= self.gagal:
            raise RuntimeError(self.pesan)
        yield Potongan("Halo ")
        yield Potongan([{"text": "dunia"}])


class TesFilter(unittest.TestCase):
    def test_validasi(self):
        with self.assertRaises(FilterError):
            FilterCari([]).validasi()
        with self.assertRaises(FilterError):
            FilterCari(["pasal"], 2030, 2026).validasi()
        FilterCari(["pasal"]).validasi()

    def test_tahun_hanya_untuk_prediksi(self):
        filter_cari = FilterCari(["pasal"], 2026, 2030)
        self.assertEqual(filter_cari.untuk_chroma("pasal"), {"jenis": "pasal"})
        self.assertIn("$and", filter_cari.untuk_chroma("prediksi_xgboost"))


class TesRetriever(unittest.TestCase):
    def test_per_jenis_menjamin_pasal_ikut(self):
        store = VectorstorePalsu()
        hasil = PerJenisRetriever(store).cari("tanya", FilterCari(["pasal", "prediksi_xgboost"], k=1))
        self.assertEqual([h.chunk_id for h in hasil], ["x1", "p1"])
        self.assertEqual(len(store.filter_dipakai), 2)
        self.assertEqual(store.jumlah_embed, 1)

    def test_global_menyaring_jenis(self):
        hasil = GlobalRetriever(VectorstorePalsu()).cari("tanya", FilterCari(["pasal"], k=2))
        for item in hasil:
            self.assertEqual(item.jenis, "pasal")


class TesLLM(unittest.TestCase):
    def test_coba_ulang_saat_sibuk(self):
        chat = ChatPalsu(gagal=2)
        teks = "".join(GeminiLLM(chat, jeda=0).stream("p"))
        self.assertEqual(teks, "Halo dunia")
        self.assertEqual(chat.dipanggil, 3)

    def test_error_lain_tidak_diulang(self):
        chat = ChatPalsu(gagal=1, pesan="400 INVALID_ARGUMENT")
        with self.assertRaises(LLMError):
            list(GeminiLLM(chat, jeda=0).stream("p"))
        self.assertEqual(chat.dipanggil, 1)


class TesAsisten(unittest.TestCase):
    def test_alur_lengkap(self):
        asisten = AsistenRag(VectorstorePalsu(), GeminiLLM(ChatPalsu(), jeda=0))
        hasil = asisten.cari("apa itu karhutla", FilterCari(["pasal"]), "Per jenis sumber")
        self.assertIn("isi p1", asisten.susun_prompt("apa itu karhutla", hasil))
        self.assertEqual("".join(asisten.jawab("apa itu karhutla", hasil)), "Halo dunia")

    def test_kuota_habis_jadi_pesan_jelas(self):
        store = VectorstorePalsu()

        def habis(teks):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        store.embed_query = habis
        asisten = AsistenRag(store, GeminiLLM(ChatPalsu()))
        with self.assertRaises(RagError) as konteks:
            asisten.cari("tanya", FilterCari(["pasal"]), "Per jenis sumber")
        self.assertIn("Kuota", str(konteks.exception))

    def test_pertanyaan_kosong(self):
        asisten = AsistenRag(VectorstorePalsu(), GeminiLLM(ChatPalsu()))
        with self.assertRaises(RagError):
            asisten.cari("  ", FilterCari(["pasal"]), "Global")


class TesPengaturan(unittest.TestCase):
    def test_simpan_dan_baca(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, ".env")
            with open(path, "w", encoding="utf-8") as file:
                file.write("# komentar\nLAIN=1\n")
            Pengaturan(path).api_key = "  abc  "
            baru = Pengaturan(path)
            self.assertEqual(baru.api_key, "abc")
            self.assertEqual(baru._data["LAIN"], "1")


if __name__ == "__main__":
    unittest.main()
