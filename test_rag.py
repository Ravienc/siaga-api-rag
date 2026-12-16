"""Tes tanpa internet: Chroma dan Gemini diganti objek palsu.

Jalankan: python -m unittest
"""
import os
import tempfile
import unittest

from rag.asisten import AsistenRag, buat_kueri
from rag.config import Pengaturan
from rag.exceptions import DataPetaError, FilterError, LLMError, RagError
from rag.llm import GeminiLLM
from rag.models import FilterCari
import numpy as np

from rag.peta import AMBANG_ZONA, DataPeta, medan_risiko
from rag.riwayat import PenyimpanRiwayat, Sesi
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

    def similarity_search_by_vector_with_relevance_scores(self, vektor, k, filter):
        hasil = []
        for doc, skor in self.similarity_search_with_relevance_scores("", k, filter):
            hasil.append((doc, 1 - skor))  # Chroma memberi jarak, bukan skor
        return hasil

    def similarity_search_with_relevance_scores(self, pertanyaan, k, filter):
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

    def __init__(self, gagal, pesan):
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
            FilterCari([], 2000, 2100, 4).validasi()
        with self.assertRaises(FilterError):
            FilterCari(["pasal"], 2030, 2026, 4).validasi()
        FilterCari(["pasal"], 2000, 2100, 4).validasi()

    def test_tahun_hanya_untuk_prediksi(self):
        filter_cari = FilterCari(["pasal"], 2026, 2030, 4)
        self.assertEqual(filter_cari.untuk_chroma("pasal"), {"jenis": "pasal"})
        self.assertIn("$and", filter_cari.untuk_chroma("prediksi_xgboost"))


class TesRetriever(unittest.TestCase):
    def test_per_jenis_menjamin_pasal_ikut(self):
        store = VectorstorePalsu()
        hasil = PerJenisRetriever(store).cari("tanya", FilterCari(["pasal", "prediksi_xgboost"], 2000, 2100, 1))
        self.assertEqual([h.chunk_id for h in hasil], ["x1", "p1"])
        self.assertEqual(len(store.filter_dipakai), 2)
        self.assertEqual(store.jumlah_embed, 1)

    def test_global_menyaring_jenis(self):
        hasil = GlobalRetriever(VectorstorePalsu()).cari("tanya", FilterCari(["pasal"], 2000, 2100, 2))
        for item in hasil:
            self.assertEqual(item.jenis, "pasal")


class TesLLM(unittest.TestCase):
    def test_coba_ulang_saat_sibuk(self):
        chat = ChatPalsu(2, "503 UNAVAILABLE")
        teks = "".join(GeminiLLM(chat, 4, 0).stream("p", None))
        self.assertEqual(teks, "Halo dunia")
        self.assertEqual(chat.dipanggil, 3)

    def test_error_lain_tidak_diulang(self):
        chat = ChatPalsu(1, "400 INVALID_ARGUMENT")
        with self.assertRaises(LLMError):
            list(GeminiLLM(chat, 4, 0).stream("p", None))
        self.assertEqual(chat.dipanggil, 1)


class TesAsisten(unittest.TestCase):
    def test_alur_lengkap(self):
        asisten = AsistenRag(VectorstorePalsu(), GeminiLLM(ChatPalsu(0, "503 UNAVAILABLE"), 4, 0))
        hasil = asisten.cari("apa itu karhutla", FilterCari(["pasal"], 2000, 2100, 4), "Per jenis sumber", [])
        self.assertIn("isi p1", asisten.susun_prompt("apa itu karhutla", hasil, []))
        self.assertEqual("".join(asisten.jawab("apa itu karhutla", hasil, None, [])), "Halo dunia")

    def test_kuota_habis_jadi_pesan_jelas(self):
        store = VectorstorePalsu()

        def habis(teks):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        store.embed_query = habis
        asisten = AsistenRag(store, GeminiLLM(ChatPalsu(0, "503 UNAVAILABLE"), 4, 0))
        with self.assertRaises(RagError) as konteks:
            asisten.cari("tanya", FilterCari(["pasal"], 2000, 2100, 4), "Per jenis sumber", [])
        self.assertIn("Kuota", str(konteks.exception))

    def test_pertanyaan_kosong(self):
        asisten = AsistenRag(VectorstorePalsu(), GeminiLLM(ChatPalsu(0, "503 UNAVAILABLE"), 4, 0))
        with self.assertRaises(RagError):
            asisten.cari("  ", FilterCari(["pasal"], 2000, 2100, 4), "Global", [])


class TesRiwayat(unittest.TestCase):
    def test_simpan_dan_muat_ulang(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "riwayat.json")
            sesi = Sesi.baru()
            sesi.tambah("user", "Siapa yang bertanggung jawab atas karhutla di tingkat kabupaten?", "")
            sesi.tambah("asisten", "Bupati.", "[1] pasal")
            penyimpan = PenyimpanRiwayat(path)
            penyimpan.simpan_sesi(sesi)
            baru = PenyimpanRiwayat(path).ambil(sesi.id)
            self.assertEqual([p.teks for p in baru.pesan], ["Siapa yang bertanggung jawab atas karhutla di tingkat kabupaten?", "Bupati."])
            self.assertEqual(baru.pesan[1].sumber, "[1] pasal")
            self.assertTrue(baru.judul.endswith("..."))  # judul dipotong dari pertanyaan pertama

    def test_file_rusak_tidak_membuat_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "riwayat.json")
            with open(path, "w", encoding="utf-8") as file:
                file.write("{bukan json")
            self.assertEqual(PenyimpanRiwayat(path).daftar(), [])
            self.assertTrue(os.path.exists(path + ".rusak"))

    def test_hapus_dan_urutan_terbaru(self):
        penyimpan = PenyimpanRiwayat(None)
        lama, baru = Sesi.baru(), Sesi.baru()
        lama.diperbarui = "2026-01-01 10:00:00"
        baru.diperbarui = "2026-01-02 10:00:00"
        penyimpan.simpan_sesi(lama)
        penyimpan.simpan_sesi(baru)
        self.assertEqual(penyimpan.daftar()[0].id, baru.id)
        penyimpan.hapus(baru.id)
        self.assertIsNone(penyimpan.ambil(baru.id))

    def test_riwayat_masuk_prompt_dan_kueri(self):
        sesi = Sesi.baru()
        sesi.tambah("user", "Provinsi mana paling berisiko pada 2028?", "")
        sesi.tambah("asisten", "Riau.", "")
        self.assertEqual(buat_kueri("kalau 2029?", sesi.pesan), "Provinsi mana paling berisiko pada 2028? kalau 2029?")
        panjang = "jelaskan dasar hukum pengendalian karhutla di tingkat provinsi secara lengkap"
        self.assertEqual(buat_kueri(panjang, sesi.pesan), panjang)  # pertanyaan baru tidak digabung
        asisten = AsistenRag(VectorstorePalsu(), GeminiLLM(ChatPalsu(0, "503 UNAVAILABLE"), 4, 0))
        prompt = asisten.susun_prompt("kalau 2029?", [], sesi.pesan)
        self.assertIn("Asisten: Riau.", prompt)
        self.assertNotIn("RIWAYAT PERCAKAPAN:", asisten.susun_prompt("tanya", [], []))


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


class TesPeta(unittest.TestCase):
    def setUp(self):
        self.folder = os.path.dirname(os.path.abspath(__file__))

    def test_bulan_pertama_berisi_provinsi_dan_klaster(self):
        titik = DataPeta(self.folder).titik(2026, 11)
        self.assertEqual({t.jenis for t in titik}, {"prediksi_xgboost", "cluster_hdbscan"})
        self.assertEqual(len([t for t in titik if t.jenis == "prediksi_xgboost"]), 34)

    def test_medan_risiko_tertinggi_di_dekat_provinsi(self):
        provinsi = [x for x in DataPeta(self.folder).titik(2026, 11) if x.jenis == "prediksi_xgboost"]
        titik = provinsi[0]
        lintang = np.array([titik.lat, titik.lat + 30])
        bujur = np.array([titik.lon])
        medan = medan_risiko(provinsi, lintang, bujur)
        self.assertGreater(medan[0, 0], AMBANG_ZONA[0])  # dekat provinsi: masuk zona
        self.assertLess(medan[1, 0], AMBANG_ZONA[0])  # jauh dari semua provinsi: di luar zona

    def test_bulan_di_luar_data_kosong(self):
        self.assertEqual(DataPeta(self.folder).titik(2020, 1), [])

    def test_folder_tanpa_data_error(self):
        with tempfile.TemporaryDirectory() as kosong:
            with self.assertRaises(DataPetaError):
                DataPeta(kosong)


if __name__ == "__main__":
    unittest.main()
