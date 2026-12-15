"""Penghubung retriever dan LLM: inti alur RAG."""
from .exceptions import RagError
from .retriever import GlobalRetriever, PerJenisRetriever

SYSTEM_PROMPT = """Kamu adalah asisten yang menjawab pertanyaan seputar:
1) Peraturan Menteri LHK No. P.32/2016 tentang Pengendalian Kebakaran Hutan
   dan Lahan (per pasal/ayat/poin),
2) Hasil prediksi model XGBoost terkait potensi karhutla per tahun,
3) Hasil klasterisasi HDBSCAN terkait pola karhutla per tahun.

ATURAN:
- Jawab HANYA berdasarkan "KONTEKS" di bawah ini. "RIWAYAT PERCAKAPAN" (jika ada)
  hanya untuk memahami pertanyaan lanjutan, bukan sumber fakta baru.
- Kalau pertanyaan menyangkut kewajiban/aturan/pasal, PRIORITASKAN jenis="pasal"
  sebagai dasar hukum, lalu lengkapi dengan data prediksi bila relevan.
- Kalau pertanyaan meminta REKOMENDASI MITIGASI, gabungkan dasar hukum
  (kewajiban, pihak bertanggung jawab, tahapan) DENGAN data prediksi
  (wilayah, tingkat risiko, periode) menjadi satu rekomendasi.
- Jika konteks tidak cukup, katakan bahwa informasi tidak ditemukan pada data
  yang tersedia. Jangan mengarang.
- Sebutkan dasarnya, misalnya "berdasarkan Pasal 56 ayat (1)" atau
  "berdasarkan hasil XGBoost tahun 2028 untuk provinsi X".
- Jika membandingkan beberapa tahun/wilayah, rangkum polanya.

KONTEKS:
{konteks}
"""

JUMLAH_RIWAYAT = 6  # pesan terakhir yang ikut ke prompt
BATAS_TEKS_RIWAYAT = 600  # jawaban lama dipotong agar prompt tidak membengkak
KATA_PERTANYAAN_PENDEK = 6


def buat_kueri(pertanyaan, riwayat):
    """Pertanyaan lanjutan yang pendek ("kalau 2029?") digabung dengan pertanyaan sebelumnya
    agar pencarian punya topik."""
    if riwayat and len(pertanyaan.split()) <= KATA_PERTANYAAN_PENDEK:
        for pesan in reversed(riwayat):
            if pesan.peran == "user":
                return f"{pesan.teks} {pertanyaan}"
    return pertanyaan


def teks_riwayat(riwayat):
    baris = []
    for pesan in riwayat[-JUMLAH_RIWAYAT:]:
        nama = "Pengguna" if pesan.peran == "user" else "Asisten"
        baris.append(f"{nama}: {pesan.teks[:BATAS_TEKS_RIWAYAT]}")
    return "\n".join(baris)


class AsistenRag:
    """Menyimpan vector store, strategi pencarian, dan LLM (composition)."""

    def __init__(self, vectorstore, llm):
        self._vectorstore = vectorstore
        self._llm = llm
        self._strategi = {}
        for retriever in (PerJenisRetriever(vectorstore), GlobalRetriever(vectorstore)):
            self._strategi[retriever.nama] = retriever

    @property
    def nama_strategi(self):
        return list(self._strategi)

    def jumlah_chunk(self):
        return self._vectorstore._collection.count()

    def jenis_dan_tahun(self):
        """Nilai jenis dan tahun yang benar-benar ada di koleksi."""
        jenis, tahun = set(), set()
        for meta in self._vectorstore._collection.get(include=["metadatas"])["metadatas"]:
            if meta.get("jenis"):
                jenis.add(meta["jenis"])
            if meta.get("tahun") is not None:
                tahun.add(int(meta["tahun"]))
        return sorted(jenis), sorted(tahun)

    def cari(self, pertanyaan, filter_cari, nama_strategi, riwayat):
        filter_cari.validasi()
        if not pertanyaan.strip():
            raise RagError("Pertanyaan masih kosong.")
        try:
            # polymorphism: cari() dipanggil sama, caranya tergantung strategi
            return self._strategi[nama_strategi].cari(buat_kueri(pertanyaan, riwayat), filter_cari)
        except RagError:
            raise
        except Exception as error:
            if "RESOURCE_EXHAUSTED" in str(error) or "429" in str(error):
                raise RagError("Kuota embedding Gemini habis. Tunggu sampai kuota pulih "
                               "atau ganti API key lewat Pengaturan.")
            raise RagError(f"Gagal mencari chunk: {error}")

    def susun_prompt(self, pertanyaan, hasil, riwayat):
        konteks = []
        for nomor, item in enumerate(hasil, start=1):
            konteks.append(item.untuk_prompt(nomor))
        prompt = SYSTEM_PROMPT.format(konteks="\n\n".join(konteks))
        if riwayat:
            prompt += f"\nRIWAYAT PERCAKAPAN:\n{teks_riwayat(riwayat)}\n"
        return prompt + f"\nPertanyaan: {pertanyaan}"

    def jawab(self, pertanyaan, hasil, saat_coba_ulang, riwayat):
        """Potongan teks jawaban dari LLM."""
        return self._llm.stream(self.susun_prompt(pertanyaan, hasil, riwayat), saat_coba_ulang)
