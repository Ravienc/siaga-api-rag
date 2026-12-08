"""
app.py
======
Streamlit chat RAG untuk:
  1) Pasal-pasal Permen LHK No. P.32/2016 tentang Pengendalian Kebakaran
     Hutan dan Lahan,
  2) Hasil prediksi XGBoost (per tahun, 10 tahun),
  3) Hasil klasterisasi HDBSCAN (per tahun, 10 tahun).

REVISI retrieval: dibanding versi sebelumnya yang melakukan SATU kali
similarity_search global (top-k), versi ini melakukan retrieval TERPISAH
PER JENIS SUMBER lalu menggabungkannya. Ini wajib karena jumlah chunk
prediksi_xgboost / cluster_hdbscan jauh lebih banyak daripada chunk pasal
peraturan -> kalau dites top-k global, hasil nyaris selalu didominasi
chunk prediksi dan pasal regulasi tidak pernah terambil walau relevan.
Dengan retrieval per jenis, setiap jenis sumber yang dipilih user di
sidebar DIJAMIN mendapat slot context sendiri.

Jalankan:
    streamlit run app.py

Prasyarat:
  - Sudah menjalankan `python ingest.py` minimal sekali.
  - GOOGLE_API_KEY sudah di-set (lihat .env.example) -- JANGAN hardcode
    API key langsung di source code.
"""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_dalkarhutla"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.1-flash-lite"

# Jenis sumber yang punya dimensi waktu (difilter tahun), selain itu
# (mis. "pasal") dianggap non-temporal.
TIPE_BERTAHUN = {"prediksi_xgboost", "cluster_hdbscan"}

SYSTEM_PROMPT = """Kamu adalah asisten yang menjawab pertanyaan seputar:
1) Peraturan Menteri LHK No. P.32/2016 tentang Pengendalian Kebakaran Hutan
   dan Lahan (per pasal/ayat/poin),
2) Hasil prediksi model XGBoost terkait potensi karhutla per tahun,
3) Hasil klasterisasi HDBSCAN terkait pola karhutla per tahun.

ATURAN:
- Jawab HANYA berdasarkan "KONTEKS" di bawah ini.
- Konteks berisi beberapa jenis sumber (ditandai dengan "jenis=..."). Kalau
  pertanyaan menyangkut kewajiban/aturan/pasal, PRIORITASKAN jenis="pasal"
  sebagai dasar hukum, lalu lengkapi dengan data prediksi (jenis=
  "prediksi_xgboost"/"cluster_hdbscan") untuk konteks situasi terkini/
  mendatang bila relevan.
- Kalau pertanyaan meminta REKOMENDASI MITIGASI, gabungkan dasar hukum
  (kewajiban, pihak bertanggung jawab, tahapan menurut Permen LHK P.32/2016)
  DENGAN data prediksi (provinsi/wilayah mana, tingkat risiko, periode)
  menjadi satu rekomendasi yang koheren, bukan dua jawaban terpisah.
- Jika konteks tidak cukup untuk menjawab, katakan dengan jujur bahwa
  informasi tersebut tidak ditemukan pada data yang tersedia. Jangan mengarang.
- Kalau relevan, sebutkan dasarnya secara eksplisit, misalnya
  "berdasarkan Pasal 56 ayat (1)" atau "berdasarkan hasil XGBoost tahun 2018
  untuk provinsi X".
- Jika pertanyaan membandingkan beberapa tahun/wilayah, rangkum polanya,
  jangan hanya menyalin ulang semua angka satu per satu.

KONTEKS:
{konteks}
"""


st.set_page_config(page_title="RAG Dalkarhutla", page_icon="\U0001F525", layout="wide")


# ---------------------------------------------------------------------------
# Resource berat: dibuat SEKALI per proses lewat st.cache_resource.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menyiapkan embedding model...")
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


@st.cache_resource(show_spinner="Menghubungkan ke vector store...")
def get_vectorstore(_embeddings):
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embeddings,
        persist_directory=CHROMA_DIR,
    )


@st.cache_resource(show_spinner="Menyiapkan model LLM...")
def get_llm():
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0.2,
        thinking_budget=0,   # matikan/minimalkan reasoning internal -> lebih cepat
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


@st.cache_data(show_spinner=False, ttl=300)
def daftar_jenis_dan_tahun(_vectorstore, _versi_cache):
    """Ambil daftar nilai 'jenis' dan rentang 'tahun' yang BENAR-BENAR ada
    di koleksi, supaya pilihan filter di sidebar selalu sinkron dengan isi
    database (bukan nilai hardcode)."""
    raw = _vectorstore._collection.get(include=["metadatas"])
    jenis_set, tahun_set = set(), set()
    for m in raw["metadatas"]:
        if m.get("jenis"):
            jenis_set.add(m["jenis"])
        if m.get("tahun") is not None:
            tahun_set.add(int(m["tahun"]))
    rentang = (min(tahun_set), max(tahun_set)) if tahun_set else (None, None)
    return sorted(jenis_set), rentang


def _filter_untuk_jenis(jenis, tahun_range):
    """Susun filter Chroma untuk SATU jenis sumber saja. Jenis temporal
    (xgboost/hdbscan) ikut difilter rentang tahun; jenis non-temporal
    (mis. pasal) tidak."""
    if jenis in TIPE_BERTAHUN and tahun_range:
        return {
            "$and": [
                {"jenis": jenis},
                {"tahun": {"$gte": tahun_range[0]}},
                {"tahun": {"$lte": tahun_range[1]}},
            ]
        }
    return {"jenis": jenis}


def retrieve_per_jenis(vectorstore, pertanyaan, selected_jenis, tahun_range, k_per_jenis):
    """Retrieval TERPISAH untuk tiap jenis sumber yang dipilih, lalu
    digabung. Ini mencegah satu jenis sumber yang jumlah chunk-nya jauh
    lebih banyak (prediksi_xgboost/cluster_hdbscan) merebut semua slot
    top-k dari jenis yang jumlahnya sedikit tapi penting (pasal regulasi).

    Setiap jenis yang dicentang user di sidebar dijamin dapat `k_per_jenis`
    chunk (kalau tersedia), lalu hasilnya diurutkan ulang berdasar skor
    relevansi untuk ditampilkan di panel sumber.
    """
    hasil_total = []
    for jenis in selected_jenis:
        filter_jenis = _filter_untuk_jenis(jenis, tahun_range)
        try:
            hasil_jenis = vectorstore.similarity_search_with_relevance_scores(
                pertanyaan, k=k_per_jenis, filter=filter_jenis,
            )
        except Exception:
            hasil_jenis = []
        hasil_total.extend(hasil_jenis)

    hasil_total.sort(key=lambda pasangan: pasangan[1], reverse=True)
    return hasil_total


def format_konteks(hasil):
    bagian = []
    for i, (doc, skor) in enumerate(hasil, start=1):
        meta = doc.metadata
        bagian.append(
            f"[{i}] jenis={meta.get('jenis')} | {meta.get('konteks', '')} | skor_relevansi={skor:.3f}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(bagian)


def main():
    st.title("\U0001F525 RAG Dalkarhutla")
    st.caption("Peraturan Menteri LHK P.32/2016 \u2022 Prediksi XGBoost \u2022 Cluster HDBSCAN")

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY belum di-set. Isi dulu di file .env (lihat .env.example), lalu restart aplikasi.")
        st.stop()

    embeddings = get_embeddings()
    vectorstore = get_vectorstore(embeddings)
    llm = get_llm()

    try:
        jumlah_dokumen = vectorstore._collection.count()
    except Exception:
        jumlah_dokumen = 0

    if jumlah_dokumen == 0:
        st.warning(
            "Vector store masih kosong. Jalankan `python ingest.py` terlebih dahulu "
            "(pastikan rag_chunks.json / rag_chunks_xgboost.json / rag_chunks_hdbscan.json sudah ada)."
        )
        st.stop()

    jenis_tersedia, rentang_tahun = daftar_jenis_dan_tahun(vectorstore, jumlah_dokumen)

    with st.sidebar:
        st.header("Filter sumber data")
        selected_jenis = st.multiselect(
            "Jenis sumber", options=jenis_tersedia, default=jenis_tersedia,
            help="pasal = isi peraturan, prediksi_xgboost = hasil model XGBoost, "
                 "cluster_hdbscan = hasil klasterisasi HDBSCAN",
        )
        tahun_range = None
        if rentang_tahun[0] is not None:
            tahun_range = st.slider(
                "Rentang tahun (khusus data XGBoost/HDBSCAN)",
                min_value=rentang_tahun[0], max_value=rentang_tahun[1],
                value=rentang_tahun,
            )
        k_per_jenis = st.slider(
            "Jumlah chunk relevan PER JENIS sumber (top-k per jenis)", 2, 10, 4,
            help="Tiap jenis sumber yang dicentang di atas akan mengambil chunk "
                 "relevan sendiri-sendiri sejumlah ini, lalu digabung. Ini "
                 "mencegah jenis sumber yang chunk-nya banyak (prediksi) "
                 "mengalahkan jenis yang chunk-nya sedikit (pasal).",
        )
        st.caption(f"Total chunk di vector store: {jumlah_dokumen}")
        st.divider()
        if st.button("\U0001F504 Reset riwayat chat"):
            st.session_state.pop("messages", None)
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sumber"):
                with st.expander("Lihat sumber"):
                    st.markdown(msg["sumber"])

    pertanyaan = st.chat_input("Tanya tentang pasal, prediksi XGBoost, atau cluster HDBSCAN...")
    if not pertanyaan:
        return

    st.session_state.messages.append({"role": "user", "content": pertanyaan})
    with st.chat_message("user"):
        st.markdown(pertanyaan)

    if not selected_jenis:
        jawaban = "Tidak ada jenis sumber yang dipilih. Centang minimal satu jenis sumber di sidebar."
        with st.chat_message("assistant"):
            st.markdown(jawaban)
        st.session_state.messages.append({"role": "assistant", "content": jawaban})
        return

    with st.chat_message("assistant"):
        with st.spinner("Mencari chunk relevan per jenis sumber..."):
            hasil = retrieve_per_jenis(
                vectorstore, pertanyaan, selected_jenis, tahun_range, k_per_jenis,
            )

        if not hasil:
            jawaban = "Tidak ditemukan chunk relevan untuk filter saat ini. Coba ubah filter jenis/tahun di sidebar."
            st.markdown(jawaban)
            st.session_state.messages.append({"role": "assistant", "content": jawaban})
            return

        konteks = format_konteks(hasil)
        prompt = SYSTEM_PROMPT.format(konteks=konteks) + f"\nPertanyaan: {pertanyaan}"

        placeholder = st.empty()

        def ekstrak_teks(content):
            """content bisa str atau list of blocks (dict/str), normalisasi jadi str."""
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                potongan_teks = []
                for bagian in content:
                    if isinstance(bagian, dict):
                        potongan_teks.append(bagian.get("text", ""))
                    else:
                        potongan_teks.append(str(bagian))
                return "".join(potongan_teks)
            return str(content) if content is not None else ""

        teks_jawaban = ""
        try:
            for potongan in llm.stream(prompt):
                teks_jawaban += ekstrak_teks(potongan.content)
                placeholder.markdown(teks_jawaban + "▌")
        except Exception as e:
            teks_jawaban = f"Terjadi error saat memanggil LLM: {e}"
        placeholder.markdown(teks_jawaban)

        sumber_md = "\n\n".join(
            f"**[{i + 1}] {d.metadata.get('jenis')}** \u2014 {d.metadata.get('konteks', '')} "
            f"(skor relevansi: {s:.3f})"
            for i, (d, s) in enumerate(hasil)
        )
        with st.expander("Lihat sumber"):
            st.markdown(sumber_md)

    st.session_state.messages.append({
        "role": "assistant", "content": teks_jawaban, "sumber": sumber_md,
    })


if __name__ == "__main__":
    main()