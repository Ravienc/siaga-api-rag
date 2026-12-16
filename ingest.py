"""Memasukkan chunk JSON ke ChromaDB. Jalankan ulang setiap file chunk berubah:
    python ingest.py
"""
import json
import time
from pathlib import Path

from langchain_core.documents import Document

from rag.config import FILE_ENV, Pengaturan
from rag.koneksi import buat_vectorstore

# File yang belum ada dilewati.
SUMBER_CHUNK = [
    "rag_chunks.json",
    "rag_chunks_xgboost.json",
    "rag_chunks_hdbscan.json",
]

BATCH_SIZE = 20          # kecilkan kalau kena rate limit
JEDA_ANTAR_BATCH = 2     # detik
MAX_RETRY = 5            # percobaan ulang per batch saat 429
JEDA_RETRY = 45          # detik, limit free tier dihitung per menit


def tambah_dengan_retry(vectorstore, batch_docs, batch_ids):
    """add_documents dengan retry otomatis kalau kena rate limit (429 RESOURCE_EXHAUSTED)."""
    for percobaan in range(1, MAX_RETRY + 1):
        try:
            vectorstore.add_documents(batch_docs, ids=batch_ids)
            return
        except Exception as e:
            pesan = str(e)
            if "RESOURCE_EXHAUSTED" in pesan or "429" in pesan:
                print(f"  kena rate limit, tunggu {JEDA_RETRY}s... (percobaan {percobaan}/{MAX_RETRY})")
                time.sleep(JEDA_RETRY)
            else:
                raise
    raise RuntimeError(
        "Gagal setelah beberapa kali retry karena rate limit terus-menerus. "
        "Kecilkan BATCH_SIZE, perbesar JEDA_RETRY, atau upgrade billing di Google AI Studio."
    )


def muat_chunk(paths):
    semua = []
    for p in paths:
        fp = Path(p)
        if not fp.exists():
            print(f"[lewati] {p} belum ada - jalankan csv_to_rag_chunks.py dulu kalau sumber ini diperlukan.")
            continue
        with open(fp, encoding="utf-8") as f:
            data = json.load(f)
        print(f"[muat]   {p}: {len(data)} chunk")
        semua.extend(data)
    return semua


def chunk_ke_document(chunk):
    """Ubah 1 chunk jadi Document. Metadata dibuat datar karena Chroma
    tidak menerima None, dict, atau list."""
    metadata = {}
    for key in ("chunk_id", "jenis", "sumber", "konteks"):
        if chunk.get(key) is not None:
            metadata[key] = chunk[key]

    if chunk.get("tahun") is not None:
        metadata["tahun"] = int(chunk["tahun"])

    hierarki = chunk.get("hierarki") or {}
    for key in ("bab_nomor", "bagian_nomor", "paragraf_nomor", "pasal_nomor"):
        if hierarki.get(key):
            metadata[key] = hierarki[key]

    entitas = chunk.get("entitas") or {}
    for key, val in entitas.items():
        if key.startswith("_") or val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            metadata[f"entitas_{key}"] = val

    # JSON lengkap disimpan untuk menampilkan rincian ayat/poin bila perlu.
    metadata["_raw_json"] = json.dumps(chunk, ensure_ascii=False)

    teks = chunk.get("teks_rag") or chunk.get("isi") or ""
    return Document(page_content=teks, metadata=metadata)


def main():
    chunks = muat_chunk(SUMBER_CHUNK)
    if not chunks:
        print("Tidak ada chunk untuk di-index. Hentikan.")
        return

    ids = [c.get("chunk_id") or f"chunk-{i}" for i, c in enumerate(chunks)]

    vectorstore = buat_vectorstore(Pengaturan(FILE_ENV).api_key)

    # Lewati chunk yang sudah ter-index agar bisa dilanjutkan setelah terhenti.
    sudah_ada = set(vectorstore._collection.get(include=[])["ids"])
    sisa = [(cid, c) for cid, c in zip(ids, chunks) if cid not in sudah_ada]
    if len(sisa) < len(chunks):
        print(f"[lewati] {len(chunks) - len(sisa)} chunk sudah ter-index sebelumnya, lanjut dari sisanya.")

    if not sisa:
        print("Semua chunk sudah ter-index. Tidak ada yang perlu dikerjakan.")
        return

    sisa_ids = [cid for cid, _ in sisa]
    sisa_docs = [chunk_ke_document(c) for _, c in sisa]

    total = len(sisa_docs)
    for i in range(0, total, BATCH_SIZE):
        batch_docs = sisa_docs[i:i + BATCH_SIZE]
        batch_ids = sisa_ids[i:i + BATCH_SIZE]
        tambah_dengan_retry(vectorstore, batch_docs, batch_ids)
        print(f"  ... {min(i + BATCH_SIZE, total)}/{total} chunk (sisa) ter-index")
        time.sleep(JEDA_ANTAR_BATCH)

    print(f"\nSelesai. Total {total} chunk baru ter-index ke vector store.")
    print("Lanjutkan dengan: python gui.py")


if __name__ == "__main__":
    main()