# RAG Dalkarhutla

Aplikasi desktop (tkinter dengan CustomTkinter) untuk tanya jawab seputar pengendalian kebakaran hutan dan lahan. Jawaban disusun dari tiga sumber:

1. Pasal-pasal Permen LHK No. P.32/2016 tentang Pengendalian Kebakaran Hutan dan Lahan
2. Hasil prediksi tingkat keparahan karhutla per provinsi (model XGBoost)
3. Hasil klasterisasi pola karhutla (HDBSCAN)

Proyek akhir mata kuliah Pemrograman Berbasis Objek, S1 Kecerdasan Artifisial UNESA, 2026.

## Masalah dan tujuan

Petugas dan perencana yang ingin menyusun mitigasi karhutla harus membuka peraturan yang panjang sekaligus membaca hasil model prediksi yang terpisah. Aplikasi ini mencari bagian yang relevan dari keduanya, lalu meminta LLM menyusun jawaban yang menyebut dasarnya (pasal, tahun, provinsi). LLM hanya boleh menjawab dari potongan yang ditemukan, dan panel Sumber menampilkan potongan itu supaya jawaban bisa dicek.

Pengguna: petugas BPBD/Manggala Agni, perencana pemerintah daerah, dan mahasiswa yang mempelajari regulasi karhutla.

## Fitur

- Tanya jawab dengan jawaban yang tampil bertahap (streaming)
- Filter jenis sumber dan rentang tahun prediksi, diambil dari isi database
- Dua strategi pencarian yang bisa dipilih: **Per jenis sumber** (tiap jenis mendapat jatah sendiri) dan **Global** (top-k dari semua data)
- Panel Sumber berisi potongan yang dipakai beserta skor relevansinya
- Peta risiko: peta interaktif (OpenStreetMap, bisa digeser dan di-zoom) menampilkan prediksi XGBoost per provinsi dan klaster HDBSCAN. Slider memilih bulan dari November 2026 sampai Oktober 2036. Klik sebuah titik untuk melihat detail, lalu tekan "Tanya asisten" untuk bertanya soal mitigasinya
- Riwayat chat: beberapa sesi tersimpan di `riwayat.json`, bisa dibuka dan dihapus, dan pertanyaan lanjutan tetap nyambung dalam satu sesi
- Pengaturan API key langsung dari aplikasi, tersimpan di `.env`
- Coba ulang otomatis saat server Gemini sibuk (503/429)
- Pesan yang jelas untuk input tidak valid: filter kosong, tahun terbalik, top-k di luar 1–20, API key kosong, database kosong
- Evaluasi retrieval dengan Precision@k, Recall@k, dan F1@k (`evaluate_retrieval.py`)

## Struktur

```
.
├── gui.py                    # aplikasi tkinter (jalankan ini)
├── rag/                      # package inti
│   ├── config.py             # konstanta + class Pengaturan (baca/tulis .env)
│   ├── models.py             # dataclass FilterCari dan HasilCari
│   ├── retriever.py          # BaseRetriever (abstrak), PerJenisRetriever, GlobalRetriever
│   ├── llm.py                # GeminiLLM (stream + coba ulang)
│   ├── asisten.py            # AsistenRag: menggabungkan retriever dan LLM
│   ├── peta.py               # DataPeta: membaca JSON prediksi dan klaster untuk peta
│   ├── riwayat.py            # Pesan, Sesi, PenyimpanRiwayat (riwayat chat)
│   ├── koneksi.py            # membuat objek Chroma dan Gemini
│   └── exceptions.py         # RagError dan turunannya
├── ingest.py                 # memasukkan chunk JSON ke Chroma (sekali di awal)
├── evaluate_retrieval.py     # evaluasi retrieval terhadap ground truth
├── test_rag.py               # unittest tanpa internet
├── assets/                   # gambar header dan ikon GUI
├── .env.example              # contoh isi .env
├── rag_chunks*.json          # data chunk pasal, XGBoost, HDBSCAN
├── ground_truth_karhutla.json
└── docs/uml.md               # UML class diagram
```

## Instalasi

Butuh Python 3.10 atau lebih baru dan API key Gemini dari Google AI Studio.

```bash
pip install -r requirements.txt
```

## Menjalankan

1. Buat database vektor (sekali saja, atau setiap file chunk berubah). Butuh API key di `.env`, lihat `.env.example`.
   ```bash
   python ingest.py
   ```
2. Jalankan aplikasi:
   ```bash
   python gui.py
   ```
   Kalau API key belum ada, aplikasi akan memintanya.
3. Tes:
   ```bash
   python -m unittest
   ```

Contoh pertanyaan:
- "Siapa yang bertanggung jawab atas pengendalian karhutla di tingkat kabupaten/kota?"
- "Provinsi mana yang diprediksi paling berisiko karhutla pada 2028?"
- "Berikan rekomendasi mitigasi untuk provinsi berisiko tertinggi tahun 2027 beserta dasar hukumnya."

## Penerapan OOP

| Konsep | Di mana |
|---|---|
| Encapsulation | Atribut `_vectorstore`, `_llm`, `_data` hanya diakses lewat method; `Pengaturan.api_key` memakai `@property` dan setter yang sekaligus menyimpan ke file |
| Abstraction | `BaseRetriever` (ABC) mewajibkan method `cari()` |
| Inheritance | `PerJenisRetriever` dan `GlobalRetriever` mewarisi `BaseRetriever`; lima exception mewarisi `RagError` |
| Polymorphism | `AsistenRag.cari()` memanggil `cari()` yang sama; hasilnya tergantung strategi yang dipilih di GUI |
| Composition | `AsistenRag` memiliki retriever dan `GeminiLLM`; `RagApp` memiliki `Pengaturan`, `AsistenRag`, `Sesi`, dan `PenyimpanRiwayat` |
| Data class | `FilterCari`, `HasilCari`, `Pesan`, `Sesi` |
| Exception | `ApiKeyError`, `VectorStoreKosongError`, `FilterError`, `LLMError`, `RiwayatError` |
| Module/package | folder `rag/` |
| File handling | `Pengaturan` membaca dan menulis `.env`; `ingest.py` membaca JSON; `PenyimpanRiwayat` menyimpan `riwayat.json`; evaluasi menulis CSV/JSON |

## Hasil evaluasi retrieval

43 pertanyaan ground truth, pencarian global (16 November 2026):

| k | Precision | Recall | F1 |
|---|---|---|---|
| 1 | 0,953 | 0,556 | 0,667 |
| 2 | 0,709 | 0,746 | 0,692 |
| 4 | 0,424 | 0,841 | 0,540 |
| 6 | 0,298 | 0,890 | 0,431 |

## Model

- LLM: `gemini-3.5-flash-lite`
- Embedding: `models/gemini-embedding-001`

Nama model diatur di `rag/config.py`.
