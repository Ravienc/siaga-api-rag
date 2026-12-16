# UML Class Diagram

GitHub menampilkan diagram ini otomatis. Untuk laporan, salin kodenya ke https://mermaid.live lalu ekspor sebagai gambar.

```mermaid
classDiagram
    class RagApp {
        -Pengaturan pengaturan
        -AsistenRag asisten
        -Queue antrean
        -Sesi sesi
        -PenyimpanRiwayat penyimpan
        +kirim(event)
        +ubah_key()
        +chat_baru()
        +buka_sesi(id_sesi)
        +hapus_sesi(id_sesi)
        +simpan_giliran()
        +baca_antrean()
    }
    class Pesan {
        +str peran
        +str teks
        +str sumber
    }
    class Sesi {
        +str id
        +str judul
        +str diperbarui
        +list pesan
        +baru() Sesi
        +tambah(peran, teks, sumber)
    }
    class PenyimpanRiwayat {
        -Path _path
        +muat()
        +simpan()
        +daftar() list
        +ambil(id_sesi) Sesi
        +simpan_sesi(sesi)
        +hapus(id_sesi)
    }
    class Pengaturan {
        -str _path
        -dict _data
        +api_key
        +muat()
        +simpan()
    }
    class AsistenRag {
        -vectorstore _vectorstore
        -GeminiLLM _llm
        -dict _strategi
        +nama_strategi
        +jumlah_chunk() int
        +jenis_dan_tahun()
        +cari(pertanyaan, filter_cari, nama_strategi, riwayat) list
        +susun_prompt(pertanyaan, hasil) str
        +jawab(pertanyaan, hasil)
    }
    class BaseRetriever {
        <<abstract>>
        #vectorstore _vectorstore
        +str nama
        +cari(pertanyaan, filter_cari)* list
        #_ubah(pasangan_doc_skor) list
    }
    class PerJenisRetriever {
        +cari(pertanyaan, filter_cari) list
    }
    class GlobalRetriever {
        +cari(pertanyaan, filter_cari) list
    }
    class GeminiLLM {
        -chat_model _chat_model
        -int _max_coba
        -int _jeda
        +stream(prompt, saat_coba_ulang)
    }
    class FilterCari {
        <<dataclass>>
        +list jenis
        +int tahun_awal
        +int tahun_akhir
        +int k
        +validasi()
        +untuk_chroma(jenis) dict
    }
    class HasilCari {
        <<dataclass>>
        +str chunk_id
        +str jenis
        +str konteks
        +str teks
        +float skor
        +label() str
        +untuk_prompt(nomor) str
    }
    class RagError
    class ApiKeyError
    class VectorStoreKosongError
    class FilterError
    class LLMError
    class RiwayatError

    RagApp *-- Pengaturan
    RagApp o-- AsistenRag
    RagApp o-- Sesi
    RagApp *-- PenyimpanRiwayat
    Sesi *-- Pesan
    PenyimpanRiwayat ..> Sesi : menyimpan
    RagError <|-- RiwayatError
    AsistenRag *-- BaseRetriever
    AsistenRag *-- GeminiLLM
    BaseRetriever <|-- PerJenisRetriever
    BaseRetriever <|-- GlobalRetriever
    BaseRetriever ..> HasilCari : membuat
    BaseRetriever ..> FilterCari : memakai
    RagApp ..> FilterCari : membuat
    Exception <|-- RagError
    RagError <|-- ApiKeyError
    RagError <|-- VectorStoreKosongError
    RagError <|-- FilterError
    RagError <|-- LLMError
```
