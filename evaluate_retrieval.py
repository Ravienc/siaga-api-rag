"""
evaluate_retrieval.py

Evaluasi otomatis retrieval RAG menggunakan Precision@k, Recall@k, dan F1@k.
Mengambil 46 pertanyaan (atau seluruh pertanyaan yang tersedia) dari
ground_truth_karhutla.json dan melakukan retrieval langsung ke ChromaDB.

Jalankan:
    python evaluate_retrieval.py

Opsional:
    python evaluate_retrieval.py --ground-truth ground_truth_karhutla.json
    python evaluate_retrieval.py --ks 3 4 5 6
    python evaluate_retrieval.py --output-dir hasil_evaluasi

Prasyarat:
    pip install python-dotenv langchain-google-genai langchain-chroma

Konfigurasi:
    GOOGLE_API_KEY harus tersedia di file .env atau environment variable.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# Samakan konfigurasi ini dengan app.py dan ingest.py.
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_dalkarhutla"
EMBEDDING_MODEL = "models/gemini-embedding-001"

DEFAULT_GROUND_TRUTH = "ground_truth_karhutla.json"
DEFAULT_KS = [1, 2, 3, 4, 5, 6]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluasi retrieval RAG dengan Precision@k, Recall@k, dan F1@k."
    )
    parser.add_argument(
        "--ground-truth",
        default=DEFAULT_GROUND_TRUTH,
        help=f"Path file ground truth (default: {DEFAULT_GROUND_TRUTH})",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=DEFAULT_KS,
        help="Daftar nilai k (default: 3 4 5 6)",
    )
    parser.add_argument(
        "--output-dir",
        default="hasil_evaluasi",
        help="Folder keluaran CSV dan JSON (default: hasil_evaluasi)",
    )
    return parser.parse_args()


def load_ground_truth(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"File ground truth tidak ditemukan: {path.resolve()}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Properti 'questions' tidak ditemukan atau kosong.")

    valid_questions = []
    for index, item in enumerate(questions, start=1):
        question_id = item.get("question_id", f"Q{index:03d}")
        question = item.get("question")
        relevant_ids = item.get("relevant_chunk_ids")

        if not question:
            raise ValueError(f"{question_id}: properti 'question' kosong.")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(
                f"{question_id}: 'relevant_chunk_ids' harus berupa list "
                "dan minimal berisi satu chunk."
            )

        valid_questions.append(
            {
                "question_id": str(question_id),
                "category": item.get("category", ""),
                "question": question,
                # Set mencegah satu chunk dihitung dua kali.
                "relevant_chunk_ids": set(str(x) for x in relevant_ids),
            }
        )

    return data, valid_questions


def create_vectorstore():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY belum ditemukan. Tambahkan GOOGLE_API_KEY=... "
            "ke file .env atau environment variable."
        )

    if not Path(CHROMA_DIR).exists():
        raise FileNotFoundError(
            f"Folder ChromaDB tidak ditemukan: {Path(CHROMA_DIR).resolve()}. "
            "Jalankan ingest.py terlebih dahulu."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    try:
        count = vectorstore._collection.count()
    except Exception as exc:
        raise RuntimeError(f"Gagal membaca koleksi ChromaDB: {exc}") from exc

    if count == 0:
        raise RuntimeError(
            f"Koleksi '{COLLECTION_NAME}' kosong. Jalankan ingest.py terlebih dahulu."
        )

    print(f"ChromaDB terhubung: {count} chunk tersedia.")
    return vectorstore


def retrieve_chunk_ids(vectorstore, question, max_k):
    """Melakukan satu retrieval sampai max_k; hasilnya dipakai untuk semua nilai k."""
    documents = vectorstore.similarity_search(question, k=max_k)

    chunk_ids = []
    for rank, document in enumerate(documents, start=1):
        chunk_id = document.metadata.get("chunk_id")

        if chunk_id is None:
            raise KeyError(
                "Metadata 'chunk_id' tidak ditemukan pada hasil retrieval "
                f"(peringkat {rank}). Pastikan ingest.py menyimpan chunk_id "
                "ke metadata setiap dokumen."
            )

        chunk_ids.append(str(chunk_id))

    return chunk_ids


def calculate_metrics(retrieved_ids, relevant_ids, k):
    retrieved_at_k = retrieved_ids[:k]
    relevant_retrieved = len(set(retrieved_at_k) & relevant_ids)

    # Precision@k memakai k sebagai penyebut, termasuk jika hasil retrieval
    # yang tersedia kurang dari k.
    precision = relevant_retrieved / k
    recall = relevant_retrieved / len(relevant_ids)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "relevant_retrieved": relevant_retrieved,
        "retrieved_chunk_ids": retrieved_at_k,
    }


def main():
    load_dotenv()
    args = parse_args()

    ks = sorted(set(args.ks))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("Semua nilai k harus berupa bilangan bulat positif.")

    _, questions = load_ground_truth(args.ground_truth)
    print(f"Jumlah pertanyaan ground truth: {len(questions)}")
    print(f"Nilai k yang dievaluasi: {ks}")

    vectorstore = create_vectorstore()
    max_k = max(ks)

    detail_rows = []
    metric_values = {k: {"precision": [], "recall": [], "f1": []} for k in ks}

    for index, item in enumerate(questions, start=1):
        print(
            f"[{index}/{len(questions)}] "
            f"{item['question_id']} - mengambil top-{max_k}..."
        )

        retrieved_ids = retrieve_chunk_ids(
            vectorstore,
            item["question"],
            max_k,
        )

        for k in ks:
            metrics = calculate_metrics(
                retrieved_ids,
                item["relevant_chunk_ids"],
                k,
            )

            metric_values[k]["precision"].append(metrics["precision"])
            metric_values[k]["recall"].append(metrics["recall"])
            metric_values[k]["f1"].append(metrics["f1"])

            detail_rows.append(
                {
                    "question_id": item["question_id"],
                    "category": item["category"],
                    "k": k,
                    "precision_at_k": metrics["precision"],
                    "recall_at_k": metrics["recall"],
                    "f1_at_k": metrics["f1"],
                    "relevant_retrieved": metrics["relevant_retrieved"],
                    "total_relevant": len(item["relevant_chunk_ids"]),
                    "retrieved_chunk_ids": json.dumps(
                        metrics["retrieved_chunk_ids"], ensure_ascii=False
                    ),
                    "relevant_chunk_ids": json.dumps(
                        sorted(item["relevant_chunk_ids"]), ensure_ascii=False
                    ),
                }
            )

    summary_rows = []
    for k in ks:
        summary_rows.append(
            {
                "k": k,
                "precision_at_k": mean(metric_values[k]["precision"]),
                "recall_at_k": mean(metric_values[k]["recall"]),
                "f1_at_k": mean(metric_values[k]["f1"]),
                "total_questions": len(questions),
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    detail_path = output_dir / f"detail_evaluasi_{timestamp}.csv"
    summary_path = output_dir / f"ringkasan_evaluasi_{timestamp}.csv"
    json_path = output_dir / f"hasil_evaluasi_{timestamp}.json"

    detail_fields = list(detail_rows[0].keys())
    with detail_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_fields = list(summary_rows[0].keys())
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    result_json = {
        "evaluation": "retrieval",
        "metrics": ["Precision@k", "Recall@k", "F1@k"],
        "ks": ks,
        "total_questions": len(questions),
        "aggregation": "macro average",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary_rows,
        "details": detail_rows,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result_json, file, ensure_ascii=False, indent=2)

    print("\n=== HASIL EVALUASI (MACRO AVERAGE) ===")
    print(
        f"{'K':<5}{'Precision@k':>16}{'Recall@k':>14}{'F1@k':>12}"
    )
    print("-" * 47)
    for row in summary_rows:
        print(
            f"{row['k']:<5}"
            f"{row['precision_at_k']:>16.4f}"
            f"{row['recall_at_k']:>14.4f}"
            f"{row['f1_at_k']:>12.4f}"
        )

    print("\nFile berhasil disimpan:")
    print(f"- Detail per pertanyaan : {detail_path.resolve()}")
    print(f"- Ringkasan per K       : {summary_path.resolve()}")
    print(f"- Hasil lengkap JSON    : {json_path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
