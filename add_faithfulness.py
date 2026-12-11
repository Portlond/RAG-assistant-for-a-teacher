"""Добавляет faithfulness к существующему CSV с результатами RAG.

Читает CSV (с колонками id, question, answer),
восстанавливает контекст через retrieval с заданными параметрами,
прогоняет LLM-судью на (question, context, answer).

Экономит квоту: не генерирует ответ заново — только судья.

Запуск:
    python add_faithfulness.py --input results/final/results_baseline_vector.csv \
                               --output results/final/results_baseline_vector_full.csv \
                               --retriever vector --no-page-context
"""
import argparse
import csv
from pathlib import Path
from statistics import mean

import rag_core
from rag_core import (
    get_client, get_or_create_collection,
    retrieve, build_context,
    DEFAULT_TOP_K, DEFAULT_THRESHOLD,
)
from evaluate import judge_faithfulness

COLLECTION_NAME = "my_documents_collection"


def add_faithfulness(
    input_path: Path,
    output_path: Path,
    retriever: str,
    use_page_context: bool,
    rerank: bool,
    top_k: int,
    threshold: float,
):
    client = get_client()
    collection = get_or_create_collection(client, COLLECTION_NAME)
    if collection.count() == 0:
        print("База пуста. Сначала загрузите учебники через app.py.")
        return

    with open(input_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print(f"Входной CSV: {input_path} ({len(rows)} вопросов)")
    print(f"Параметры: retriever={retriever}, page_context={use_page_context}, "
          f"rerank={rerank}, top_k={top_k}, threshold={threshold}")
    print()

    # Гарантируем колонки faithful и unsupported_claims
    for row in rows:
        row.setdefault("faithful", "")
        row.setdefault("unsupported_claims", "")

    errors = 0
    for i, row in enumerate(rows, start=1):
        q = row["question"]
        answer = row.get("answer", "")

        # Пропускаем строки с ошибками API (нет смысла судить пустой ответ)
        if not answer or answer.startswith("Ошибка API") or answer.startswith("Сетевая ошибка"):
            row["faithful"] = "skip"
            row["unsupported_claims"] = "answer_has_api_error"
            print(f"[{i}/{len(rows)}] {q[:60]}... SKIP (api error)")
            continue

        # Восстанавливаем контекст (как в evaluate.py)
        relevant, sources = retrieve(
            q, collection, top_k, threshold, retriever, rerank,
        )
        if relevant or sources:
            context = build_context(relevant, sources, collection, use_page_context)
        else:
            context = ""

        print(f"[{i}/{len(rows)}] {q[:60]}...")

        faithful, info = judge_faithfulness(q, context or "(пусто)", answer)
        if info == "judge_api_error":
            errors += 1
        row["faithful"] = faithful
        row["unsupported_claims"] = info

    # Сохраняем
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Метрики
    judged = [r for r in rows
              if str(r.get("faithful", "")).lower() in ("true", "false")]
    if judged:
        faith_vals = [
            1 if str(r["faithful"]).lower() == "true" else 0
            for r in judged
        ]
        m = mean(faith_vals)
        print()
        print("=" * 60)
        print(f"Faithfulness: {m:.3f} ({sum(faith_vals)}/{len(faith_vals)})")
        if errors:
            print(f"⚠️  Ошибок API судьи: {errors}")
        print("=" * 60)

    print(f"Сохранено: {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--retriever", choices=["vector", "hybrid"], default="vector")
    ap.add_argument("--no-page-context", action="store_true",
                    help="Не использовать page-level контекст")
    ap.add_argument("--rerank", action="store_true",
                    help="Использовать reranker")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    add_faithfulness(
        Path(args.input),
        Path(args.output),
        args.retriever,
        not args.no_page_context,
        args.rerank,
        args.top_k,
        args.threshold,
    )


if __name__ == "__main__":
    main()