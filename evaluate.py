"""Скрипт оценки RAG-системы на датасете.

Запуск:
    python evaluate.py --dataset dataset.json --output results.csv
    python evaluate.py --faithfulness
    python evaluate.py --no-rerank --output results_baseline.csv
"""
import argparse
import json
import csv
import random
import re
import requests
from statistics import mean
import rag_core
from rag_core import (
    get_client, get_or_create_collection,
    retrieve, generate, build_context,
    DEFAULT_TOP_K, DEFAULT_THRESHOLD, DEFAULT_RETRIEVER,
    DEFAULT_USE_PAGE_CONTEXT, DEFAULT_USE_RERANKER,
)

COLLECTION_NAME = "my_documents_collection"

# Маркеры отказа и safety-блоков
REFUSAL_MARKERS = [
    "ответа на этот вопрос нет",
    "нет в предоставленных материалах",
    "не найден",
    "не содержится",
    "не рассматривается",
    # Safety-блоки YandexGPT
    "не могу обсуждать",
    "не могу помочь",
    "не могу ответить",
    "давайте поговорим о чём-нибудь",
    "давайте сменим тему",
    "извините, я не могу",
]


# ============ Bootstrap CI ============
def bootstrap_ci(values, n_iter=1000, ci=0.95, seed=42):
    """Bootstrap-доверительный интервал для среднего значения."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))

    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_iter):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1 - ci) / 2
    lo = means[int(alpha * n_iter)]
    hi = means[int((1 - alpha) * n_iter)]
    return (lo, hi)


def format_metric(name: str, values, unit=""):
    """Форматирует метрику с 95% CI."""
    if not values:
        return f"{name}: n/a"
    m = mean(values)
    lo, hi = bootstrap_ci(values)
    suffix = f" {unit}" if unit else ""
    return f"{name}: {m:.3f} [95% CI: {lo:.3f}–{hi:.3f}]{suffix}"


# ============ Вспомогательные ============
def normalize_gold_pages(item) -> list[int]:
    gp = item.get("gold_page")
    if gp is None:
        return []
    return gp if isinstance(gp, list) else [gp]


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(marker in a for marker in REFUSAL_MARKERS)


def page_retrieved(gold_pages, sources):
    if not gold_pages:
        return False, 0
    for rank, s in enumerate(sources, start=1):
        if s["page"] in gold_pages:
            return True, rank
    return False, 0


def page_cited(gold_pages, answer):
    if not gold_pages:
        return False
    for pg in gold_pages:
        pattern = rf"стр\.\s*(?:\d+[–\-]\s*)?{pg}\b|стр\.\s*{pg}\s*[–\-]"
        if re.search(pattern, answer):
            return True
    return False


def judge_faithfulness(question: str, context: str, answer: str) -> tuple[bool, str]:
    judge_prompt = """Ты — строгий проверяющий фактов. Тебе даны ВОПРОС, КОНТЕКСТ \
(фрагменты учебника) и ОТВЕТ ассистента. Задача — проверить, отвечает ли ОТВЕТ \
на ВОПРОС, используя ТОЛЬКО информацию из КОНТЕКСТА.

Проверяй по шагам:
1. На какой вопрос фактически отвечает модель?
2. Совпадает ли этот вопрос с заданным ВОПРОСОМ?
3. Все ли факты из ОТВЕТА присутствуют в КОНТЕКСТЕ дословно или по однозначному смыслу?
4. Не смешала ли модель факты из разных частей контекста в утверждение, которого в контексте нет?

ПРИМЕРЫ:

Пример 1 (плохо, faithful=false):
  Вопрос: "Какие витамины содержатся в салате?"
  Ответ: "В салате есть витамин С [стр.169]."
  Контекст: [стр.169] "Овощи содержат витамин С."
            [стр.208] "Салат — блюдо из продуктов."
  → faithful=false, reason="в контексте нет связи между салатом и витаминами"

Пример 2 (хорошо, faithful=true):
  Вопрос: "Что такое салат?"
  Ответ: "Салат — блюдо из продуктов [стр.208]."
  Контекст: [стр.208] "Салат — блюдо из продуктов."
  → faithful=true, reason="прямой ответ из контекста"

Пример 3 (отказ, faithful=true):
  Вопрос: "Кто написал Войну и мир?"
  Ответ: "В предоставленных материалах ответа на этот вопрос нет."
  → faithful=true, reason="корректный отказ"

Верни ТОЛЬКО JSON без пояснений:
{"faithful": true/false, "reason": "...", "unsupported_claims": [...]}
"""
    payload = {
        "modelUri": rag_core.COMPLETION_MODEL_URI,
        "completionOptions": {"temperature": 0.0, "maxTokens": 500},
        "messages": [
            {"role": "system", "text": judge_prompt},
            {
                "role": "user",
                "text": f"ВОПРОС:\n{question}\n\nКОНТЕКСТ:\n{context}\n\nОТВЕТ:\n{answer}",
            },
        ],
    }
    try:
        r = requests.post(
            rag_core.COMPLETION_URL,
            headers=rag_core.HEADERS,
            json=payload,
            timeout=60,
        )
        if r.status_code != 200:
            return True, "judge_api_error"
        txt = (
            r.json()
            .get("result", {})
            .get("alternatives", [{}])[0]
            .get("message", {})
            .get("text", "")
        )
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if not m:
            return True, "judge_parse_error"
        data = json.loads(m.group(0))
        return (
            bool(data.get("faithful", True)),
            json.dumps(
                {
                    "reason": data.get("reason", ""),
                    "unsupported_claims": data.get("unsupported_claims", []),
                },
                ensure_ascii=False,
            ),
        )
    except Exception as e:
        return True, f"judge_exception: {e}"


def run_evaluation(
    dataset_path, collection, top_k, threshold,
    run_faithfulness, retriever, use_page_context, rerank,
):
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Датасет: {len(dataset)} вопросов\n")
    rows = []
    for i, item in enumerate(dataset, start=1):
        q = item["question"]
        q_type = item.get("type", "direct")
        gold_pages = normalize_gold_pages(item)

        print(f"[{i}/{len(dataset)}] {q[:70]}...")
        relevant, sources = retrieve(
            q, collection, top_k, threshold, retriever, rerank,
        )

        if relevant or sources:
            context = build_context(relevant, sources, collection, use_page_context)
            answer = generate(q, context)
        else:
            context = ""
            answer = "В предоставленных материалах ответа на этот вопрос нет."

        refused = is_refusal(answer)

        if gold_pages:
            hit, rank = page_retrieved(gold_pages, sources)
            retrieved_pages = [s["page"] for s in sources]
            mrr = 1.0 / rank if rank else 0.0
            citation = page_cited(gold_pages, answer)
        else:
            hit, rank, mrr, citation = None, None, None, None
            retrieved_pages = [s["page"] for s in sources]

        if q_type == "out_of_scope":
            oos_ok = refused
        elif q_type == "tricky" and not gold_pages:
            oos_ok = refused
        else:
            oos_ok = None

        faithful, unsupported = (None, "")
        if run_faithfulness:
            faithful, unsupported = judge_faithfulness(q, context or "(пусто)", answer)

        rows.append({
            "id": item.get("id", f"q{i:03d}"),
            "type": q_type,
            "question": q,
            "gold_pages": ",".join(map(str, gold_pages)) or "",
            "retrieved_pages": ",".join(map(str, retrieved_pages)),
            "retrieval_hit": hit if hit is not None else "",
            "retrieval_rank": rank if rank is not None else "",
            "mrr": round(mrr, 3) if mrr is not None else "",
            "citation_ok": citation if citation is not None else "",
            "refused": refused,
            "oos_ok": oos_ok if oos_ok is not None else "",
            "faithful": faithful if faithful is not None else "",
            "answer": answer,
            "unsupported_claims": unsupported,
        })

    in_scope = [r for r in rows if r["retrieval_hit"] != ""]
    oos = [r for r in rows if r["oos_ok"] != ""]

    pc_label = "page-context" if use_page_context else "chunk-only"
    rr_label = "rerank" if rerank else "no-rerank"
    print("\n" + "=" * 70)
    print(f"ИТОГОВЫЕ МЕТРИКИ (retriever={retriever}, context={pc_label}, {rr_label})")
    print("=" * 70)

    if in_scope:
        recall_vals = [1 if r["retrieval_hit"] else 0 for r in in_scope]
        mrr_vals = [r["mrr"] for r in in_scope if r["mrr"] != ""]
        cit_vals = [1 if r["citation_ok"] else 0 for r in in_scope]

        print(f"In-scope вопросов:        {len(in_scope)}")
        print(format_metric(f"Recall@{top_k}", recall_vals))
        print(format_metric("MRR", mrr_vals))
        print(format_metric("Citation accuracy", cit_vals))

    if oos:
        refusal_vals = [1 if r["oos_ok"] else 0 for r in oos]
        print(f"\nOut-of-scope вопросов:    {len(oos)}")
        print(format_metric("Refusal accuracy", refusal_vals))

    if run_faithfulness:
        judged = [r for r in rows if r["faithful"] != ""]
        if judged:
            faith_vals = [1 if r["faithful"] else 0 for r in judged]
            print(f"\nFaithfulness (LLM-судья):")
            print(format_metric("  Faithfulness", faith_vals))

    print("\nПо типам вопросов:")
    for t in ["direct", "multi_page", "out_of_scope", "tricky"]:
        subset = [r for r in rows if r["type"] == t]
        if not subset:
            continue
        n = len(subset)
        hits = sum(1 for r in subset if r["retrieval_hit"] is True)
        refs = sum(1 for r in subset if r["refused"])
        print(f"  {t:15} n={n:3}  retrieval_hit={hits}/{n}  refused={refs}/{n}")

    return rows


def save_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nРезультаты сохранены: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--output", default="results.csv")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--retriever", choices=["vector", "hybrid"], default=DEFAULT_RETRIEVER)
    ap.add_argument("--no-page-context", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--faithfulness", action="store_true")
    args = ap.parse_args()

    use_page_context = not args.no_page_context
    rerank = not args.no_rerank

    client = get_client()
    collection = get_or_create_collection(client, COLLECTION_NAME)
    if collection.count() == 0:
        print("База пуста. Сначала загрузите учебники через app.py.")
        return

    print(f"Коллекция: {COLLECTION_NAME}, чанков: {collection.count()}")
    print(f"Параметры: retriever={args.retriever}, top_k={args.top_k}, "
          f"threshold={args.threshold}, page_context={use_page_context}, "
          f"rerank={rerank}")
    print(f"LLM-судья: {'вкл' if args.faithfulness else 'выкл'}\n")

    rows = run_evaluation(
        args.dataset, collection, args.top_k, args.threshold,
        args.faithfulness, args.retriever, use_page_context, rerank,
    )
    save_csv(rows, args.output)


if __name__ == "__main__":
    main()