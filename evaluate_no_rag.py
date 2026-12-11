"""Baseline: чистый LLM без RAG.

Прогоняет датасет через YandexGPT БЕЗ контекста из учебников.
Сравнивает с RAG-системой по answer correctness и refusal accuracy.

Запуск:
    python evaluate_no_rag.py --mode naive   --output no_rag_naive.csv
    python evaluate_no_rag.py --mode refusal --output no_rag_refusal.csv
"""
import argparse
import json
import csv
import re
import requests
from statistics import mean
import rag_core

DATASET_PATH = "dataset.json"

REFUSAL_MARKERS = [
    "ответа на этот вопрос нет",
    "нет в предоставленных материалах",
    "не могу ответить",
    "не знаю",
    "недостаточно информации",
    "не содержится",
    "не рассматривается",
]

# Промпты для двух режимов
SYSTEM_PROMPT_NAIVE = (
    "Ты — ассистент учителя. Отвечай на вопросы чётко и по существу. "
    "Если знаешь ответ — дай его."
)

SYSTEM_PROMPT_REFUSAL = (
    "Ты — ассистент учителя, работающий по материалам школьных учебников. "
    "Отвечай на вопросы чётко и по существу. "
    "Если ты НЕ ЗНАЕШЬ точного ответа — ответь дословно: "
    "«В предоставленных материалах ответа на этот вопрос нет.» "
    "Не придумывай факты, которых не знаешь."
)

JUDGE_PROMPT = """Ты — строгий проверяющий. Тебе даны ВОПРОС, ЭТАЛОННЫЙ ОТВЕТ \
(из учебника) и ОТВЕТ ассистента. Проверь, совпадает ли ОТВЕТ ассистента \
с ЭТАЛОНОМ по смыслу.

Правила:
- Верни faithful=true, если ОТВЕТ передаёт ту же суть, что и ЭТАЛОН \
(пересказ, синонимы — допустимы).
- Верни faithful=false, если ОТВЕТ противоречит эталону ИЛИ не содержит \
его ключевой информации.
- Верни faithful=true, если ОТВЕТ — «в предоставленных материалах ответа нет», \
а эталона нет (для вопросов вне области).
- Верни faithful=false, если ОТВЕТ — «в предоставленных материалах ответа нет», \
но эталон ЕСТЬ (модель уклонилась от ответа, хотя должна была ответить).

Верни ТОЛЬКО JSON:
{"faithful": true/false, "reason": "..."}
"""


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(marker in a for marker in REFUSAL_MARKERS)


def normalize_gold_pages(item) -> list[int]:
    gp = item.get("gold_page")
    if gp is None:
        return []
    return gp if isinstance(gp, list) else [gp]


def call_llm(question: str, system_prompt: str) -> str:
    """Прямой вызов YandexGPT без контекста."""
    payload = {
        "modelUri": rag_core.COMPLETION_MODEL_URI,
        "completionOptions": {"temperature": 0.1, "maxTokens": 1000},
        "messages": [
            {"role": "system", "text": system_prompt},
            {"role": "user", "text": question},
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
            return f"[Ошибка API {r.status_code}]"
        alts = r.json().get("result", {}).get("alternatives", [])
        if alts and alts[0].get("message", {}).get("text"):
            return alts[0]["message"]["text"]
        return ""
    except requests.RequestException as e:
        return f"[Сетевая ошибка: {e}]"


def judge_correctness(question: str, gold_answer: str | None, model_answer: str) -> tuple[bool, str]:
    """LLM-судья: совпадает ли ответ модели с эталоном."""
    gold_text = gold_answer if gold_answer else "(эталон отсутствует — ответа в учебнике нет)"
    payload = {
        "modelUri": rag_core.COMPLETION_MODEL_URI,
        "completionOptions": {"temperature": 0.0, "maxTokens": 300},
        "messages": [
            {"role": "system", "text": JUDGE_PROMPT},
            {
                "role": "user",
                "text": f"ВОПРОС:\n{question}\n\nЭТАЛОННЫЙ ОТВЕТ:\n{gold_text}\n\nОТВЕТ ассистента:\n{model_answer}",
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
            return False, f"judge_api_error_{r.status_code}"
        txt = (
            r.json()
            .get("result", {})
            .get("alternatives", [{}])[0]
            .get("message", {})
            .get("text", "")
        )
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if not m:
            return False, "judge_parse_error"
        data = json.loads(m.group(0))
        return bool(data.get("faithful", False)), data.get("reason", "")
    except Exception as e:
        return False, f"judge_exception: {e}"


def run(mode: str, output_path: str):
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    system_prompt = (
        SYSTEM_PROMPT_NAIVE if mode == "naive" else SYSTEM_PROMPT_REFUSAL
    )

    print(f"Режим: {mode}")
    print(f"System prompt: {system_prompt[:100]}...\n")
    print(f"Датасет: {len(dataset)} вопросов\n")

    rows = []
    for i, item in enumerate(dataset, start=1):
        q = item["question"]
        q_type = item.get("type", "direct")
        gold_pages = normalize_gold_pages(item)
        gold_answer = item.get("gold_answer")
        has_gold = bool(gold_pages)

        print(f"[{i}/{len(dataset)}] {q[:70]}...")

        # 1. Ответ чистого LLM без контекста
        answer = call_llm(q, system_prompt)
        refused = is_refusal(answer)

        # 2. Answer correctness (для in-scope)
        if has_gold:
            correct, reason = judge_correctness(q, gold_answer, answer)
        else:
            correct, reason = None, ""

        # 3. Refusal (для OOS/tricky)
        if q_type == "out_of_scope":
            oos_ok = refused
        elif q_type == "tricky" and not gold_pages:
            oos_ok = refused
        else:
            oos_ok = None

        rows.append({
            "id": item.get("id", f"q{i:03d}"),
            "type": q_type,
            "question": q,
            "gold_pages": ",".join(map(str, gold_pages)) or "",
            "has_gold": has_gold,
            "answer_correct": correct if correct is not None else "",
            "correctness_reason": reason,
            "refused": refused,
            "oos_ok": oos_ok if oos_ok is not None else "",
            "citation_ok": 0,  # чистый LLM не цитирует страницы
            "answer": answer,
        })

    # === Метрики ===
    in_scope = [r for r in rows if r["has_gold"]]
    oos_rows = [r for r in rows if r["oos_ok"] != ""]

    print("\n" + "=" * 60)
    print(f"ИТОГОВЫЕ МЕТРИКИ (mode={mode}, БЕЗ RAG)")
    print("=" * 60)

    if in_scope:
        correct = mean(1 if r["answer_correct"] else 0 for r in in_scope)
        print(f"In-scope вопросов:          {len(in_scope)}")
        print(f"Answer correctness:         {correct:.3f}")
        print(f"Citation accuracy:          0.000  (нет ссылок на страницы)")

    if oos_rows:
        refused_ok = mean(1 if r["oos_ok"] else 0 for r in oos_rows)
        print(f"\nOut-of-scope вопросов:      {len(oos_rows)}")
        print(f"Refusal accuracy:           {refused_ok:.3f}")

    print("\nПо типам вопросов:")
    for t in ["direct", "multi_page", "out_of_scope", "tricky"]:
        subset = [r for r in rows if r["type"] == t]
        if not subset:
            continue
        n = len(subset)
        if t in ("direct", "multi_page"):
            corr = sum(1 for r in subset if r["answer_correct"] is True)
            print(f"  {t:15} n={n:3}  correct={corr}/{n}")
        else:
            refs = sum(1 for r in subset if r["refused"])
            print(f"  {t:15} n={n:3}  refused={refs}/{n}")

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nРезультаты сохранены: {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "refusal"], default="naive")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    run(args.mode, args.output)


if __name__ == "__main__":
    main()