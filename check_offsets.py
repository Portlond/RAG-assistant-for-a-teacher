"""Проверка offset: показывает содержимое gold_page для контрольных вопросов.

Берёт по одному вопросу на учебник из dataset.json, читает из базы
текст на gold_page и сравнивает с gold_answer.
"""
import json
from pathlib import Path

from rag_core import get_client, get_or_create_collection

COLLECTION_NAME = "my_documents_collection"

# Контрольные вопросы — по одному на каждый учебник
CONTROLS = [
    ("q001", "История древнего мира 5 класс Мединский В.Р. 2025.pdf"),
    ("q026", "Физика 7 класс Перышкин И.М. 2026.pdf"),
    ("q051", "География 7 класс Алексеев А.И. 2024.pdf"),
    ("q084", "Биология 5 класс Пасечник В.В. 2024.pdf"),
    ("q101", "Алгебра 8 класс Макарычев Ю.Н. 2024.pdf"),
]


def _chunk_idx_key(item: tuple) -> int:
    """Ключ сортировки чанков по chunk_idx. Явно приводит к int.

    ChromaDB возвращает метаданные как union-тип, включающий SparseVector,
    который не поддерживает сравнение. Приведение к int решает и проблему
    типизации (Pylance), и рантайм-надёжность (если в базе случайно строка).
    """
    m = item[1]
    if not m:
        return 0
    v = m.get("chunk_idx", 0)
    try:
        return int(v) if v is not None else 0
    except (ValueError, TypeError):
        return 0


def main():
    with open("dataset.json", encoding="utf-8") as f:
        dataset = {item["id"]: item for item in json.load(f)}

    client = get_client()
    collection = get_or_create_collection(client, COLLECTION_NAME)
    print(f"Чанков в базе: {collection.count()}\n")

    for q_id, source in CONTROLS:
        item = dataset.get(q_id)
        if not item:
            print(f"⚠️  {q_id}: не найден в dataset.json")
            continue

        gold_page = item["gold_page"]
        gold_answer = (item["gold_answer"] or "")[:120]

        print("=" * 80)
        print(f"{q_id}: {item['question']}")
        print(f"Источник: {source}")
        print(f"gold_page: {gold_page}")
        print(f"gold_answer: {gold_answer}...")
        print("-" * 80)

        # Что реально лежит на этой странице в базе?
        res = collection.get(
            where={"$and": [{"source": source}, {"page": gold_page}]},
            include=["documents", "metadatas"],
        )
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        if not docs:
            print(f"❌ На стр. {gold_page} НЕТ ЧАНКОВ в базе для этого источника.")
            print(f"   Это означает, что offset неправильный или страница пропущена.")
            print()
            continue

        # Склеиваем все чанки страницы
        items = sorted(zip(docs, metas), key=_chunk_idx_key)
        page_text = "\n".join(d for d, _ in items)
        preview = page_text[:300].replace("\n", " ")

        print(f"✓ На стр. {gold_page} найдено {len(docs)} чанков.")
        print(f"  Текст (первые 300 символов):")
        print(f"  {preview}...")
        print()

        # Проверка: содержит ли текст ключевые слова из gold_answer
        if gold_answer:
            # Берём первые 3 значимых слова из gold_answer (длиннее 4 символов)
            keywords = [
                w.strip(".,;:—–-\"'()«»").lower()
                for w in gold_answer.split()
                if len(w.strip(".,;:—–-\"'()«»")) > 4
            ][:3]

            found = sum(1 for kw in keywords if kw in page_text.lower())
            if found >= 2:
                print(f"  ✅ СОВПАДЕНИЕ: найдено {found}/3 ключевых слов из gold_answer.")
                print(f"     Offset для этого учебника правильный.")
            else:
                print(f"  ⚠️  СОВПАДЕНИЕ СЛАБОЕ: найдено {found}/3 ключевых слов.")
                print(f"     Ключевые слова: {keywords}")
                print(f"     Возможно, offset неправильный — проверь вручную.")
        print()


if __name__ == "__main__":
    main()