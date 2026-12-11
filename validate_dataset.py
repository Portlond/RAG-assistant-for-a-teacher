"""Валидация dataset.json. Запуск: python validate_dataset.py"""
import json
from collections import Counter
from rag_core import get_client, get_or_create_collection

COLLECTION_NAME = "my_documents_collection"
VALID_TYPES = {"direct", "multi_page", "out_of_scope", "tricky"}


def main():
    with open("dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)

    errors = []
    warnings = []

    # 1. Уникальность id
    ids = [item.get("id") for item in dataset]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        errors.append(f"Дубли id: {dupes}")

    # 2. Допустимые типы
    for item in dataset:
        if item.get("type") not in VALID_TYPES:
            errors.append(
                f"{item.get('id')}: недопустимый type={item.get('type')}"
            )

    # 3. Структура в зависимости от типа
    for item in dataset:
        t = item.get("type")
        gp = item.get("gold_page")
        if t in ("direct", "multi_page") and not gp:
            errors.append(f"{item.get('id')}: type={t}, но gold_page пустой")
        if t == "out_of_scope" and gp:
            errors.append(f"{item.get('id')}: type=out_of_scope, но gold_page задан")

    # 4. gold_page существует в базе (по source+page)
    client = get_client()
    coll = get_or_create_collection(client, COLLECTION_NAME)
    data = coll.get(include=["metadatas"])
    existing = set()
    metas = data.get("metadatas") or []
    for m in metas:
        if not m:
            continue
        existing.add((m.get("source"), m.get("page")))

    for item in dataset:
        gp = item.get("gold_page")
        src = item.get("gold_source")
        if not gp or not src:
            continue
        pages = gp if isinstance(gp, list) else [gp]
        for p in pages:
            if (src, p) not in existing:
                warnings.append(
                    f"{item.get('id')}: gold=({src}, стр. {p}) не найдено "
                    f"в базе. Проверь имя файла или номер страницы."
                )

    # 5. Распределение по типам
    types = Counter(item.get("type") for item in dataset)

    print(f"Всего вопросов: {len(dataset)}")
    print("По типам:")
    for t in ["direct", "multi_page", "out_of_scope", "tricky"]:
        print(f"  {t:15} {types.get(t, 0)}")

    if errors:
        print("\n❌ ОШИБКИ:")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print("\n⚠️ ПРЕДУПРЕЖДЕНИЯ:")
        for w in warnings:
            print(f"  - {w}")
    if not errors and not warnings:
        print("\n✅ Датасет валиден.")


if __name__ == "__main__":
    main()