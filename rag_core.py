"""Общая логика RAG: извлечение, эмбеддинги, поиск, генерация.

ФИНАЛЬНАЯ КОНФИГУРАЦИЯ (по результатам ablation study на 120 вопросах):
  - retriever = hybrid (векторный + BM25 через RRF)
  - page-level контекст (страница целиком, а не отдельные чанки)
  - top_k = 10
  - reranker ОТКЛЮЧЁН по умолчанию: cross-encoder ухудшает Faithfulness
    (1.000 → 0.975) и Refusal (1.000 → 0.947) на данном корпусе.
  - дехайфенация OCR-текста на этапе ingestion: склеиваем слова,
    разорванные переносом («хана-анейском» → «ханаанейском»).

Метрики финальной конфигурации (120 вопросов, 5 учебников):
  Recall@10 = 0.950, MRR = 0.729, Citation = 0.802,
  Refusal = 1.000, Faithfulness = 1.000.

Автоопределение offset нумерации (5 стратегий):
  1. Sequential validation (печатные номера в текстовых PDF)
  2. Нетривиальные PDF page labels
  3. Sequential с низкой уверенностью
  4. Mode (мода offset'ов)
  5. OCR-sequential (для сканированных PDF)
"""
import os
import hashlib
import re
import time
from collections import Counter
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import pytesseract
from PIL import Image
import requests

try:
    import pymupdf as fitz
except ImportError:
    raise ImportError("Установите PyMuPDF: python -m pip install pymupdf")

try:
    from rank_bm25 import BM25Okapi
    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False

try:
    from sentence_transformers import CrossEncoder
    _CE_AVAILABLE = True
except ImportError:
    _CE_AVAILABLE = False

# ============ Конфигурация ============
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

load_dotenv()
API_KEY = os.getenv("YA_API_KEY")
FOLDER_ID = os.getenv("YA_FOLDER_ID")

if not API_KEY or not FOLDER_ID:
    raise ValueError("В .env не заданы YA_API_KEY или YA_FOLDER_ID")

COMPLETION_MODEL_URI = f"gpt://{FOLDER_ID}/yandexgpt-lite"
COMPLETION_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
EMBEDDING_MODEL_URI = "emb://b1gg1jtp3pcq2a0ibhn2/text-embeddings-v2-doc/latest"
EMB_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/textEmbedding"
HEADERS = {
    "Authorization": f"Api-Key {API_KEY}",
    "Content-Type": "application/json",
}

# === Финальные гиперпараметры ===
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 10
DEFAULT_THRESHOLD = 0.45
DEFAULT_RETRIEVER = "hybrid"
DEFAULT_USE_PAGE_CONTEXT = True
DEFAULT_USE_RERANKER = False  # Отключено по результатам ablation study

EMBEDDING_THROTTLE_SEC = 0.1

RRF_K = 60
BM25_TOP_N = 100

RERANKER_MODEL = "DiTy/cross-encoder-russian-msmarco"
RERANKER_CANDIDATES = 20
RERANKER_PAGE_CHARS = 1800

# OCR-стратегия для определения offset (только для сканированных PDF)
OCR_OFFSET_SAMPLE_PAGES = 20
OCR_OFFSET_DPI = 150

# Дехайфенация: частицы, при которых дефис сохраняется
KEEP_HYPHEN_RIGHT = {"то", "либо", "нибудь", "ка", "таки", "де"}

SYSTEM_PROMPT = """Ты — ассистент учителя, работающий СТРОГО по материалам загруженного учебника.

ПРАВИЛА (обязательны к соблюдению):
1. Используй ТОЛЬКО информацию из блока «Контекст».
2. Не привлекай внешние знания, даже если они кажутся очевидными.
3. Если в контексте нет ПРЯМОГО ответа на вопрос — ответь дословно:
   «В предоставленных материалах ответа на этот вопрос нет.»
4. «Тема упоминается» ≠ «ответ есть». Если в контексте говорится о
   смежном, но не отвечает прямо на заданный вопрос — это отказ.
5. Отвечай ИМЕННО на заданный вопрос. Если вопрос «что такое X» —
   дай определение X. Не переключайся на соседние темы.
6. Просматривай контекст ЦЕЛИКОМ, включая конец длинных фрагментов.
   Нужная фраза может быть в конце.
7. После каждого ключевого утверждения ставь ссылку в формате
   [Учебник, стр. N] — используй ту страницу, где факт находится,
   а не «ближайшую подходящую по контексту».
8. Отвечай кратко, структурированно и по существу.
9. Ты работаешь в образовательном контексте школьного учебника.
   Исторические, мифологические и религиозные темы — часть учебной
   программы. Отвечай на такие вопросы фактологически, опираясь
   на контекст, без субъективных оценок и без отказа от обсуждения.
10. Если в контексте есть конкретный факт (дата, число, имя,
    определение), даже если он в конце длинного фрагмента или
    в середине абзаца — это ПРЯМОЙ ответ. Не отказывайся, если
    факт присутствует. Отказ допустим только когда факта в
    контексте действительно нет.
11. Если в контексте встречаются слова с дефисом на месте переноса
    («хана-анейском») — это результат OCR, склеивай такие части
    («ханаанейском»). Дехайфенация применяется при ingestion, но
    отдельные случаи могут проскакивать — считай их цельными словами.

ПРИМЕРЫ ПРАВИЛЬНОГО ПОВЕДЕНИЯ:

Пример 1.
Вопрос: «Что такое салат?»
Контекст: [Учебник, стр. 208] «Салат — это блюдо из различных пищевых
продуктов, заправленных сметаной, растительным маслом, майонезом.»
Ответ: «Салат — это блюдо из различных пищевых продуктов, заправленных
сметаной, растительным маслом, майонезом [Учебник, стр. 208].»

Пример 2.
Вопрос: «Какие витамины содержатся в салате из свежих овощей?»
Контекст: [Учебник, стр. 208] «Салат — это блюдо из продуктов…»
          [Учебник, стр. 169] «Овощи содержат витамин С.»
Ответ: «В предоставленных материалах ответа на этот вопрос нет.»
(В контексте упомянуты витамины в овощах, но нет информации о
витаминах именно в салате — это не прямой ответ.)

Пример 3.
Вопрос: «Почему пластмассы вредны для экологии?»
Контекст: [Учебник, стр. 103] «При работе с пластмассами возникают
проблемы, связанные с их утилизацией и переработкой.»
Ответ: «В предоставленных материалах ответа на этот вопрос нет.»
(Контекст упоминает проблемы утилизации, но не объясняет, почему
пластмассы вредны для экологии.)

Пример 4.
Вопрос: «В каком году Вавилон восстал против Ассирии?»
Контекст: [Учебник, стр. 74] «…В 626 году до н. э. Вавилон восстал
против Ассирии, ранее покорившей его.»
Ответ: «В 626 году до н. э. [Учебник, стр. 74].»
(Факт есть в контексте, хоть и в середине абзаца — это прямой ответ.)
"""


# ============ Дехайфенация OCR-текста ============
def _dehyphenate(text: str) -> str:
    """Склеивает слова, разорванные переносом (дефис + перевод строки).

    Паттерн «слово-\\nслово» → «словослово», кроме случаев, когда
    правая часть — известная частица (то, либо, нибудь, ка, таки, де).

    Ограничения:
    - Имена собственные с дефисом (Москва-река) при переносе могут быть
      склеены ошибочно. Такие случаи редки в учебниках.
    - Наречия на -ски (по-русски), разорванные переносом, могут быть
      склеены. Также редки.
    """
    def _replace(match):
        left = match.group(1)
        right = match.group(2)
        if right.lower() in KEEP_HYPHEN_RIGHT:
            return f"{left}-{right}"
        return f"{left}{right}"

    # Паттерн: слово + дефис + (пробелы) + перевод строки + (пробелы) + слово
    # Работает с кириллицей и латиницей
    pattern = r"([А-Яа-яЁёA-Za-z]+)-[ \t]*\n[ \t]*([А-Яа-яЁёA-Za-z]+)"
    return re.sub(pattern, _replace, text)


# ============ Клиент и коллекция ============
def get_client(path: str = "./chromadb_data"):
    """PersistentClient с защитой от «протухшего» кэша SharedSystemClient."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    return chromadb.PersistentClient(path=path)


def get_or_create_collection(client, name: str):
    try:
        c = client.get_collection(name)
        if c.metadata and c.metadata.get("hnsw:space") == "cosine":
            return c
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name=name, metadata={"hnsw:space": "cosine"})


# ============ Эмбеддинги ============
def get_embedding(text: str, max_retries: int = 3) -> list[float] | None:
    for attempt in range(max_retries):
        try:
            r = requests.post(
                EMB_URL, headers=HEADERS,
                json={"modelUri": EMBEDDING_MODEL_URI, "text": text[:8000]},
                timeout=30,
            )
            if r.status_code == 200:
                return r.json().get("embedding")
            time.sleep(1 + attempt)
        except requests.RequestException:
            time.sleep(1 + attempt)
    return None


# ============ BM25 ============
_bm25_state = {"count": -1, "bm25": None, "docs": [], "metas": [], "ids": []}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _get_bm25(collection):
    if not _BM25_AVAILABLE:
        return None, [], [], []
    count = collection.count()
    if count == 0:
        return None, [], [], []
    if _bm25_state["count"] == count:
        return (
            _bm25_state["bm25"], _bm25_state["docs"],
            _bm25_state["metas"], _bm25_state["ids"],
        )
    print(f"[bm25] пересборка индекса: {count} чанков")
    data = collection.get(include=["documents", "metadatas"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    ids = data.get("ids") or []
    tokenized = [_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    _bm25_state.update({
        "count": count, "bm25": bm25,
        "docs": docs, "metas": metas, "ids": ids,
    })
    return bm25, docs, metas, ids


# ============ Reranker ============
_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is not None:
        return _reranker
    if not _CE_AVAILABLE:
        print("[reranker] sentence-transformers не установлен — baseline")
        return None
    try:
        print(f"[reranker] загрузка модели {RERANKER_MODEL}...")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print("[reranker] модель загружена")
    except Exception as e:
        print(f"[reranker] ошибка загрузки: {e} — baseline")
        return None
    return _reranker


def _page_text_from_collection(source: str, page, collection) -> str:
    res = collection.get(
        where={"$and": [{"source": source}, {"page": page}]},
        include=["documents", "metadatas"],
    )
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []
    items = sorted(
        zip(docs, metas),
        key=lambda x: (x[1].get("chunk_idx", 0) if x[1] else 0),
    )
    return "\n".join(d for d, _ in items if d)


def rerank_sources(question, sources, collection, top_k):
    if not sources or len(sources) <= top_k:
        return sources
    reranker = _get_reranker()
    if reranker is None:
        return sources[:top_k]
    page_texts = [
        _page_text_from_collection(s["source"], s["page"], collection)[:RERANKER_PAGE_CHARS]
        for s in sources
    ]
    pairs = [(question, t) for t in page_texts]
    try:
        scores = reranker.predict(pairs)
    except Exception as e:
        print(f"[reranker] ошибка predict: {e} — baseline")
        return sources[:top_k]
    ranked = sorted(zip(sources, scores), key=lambda x: -float(x[1]))
    return [
        {**s, "rerank_score": round(float(sc), 4)}
        for s, sc in ranked[:top_k]
    ]


# ============ Автоопределение offset ============
def _extract_number_candidate(text: str) -> int | None:
    """Извлекает номер страницы из строки. Возвращает int или None."""
    if not text:
        return None
    text = text.strip()
    if not text or len(text) > 25:
        return None

    text = re.sub(r"^(с\.|стр\.)\s*", "", text, flags=re.IGNORECASE).strip()

    forbidden = re.compile(
        r"(§|гл\.|глава|рис|табл|таблица|chapter|section|part|"
        r"стр\.|страница|page|урок|lesson|тема|задание|задача|"
        r"упражнение|exercise|класс|grade)",
        re.IGNORECASE,
    )
    if forbidden.search(text):
        return None

    cleaned = text.strip(" \t\r\n.-–—()[]")

    if cleaned.isdigit():
        n = int(cleaned)
        if 1 <= n <= 2000:
            return n
    return None


def _detect_page_number_candidates(page) -> list[int]:
    """Детекция номеров страниц в header/footer (8% зоны)."""
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return []
    page_h = page.rect.height

    candidates = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            bbox = line.get("bbox")
            if not bbox:
                continue
            _x0, y0, _x1, y1 = bbox
            in_header = y1 < page_h * 0.08
            in_footer = y0 > page_h * 0.92
            if not (in_header or in_footer):
                continue
            text = "".join(s.get("text", "") for s in line.get("spans", []))
            num = _extract_number_candidate(text)
            if num is not None:
                candidates.append(num)
    return candidates


def _is_scanned_pdf(doc, sample_first: int = 5) -> bool:
    """Определяет, сканированный ли PDF (нет текстового слоя)."""
    text_chars = 0
    for i in range(min(sample_first, doc.page_count)):
        try:
            t = doc[i].get_text("text")
            if isinstance(t, str):
                text_chars += len(t.strip())
        except Exception:
            pass
    return text_chars < 200


def _ocr_page_edge_numbers(page, dpi: int = OCR_OFFSET_DPI) -> set[int]:
    """OCR одной страницы, извлекает числа из первых 3 и последних 3 строк."""
    try:
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        ocr_text = pytesseract.image_to_string(img, lang="rus").strip()
    except Exception:
        return set()

    lines = [l.strip() for l in ocr_text.split("\n") if l.strip()]
    if not lines:
        return set()

    edge_lines = lines[:3] + lines[-3:]
    nums = set()
    for line in edge_lines:
        n = _extract_number_candidate(line)
        if n is not None:
            nums.add(n)
    return nums


def _compute_offset_from_ocr(doc, sample_pages: int = OCR_OFFSET_SAMPLE_PAGES):
    """OCR-based detection для сканированных PDF."""
    total = doc.page_count
    if total < 5:
        return None

    step = max(1, total // sample_pages)
    indices = list(range(2, total, step))[:sample_pages]

    print(f"[offset] OCR-стратегия: обрабатываю {len(indices)} страниц "
          f"(dpi={OCR_OFFSET_DPI}) — может занять 30-60 секунд...")

    candidates: dict[int, set[int]] = {}
    for j, idx in enumerate(indices):
        page = doc[idx]
        nums = _ocr_page_edge_numbers(page)
        candidates[idx + 1] = nums
        if (j + 1) % 5 == 0:
            print(f"[offset] OCR: обработано {j + 1}/{len(indices)} страниц")

    pages_with_numbers = sum(1 for nums in candidates.values() if nums)
    if pages_with_numbers < 3:
        print(f"[offset] OCR: только {pages_with_numbers} страниц с номерами — "
              f"недостаточно")
        return None

    best_offset = 0
    best_score = 0.0
    best_checked = 0

    for offset in range(-40, 11):
        matched = 0
        checked = 0
        for pdf_pg, nums in candidates.items():
            expected = pdf_pg + offset
            if expected < 1:
                continue
            checked += 1
            if expected in nums:
                matched += 1
        if checked < 5:
            continue
        score = matched / checked
        if score > best_score:
            best_score = score
            best_offset = offset
            best_checked = checked

    if best_checked == 0:
        return None
    return (best_offset, best_score, best_checked)


def _compute_offset_from_labels(doc, sample_pages: int = 100):
    """Возвращает (offset, confidence, is_trivial) или None."""
    try:
        label_offsets = []
        for i in range(min(doc.page_count, sample_pages)):
            lab = doc[i].get_label()
            if lab and str(lab).strip().isdigit():
                label_offsets.append(int(lab) - (i + 1))
    except Exception:
        return None

    if len(label_offsets) < max(5, sample_pages * 0.2):
        return None

    c = Counter(label_offsets)
    best, count = c.most_common(1)[0]
    confidence = count / len(label_offsets)
    is_trivial = all(o == 0 for o in label_offsets)
    return (best, confidence, is_trivial)


def _compute_offset_from_sequential(doc, sample_pages: int = 100):
    """Sequential validation на текстовом PDF."""
    candidates: dict[int, set[int]] = {}
    for i in range(min(doc.page_count, sample_pages)):
        nums = _detect_page_number_candidates(doc[i])
        candidates[i + 1] = set(nums)

    pages_with_candidates = sum(1 for nums in candidates.values() if nums)
    if pages_with_candidates < 5:
        return None

    best_offset = 0
    best_score = 0.0
    best_checked = 0

    for offset in range(-40, 11):
        matched = 0
        checked = 0
        for pdf_pg, nums in candidates.items():
            expected = pdf_pg + offset
            if expected < 1:
                continue
            checked += 1
            if expected in nums:
                matched += 1
        if checked < 10:
            continue
        score = matched / checked
        if score > best_score + 0.02:
            best_score = score
            best_offset = offset
            best_checked = checked
        elif abs(score - best_score) <= 0.02 and abs(offset) < abs(best_offset):
            best_offset = offset
            best_checked = checked
    return (best_offset, best_score, best_checked)


def _compute_offset_from_mode(doc, sample_pages: int = 100):
    """Fallback: мода offset'ов в диапазоне −15…+5."""
    candidates: dict[int, set[int]] = {}
    for i in range(min(doc.page_count, sample_pages)):
        nums = _detect_page_number_candidates(doc[i])
        candidates[i + 1] = set(nums)

    all_offsets = []
    for pdf_pg, nums in candidates.items():
        for n in nums:
            off = n - pdf_pg
            if -15 <= off <= 5:
                all_offsets.append(off)

    if not all_offsets:
        return None

    c = Counter(all_offsets)
    best, count = c.most_common(1)[0]
    confidence = count / len(all_offsets)
    if confidence >= 0.3:
        return (best, confidence)
    return None


def compute_page_offset(doc, sample_pages: int = 100) -> tuple[int, float]:
    """Определяет offset с confidence."""
    label_result = _compute_offset_from_labels(doc, sample_pages)
    seq_result = _compute_offset_from_sequential(doc, sample_pages)
    mode_result = _compute_offset_from_mode(doc, sample_pages)

    if label_result:
        lab_off, lab_conf, lab_trivial = label_result
        if lab_trivial:
            print(f"[offset] labels найдены, но тривиальны "
                  f"(дублируют PDF-номера), пропускаю")
        else:
            print(f"[offset] labels: {lab_off:+d}, conf={lab_conf:.2f}")

    if seq_result:
        seq_off, seq_conf, seq_checked = seq_result
        print(f"[offset] sequential: {seq_off:+d}, conf={seq_conf:.2f} "
              f"({int(seq_conf * seq_checked)}/{seq_checked} страниц совпали)")

    if seq_result and seq_result[1] >= 0.4:
        if label_result and not label_result[2] and label_result[1] >= 0.5:
            lab_off, _lab_conf, _ = label_result
            seq_off = seq_result[0]
            if abs(lab_off - seq_off) > 1:
                print(f"[offset] ⚠️  конфликт: labels={lab_off:+d}, "
                      f"sequential={seq_off:+d}. Использую sequential.")
        return (seq_result[0], seq_result[1])

    if label_result and not label_result[2] and label_result[1] >= 0.5:
        print(f"[offset] использую нетривиальные labels: "
              f"{label_result[0]:+d}, conf={label_result[1]:.2f}")
        return (label_result[0], label_result[1])

    if seq_result and seq_result[1] > 0.2:
        print(f"[offset] sequential низкой уверенности: "
              f"{seq_result[0]:+d}, conf={seq_result[1]:.2f}")
        return (seq_result[0], seq_result[1])

    if mode_result:
        print(f"[offset] mode: {mode_result[0]:+d}, conf={mode_result[1]:.2f}")
        return mode_result

    if _is_scanned_pdf(doc):
        print(f"[offset] PDF сканированный (нет текстового слоя) — "
              f"запускаю OCR-стратегию")
        ocr_result = _compute_offset_from_ocr(doc)
        if ocr_result:
            ocr_off, ocr_conf, ocr_checked = ocr_result
            print(f"[offset] OCR sequential: {ocr_off:+d}, conf={ocr_conf:.2f} "
                  f"({int(ocr_conf * ocr_checked)}/{ocr_checked} страниц совпали)")
            if ocr_conf >= 0.3:
                return (ocr_off, ocr_conf)

    print(f"[offset] все стратегии провалились, возвращаю 0 с conf=0.0")
    return (0, 0.0)


# ============ Извлечение текста ============
def extract_pages(pdf_path: str, ocr_dpi: int = 200) -> tuple[list[dict], int, float]:
    """Returns (pages, offset, confidence)."""
    doc = fitz.open(pdf_path)
    pages = []
    try:
        offset, confidence = compute_page_offset(doc)
        total = doc.page_count
        print(f"[extract_pages] {pdf_path}: {total} страниц")
        print(f"[extract_pages] offset={offset:+d}, confidence={confidence:.2f}")

        if confidence >= 0.4:
            print(f"[extract_pages] Проверка: PDF → печатная")
            samples = sorted(set([1, 2, 5, 10, min(50, total), total]))
            for s in samples:
                if 1 <= s <= total:
                    printed = s + offset
                    shown = printed if printed >= 1 else "(пропуск)"
                    print(f"[extract_pages]   PDF {s} → {shown}")

        if confidence < 0.5:
            print(f"[extract_pages] ⚠️  Низкая уверенность ({confidence:.2f}). "
                  f"Если номера страниц не совпадают — используйте manual_offset.")

        skipped = 0
        for i in range(total):
            page = doc[i]
            raw = page.get_text("text")
            text = raw.strip() if isinstance(raw, str) else ""
            if len(text) < 30:
                pix = page.get_pixmap(dpi=ocr_dpi)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text = pytesseract.image_to_string(img, lang="rus").strip()
            text = _dehyphenate(text)  # ← дехайфенация перед чанкингом
            printed = i + 1 + offset
            if printed < 1:
                skipped += 1
                if (i + 1) % 20 == 0:
                    print(f"[extract_pages] обработано {i + 1}/{total} страниц")
                continue
            pages.append({
                "pdf_page": i + 1,
                "printed_page": printed,
                "text": text,
            })
            if (i + 1) % 20 == 0:
                print(f"[extract_pages] обработано {i + 1}/{total} страниц")
        if skipped:
            print(f"[extract_pages] пропущено {skipped} страниц (обложка/титул)")
    finally:
        doc.close()
    return pages, offset, confidence


def _chunk_id(book_name: str, pdf_page: int, chunk_idx: int) -> str:
    h = hashlib.md5(f"{book_name}:{pdf_page}:{chunk_idx}".encode("utf-8")).hexdigest()[:12]
    return f"{h}_{pdf_page}_{chunk_idx}"


def ingest_pdf(
    pdf_path: str,
    book_name: str,
    collection,
    manual_offset: int = 0,
    progress_callback=None,
) -> tuple[int, int, float]:
    """Returns (chunks_added, applied_offset, confidence)."""
    print(f"[ingest_pdf] старт: {book_name}")
    existing = collection.get(where={"source": book_name}, limit=1)
    if existing.get("ids"):
        print(f"[ingest_pdf] {book_name} уже в базе — пропускаю")
        return 0, 0, 1.0

    pages, auto_offset, confidence = extract_pages(pdf_path)

    if manual_offset != 0:
        applied_offset = manual_offset
        if manual_offset != auto_offset:
            print(f"[ingest_pdf] manual_offset={manual_offset:+d} "
                  f"(auto был {auto_offset:+d} с conf={confidence:.2f})")
            for p in pages:
                new_printed = p["pdf_page"] + manual_offset
                if new_printed < 1:
                    p["text"] = ""
                else:
                    p["printed_page"] = new_printed
            pages = [p for p in pages if p["text"]]
        confidence = 1.0
    else:
        applied_offset = auto_offset

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    for p in pages:
        if not p["text"]:
            continue
        for idx, chunk in enumerate(splitter.split_text(p["text"])):
            chunk = chunk.strip()
            if chunk:
                chunks.append({
                    "text": chunk,
                    "printed_page": p["printed_page"],
                    "pdf_page": p["pdf_page"],
                    "chunk_idx": idx,
                })

    print(f"[ingest_pdf] нарезано {len(chunks)} чанков")
    if not chunks:
        return 0, applied_offset, confidence

    valid_chunks, valid_embs = [], []
    for i, c in enumerate(chunks):
        emb = get_embedding(c["text"])
        if emb is not None:
            valid_chunks.append(c)
            valid_embs.append(emb)
        else:
            print(f"[ingest_pdf] чанк {i + 1}/{len(chunks)} пропущен (emb=None)")
        if progress_callback:
            progress_callback(i + 1, len(chunks))
        if (i + 1) % 50 == 0:
            print(f"[ingest_pdf] эмбеддинги {i + 1}/{len(chunks)}")
        time.sleep(EMBEDDING_THROTTLE_SEC)

    print(f"[ingest_pdf] готово: {len(valid_chunks)} / {len(chunks)} чанков")
    if not valid_chunks:
        return 0, applied_offset, confidence

    collection.add(
        embeddings=valid_embs,
        documents=[c["text"] for c in valid_chunks],
        metadatas=[
            {
                "source": book_name,
                "page": c["printed_page"],
                "pdf_page": c["pdf_page"],
                "chunk_idx": c["chunk_idx"],
            }
            for c in valid_chunks
        ],
        ids=[
            _chunk_id(book_name, c["pdf_page"], c["chunk_idx"])
            for c in valid_chunks
        ],
    )
    _bm25_state["count"] = -1
    return len(valid_chunks), applied_offset, confidence


# ============ Retrieval: vector-only ============
def _retrieve_vector(question, collection, top_k, threshold):
    q_emb = get_embedding(question)
    if q_emb is None:
        return [], []

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    relevant, sources = [], []
    seen = set()
    for d, m, dist in zip(docs, metas, dists):
        if dist >= threshold:
            continue
        src = m.get("source", "учебник")
        pg = m.get("page", "?")
        relevant.append({
            "text": d, "source": src, "page": pg,
            "score": round(1 - dist, 3),
        })
        if (src, pg) not in seen:
            seen.add((src, pg))
            sources.append({
                "source": src, "page": pg,
                "pdf_page": m.get("pdf_page"),
                "score": round(1 - dist, 3),
            })
    return relevant, sources


# ============ Retrieval: hybrid ============
def _retrieve_hybrid(question, collection, top_k, threshold):
    q_emb = get_embedding(question)
    if q_emb is None:
        return [], []

    total = collection.count()
    if total == 0:
        return [], []

    v_results = collection.query(
        query_embeddings=[q_emb],
        n_results=total,
        include=["documents", "metadatas", "distances"],
    )
    v_docs = v_results["documents"][0]
    v_metas = v_results["metadatas"][0]
    v_dists = v_results["distances"][0]
    v_ids = v_results["ids"][0]

    dist_by_id = dict(zip(v_ids, v_dists))

    bm25, b_docs, b_metas, b_ids = _get_bm25(collection)
    bm25_scores = None
    if bm25 is not None:
        tokens = _tokenize(question)
        bm25_scores = bm25.get_scores(tokens)

    rrf_scores: dict[str, float] = {}

    v_rank = 0
    for d, m, dist, doc_id in zip(v_docs, v_metas, v_dists, v_ids):
        if dist >= threshold:
            continue
        v_rank += 1
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + v_rank)

    if bm25_scores is not None:
        nonzero = [i for i, s in enumerate(bm25_scores) if s > 0]
        nonzero.sort(key=lambda i: -bm25_scores[i])
        for b_rank, b_idx in enumerate(nonzero[:BM25_TOP_N], start=1):
            doc_id = b_ids[b_idx]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + b_rank)

    if not rrf_scores:
        return [], []

    sorted_ids = sorted(rrf_scores, key=lambda i: -rrf_scores[i])[:top_k]

    if not any(dist_by_id.get(i, 1.0) < threshold for i in sorted_ids):
        return [], []

    fetched = collection.get(ids=sorted_ids, include=["documents", "metadatas"])
    doc_map = {
        id_: (d, m)
        for id_, d, m in zip(
            fetched.get("ids", []),
            fetched.get("documents", []),
            fetched.get("metadatas", []),
        )
    }

    relevant, sources = [], []
    seen = set()
    for doc_id in sorted_ids:
        if doc_id not in doc_map:
            continue
        d, m = doc_map[doc_id]
        src = m.get("source", "учебник")
        pg = m.get("page", "?")
        score = round(rrf_scores[doc_id], 4)
        relevant.append({
            "text": d, "source": src, "page": pg,
            "score": score,
            "vector_dist": round(dist_by_id.get(doc_id, 1.0), 3),
        })
        if (src, pg) not in seen:
            seen.add((src, pg))
            sources.append({
                "source": src, "page": pg,
                "pdf_page": m.get("pdf_page"),
                "score": score,
            })
    return relevant, sources


# ============ Универсальный retrieve ============
def retrieve(
    question: str,
    collection,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
    retriever: str = DEFAULT_RETRIEVER,
    rerank: bool = DEFAULT_USE_RERANKER,
) -> tuple[list[dict], list[dict]]:
    if rerank:
        fetch_k = max(top_k * 2, RERANKER_CANDIDATES)
    else:
        fetch_k = top_k

    if retriever == "vector":
        relevant, sources = _retrieve_vector(question, collection, fetch_k, threshold)
    elif retriever == "hybrid":
        relevant, sources = _retrieve_hybrid(question, collection, fetch_k, threshold)
    else:
        raise ValueError(f"Неизвестный retriever: {retriever}. Ожидается 'vector' или 'hybrid'.")

    if rerank and len(sources) > top_k:
        sources = rerank_sources(question, sources, collection, top_k)
    elif len(sources) > top_k:
        sources = sources[:top_k]

    return relevant, sources


# ============ Page-level контекст ============
def get_page_context(sources: list[dict], collection) -> str:
    if not sources:
        return ""

    seen = set()
    page_blocks = []
    for s in sources:
        key = (s["source"], s["page"])
        if key in seen:
            continue
        seen.add(key)
        page_text = _page_text_from_collection(s["source"], s["page"], collection)
        if page_text.strip():
            page_blocks.append(
                f"[{s['source']}, стр. {s['page']}]\n{page_text}"
            )
    return "\n\n---\n\n".join(page_blocks)


def build_context(
    relevant: list[dict],
    sources: list[dict],
    collection,
    use_page_context: bool = DEFAULT_USE_PAGE_CONTEXT,
) -> str:
    if use_page_context and sources:
        ctx = get_page_context(sources, collection)
        if ctx:
            return ctx
    return "\n\n---\n\n".join(
        f"[{c['source']}, стр. {c['page']}]\n{c['text']}" for c in relevant
    )


# ============ Генерация ============
def generate(question: str, context: str, chat_history: list[dict] | None = None) -> str:
    messages = [{"role": "system", "text": SYSTEM_PROMPT}]
    for m in (chat_history or [])[-6:]:
        messages.append({"role": m["role"], "text": m["text"]})
    messages.append({
        "role": "user",
        "text": f"Контекст:\n{context}\n\nВопрос: {question}",
    })
    payload = {
        "modelUri": COMPLETION_MODEL_URI,
        "completionOptions": {"temperature": 0.1, "maxTokens": 1000},
        "messages": messages,
    }
    try:
        r = requests.post(COMPLETION_URL, headers=HEADERS, json=payload, timeout=60)
        if r.status_code != 200:
            return f"Ошибка API ({r.status_code}): {r.text[:200]}"
        ans = r.json()
        alts = ans.get("result", {}).get("alternatives", [])
        if alts and alts[0].get("message", {}).get("text"):
            return alts[0]["message"]["text"]
        return ""
    except requests.RequestException as e:
        return f"Сетевая ошибка: {e}"


# ============ End-to-end ============
def ask(
    question: str,
    collection,
    chat_history: list[dict] | None = None,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
    retriever: str = DEFAULT_RETRIEVER,
    use_page_context: bool = DEFAULT_USE_PAGE_CONTEXT,
    rerank: bool = DEFAULT_USE_RERANKER,
) -> tuple[str, list[dict]]:
    relevant, sources = retrieve(
        question, collection, top_k, threshold, retriever, rerank,
    )
    if not relevant and not sources:
        return "В предоставленных материалах ответа на этот вопрос нет.", []
    context = build_context(relevant, sources, collection, use_page_context)
    answer = generate(question, context, chat_history)
    return answer, sources