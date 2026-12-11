import streamlit as st
import os
import hashlib

import rag_core as core

st.set_page_config(page_title="AI Помощник учителя", page_icon="📚", layout="wide")
st.title("📚 AI Помощник учителя")

if "chat" not in st.session_state:
    st.session_state.chat = []

client = core.get_client()
collection = core.get_or_create_collection(client, "my_documents_collection")

with st.sidebar:
    st.header("База знаний")
    st.caption(f"Чанков в базе: **{collection.count()}**")
    if st.button("🗑️ Сбросить базу", use_container_width=True):
        try:
            client.delete_collection("my_documents_collection")
        except Exception:
            pass
        st.session_state.chat = []
        st.rerun()

    st.divider()
    st.header("Параметры поиска")
    retriever = st.selectbox(
        "Метод поиска",
        options=["hybrid", "vector"],
        index=0,
        help="hybrid = векторный + BM25 (RRF). vector = только векторный.",
    )
    use_page_context = st.checkbox(
        "Использовать полные страницы",
        value=core.DEFAULT_USE_PAGE_CONTEXT,
        help="Модель получает страницу целиком, а не отдельный чанк.",
    )
    use_reranker = st.checkbox(
        "Использовать reranker",
        value=core.DEFAULT_USE_RERANKER,
        help="Cross-encoder пересортирует найденные страницы.",
    )
    top_k = st.slider("Сколько страниц передавать модели", 1, 15, core.DEFAULT_TOP_K)
    threshold = st.slider("Порог релевантности", 0.10, 1.00, core.DEFAULT_THRESHOLD, 0.05)

    st.divider()
    st.header("Нумерация страниц")
    manual_offset = st.number_input(
        "Ручная поправка (0 = автоопределение)",
        min_value=-200, max_value=200, value=0, step=1,
        help="Оставьте 0 — алгоритм определит автоматически. "
             "Используйте, только если автоопределение ошиблось.",
    )

uploaded_file = st.file_uploader("Загрузите учебник (PDF)", type="pdf")

if uploaded_file:
    book_name = uploaded_file.name
    existing = collection.get(where={"source": book_name}, limit=1)
    already_in_base = bool(existing.get("ids"))

    if already_in_base:
        st.info(f"✅ Учебник «{book_name}» уже в базе. Можно задавать вопросы.")
    else:
        size_mb = uploaded_file.size / 1024 / 1024
        st.warning(
            f"📄 Файл «{book_name}» ({size_mb:.1f} МБ) загружен, "
            f"но ещё не обработан."
        )
        if st.button("▶️ Обработать и добавить в базу", type="primary"):
            tmp_path = f"./tmp_{hashlib.md5(book_name.encode()).hexdigest()}.pdf"
            try:
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                status = st.empty()
                progress = st.progress(0.0, text="Подготовка...")

                def cb(done, total):
                    progress.progress(
                        done / total, text=f"Векторизация: {done} / {total}"
                    )

                status.info("⏳ Извлекаю текст из PDF (для сканированных страниц — OCR)...")

                added, applied, confidence = core.ingest_pdf(
                    tmp_path, book_name, collection,
                    manual_offset=manual_offset, progress_callback=cb,
                )

                if added > 0:
                    status.success(
                        f"✅ Загружено {added} фрагментов из «{book_name}». "
                        f"Смещение нумерации: {applied:+d} "
                        f"(уверенность {confidence:.0%})."
                    )
                    if confidence < 0.5:
                        st.warning(
                            f"⚠️ Уверенность автоопределения низкая "
                            f"({confidence:.0%}). Проверьте: откройте в PDF "
                            f"страницу с известным содержимым, посмотрите "
                            f"печатный номер, сравните с указанным в источнике. "
                            f"Если номер не совпадает — сбросьте базу, "
                            f"задайте manual_offset и загрузите снова."
                        )
                    st.rerun()
                else:
                    status.warning(
                        f"⚠️ Не удалось извлечь текст из «{book_name}». "
                        f"Проверьте консоль Streamlit."
                    )
            except Exception as e:
                st.error(f"Ошибка обработки: {e}")
                import traceback
                st.code(traceback.format_exc())
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

st.divider()

if collection.count() == 0:
    st.info("Сначала загрузите хотя бы один учебник.")
else:
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("sources"):
                with st.expander(f"📎 Источники ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        extra = f" (PDF {s['pdf_page']})" if s.get("pdf_page") else ""
                        rerank_info = (
                            f" · rerank: {s['rerank_score']}"
                            if s.get("rerank_score") is not None else ""
                        )
                        st.caption(
                            f"📄 {s['source']}, стр. {s['page']}{extra} — "
                            f"{s['score']}{rerank_info}"
                        )

    if question := st.chat_input("Ваш вопрос по учебнику..."):
        st.session_state.chat.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Ищу ответ..."):
                answer, sources = core.ask(
                    question, collection,
                    st.session_state.chat[:-1],
                    top_k, threshold, retriever,
                    use_page_context, use_reranker,
                )
            st.markdown(answer)
            if sources:
                with st.expander(f"📎 Источники ({len(sources)})"):
                    for s in sources:
                        extra = f" (PDF {s['pdf_page']})" if s.get("pdf_page") else ""
                        rerank_info = (
                            f" · rerank: {s['rerank_score']}"
                            if s.get("rerank_score") is not None else ""
                        )
                        st.caption(
                            f"📄 {s['source']}, стр. {s['page']}{extra} — "
                            f"{s['score']}{rerank_info}"
                        )
        st.session_state.chat.append(
            {"role": "assistant", "text": answer, "sources": sources}
        )