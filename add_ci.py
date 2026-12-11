"""Bootstrap CI для всех CSV с результатами — без вызовов API.

Читает готовые CSV (от evaluate.py и evaluate_no_rag.py),
считает 95% доверительные интервалы для всех метрик.

Методология:
  - Бинарные метрики (Recall, Citation, Refusal, Faithfulness, Answer corr.)
    → Wilson score interval. Корректно работает при малых n и при
      экстремальных пропорциях (0/0 или n/n).
  - Непрерывная метрика (MRR)
    → Bootstrap (1000 итераций, seed=42).

Запуск:
    python add_ci.py
    python add_ci.py results/final/*.csv
"""
import csv
import math
import random
import sys
from pathlib import Path
from statistics import mean


def wilson_ci(k: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score interval для пропорции k/n."""
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054  # 97.5-й перцентиль нормального распределения
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return (lo, hi)


def bootstrap_ci(values, n_iter=1000, ci=0.95, seed=42):
    """Bootstrap 95% CI для непрерывной метрики."""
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


def metric_binary(name: str, values: list[int]) -> tuple[float, float, float, int]:
    if not values:
        return (0.0, 0.0, 0.0, 0)
    k = sum(values)
    n = len(values)
    m = k / n
    lo, hi = wilson_ci(k, n)
    return (m, lo, hi, n)


def metric_continuous(name: str, values: list[float]) -> tuple[float, float, float, int]:
    if not values:
        return (0.0, 0.0, 0.0, 0)
    m = mean(values)
    lo, hi = bootstrap_ci(values)
    return (m, lo, hi, len(values))


def to_bool(v):
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def to_float(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def detect_format(rows: list[dict]) -> str:
    if not rows:
        return "unknown"
    keys = set(rows[0].keys())
    if "retrieval_hit" in keys:
        return "rag"
    if "answer_correct" in keys:
        return "no_rag"
    return "unknown"


def compute_metrics(rows: list[dict], fmt: str) -> dict:
    in_scope = [r for r in rows
                if r.get("gold_pages", "") or to_bool(r.get("retrieval_hit")) is not None]
    oos = [r for r in rows if to_bool(r.get("oos_ok")) is not None]

    metrics = {}

    if fmt == "rag":
        hit_vals: list[int] = []
        for r in in_scope:
            v = to_bool(r.get("retrieval_hit"))
            if v is not None:
                hit_vals.append(1 if v else 0)
        if hit_vals:
            metrics["Recall@10"] = metric_binary("Recall@10", hit_vals)

        mrr_vals: list[float] = []
        for r in in_scope:
            v = to_float(r.get("mrr"))
            if v is not None:
                mrr_vals.append(v)
        if mrr_vals:
            metrics["MRR"] = metric_continuous("MRR", mrr_vals)

        cit_vals: list[int] = []
        for r in in_scope:
            v = to_bool(r.get("citation_ok"))
            if v is not None:
                cit_vals.append(1 if v else 0)
        if cit_vals:
            metrics["Citation"] = metric_binary("Citation", cit_vals)

    elif fmt == "no_rag":
        corr_vals: list[int] = []
        for r in in_scope:
            v = to_bool(r.get("answer_correct"))
            if v is not None:
                corr_vals.append(1 if v else 0)
        if corr_vals:
            metrics["Answer corr."] = metric_binary("Answer corr.", corr_vals)

        cit_vals_nr: list[int] = []
        for r in in_scope:
            v = to_bool(r.get("citation_ok"))
            if v is not None:
                cit_vals_nr.append(1 if v else 0)
        if cit_vals_nr:
            metrics["Citation"] = metric_binary("Citation", cit_vals_nr)

    if oos:
        ref_vals: list[int] = []
        for r in oos:
            v = to_bool(r.get("oos_ok"))
            if v is not None:
                ref_vals.append(1 if v else 0)
        if ref_vals:
            metrics["Refusal"] = metric_binary("Refusal", ref_vals)

    faith_vals: list[int] = []
    for r in rows:
        v = to_bool(r.get("faithful"))
        if v is not None:
            faith_vals.append(1 if v else 0)
    if faith_vals:
        metrics["Faithfulness"] = metric_binary("Faithfulness", faith_vals)

    return metrics


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_label(path: Path) -> str:
    name = path.stem
    replacements = {
        # Финальная конфигурация (C — без reranker)
        "results_v12_final3": "C. + Page-context (final)",
        
        # Ablation study
        "ablation_a_vector": "A. Vector + chunk-only",
        "ablation_b_hybrid": "B. + Hybrid",
        "ablation_c_pagectx": "C. + Page-context (no judge)",
        "ablation_c_pagectx_full": "C. + Page-context",
        
        # Эксперимент D (reranker) — оставлен для ablation, не финал
        "results_v12_final2": "D. + Reranker (эксперимент)",
        
        # Финальные baseline (120 вопросов)
        "no_rag_naive_120q": "Pure LLM (naive, 120 q)",
        "no_rag_refusal_120q": "Pure LLM (refusal prompt, 120 q)",
        
        # Старые итерации (60 вопросов)
        "results_final_rerank_full": "RAG final (reranker + judge, 60 q)",
        "results_final_rerank": "RAG final (reranker, 60 q)",
        "results_final_baseline_full": "RAG (hybrid + page-ctx, 60 q)",
        "results_final_baseline": "RAG (hybrid, 60 q)",
        "results_baseline_vector_full": "RAG (vector, chunk-only, 60 q)",
        "results_baseline_vector": "RAG (vector, chunk-only, no judge, 60 q)",
        "no_rag_naive": "Pure LLM (naive, 60 q)",
        "no_rag_refusal": "Pure LLM (refusal prompt, 60 q)",
    }
    return replacements.get(name, name)


def main():
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    else:
        paths = sorted(Path("results/final").glob("*.csv"))
        if not paths:
            paths = sorted(Path(".").glob("*.csv"))

    if not paths:
        print("Не найдено CSV-файлов.")
        return

    print(f"Обрабатываю {len(paths)} файлов:\n")

    all_results = []
    for path in paths:
        if not path.exists():
            print(f"[пропуск] {path} не найден")
            continue
        rows = read_csv(path)
        if not rows:
            print(f"[пропуск] {path} пуст")
            continue
        fmt = detect_format(rows)
        metrics = compute_metrics(rows, fmt)
        label = get_label(path)
        all_results.append((label, fmt, metrics))
        print(f"[OK] {path.name}: {fmt}, {len(rows)} вопросов, "
              f"{len(metrics)} метрик")

    # ===== Сводная таблица =====
    print("\n" + "=" * 95)
    print("СВОДНАЯ ТАБЛИЦА С 95% CI")
    print("  (Wilson для бинарных метрик, bootstrap для MRR)")
    print("=" * 95)
    print(f"{'Конфигурация':<35} {'Метрика':<18} {'Значение':<10} {'95% CI':<18} {'n':<5}")
    print("-" * 95)
    for label, fmt, metrics in all_results:
        first = True
        for name, (m, lo, hi, n) in metrics.items():
            prefix = label if first else ""
            print(f"{prefix:<35} {name:<18} {m:<10.3f} "
                  f"[{lo:.3f}–{hi:.3f}]     {n:<5}")
            first = False
        print("-" * 95)

    # ===== Markdown-таблица =====
    print("\n" + "=" * 95)
    print("MARKDOWN ДЛЯ ВСТАВКИ В ДИССЕРТАЦИЮ")
    print("=" * 95)
    all_metric_names = set()
    for _, _, m in all_results:
        all_metric_names.update(m.keys())
    metric_order = ["Recall@10", "MRR", "Answer corr.", "Citation", "Refusal", "Faithfulness"]
    columns = [mn for mn in metric_order if mn in all_metric_names]

    header = "| Конфигурация | " + " | ".join(columns) + " |"
    sep = "|---|" + "|".join(["---"] * len(columns)) + "|"
    print(header)
    print(sep)
    for label, fmt, metrics in all_results:
        cells = []
        for col in columns:
            if col in metrics:
                m, lo, hi, n = metrics[col]
                cells.append(f"{m:.3f} [{lo:.2f}–{hi:.2f}]")
            else:
                cells.append("—")
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\n" + "=" * 95)
    print("Готово.")


if __name__ == "__main__":
    main()