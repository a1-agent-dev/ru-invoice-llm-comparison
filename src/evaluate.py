"""Подсчёт метрик и построение графиков по результатам run_extraction.py.

Читает results/raw/<ocr>/<model>.jsonl и data/ground_truth.jsonl, пишет:
  results/metrics/*.csv   — все таблицы
  results/figures/*.png   — графики для статьи
  results/report.md       — сводка с таблицами (Markdown)

Запуск:  python src/evaluate.py  [--bootstrap 2000] [--ocr paddle tesseract]

Методика оценки (для раздела «Методы» статьи):
  * Значения нормализуются (ИНН/КПП — только цифры; дата — DD.MM.YYYY; номер —
    верхний регистр без пробелов, единый дефис; суммы — float с допуском 0.01 руб).
  * Accuracy поля = доля документов, где нормализованное значение совпало с эталоном
    (включая корректный null, если поля нет в документе).
  * Precision/Recall/F1 поля: TP — верное непустое значение; FP — неверное
    непустое значение или значение при пустом эталоне (галлюцинация);
    FN — эталон непустой, а ответ пустой или неверный.
  * Document exact match — все 8 полей документа верны.
  * 95% ДИ — перцентильный бутстрэп по документам.
  * Попарное сравнение моделей — точный тест Макнемара на парах (документ, поле).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from config import (EXPERIMENT_USD_RUB, OPENROUTER_MODEL, FIELD_LABELS, FIELDS, FIG_DIR, GT_PATH, METRICS_DIR, MODEL_LABELS, OCR_DIR,
                    PRICES_RUB_PER_1K, RAW_DIR, RESULTS_DIR, model_label)

# ============================================================== нормализация
DASHES = re.compile(r"[‐-―−]")
# латинские и греческие буквы-двойники в номерах -> кириллица (OCR выдаёт «CФ», «CΦ» вместо «СФ»)
LAT2CYR = str.maketrans("ABCEHKMOPTXY" + "ΑΒΕΗΚΜΟΡΤΧΥΦ", "АВСЕНКМОРТХУ" + "АВЕНКМОРТХУФ")
MONTHS = {m: i for i, m in enumerate(["январ", "феврал", "март", "апрел", "ма", "июн", "июл",
                                      "август", "сентябр", "октябр", "ноябр", "декабр"], 1)}


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "--", "-", "—", "n/a"))


def norm_digits(v):
    if _empty(v):
        return None
    d = re.sub(r"\D", "", str(v))
    return d or None


def norm_number(v):
    if _empty(v):
        return None
    s = DASHES.sub("-", str(v)).upper().replace("№", "")
    s = re.sub(r"\s+", "", s).translate(LAT2CYR)
    return s or None


def norm_date(v):
    if _empty(v):
        return None
    s = str(v).strip().lower()
    m = re.search(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", s)
    if m:
        d, mo, y = m.groups()
        return f"{int(d):02d}.{int(mo):02d}.{y}"
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = m.groups()
        return f"{int(d):02d}.{int(mo):02d}.{y}"
    m = re.search(r"(\d{1,2})\s+([а-я]+)\s+(\d{4})", s)
    if m:
        d, word, y = m.groups()
        for stem, num in sorted(MONTHS.items(), key=lambda kv: -len(kv[0])):
            if word.startswith(stem):
                return f"{int(d):02d}.{num:02d}.{y}"
    return s


def norm_money(v):
    if _empty(v):
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = re.sub(r"[^\d,.\-]", "", str(v))
    if s.count(",") == 1 and s.count(".") == 0:
        s = s.replace(",", ".")
    elif s.count(",") and s.count("."):
        s = s.replace(",", "")
    try:
        return round(float(s), 2)
    except ValueError:
        return str(v)


NORM = {"seller_inn": norm_digits, "seller_kpp": norm_digits, "buyer_inn": norm_digits,
        "buyer_kpp": norm_digits, "invoice_number": norm_number, "invoice_date": norm_date,
        "total_sum": norm_money, "vat_sum": norm_money}


def equal(field, a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if field in ("total_sum", "vat_sum") and isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 0.01
    return a == b


REFUSAL_MARKERS = ("чувствительными темами", "не обладает собственным мнением",
                   "временно ограничены", "не могу ответить")


def is_refusal(raw) -> bool:
    """Шаблонный отказ встроенного цензора модели вместо ответа (у GigaChat — фиксированный текст)."""
    return isinstance(raw, str) and not raw.lstrip().startswith("{") and any(
        m in raw.lower() for m in REFUSAL_MARKERS)


# ============================================================== загрузка
def load_gt() -> dict:
    gt = {}
    for line in GT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gt[r["id"]] = r
    return gt


def load_runs(ocr_filter=None, model_filter=None) -> list[dict]:
    """Последняя запись на (ocr, model, id, repeat); успешные ответы приоритетнее api_error."""
    best = {}
    for path in sorted(RAW_DIR.glob("*/*.jsonl")):
        if ocr_filter and path.parent.name not in ocr_filter:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["model"] == OPENROUTER_MODEL + ":free":
                r["model"] = OPENROUTER_MODEL
                r.setdefault("extra", {}).update(route=OPENROUTER_MODEL.split(":", 1)[1] + ":free", cost_usd=0.0)
            if model_filter and r["model"] not in model_filter:
                continue
            key = (r["ocr"], r["model"], r["id"], r.get("repeat", 0))
            prev = best.get(key)
            if prev is None or r["status"] != "api_error" or prev["status"] == "api_error":
                best[key] = r
    return list(best.values())


# ============================================================== поэлементная оценка
def score_rows(runs, gt) -> pd.DataFrame:
    rows = []
    for r in runs:
        if r["id"] not in gt:
            continue
        g = gt[r["id"]]["fields"]
        parsed = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
        for f in FIELDS:
            gv = NORM[f](g[f])
            if r["status"] == "api_error" or parsed is None:
                if r["status"] == "api_error":
                    cat = "api_error"
                elif is_refusal(r.get("raw_response")):
                    cat = "refused"
                else:
                    cat = "invalid_json"
                pv = None
            else:
                pv = NORM[f](parsed.get(f))
                if equal(f, pv, gv):
                    cat = "correct"
                elif pv is None:
                    cat = "missed"
                elif gv is None:
                    cat = "hallucinated"
                else:
                    cat = "wrong_value"
            rows.append({"ocr": r["ocr"], "model": r["model"], "id": r["id"], "repeat": r.get("repeat", 0),
                         "doc_type": gt[r["id"]].get("doc_type", "upd"),
                         "layout": gt[r["id"]].get("layout", "upd"), "field": f, "gt": gv, "pred": pv, "category": cat, "correct": cat == "correct",
                         "gt_present": gv is not None, "pred_present": pv is not None})
    return pd.DataFrame(rows)


def prf(df: pd.DataFrame) -> dict:
    tp = int(((df.category == "correct") & df.gt_present).sum())
    fp = int((df.pred_present & (df.category != "correct")).sum())
    fn = int((df.gt_present & (df.category != "correct")).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f1}


def bootstrap_ci(per_doc: pd.Series, n: int, rng) -> tuple[float, float]:
    vals = per_doc.to_numpy(dtype=float)
    if len(vals) < 2 or n <= 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


# ============================================================== OCR: потолок качества
RU_MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
                 "сентября", "октября", "ноября", "декабря"]


def ocr_recoverable(field, gv, text: str) -> bool:
    """Есть ли эталонное значение в OCR-тексте дословно (без учёта пробелов)."""
    flat = re.sub(r"\s+", "", text).lower()
    if field in ("total_sum", "vat_sum"):
        if gv == 0:
            return "безндс" in flat or "0,00" in flat or re.search(r"ндс:?0(?!\d)", flat) is not None
        # «240 000,00» (УПД; в тексте суммы могут идти вплотную: «40000,00240000,00»)
        # или «628 200» (счёт-фактура) — целое число без соседних цифр
        return (f"{gv:.2f}".replace(".", ",") in flat
                or re.search(rf"(?<!\d){int(gv)}(?![\d,])", flat) is not None)
    if field == "invoice_date":
        d, m, y = gv.split(".")
        return f"{int(d)}{RU_MONTHS_GEN[int(m) - 1]}{y}" in flat or gv in flat
    if field == "invoice_number":  # латиница-двойники приравниваются к кириллице, как при оценке ответов
        return norm_number(gv) in re.sub(r"\s+", "", text).upper().translate(LAT2CYR)
    return str(gv).lower() in flat


def ocr_quality(gt) -> pd.DataFrame:
    rows = []
    for eng_dir in sorted(p for p in OCR_DIR.iterdir() if p.is_dir()):
        timing_p = eng_dir / "_timing.json"
        timing = json.loads(timing_p.read_text(encoding="utf-8")) if timing_p.exists() else {}
        for doc_id, g in gt.items():
            tp = eng_dir / f"{doc_id}.txt"
            if not tp.exists():
                continue
            text = tp.read_text(encoding="utf-8")
            for f in FIELDS:
                gv = NORM[f](g["fields"][f])
                if gv is None:
                    continue
                rows.append({"ocr": eng_dir.name, "id": doc_id, "field": f,
                             "recoverable": ocr_recoverable(f, gv, text),
                             "ocr_time_s": timing.get(doc_id, np.nan)})
    return pd.DataFrame(rows)


# ============================================================== графики
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8985"
CAT_COLORS = {"correct": "#1baf7a", "wrong_value": "#eb6834", "missed": "#eda100",
              "hallucinated": "#e34948", "invalid_json": "#6250d6", "refused": "#e87ba4", "api_error": GRAY}
CAT_LABELS = {"correct": "Верно", "wrong_value": "Неверное значение", "missed": "Пропуск (null)",
              "hallucinated": "Галлюцинация", "invalid_json": "Невалидный JSON",
              "refused": "Отказ модели (цензор)", "api_error": "Ошибка API"}
LAYOUT_LABELS = {"upd": "УПД (бланк)", "invoice_factura": "Счёт-фактура",
                 "invoice_factura_v1": "СФ: текст", "invoice_factura_v2": "СФ: текст, цветной",
                 "invoice_factura_v3": "СФ: таблица"}


def model_colors(models):
    """Цвет закреплён за моделью (по порядку в config.MODEL_LABELS), а не по рангу."""
    order = [m for m in MODEL_LABELS if not m.startswith("regex")]
    extra = [m for m in models if m not in order and not m.startswith("regex")]
    order += extra
    cmap = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(order)}
    return {m: (GRAY if m.startswith("regex") else cmap[m]) for m in models}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ad",
        "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
        "savefig.bbox": "tight", "legend.frameon": False,
    })
    return plt


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    import matplotlib.pyplot as plt
    plt.close(fig)


def make_figures(summary, field_df, err_df, scored, ocr_df, doc_df, type_df):
    plt = setup_mpl()
    ocrs = sorted(summary.ocr.unique())
    main_ocr = "paddle" if "paddle" in ocrs else ocrs[0]
    s_main = summary[summary.ocr == main_ocr].sort_values("accuracy")
    models = list(s_main.model)
    colors = model_colors(sorted(summary.model.unique()))
    labels = [model_label(m) for m in models]
    # фиксированный порядок (как в config) — для легенд и сгруппированных столбцов
    cfg_order = list(MODEL_LABELS)
    models_fixed = sorted(models, key=lambda m: cfg_order.index(m) if m in cfg_order else len(cfg_order))

    # 1. Общая точность с 95% ДИ
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(models) + 1.2))
    y = np.arange(len(models))
    acc = s_main.accuracy.to_numpy()
    err = np.vstack([acc - s_main.acc_ci_low, s_main.acc_ci_high - acc])
    ax.barh(y, acc, height=0.55, color=[colors[m] for m in models])
    ax.errorbar(acc, y, xerr=err, fmt="none", ecolor="#0b0b0b", elinewidth=1, capsize=3)
    for yi, a, hi in zip(y, acc, s_main.acc_ci_high.fillna(s_main.accuracy)):
        ax.text(hi + 0.015, yi, f"{a:.1%}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.15)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy по всем полям (95% ДИ, бутстрэп)")
    ax.set_title(f"Точность извлечения реквизитов (OCR: {main_ocr})")
    save(fig, "01_overall_accuracy")

    # 2. Точность по полям (сгруппированные столбцы)
    fd = field_df[field_df.ocr == main_ocr]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(models)
    x = np.arange(len(FIELDS))
    for i, m in enumerate(models_fixed):
        vals = [fd[(fd.model == m) & (fd.field == f)].accuracy.mean() for f in FIELDS]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, width=w * 0.9, color=colors[m],
               label=model_label(m), edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [FIELD_LABELS[f] for f in FIELDS], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Точность по полям (OCR: {main_ocr})")
    ax.legend(ncol=min(len(models), 4), loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "02_field_accuracy_bars")

    # 3. Тепловая карта модель × поле (F1)
    for metric, title in (("accuracy", "Accuracy"), ("f1", "F1-score")):
        mat = np.array([[fd[(fd.model == m) & (fd.field == f)][metric].mean() for f in FIELDS] for m in models])
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(models) + 1.6))
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(FIELDS)), [FIELD_LABELS[f] for f in FIELDS], rotation=25, ha="right")
        ax.set_yticks(range(len(models)), labels)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 else "#0b0b0b")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        ax.set_title(f"{title} по полям (OCR: {main_ocr})")
        save(fig, f"03_heatmap_{metric}")

    # 4. Структура ошибок
    # Показываем только ошибки (доля «верно» = 100% − длина столбца), иначе мелкие доли не видны
    for o in ocrs:
        ed = err_df[err_df.ocr == o].set_index("model").reindex(models).fillna(0)
        cats = [c for c in CAT_LABELS if c != "correct" and c in ed.columns and ed[c].sum() > 0]
        if not cats:
            continue
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(models) + 1.6))
        left = np.zeros(len(models))
        for c in cats:
            v = ed[c].to_numpy()
            ax.barh(y, v, left=left, height=0.55, color=CAT_COLORS[c], label=CAT_LABELS[c],
                    edgecolor="white", linewidth=1.5)
            left += v
        for yi, tot in zip(y, left):
            ax.text(tot + left.max() * 0.01, yi, f"{tot:.1%}", va="center", fontsize=9, color="#0b0b0b")
        ax.set_yticks(y, labels)
        ax.set_xlim(0, left.max() * 1.15 or 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Доля полей с ошибкой")
        ax.set_title(f"Типы ошибок (OCR: {o})")
        ax.legend(ncol=len(cats), loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
        save(fig, f"04_error_types_{o}")

    # 5. Задержка ответа
    lat = scored.drop_duplicates(["ocr", "model", "id", "repeat"])
    lat = lat[(lat.ocr == main_ocr)]
    data = [lat[lat.model == m].latency_s.dropna().to_numpy() for m in models]
    if any(len(d) for d in data):
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(models) + 1.2))
        bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                        medianprops={"color": "#0b0b0b", "linewidth": 1.5},
                        flierprops={"markersize": 4, "markeredgecolor": "#52514e"})
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(colors[m])
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(models) + 1), labels)
        ax.set_xlabel("Время ответа LLM на документ, с")
        ax.grid(axis="y", visible=False)
        ax.set_title("Скорость обработки")
        save(fig, "05_latency")

    # 6. Стоимость vs точность
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in s_main.iterrows():
        ax.scatter(r.cost_rub_per_1000_docs, r.accuracy, s=70, color=colors[r.model],
                   edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(model_label(r.model), (r.cost_rub_per_1000_docs, r.accuracy),
                    xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Стоимость обработки 1000 документов, ₽")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    ax.set_title("Стоимость и точность")
    save(fig, "06_cost_vs_accuracy")

    # 7. Сравнение OCR-движков (если их больше одного)
    if len(ocrs) > 1:
        fig, ax = plt.subplots(figsize=(9, 4))
        ms = [m for m in models if (summary.model == m).sum() > 1] or models
        x = np.arange(len(ms))
        w = 0.8 / len(ocrs)
        for i, o in enumerate(ocrs):
            vals = [summary[(summary.model == m) & (summary.ocr == o)].accuracy.mean() for m in ms]
            ax.bar(x + (i - (len(ocrs) - 1) / 2) * w, vals, width=w * 0.9, color=PALETTE[i], label=o,
                   edgecolor="white")
        ax.set_xticks(x, [model_label(m) for m in ms], rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Accuracy")
        ax.set_title("Влияние OCR-движка на точность")
        ax.legend(title="OCR", loc="upper left", bbox_to_anchor=(1.01, 1))
        save(fig, "07_ocr_engine_comparison")

    # 8. «Потолок» OCR: есть ли верное значение в тексте
    if ocr_df is not None and len(ocr_df):
        engs = sorted(ocr_df.ocr.unique())
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(FIELDS))
        w = 0.8 / len(engs)
        for i, e in enumerate(engs):
            vals = [ocr_df[(ocr_df.ocr == e) & (ocr_df.field == f)].recoverable.mean() for f in FIELDS]
            ax.bar(x + (i - (len(engs) - 1) / 2) * w, vals, width=w * 0.9, color=PALETTE[i], label=e,
                   edgecolor="white")
        ax.set_xticks(x, [FIELD_LABELS[f] for f in FIELDS], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Доля документов")
        ax.set_title("Значение поля распознано OCR без ошибок (верхняя граница для LLM)")
        ax.legend(title="OCR", loc="upper left", bbox_to_anchor=(1.01, 1))
        save(fig, "08_ocr_ceiling")

    # 9. Документы × модели
    dd = doc_df[doc_df.ocr == main_ocr].pivot_table(index="id", columns="model", values="field_acc")
    dd = dd.reindex(columns=models)
    dd = dd.loc[dd.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(0.9 * len(models) + 3, 0.16 * len(dd) + 1.5))
    im = ax.imshow(dd.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(models)), labels, rotation=30, ha="right")
    short = lambda i: (i.replace("invoice_factura_doc_", "СФ ").replace("upd_doc_", "УПД ")  # noqa: E731
                       .replace("_aug_1", ""))
    ax.set_yticks(range(len(dd)), [short(i) for i in dd.index], fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Доля верных полей")
    ax.set_title("Сложность документов")
    save(fig, "09_documents_heatmap")

    # 10. Точность по макетам документов
    td = type_df[(type_df.level == "layout") & (type_df.ocr == main_ocr)]
    layouts = sorted(td.group.unique(), key=lambda s: (s != "upd", s))
    if len(layouts) > 1:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(layouts))
        w = 0.8 / len(models_fixed)
        for i, m in enumerate(models_fixed):
            vals = [td[(td.model == m) & (td.group == lo)].accuracy.mean() for lo in layouts]
            ax.bar(x + (i - (len(models_fixed) - 1) / 2) * w, vals, width=w * 0.9, color=colors[m],
                   label=model_label(m), edgecolor="white", linewidth=0.5)
        n_docs = [int(td[td.group == lo].n_docs.max()) for lo in layouts]
        ax.set_xticks(x, [f"{LAYOUT_LABELS.get(lo, lo)}\n(n={n})" for lo, n in zip(layouts, n_docs)])
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Точность по макетам документов (OCR: {main_ocr})")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
        save(fig, "10_accuracy_by_layout")


# ============================================================== основной расчёт
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--ocr", nargs="*", default=None, help="ограничить OCR-движками")
    ap.add_argument("--models", nargs="*", default=None,
                    help="учитывать только эти модели (provider:model); по умолчанию — все из results/raw")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    gt = load_gt()
    runs = load_runs(args.ocr, args.models)
    if not runs:
        raise SystemExit("Нет результатов в results/raw — сначала запустите src/run_extraction.py")
    scored = score_rows(runs, gt)
    meta = pd.DataFrame([{"ocr": r["ocr"], "model": r["model"], "id": r["id"], "repeat": r.get("repeat", 0),
                          "status": r["status"], "had_markdown": r.get("had_markdown", False),
                          "latency_s": r.get("latency_s"), "input_tokens": r.get("input_tokens", 0),
                          "output_tokens": r.get("output_tokens", 0),
                          "route": r.get("extra", {}).get("route"),
                          "cost_usd": r.get("extra", {}).get("cost_usd"),
                          "raw": r.get("raw_response")} for r in runs])
    scored = scored.merge(meta.drop(columns="raw"), on=["ocr", "model", "id", "repeat"], how="left")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(METRICS_DIR / "per_field_predictions.csv", index=False, encoding="utf-8-sig")

    ocr_df = ocr_quality(gt) if OCR_DIR.exists() else pd.DataFrame()
    ocr_time = ocr_df.drop_duplicates(["ocr", "id"]).groupby("ocr").ocr_time_s.mean() if len(ocr_df) else {}

    # --- по полям
    field_rows = []
    for (o, m, f), g in scored.groupby(["ocr", "model", "field"]):
        field_rows.append({"ocr": o, "model": m, "model_label": model_label(m), "field": f,
                           "field_label": FIELD_LABELS[f], "n": len(g), "accuracy": g.correct.mean(), **prf(g)})
    field_df = pd.DataFrame(field_rows)
    field_df.to_csv(METRICS_DIR / "field_metrics.csv", index=False, encoding="utf-8-sig")

    # --- по документам
    doc_df = (scored.groupby(["ocr", "model", "id", "repeat"])
              .agg(field_acc=("correct", "mean"), exact=("correct", "all")).reset_index())
    doc_df.to_csv(METRICS_DIR / "document_metrics.csv", index=False, encoding="utf-8-sig")

    # --- по типу документа и макету
    bt = []
    for level in ("doc_type", "layout"):
        for (o, m, grp), g in scored.groupby(["ocr", "model", level]):
            hall = g[~g.gt_present]
            bt.append({"level": level, "group": grp, "ocr": o, "model": m, "model_label": model_label(m),
                       "n_docs": g.id.nunique(), "accuracy": g.correct.mean(),
                       "doc_exact_match": g.groupby(["id", "repeat"]).correct.all().mean(),
                       "macro_f1": np.mean([prf(gf)["f1"] for _, gf in g.groupby("field")]),
                       "n_empty_fields": int((~g.gt_present).sum()),
                       "hallucination_rate_on_empty": hall.pred_present.mean() if len(hall) else np.nan})
    type_df = pd.DataFrame(bt)
    type_df.to_csv(METRICS_DIR / "by_doc_type.csv", index=False, encoding="utf-8-sig")

    # --- структура ошибок
    err_df = (scored.groupby(["ocr", "model"]).category.value_counts(normalize=True)
              .unstack(fill_value=0).reset_index())
    err_df.to_csv(METRICS_DIR / "error_types.csv", index=False, encoding="utf-8-sig")

    # --- сводка по модели
    summ = []
    for (o, m), g in scored.groupby(["ocr", "model"]):
        req = meta[(meta.ocr == o) & (meta.model == m)]
        dg = doc_df[(doc_df.ocr == o) & (doc_df.model == m)]
        per_doc_acc = dg.groupby("id").field_acc.mean()
        per_doc_exact = dg.groupby("id").exact.mean()
        fm = field_df[(field_df.ocr == o) & (field_df.model == m)]
        price = PRICES_RUB_PER_1K.get(m, {"input": float("nan"), "output": float("nan")})
        ok = req[req.status != "api_error"]
        cost_doc = (ok.input_tokens * price["input"] + ok.output_tokens * price["output"]).mean() / 1000
        cost_total = cost_doc * len(ok)
        usd_total = np.nan
        if m == OPENROUTER_MODEL:
            usd_total = ok.cost_usd.sum(min_count=max(1, len(ok)))
            cost_total = usd_total * EXPERIMENT_USD_RUB
            cost_doc = cost_total / len(ok) if len(ok) else np.nan
        lat = ok.latency_s.dropna()
        lo, hi = bootstrap_ci(per_doc_acc, args.bootstrap, rng)
        elo, ehi = bootstrap_ci(per_doc_exact, args.bootstrap, rng)
        hall = g[~g.gt_present]
        ocr_t = float(ocr_time.get(o, np.nan)) if len(ocr_df) else np.nan
        summ.append({
            "ocr": o, "model": m, "model_label": model_label(m), "n_requests": len(req),
            "accuracy": g.correct.mean(), "acc_ci_low": lo, "acc_ci_high": hi,
            "macro_f1": fm.f1.mean(), **{f"micro_{k}": v for k, v in prf(g).items() if k in ("precision", "recall", "f1")},
            "doc_exact_match": per_doc_exact.mean(), "exact_ci_low": elo, "exact_ci_high": ehi,
            "schema_valid_rate": (req.status == "success").mean(),
            "refusal_rate": req.raw.map(is_refusal).mean() if "raw" in req else np.nan,
            "markdown_wrapped_rate": req.had_markdown.fillna(False).astype(bool).mean(),
            "api_error_rate": (req.status == "api_error").mean(),
            "hallucination_rate_on_empty": (hall.pred_present.mean() if len(hall) else np.nan),
            "latency_mean_s": lat.mean(), "latency_median_s": lat.median(),
            "latency_p95_s": lat.quantile(0.95) if len(lat) else np.nan,
            "ocr_time_mean_s": ocr_t, "pipeline_time_mean_s": (lat.mean() + ocr_t) if not np.isnan(ocr_t) else np.nan,
            "input_tokens_mean": ok.input_tokens.mean(), "output_tokens_mean": ok.output_tokens.mean(),
            "cost_rub_per_doc": cost_doc, "cost_rub_per_1000_docs": cost_doc * 1000,
            "input_tokens_total": int(ok.input_tokens.sum()), "output_tokens_total": int(ok.output_tokens.sum()),
            "tokens_total": int(ok.input_tokens.sum() + ok.output_tokens.sum()),
            "cost_rub_total": cost_total, "cost_usd_total": usd_total,
            "free_route_responses": int(ok.route.str.endswith(":free", na=False).sum()) if m == OPENROUTER_MODEL else 0,
        })
    summary = pd.DataFrame(summ)
    # JSON валиден, если ответ распарсился (parsed не None)
    parsed_ok = scored.drop_duplicates(["ocr", "model", "id", "repeat"])
    jv = (parsed_ok.assign(v=~parsed_ok.category.isin(["invalid_json", "api_error"]))
          .groupby(["ocr", "model"]).v.mean().rename("json_valid_rate").reset_index())
    summary = summary.merge(jv, on=["ocr", "model"])
    summary = summary.sort_values(["ocr", "accuracy"], ascending=[True, False])
    summary.to_csv(METRICS_DIR / "summary.csv", index=False, encoding="utf-8-sig")

    # --- стабильность (если были повторы)
    stab = []
    for (o, m), g in scored.groupby(["ocr", "model"]):
        if g.repeat.nunique() < 2 or m.startswith("regex"):  # regex детерминирован
            continue
        # repr: None -> 'None' (иначе pandas считает None пропуском и «все null» выглядят как расхождение)
        same = g.groupby(["id", "field"]).pred.agg(lambda s: len({repr(v) for v in s}) == 1)
        acc_by_rep = g.groupby("repeat").correct.mean()
        stab.append({"ocr": o, "model": m, "model_label": model_label(m), "repeats": g.repeat.nunique(),
                     "field_agreement": same.mean(),
                     "doc_agreement": same.groupby(level="id").all().mean(),
                     "n_unstable_fields": int((~same).sum()),
                     "accuracy_min": acc_by_rep.min(), "accuracy_max": acc_by_rep.max(),
                     "accuracy_std": acc_by_rep.std(ddof=0)})
    stab_df = pd.DataFrame(stab)
    if stab:
        stab_df.to_csv(METRICS_DIR / "stability.csv", index=False, encoding="utf-8-sig")

    # --- попарный тест Макнемара
    mc = []
    for o, g in scored[scored.repeat == 0].groupby("ocr"):
        piv = g.pivot_table(index=["id", "field"], columns="model", values="correct", aggfunc="first")
        ms = list(piv.columns)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = piv[ms[i]], piv[ms[j]]
                mask = a.notna() & b.notna()
                a, b = a[mask].astype(bool), b[mask].astype(bool)
                n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
                mc.append({"ocr": o, "model_a": model_label(ms[i]), "model_b": model_label(ms[j]),
                           "acc_a": a.mean(), "acc_b": b.mean(), "only_a_correct": n10, "only_b_correct": n01,
                           "p_value": mcnemar_exact(n10, n01)})
    mc_df = pd.DataFrame(mc)
    mc_df.to_csv(METRICS_DIR / "mcnemar_pairwise.csv", index=False, encoding="utf-8-sig")

    # --- качество OCR
    if len(ocr_df):
        ocr_sum = ocr_df.groupby(["ocr", "field"]).recoverable.mean().unstack()
        ocr_sum["mean"] = ocr_sum.mean(axis=1)
        ocr_sum["ocr_time_mean_s"] = ocr_df.drop_duplicates(["ocr", "id"]).groupby("ocr").ocr_time_s.mean()
        ocr_sum.to_csv(METRICS_DIR / "ocr_ceiling.csv", encoding="utf-8-sig")

    if not args.no_figures:
        make_figures(summary, field_df, err_df, scored, ocr_df, doc_df, type_df)

    write_report(summary, field_df, mc_df, ocr_df, len(gt), stab_df, type_df)
    print(summary[["ocr", "model_label", "accuracy", "macro_f1", "doc_exact_match", "json_valid_rate",
                   "latency_mean_s", "cost_rub_per_1000_docs"]].to_string(index=False))
    print(f"\nТаблицы: {METRICS_DIR}\nГрафики: {FIG_DIR}\nОтчёт:   {RESULTS_DIR / 'report.md'}")


def _fmt(v, pct=False, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.1%}" if pct else f"{v:.{nd}f}"


def write_report(summary, field_df, mc_df, ocr_df, n_docs, stab_df=None, type_df=None):
    L = [f"# Результаты сравнения LLM ({datetime.now():%d.%m.%Y %H:%M})", "",
         f"Документов в эталоне: {n_docs}. Полей на документ: {len(FIELDS)}.", "",
         "## Сводная таблица", "",
         "| OCR | Модель | Accuracy [95% ДИ] | Macro-F1 | Doc exact | Валидный JSON | Отказы цензора | Галлюц. на пустых | "
         "Время LLM, с (сред/p95) | Токены вход/выход | ₽ / 1000 док. |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        L.append(f"| {r.ocr} | {r.model_label} | {_fmt(r.accuracy, True)} [{_fmt(r.acc_ci_low, True)}–"
                 f"{_fmt(r.acc_ci_high, True)}] | {_fmt(r.macro_f1)} | {_fmt(r.doc_exact_match, True)} | "
                 f"{_fmt(r.json_valid_rate, True)} | {_fmt(r.refusal_rate, True)} | {_fmt(r.hallucination_rate_on_empty, True)} | "
                 f"{_fmt(r.latency_mean_s)} / {_fmt(r.latency_p95_s)} | {_fmt(r.input_tokens_mean, nd=0)} / "
                 f"{_fmt(r.output_tokens_mean, nd=0)} | {_fmt(r.cost_rub_per_1000_docs)} |")
    llm = summary[summary.tokens_total > 0]
    if len(llm):
        L += ["", "## Расход токенов за весь прогон", "",
              "| OCR | Модель | Запросов | Токены вход | Токены выход | Всего токенов | Стоимость прогона, ₽ |",
              "|---|---|---|---|---|---|---|"]
        for _, r in llm.iterrows():
            L.append(f"| {r.ocr} | {r.model_label} | {r.n_requests} | {r.input_tokens_total:,} | "
                     f"{r.output_tokens_total:,} | {r.tokens_total:,} | {_fmt(r.cost_rub_total)} |".replace(",", " "))
        by_model = llm.groupby("model_label")[["tokens_total", "cost_rub_total"]].sum()
        th = lambda n: f"{int(n):,}".replace(",", " ")  # noqa: E731
        L += ["", "Итого по моделям (все OCR): " + "; ".join(
            f"{m} — {th(r.tokens_total)} ток., {r.cost_rub_total:.2f} ₽" for m, r in by_model.iterrows()) +
            f". **Всего: {th(llm.tokens_total.sum())} токенов, {llm.cost_rub_total.sum():.2f} ₽**"]
    nemotron = summary[summary.model == OPENROUTER_MODEL]
    if len(nemotron):
        L += ["", "## Стоимость Nemotron по данным OpenRouter", "",
              "Цена из usage.cost, пересчёт по курсу ЦБ на 03.12.2026 (83,0426 ₽/USD). "
              "Время и качество усреднены по обоим маршрутам.", "",
              "| OCR | Бесплатных ответов | Всего USD |", "|---|---:|---:|"]
        for r in nemotron.itertuples():
            L.append(f"| {r.ocr} | {r.free_route_responses} | {r.cost_usd_total:.6f} |")
    for o in sorted(field_df.ocr.unique()):
        fd = field_df[field_df.ocr == o]
        ms = list(summary[summary.ocr == o].model)
        L += ["", f"## Accuracy / F1 по полям (OCR: {o})", "",
              "| Поле | " + " | ".join(model_label(m) for m in ms) + " |",
              "|---|" + "---|" * len(ms)]
        for f in FIELDS:
            cells = []
            for m in ms:
                r = fd[(fd.model == m) & (fd.field == f)]
                cells.append(f"{r.accuracy.mean():.2f} / {r.f1.mean():.2f}" if len(r) else "—")
            L.append(f"| {FIELD_LABELS[f]} | " + " | ".join(cells) + " |")
    if type_df is not None and type_df.group.nunique() > 1:
        L += ["", "## Результаты по типу документа и макету", "",
              "| OCR | Модель | Группа | Документов | Accuracy | Doc exact | Macro-F1 | Галлюц. на пустых (n — пустых полей с учётом повторов) |",
              "|---|---|---|---|---|---|---|---|"]
        # сначала типы документов, затем макеты; «upd» и уровень doc_type идут первыми
        td = type_df.assign(_lvl=(type_df.level != "doc_type"), _g=type_df.group.str.replace("upd", "0"))
        for _, r in td.sort_values(["ocr", "model_label", "_lvl", "_g"]).iterrows():
            if r.level == "layout" and r.group == "upd":
                continue  # совпадает со строкой типа «УПД»
            hal = f"{_fmt(r.hallucination_rate_on_empty, True)} ({r.n_empty_fields})" if r.n_empty_fields else "—"
            L.append(f"| {r.ocr} | {r.model_label} | {LAYOUT_LABELS.get(r.group, r.group)} | {r.n_docs} | "
                     f"{_fmt(r.accuracy, True)} | {_fmt(r.doc_exact_match, True)} | {_fmt(r.macro_f1)} | {hal} |")
    if stab_df is not None and len(stab_df):
        L += ["", "## Стабильность ответов при повторных запросах", "",
              "| OCR | Модель | Повторов | Совпадение полей | Документы целиком совпали | Нестабильных полей | "
              "Accuracy мин–макс по повторам |", "|---|---|---|---|---|---|---|"]
        for _, r in stab_df.iterrows():
            L.append(f"| {r.ocr} | {r.model_label} | {r.repeats} | {_fmt(r.field_agreement, True)} | "
                     f"{_fmt(r.doc_agreement, True)} | {r.n_unstable_fields} | "
                     f"{_fmt(r.accuracy_min, True)}–{_fmt(r.accuracy_max, True)} |")
    if len(mc_df):
        L += ["", "## Попарный тест Макнемара (пары документ×поле)", "",
              "| OCR | Модель A | Модель B | Acc A | Acc B | Только A верно | Только B верно | p-value |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in mc_df.iterrows():
            L.append(f"| {r.ocr} | {r.model_a} | {r.model_b} | {_fmt(r.acc_a, True)} | {_fmt(r.acc_b, True)} | "
                     f"{r.only_a_correct} | {r.only_b_correct} | {r.p_value:.4f} |")
    if len(ocr_df):
        L += ["", "## Качество OCR: доля полей, распознанных без ошибок", "",
              "| OCR | " + " | ".join(FIELD_LABELS[f] for f in FIELDS) + " | Среднее | Время, с |",
              "|---|" + "---|" * (len(FIELDS) + 2)]
        for e, g in ocr_df.groupby("ocr"):
            vals = [g[g.field == f].recoverable.mean() for f in FIELDS]
            L.append(f"| {e} | " + " | ".join(_fmt(v, True) for v in vals) +
                     f" | {_fmt(np.nanmean(vals), True)} | {_fmt(g.drop_duplicates('id').ocr_time_s.mean())} |")
    L += ["", "## Графики", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted(FIG_DIR.glob("*.png"))]
    (RESULTS_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
