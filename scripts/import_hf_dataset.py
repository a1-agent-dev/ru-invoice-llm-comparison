"""Импорт документов из датасета Hugging Face p4ulbr4dl3y/doc2json-vlm-full.

Источник наших изображений — этот датасет (синтетика, 700 исходных документов,
по 4 варианта отрисовки `aug_1..aug_4`). В каждой строке датасета размечен лишь
случайный поднабор полей (на русском или английском), поэтому разметка документа
собирается как объединение всех его строк; расхождения между строками выводятся
как конфликты.

Что делает скрипт:
  * сохраняет изображение варианта aug_1 в data/raw_img/<source_id>_aug_1.jpg
    (в эксперимент берётся один вариант на документ — остальные не являются
    независимыми документами);
  * пишет разметку в data/hf_labels.jsonl (8 полей схемы + тип, макет, статус);
  * для уже имеющихся документов (старые 34 УПД) только сверяет разметку.

Скачать датасет (~410 МБ):
  https://huggingface.co/datasets/p4ulbr4dl3y/doc2json-vlm-full/tree/main/data

Запуск:
  python scripts/import_hf_dataset.py --parquet-dir <папка с train/validation parquet>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "raw_img"
OUT = ROOT / "data" / "hf_labels.jsonl"
DOC_TYPES = ("upd", "invoice_factura")

# путь в разметке датасета -> поле нашей схемы (для обоих языков ключей)
MAP = {
    "upd": {
        "seller_inn": ["parties.seller.inn", "стороны.продавец.инн"],
        "seller_kpp": ["parties.seller.kpp", "стороны.продавец.кпп"],
        "buyer_inn": ["parties.buyer.inn", "стороны.покупатель.инн"],
        "buyer_kpp": ["parties.buyer.kpp", "стороны.покупатель.кпп"],
        "invoice_number": ["document_info.number", "информация_о_документе.номер"],
        "invoice_date": ["document_info.date", "информация_о_документе.дата"],
        "total_sum": ["terms.total_amount_with_vat", "условия.всего_с_nds"],
        "vat_sum": ["terms.total_vat_amount", "условия.всего_nds"],
        "_status": ["document_info.status", "информация_о_документе.статус"],
        "_net_sum": ["terms.total_amount_without_vat", "условия.всего_без_nds"],
    },
    "invoice_factura": {
        "seller_inn": ["parties.seller.inn", "стороны.продавец.инн"],
        "seller_kpp": ["parties.seller.kpp", "стороны.продавец.кпп"],
        "buyer_inn": ["parties.buyer.inn", "стороны.покупатель.инн"],
        "buyer_kpp": ["parties.buyer.kpp", "стороны.покупатель.кпп"],
        "invoice_number": ["document_info.number", "информация_о_документе.номер"],
        "invoice_date": ["document_info.date", "информация_о_документе.дата"],
        "total_sum": ["terms.total_amount", "условия.сумма"],
        "vat_sum": ["terms.vat_amount", "условия.сумма_nds"],
    },
}
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
          "сентября", "октября", "ноября", "декабря"]


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}.{k}" if p else k)
    elif not isinstance(o, list):
        yield p, o


def norm_date(s):
    if s is None:
        return None
    s = str(s).strip()
    m = re.fullmatch(r"(\d{2})\.(\d{2})\.(\d{4})", s)
    if m:
        return s
    m = re.match(r"(\d{1,2})\s+([а-я]+)\s+(\d{4})", s.lower())
    if m and m.group(2) in MONTHS:
        return f"{int(m.group(1)):02d}.{MONTHS.index(m.group(2)) + 1:02d}.{m.group(3)}"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", required=True)
    args = ap.parse_args()

    docs: dict[str, dict] = {}
    for split in ("train", "validation"):
        tbl = pq.read_table(Path(args.parquet_dir) / f"{split}.parquet")
        for r in tbl.to_pylist():
            md = r["metadata"]
            if md["document_type"] not in DOC_TYPES:
                continue
            d = docs.setdefault(md["source_document_id"], {
                "type": md["document_type"], "variant": md["template_variant"], "split": split,
                "values": {}, "image": None})
            if md["augmentation_index"] == 1:
                d["image"] = r["image"]["bytes"]
            mapping = MAP[md["document_type"]]
            found = dict(flat(json.loads(r["conversations"][1]["value"])))
            for field, paths in mapping.items():
                for p in paths:
                    if p in found:
                        d["values"].setdefault(field, []).append(found[p])

    existing = {p.stem for p in IMG_DIR.glob("*.jpg")}
    out, n_new, conflicts, missing_total = [], 0, [], {}
    for sid, d in sorted(docs.items(), key=lambda kv: (kv[1]["type"], int(kv[0].rsplit("_", 1)[1]))):
        doc_id = f"{sid}_aug_1"
        fields, missing = {}, []
        for field in MAP[d["type"]]:
            vals = d["values"].get(field, [])
            if field == "invoice_date":
                vals = [norm_date(v) for v in vals]
            uniq = {json.dumps(v, ensure_ascii=False) for v in vals}
            if len(uniq) > 1:
                conflicts.append((doc_id, field, sorted(uniq)))
            fields[field] = vals[0] if vals else None
            if not vals and not field.startswith("_"):
                missing.append(field)
        status = int(fields.pop("_status")) if fields.get("_status") is not None else None
        net = fields.pop("_net_sum", None)
        # total_sum не размечен, но есть сумма без НДС и НДС -> итог = их сумма (проверяется по фото)
        if fields.get("total_sum") is None and net is not None and fields.get("vat_sum") is not None:
            fields["total_sum"] = net + fields["vat_sum"]
            missing.remove("total_sum")
        for f in ("total_sum", "vat_sum"):
            if fields.get(f) is not None:
                fields[f] = float(fields[f])
        for f in missing:
            missing_total[f] = missing_total.get(f, 0) + 1
        is_new = doc_id not in existing
        if is_new:
            img = cv2.imdecode(np.frombuffer(d["image"], np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(IMG_DIR / f"{doc_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_new += 1
        out.append({"id": doc_id, "doc_type": d["type"], "template_variant": d["variant"], "hf_split": d["split"],
                    "upd_status": status, "new": is_new, "fields": fields, "missing": missing})

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"Документов: {len(out)}, новых изображений: {n_new} -> {IMG_DIR}")
    print(f"Разметка: {OUT}")
    print(f"Незаполненные поля (документов): {missing_total or 'нет'}")
    print(f"Конфликтов между строками датасета: {len(conflicts)}")
    for c in conflicts:
        print("   ", c)


if __name__ == "__main__":
    main()
