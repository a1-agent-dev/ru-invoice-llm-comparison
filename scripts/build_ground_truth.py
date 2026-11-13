"""Собирает проверенный эталон data/ground_truth.jsonl под плоскую схему из
«Промты и схема запросов» (8 полей).

Источник: data/dataset.jsonl (старая вложенная разметка) + ручная сверка
каждого изображения data/raw_img/*.jpg (ноябрь 2026).

Что исправлено относительно старой разметки (подробно — data/GROUND_TRUTH_AUDIT.md):
  * добавлена дата счёта-фактуры (её не было ни в одном документе);
  * добавлен КПП покупателя (его не было);
  * total_sum = «Всего к оплате, стоимость с налогом» (графа 11), а не сумма без НДС;
  * в 5 документах со «Статус 2» (передаточный документ) номер и дата
    в бланке не заполнены («№ -- от --») — эталон null. В старой разметке
    у 4 из них стоял номер, которого на документе нет.

Плюс документы из датасета Hugging Face (data/hf_labels.jsonl, создаётся
scripts/import_hf_dataset.py): 6 УПД и 50 счетов-фактур другого макета.

Запуск:  python scripts/build_ground_truth.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "dataset.jsonl"
HF = ROOT / "data" / "hf_labels.jsonl"
DST = ROOT / "data" / "ground_truth.jsonl"
FIELDS = ["seller_inn", "seller_kpp", "buyer_inn", "buyer_kpp",
          "invoice_number", "invoice_date", "total_sum", "vat_sum"]

# Поля, которых нет в разметке датасета, — взяты с изображения вручную
HF_FIXES = {
    "upd_doc_1_aug_1": {"vat_sum": 72000.0},
}

# Сверено вручную по изображениям: (статус УПД, дата или None)
VERIFIED = {
    "upd_doc_2_aug_1": (1, "18.05.2026"),
    "upd_doc_3_aug_1": (1, "01.11.2026"),
    "upd_doc_4_aug_1": (1, "14.12.2026"),
    "upd_doc_5_aug_1": (1, "25.12.2026"),
    "upd_doc_6_aug_1": (1, "16.12.2026"),
    "upd_doc_7_aug_1": (1, "21.10.2026"),
    "upd_doc_8_aug_1": (1, "09.12.2026"),
    "upd_doc_9_aug_1": (2, None),
    "upd_doc_11_aug_1": (1, "12.12.2026"),
    "upd_doc_12_aug_1": (1, "20.08.2026"),
    "upd_doc_13_aug_1": (1, "19.10.2026"),
    "upd_doc_14_aug_1": (1, "01.02.2026"),
    "upd_doc_15_aug_1": (1, "21.11.2026"),
    "upd_doc_16_aug_1": (2, None),
    "upd_doc_17_aug_1": (1, "23.11.2026"),
    "upd_doc_19_aug_1": (1, "08.07.2026"),
    "upd_doc_20_aug_1": (1, "19.10.2026"),
    "upd_doc_21_aug_1": (1, "17.02.2026"),
    "upd_doc_22_aug_1": (2, None),
    "upd_doc_23_aug_1": (1, "13.11.2026"),
    "upd_doc_24_aug_1": (2, None),
    "upd_doc_26_aug_1": (2, None),
    "upd_doc_27_aug_1": (1, "01.12.2026"),
    "upd_doc_29_aug_1": (1, "26.08.2026"),
    "upd_doc_30_aug_1": (1, "05.10.2026"),
    "upd_doc_31_aug_1": (1, "23.04.2026"),
    "upd_doc_32_aug_1": (1, "05.12.2026"),
    "upd_doc_33_aug_1": (1, "02.06.2026"),
    "upd_doc_34_aug_1": (1, "08.09.2026"),
    "upd_doc_36_aug_1": (1, "23.06.2026"),
    "upd_doc_37_aug_1": (1, "04.11.2026"),
    "upd_doc_38_aug_1": (1, "04.10.2026"),
    "upd_doc_39_aug_1": (1, "22.10.2026"),
    "upd_doc_40_aug_1": (1, "07.10.2026"),
}


def main() -> None:
    out = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        doc_id = Path(rec["text_path"]).stem
        g = rec["ground_truth"]
        status, date = VERIFIED[doc_id]
        items = g["terms"]["items"]
        net = sum(i["total_amount"] for i in items)  # в старой разметке — без НДС
        vat = sum(i.get("vat_amount", 0) for i in items)
        seller, buyer = g["parties"]["seller"], g["parties"]["buyer"]
        # На всех 34 бланках КПП = первые 4 цифры ИНН + "01001" (проверено по фото)
        buyer_kpp = buyer["inn"][:4] + "01001"
        out.append({
            "id": doc_id,
            "doc_type": "upd",
            "layout": "upd",
            "source": "dataset.jsonl + ручная сверка",
            "upd_status": status,
            "vat_rates": sorted({i.get("vat_rate", "") for i in items}),
            "n_items": len(items),
            "fields": {
                "seller_inn": seller["inn"],
                "seller_kpp": seller["kpp"],
                "buyer_inn": buyer["inn"],
                "buyer_kpp": buyer_kpp,
                "invoice_number": g["document_info"]["number"] or None if status == 1 else None,
                "invoice_date": date,
                "total_sum": float(net + vat),
                "vat_sum": float(vat),
            },
        })
    known = {r["id"] for r in out}

    # --- документы, добавленные из датасета Hugging Face (scripts/import_hf_dataset.py)
    if HF.exists():
        for line in HF.read_text(encoding="utf-8").splitlines():
            h = json.loads(line)
            if h["id"] in known:
                continue
            f = dict(h["fields"])
            notes = []
            for field, value in HF_FIXES.get(h["id"], {}).items():
                f[field] = value
                notes.append(f"{field}: сверено по фото")
            # Покупатель-ИП (ИНН из 12 цифр): КПП у ИП не бывает и на бланке его нет -> эталон null.
            # Это проверка модели на выдумывание значения (см. аудит).
            nullable = {"buyer_kpp"} if len(f.get("buyer_inn") or "") == 12 else set()
            if "buyer_kpp" in nullable:
                notes.append("покупатель — ИП, КПП нет")
            missing = [k for k in FIELDS if f.get(k) is None and k not in nullable]
            if missing:
                raise SystemExit(f"{h['id']}: не заполнены {missing} — проверьте по фото и добавьте в HF_FIXES")
            out.append({
                "id": h["id"],
                "doc_type": h["doc_type"],
                "layout": h["doc_type"] if h["doc_type"] == "upd" else f"{h['doc_type']}_v{h['template_variant']}",
                "source": "HF doc2json-vlm-full" + (" (" + "; ".join(notes) + ")" if notes else ""),
                "upd_status": h["upd_status"],
                "fields": {k: f[k] for k in FIELDS},
            })

    out.sort(key=lambda r: (r["doc_type"] != "upd", r["doc_type"], int(r["id"].split("_doc_")[1].split("_")[0])))
    DST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"{len(out)} документов -> {DST}")


if __name__ == "__main__":
    main()
