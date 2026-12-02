"""Прогон извлечения реквизитов: OCR-текст -> LLM -> JSON.

Сырые ответы сохраняются в results/raw/<ocr>/<model>.jsonl (по строке на
документ и повтор). Прогон можно прерывать — уже готовые документы пропускаются.

Примеры:
  python src/run_extraction.py                                   # все модели по умолчанию, OCR=paddle
  python src/run_extraction.py --ocr tesseract paddle            # оба OCR
  python src/run_extraction.py --models gigachat:GigaChat-2-Pro yandex:yandexgpt/rc
  python src/run_extraction.py --models regex:baseline           # бейзлайн без LLM (без токенов)
  python src/run_extraction.py --repeats 3                       # 3 повтора — для оценки стабильности
  python src/run_extraction.py --limit 2                         # пробный запуск на 2 документах
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

from config import DEFAULT_MODELS, GT_PATH, OCR_DIR, OPENROUTER_MODEL, RAW_DIR, model_slug
from llm_clients import LLMError, make_client
from prompts import parse_llm_response


def load_ids() -> list[str]:
    return [json.loads(l)["id"] for l in GT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def done_keys(path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("status") != "api_error":  # упавшие запросы перезапускаем
            keys.add((r["id"], r.get("repeat", 0)))
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="provider:model")
    ap.add_argument("--ocr", nargs="+", default=["paddle"], help="папки в ocr_output/")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=0.0, help="пауза между запросами, с")
    args = ap.parse_args()

    ids = load_ids()[: args.limit]
    for ocr in args.ocr:
        ocr_dir = OCR_DIR / ocr
        if not ocr_dir.exists():
            print(f"!! нет {ocr_dir} — сначала запустите src/ocr.py --engine {ocr}")
            continue
        for model_key in args.models:
            try:
                client = make_client(model_key)
            except (LLMError, ValueError) as e:
                print(f"!! {model_key}: пропуск — {e}")
                continue
            out_path = RAW_DIR / ocr / f"{model_slug(model_key)}.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            done = done_keys(out_path)
            if model_key == OPENROUTER_MODEL:
                done.update(done_keys(out_path.with_name(model_slug(model_key + ":free") + ".jsonl")))
            n_err = n_skipped = 0
            print(f"== OCR={ocr}  model={model_key}")
            with out_path.open("a", encoding="utf-8") as f:
                for rep in range(args.repeats):
                    for doc_id in ids:
                        if (doc_id, rep) in done:
                            continue
                        txt_path = ocr_dir / f"{doc_id}.txt"
                        if not txt_path.exists():  # OCR ещё не готов — обработается при следующем запуске
                            n_skipped += 1
                            continue
                        ocr_text = txt_path.read_text(encoding="utf-8")
                        rec = {"id": doc_id, "model": model_key, "ocr": ocr, "repeat": rep,
                               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                        try:
                            res = client.complete(ocr_text)
                        except LLMError as e:
                            n_err += 1
                            rec.update(status="api_error", error=str(e))
                            print(f"   {doc_id}: API ERROR {str(e)[:150]}")
                        else:
                            parsed = parse_llm_response(res.text)
                            rec.update(
                                status=parsed["status"], error=parsed["message"],
                                had_markdown=parsed["had_markdown"], raw_response=res.text,
                                parsed=parsed["data"], input_tokens=res.input_tokens,
                                output_tokens=res.output_tokens, latency_s=round(res.latency_s, 4),
                                model_version=res.model_version, extra=res.extra,
                            )
                            print(f"   {doc_id} r{rep}: {parsed['status']:7s} {res.latency_s:5.2f}s "
                                  f"tok={res.input_tokens}+{res.output_tokens}")
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        if model_key.startswith("openrouter:") and rec["status"] == "api_error" and any(
                            code in rec["error"] for code in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")
                        ):
                            raise SystemExit("OpenRouter отклонил запрос. Прогон остановлен.")
                        if model_key.startswith("openrouter:") and rec["status"] == "api_error" and "HTTP 429" in rec["error"]:
                            raise SystemExit("OpenRouter ограничил запросы. Готовые ответы сохранены.")
                        if args.sleep:
                            time.sleep(args.sleep)
            if n_err:
                print(f"   ({n_err} ошибок API — перезапустите команду, они будут повторены)")
            if n_skipped:
                print(f"   ({n_skipped} запросов пропущено: нет текста OCR — запустите команду после OCR)")
    print("Готово. Дальше: python src/evaluate.py")


if __name__ == "__main__":
    main()
