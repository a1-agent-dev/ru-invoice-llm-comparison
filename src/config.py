"""Общие настройки эксперимента: пути, модели, тарифы.

Чтобы добавить или убрать модель — правьте только этот файл (см. README,
раздел «Добавить или убрать модель»): DEFAULT_MODELS, MODEL_LABELS, PRICES_RUB_PER_1K.

Источники тарифов:
  GigaChat:  https://developers.sber.ru/docs/ru/gigachat/tariffs
  YandexGPT: https://yandex.cloud/ru/docs/foundation-models/pricing
Цены можно переопределить без правки кода в файле prices.json в корне проекта
(формат тот же, что у PRICES_RUB_PER_1K ниже).
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "raw_img"
GT_PATH = DATA_DIR / "ground_truth.jsonl"
OCR_DIR = ROOT / "ocr_output"          # ocr_output/<engine>/<doc_id>.txt
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"          # results/raw/<ocr>/<model>.jsonl
METRICS_DIR = RESULTS_DIR / "metrics"
FIG_DIR = RESULTS_DIR / "figures"

try:  # .env с токенами (необязательно)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# Модели, которые запускаются по умолчанию, в формате provider:model.
# provider — gigachat | yandex | regex (см. make_client в llm_clients.py).
# Имена моделей:
#   GigaChat: GigaChat-2 (Lite; синоним GigaChat), GigaChat-2-Pro, GigaChat-2-Max
#   Yandex:   yandexgpt-lite/latest, yandexgpt/latest (Pro 5), yandexgpt/rc (Pro 5.1)
OPENROUTER_MODEL = "openrouter:nvidia/nemotron-3.5-lightning"
# https://www.cbr.ru/scripts/XML_daily.asp?date_req=03/12/2026
EXPERIMENT_USD_RUB = 83.0426
DEFAULT_MODELS = [
    OPENROUTER_MODEL,
    "gigachat:GigaChat-2",
    "gigachat:GigaChat-2-Pro",
    "gigachat:GigaChat-2-Max",
    "regex:baseline",
    # YandexGPT — раскомментируйте, когда в .env будут YANDEX_API_KEY и YANDEX_FOLDER_ID
    # "yandex:yandexgpt-lite/latest",
    # "yandex:yandexgpt/rc",
]

# Человекочитаемые подписи для графиков
MODEL_LABELS = {
    OPENROUTER_MODEL: "Nemotron 3.5 Lightning",
    "gigachat:GigaChat-2": "GigaChat-2 Lite",
    "gigachat:GigaChat-2-Pro": "GigaChat-2 Pro",
    "gigachat:GigaChat-2-Max": "GigaChat-2 Max",
    "yandex:yandexgpt-lite/latest": "YandexGPT Lite",
    "yandex:yandexgpt/rc": "YandexGPT Pro 5.1",
    "yandex:yandexgpt/latest": "YandexGPT Pro 5",
    "regex:baseline": "Regex (без LLM)",
}

# Руб. за 1000 токенов (вход, выход), с НДС.
# GigaChat — проверено по пакетам Сбера (ноябрь 2026), вход и выход по одной цене:
#   Lite 20 млн ток. = 1 300 ₽ -> 0.065;  Pro 3 млн = 1 500 ₽ -> 0.5;  Max 3 млн = 1 950 ₽ -> 0.65
# YandexGPT — ОРИЕНТИРОВОЧНО, не проверено: сверьте с прайсом Yandex Cloud перед запуском.
PRICES_RUB_PER_1K = {
    OPENROUTER_MODEL + ":free": {"input": 0.0, "output": 0.0},
    "gigachat:GigaChat-2": {"input": 0.065, "output": 0.065},
    "gigachat:GigaChat-2-Pro": {"input": 0.5, "output": 0.5},
    "gigachat:GigaChat-2-Max": {"input": 0.65, "output": 0.65},
    "yandex:yandexgpt-lite/latest": {"input": 0.2, "output": 0.2},
    "yandex:yandexgpt/latest": {"input": 1.2, "output": 1.2},
    "yandex:yandexgpt/rc": {"input": 0.8, "output": 0.8},
    "regex:baseline": {"input": 0.0, "output": 0.0},
}
_prices_file = ROOT / "prices.json"
if _prices_file.exists():
    PRICES_RUB_PER_1K.update(json.loads(_prices_file.read_text(encoding="utf-8")))

# Параметры запроса (из документа «Промты и схема запросов»)
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "500"))

FIELDS = [
    "seller_inn", "seller_kpp", "buyer_inn", "buyer_kpp",
    "invoice_number", "invoice_date", "total_sum", "vat_sum",
]
FIELD_LABELS = {
    "seller_inn": "ИНН продавца",
    "seller_kpp": "КПП продавца",
    "buyer_inn": "ИНН покупателя",
    "buyer_kpp": "КПП покупателя",
    "invoice_number": "Номер СФ",
    "invoice_date": "Дата СФ",
    "total_sum": "Сумма с НДС",
    "vat_sum": "Сумма НДС",
}


def model_label(model_key: str) -> str:
    return MODEL_LABELS.get(model_key, model_key)


def model_slug(model_key: str) -> str:
    """Имя файла для модели: gigachat:GigaChat-2 -> gigachat__GigaChat-2"""
    return model_key.replace(":", "__").replace("/", "_")
