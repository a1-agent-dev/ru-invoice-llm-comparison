"""Промпты и JSON Schema — дословно по документу «Промты и схема запросов»."""
import json
import re

SYSTEM_PROMPT = """Ты — высококвалифицированный ИИ-ассистент по бухгалтерскому учету. Твоя специализация — извлечение структурированных реквизитов из текстов первичной финансовой документации (счетов-фактур).

КРИТИЧЕСКИ ВАЖНЫЕ ПРАВИЛА:
1. На вход ты получаешь сырой текст, распознанный с помощью OCR. В тексте могут быть лишние пробелы, переносы строк, склеенные слова и ошибки распознавания. Игнорируй мусор.
2. Извлекай только те данные, которые явно присутствуют в тексте. Если значение поля не найдено, нечитаемо или вызывает сомнения — верни null. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО выдумывать или достраивать данные (например, угадывать цифры ИНН).
3. Форматирование полей:
   - ИНН: только цифры (10 или 12 знаков).
   - КПП: только цифры (9 знаков).
   - Дата: строго формат DD.MM.YYYY.
   - Суммы (total_sum, vat_sum): только числа (float). Убирай пробелы, знаки валют ("руб.", "коп.") и заменяй запятую на точку.
4. Твой ответ должен быть СТРОГО валидным JSON-объектом. Не добавляй markdown-разметку (```json), не пиши вступительных слов, комментариев или пояснений. Только чистый JSON."""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "seller_inn": {"type": ["string", "null"], "description": "ИНН продавца (10 или 12 цифр). Только цифры."},
        "seller_kpp": {"type": ["string", "null"], "description": "КПП продавца (9 цифр). Только цифры."},
        "buyer_inn": {"type": ["string", "null"], "description": "ИНН покупателя (10 или 12 цифр). Только цифры."},
        "buyer_kpp": {"type": ["string", "null"], "description": "КПП покупателя (9 цифр). Только цифры."},
        "invoice_number": {"type": ["string", "null"], "description": "Номер счета-фактуры (может содержать буквы и знаки)."},
        "invoice_date": {"type": ["string", "null"], "description": "Дата счета-фактуры в формате DD.MM.YYYY."},
        "total_sum": {"type": ["number", "null"], "description": "Итоговая сумма к оплате (включая НДС). Только число, без пробелов и валюты."},
        "vat_sum": {"type": ["number", "null"], "description": "Сумма НДС. Если НДС нет или не указан, верни 0.0."},
    },
    "required": ["seller_inn", "buyer_inn", "invoice_number", "invoice_date", "total_sum"],
}

USER_TEMPLATE = '''Извлеки реквизиты из предоставленного текста счета-фактуры и верни результат строго в формате JSON, соответствующем схеме.

Текст документа (результат OCR):
"""
{ocr_text}
"""

Схема для ответа (JSON Schema):
{json_schema}

Твой ответ (только JSON):'''


def build_messages(ocr_text: str) -> list[dict]:
    user = USER_TEMPLATE.format(
        ocr_text=ocr_text.strip(),
        json_schema=json.dumps(JSON_SCHEMA, ensure_ascii=False, indent=2),
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


REQUIRED = JSON_SCHEMA["required"]


def parse_llm_response(raw: str) -> dict:
    """Валидация ответа (раздел 4 документа) + терпимость к ```json-обёртке.

    Возвращает {"status": "success"|"error", "data": dict|None, "message": str,
    "had_markdown": bool}.
    """
    text = (raw or "").strip()
    had_md = text.startswith("```")
    if had_md:
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # последний шанс: вырезать первый {...}
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {"status": "error", "data": None, "message": "Invalid JSON format", "had_markdown": had_md}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"status": "error", "data": None, "message": "Invalid JSON format", "had_markdown": had_md}
    if not isinstance(data, dict):
        return {"status": "error", "data": None, "message": "JSON is not an object", "had_markdown": had_md}
    missing = [f for f in REQUIRED if f not in data]
    if missing:
        return {"status": "error", "data": data, "message": f"Missing required field(s): {missing}", "had_markdown": had_md}
    return {"status": "success", "data": data, "message": "", "had_markdown": had_md}
