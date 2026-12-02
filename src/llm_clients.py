"""Клиенты LLM: GigaChat, YandexGPT, любой OpenAI-совместимый API и regex-бейзлайн (без LLM).

Каждый клиент возвращает LLMResult с текстом ответа, токенами и задержкой.

Переменные окружения (см. .env.example):
  GIGACHAT_CREDENTIALS   ключ авторизации (Base64 client_id:secret) из личного кабинета
  GIGACHAT_SCOPE         GIGACHAT_API_PERS | GIGACHAT_API_B2B | GIGACHAT_API_CORP
  GIGACHAT_VERIFY_SSL    путь к корневому сертификату НУЦ Минцифры или "false"
  YANDEX_API_KEY         API-ключ сервисного аккаунта (роль ai.languageModels.user)
  YANDEX_IAM_TOKEN       альтернатива API-ключу
  YANDEX_FOLDER_ID       id каталога Yandex Cloud
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field

import requests

from config import MAX_TOKENS, TEMPERATURE
from prompts import JSON_SCHEMA, build_messages


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model_version: str = ""
    extra: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


def _post_with_retry(url, *, retries=5, **kw) -> requests.Response:
    """POST с экспоненциальной паузой на 429/5xx и сетевых ошибках."""
    delay = 2.0
    for attempt in range(retries):
        try:
            r = requests.post(url, timeout=120, **kw)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise LLMError(f"network error: {e}") from e
        else:
            if r.status_code < 400:
                return r
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
        time.sleep(delay)
        delay *= 2
    raise LLMError("unreachable")


# --------------------------------------------------------------------------- GigaChat
class GigaChatClient:
    OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    API_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

    def __init__(self, model: str):
        self.model = model
        self.credentials = os.getenv("GIGACHAT_CREDENTIALS")
        if not self.credentials:
            raise LLMError("Не задан GIGACHAT_CREDENTIALS (см. .env.example)")
        self.scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        v = os.getenv("GIGACHAT_VERIFY_SSL", "true")
        self.verify = False if v.lower() == "false" else (True if v.lower() == "true" else v)
        if self.verify is False:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self._token = None
        self._token_exp = 0.0
        # GigaChat требует temperature > 0; 0 из методики заменяем минимальным значением
        self.temperature = TEMPERATURE if TEMPERATURE > 0 else 0.01

    def _auth(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        r = _post_with_retry(
            self.OAUTH_URL,
            headers={
                "Authorization": f"Basic {self.credentials}",
                "RqUID": str(uuid.uuid4()),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data={"scope": self.scope},
            verify=self.verify,
        )
        js = r.json()
        self._token = js["access_token"]
        self._token_exp = js.get("expires_at", 0) / 1000 or time.time() + 1500
        return self._token

    def complete(self, ocr_text: str) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": build_messages(ocr_text),
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        }
        t0 = time.perf_counter()
        r = _post_with_retry(
            self.API_URL,
            headers={"Authorization": f"Bearer {self._auth()}", "Accept": "application/json"},
            json=payload,
            verify=self.verify,
        )
        dt = time.perf_counter() - t0
        js = r.json()
        usage = js.get("usage", {})
        return LLMResult(
            text=js["choices"][0]["message"]["content"],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_s=dt,
            model_version=js.get("model", self.model),
            extra={"finish_reason": js["choices"][0].get("finish_reason")},
        )


# --------------------------------------------------------------------------- YandexGPT
class YandexGPTClient:
    API_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

    def __init__(self, model: str, use_json_schema: bool = True):
        self.model = model  # напр. "yandexgpt/rc" или "yandexgpt-lite/latest"
        self.folder = os.getenv("YANDEX_FOLDER_ID")
        key, iam = os.getenv("YANDEX_API_KEY"), os.getenv("YANDEX_IAM_TOKEN")
        if not self.folder or not (key or iam):
            raise LLMError("Нужны YANDEX_FOLDER_ID и YANDEX_API_KEY (или YANDEX_IAM_TOKEN)")
        self.headers = {
            "Authorization": f"Api-Key {key}" if key else f"Bearer {iam}",
            "x-folder-id": self.folder,
        }
        self.use_json_schema = use_json_schema

    def complete(self, ocr_text: str) -> LLMResult:
        msgs = [{"role": m["role"], "text": m["content"]} for m in build_messages(ocr_text)]
        payload = {
            "modelUri": f"gpt://{self.folder}/{self.model}",
            "completionOptions": {"stream": False, "temperature": TEMPERATURE, "maxTokens": str(MAX_TOKENS)},
            "messages": msgs,
        }
        # Structured output (response_format) — как рекомендовано в методике
        if self.use_json_schema:
            payload["jsonSchema"] = {"schema": JSON_SCHEMA}
        t0 = time.perf_counter()
        try:
            r = _post_with_retry(self.API_URL, headers=self.headers, json=payload)
        except LLMError as e:
            # старые версии моделей не поддерживают jsonSchema -> jsonObject
            if self.use_json_schema and "HTTP 400" in str(e):
                payload.pop("jsonSchema")
                payload["jsonObject"] = True
                t0 = time.perf_counter()
                r = _post_with_retry(self.API_URL, headers=self.headers, json=payload)
            else:
                raise
        dt = time.perf_counter() - t0
        res = r.json()["result"]
        usage = res.get("usage", {})
        return LLMResult(
            text=res["alternatives"][0]["message"]["text"],
            input_tokens=int(usage.get("inputTextTokens", 0)),
            output_tokens=int(usage.get("completionTokens", 0)),
            latency_s=dt,
            model_version=res.get("modelVersion", ""),
            extra={"status": res["alternatives"][0].get("status")},
        )


# --------------------------------------------------------------------------- OpenAI-совместимые API
class OpenAICompatibleClient:
    """Любой сервис с OpenAI-совместимым /chat/completions (vLLM, Ollama, OpenRouter, DeepSeek и т.п.).

    Модель задаётся как openai:<имя модели>. Переменные окружения:
      OPENAI_BASE_URL  напр. https://openrouter.ai/api/v1 или http://localhost:11434/v1
      OPENAI_API_KEY   ключ (для локальных серверов можно любой)
    """

    def __init__(self, model: str, *, openrouter=False):
        self.model = model
        self.openrouter = openrouter
        self.base = "https://openrouter.ai/api/v1" if openrouter else os.getenv("OPENAI_BASE_URL", "").rstrip("/")
        if not self.base:
            raise LLMError("Не задан OPENAI_BASE_URL (см. .env.example)")
        key = os.getenv("OPENROUTER_API_KEY") if openrouter else os.getenv("OPENAI_API_KEY", "none")
        if not key:
            raise LLMError("Не задан ключ API " + ("OPENROUTER_API_KEY" if openrouter else "OPENAI_API_KEY"))
        self.headers = {"Authorization": f"Bearer {key}"}

    def complete(self, ocr_text: str) -> LLMResult:
        payload = {"model": self.model, "messages": build_messages(ocr_text), "temperature": TEMPERATURE,
                   "max_tokens": MAX_TOKENS}
        if self.openrouter:
            payload.update(temperature=TEMPERATURE or 0.01, reasoning={"enabled": False})
        else:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            if self.openrouter:
                # Передаём русский OCR-текст в UTF-8 без расширения каждого символа до \uXXXX.
                headers = {**self.headers, "Content-Type": "application/json"}
                r = _post_with_retry(f"{self.base}/chat/completions", headers=headers,
                                     data=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            else:
                r = _post_with_retry(f"{self.base}/chat/completions", headers=self.headers, json=payload)
        except LLMError as e:  # не все серверы понимают response_format
            if "response_format" not in payload or "HTTP 400" not in str(e):
                raise
            payload.pop("response_format")
            t0 = time.perf_counter()
            r = _post_with_retry(f"{self.base}/chat/completions", headers=self.headers, json=payload)
        dt = time.perf_counter() - t0
        js = r.json()
        usage = js.get("usage") or {}
        if not js.get("choices"):
            raise LLMError(f"Ответ без choices: {str(js.get('error', ''))[:300]}")
        choice = js["choices"][0]
        extra = {"finish_reason": choice.get("finish_reason")}
        if self.openrouter:
            extra.update(provider=js.get("provider"), reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            extra.update(route=self.model, cost_usd=usage.get("cost"), generation_id=js.get("id"))
        return LLMResult(
            text=choice["message"].get("content") or "",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_s=dt,
            model_version=js.get("model", self.model),
            extra=extra,
        )


# --------------------------------------------------------------------------- Regex baseline
class RegexBaseline:
    """Правиловый бейзлайн без LLM — нижняя граница для сравнения.

    Ищет реквизиты по подписям полей бланка счёта-фактуры.
    """

    MONTHS = {m: i for i, m in enumerate(
        ["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
         "августа", "сентября", "октября", "ноября", "декабря"], 1)}

    def __init__(self, model: str = "baseline"):
        self.model = model

    @staticmethod
    def _money(s: str | None):
        if not s:
            return None
        s = re.sub(r"[\s ]", "", s).replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None

    def complete(self, ocr_text: str) -> LLMResult:
        t0 = time.perf_counter()
        t = ocr_text
        out = dict.fromkeys(JSON_SCHEMA["properties"])

        def inn_kpp(label):
            m = re.search(label + r"[^\n\d]*(\d{10,12})\s*/\s*(\d{9})", t, re.I)
            return (m.group(1), m.group(2)) if m else (None, None)

        out["seller_inn"], out["seller_kpp"] = inn_kpp(r"продавц")
        out["buyer_inn"], out["buyer_kpp"] = inn_kpp(r"покупател")
        m = re.search(r"ФАКТУРА\s*№\s*([^\s]+)\s+от\s+(\d{1,2})\s+([а-я]+)\s+(\d{4})", t, re.I)
        if m:
            out["invoice_number"] = m.group(1)
            mon = self.MONTHS.get(m.group(3).lower())
            if mon:
                out["invoice_date"] = f"{int(m.group(2)):02d}.{mon:02d}.{m.group(4)}"
        money = r"(\d{1,3}(?:[  ]\d{3})*,\d{2})"
        m = re.search(r"Всего к оплате.*", t)
        if m:
            nums = re.findall(money, m.group(0))
            if nums:
                out["total_sum"] = self._money(nums[-1])
                out["vat_sum"] = self._money(nums[-2]) if len(nums) >= 3 else 0.0

        # --- Макет «поле: значение» (счёт-фактура из HF-датасета): разделы Продавец / Покупатель / Условия
        def section(start, end):
            m = re.search(f"(?:{start})(.*?)(?:{end or chr(92) + 'Z'})", t, re.I | re.S)
            return m.group(1) if m else ""

        def field_after(label, text, pattern):
            m = re.search(label + r"\s*:?\s*" + pattern, text, re.I)
            return m.group(1) if m else None

        seller_txt = section(r"продавец", r"покупатель")
        buyer_txt = section(r"покупатель", r"товары|позиции|наименование")
        for prefix, txt in (("seller", seller_txt), ("buyer", buyer_txt)):
            if out[f"{prefix}_inn"] is None:
                out[f"{prefix}_inn"] = field_after(r"ИНН", txt, r"(\d{10,12})")
                out[f"{prefix}_kpp"] = field_after(r"КПП", txt, r"(\d{9})")
        if out["invoice_number"] is None:
            out["invoice_number"] = field_after(r"Номер", t, r"([^\s]+)")
        if out["invoice_date"] is None:
            out["invoice_date"] = field_after(r"Дата", t, r"(\d{2}\.\d{2}\.\d{4})")
        if out["total_sum"] is None:
            terms = section(r"условия", None) or t
            num = r"(\d{1,3}(?:[  ]\d{3})*(?:,\d{2})?)"
            vat = field_after(r"Сумма НДС", terms, num)
            total = field_after(r"Сумма(?! НДС)", terms, num)
            out["total_sum"] = self._money(total)
            out["vat_sum"] = self._money(vat) if vat else (0.0 if total else None)
        return LLMResult(text=json.dumps(out, ensure_ascii=False), latency_s=time.perf_counter() - t0,
                         model_version="regex-v2")


def make_client(model_key: str):
    provider, _, model = model_key.partition(":")
    if provider == "gigachat":
        return GigaChatClient(model)
    if provider == "yandex":
        return YandexGPTClient(model)
    if provider == "openai":
        return OpenAICompatibleClient(model)
    if provider == "openrouter":
        return OpenAICompatibleClient(model, openrouter=True)
    if provider == "regex":
        return RegexBaseline(model)
    raise ValueError(f"Неизвестный провайдер: {provider} (ожидается gigachat|yandex|openai|regex)")
