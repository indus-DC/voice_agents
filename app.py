"""FastAPI POC for voice-order lookup.

Run:
    uvicorn app:app --reload --port 8010

Example:
    curl -X POST http://127.0.0.1:8010/test-order \
      -H 'Content-Type: application/json' \
      -d '{"voice_message":"mujhe 9 watt LED bulb E27 ke 12 piece chahiye"}'

STT endpoints require audio file upload (multipart/form-data):
    POST /sarvam-order      — Sarvam STT only
    POST /deepgram-order    — Deepgram STT only
    POST /indus-order       — Indus STT only
    POST /stt-compare-order — Sarvam, Deepgram, and Indus STT side-by-side

Required env vars (only for STT endpoints):
    SARVAM_API_KEY or SARVAM_API_SUBSCRIPTION_KEY
    DEEPGRAM_API_KEY
    GROQ_API_KEY or GROQ_API_KEYS  (comma-separated fallback list)
"""

from __future__ import annotations

import asyncio
from collections import Counter
from difflib import SequenceMatcher
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Load .env file if it exists
if os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)

_APP_DIR = Path(__file__).resolve().parent
MAX_PRODUCTS_PER_DIVISION = 1500

# Required API keys for STT and LLM services.
# Please set these as environment variables in your shell or .env file.
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Note: os.environ.setdefault is avoided here to prevent hardcoded secrets from being committed.

# Indus debug: last normalized upload is always saved here for manual re-test.
_INDUS_DEBUG_PATH = os.path.join(tempfile.gettempdir(), "last_indus_upload.wav")


class _StandaloneCatalog:
    SKU_KNOWLEDGE_BASE_PATH = _APP_DIR / "catalog.json"
    _FALLBACK_SKU_KNOWLEDGE_BASE_PATH = Path("")

    def __init__(self) -> None:
        self._SKU_BY_ID: dict[str, dict[str, Any]] = {}
        self._SEARCH_INDEX: list[tuple[set[str], str, str]] = []
        self._CATEGORY_INDEX: dict[str, dict[str, Any]] = {}
        self._SUB_CATEGORY_INDEX: dict[str, dict[str, Any]] = {}

    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""
        normalized = str(text).casefold().strip().replace("&", " and ")
        normalized = re.sub(r"(\d+)\s*(?:watts?|watt|w)\b", r"\1 w", normalized)
        normalized = re.sub(r"(\d+)\s*(?:millimeters?|millimetres?|mm)\b", r"\1 mm", normalized)
        normalized = re.sub(r"(\d+)\s*(?:litres?|liters?|ltr|l)\b", r"\1 l", normalized)
        normalized = re.sub(r"\bcolou?r\b", " ", normalized)
        normalized = re.sub(
            r"\b(?:mujhe|humein|humko|chahiye|please|order|quantity|qty|ka|ke|ki|wala|wali)\b",
            " ",
            normalized,
        )
        normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    def _humanize_product_name(self, text: str) -> str:
        cleaned = re.sub(r"[/_\\-]+", " ", str(text or ""))
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .,-")
        letters = [ch for ch in cleaned if ch.isalpha()]
        if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.60:
            cleaned = cleaned.lower().title()
        return cleaned

    def _load_catalog(self) -> None:
        if not self.SKU_KNOWLEDGE_BASE_PATH.exists():
            self._SKU_BY_ID = {}
            self._build_search_index()
            self._build_category_index()
            return
        try:
            rows = json.loads(self.SKU_KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("Failed to load catalog from %s", self.SKU_KNOWLEDGE_BASE_PATH)
            rows = []
        catalog: dict[str, dict[str, Any]] = {}
        division_counts: Counter[str] = Counter()
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            sku_id = str(row.get("sku_id") or row.get("Item_Code") or "").strip()
            if not sku_id:
                continue
            record = dict(row)
            division = str(record.get("division") or record.get("company") or record.get("category") or "Uncategorized").strip() or "Uncategorized"
            if division_counts[division] >= MAX_PRODUCTS_PER_DIVISION:
                continue
            record.setdefault("sku_id", sku_id)
            record.setdefault("name", self._humanize_product_name(row.get("Item_Description") or row.get("name") or ""))
            record.setdefault("short_name", self._humanize_product_name(row.get("Item_Short Description") or record.get("name") or ""))
            record.setdefault("spoken_name", str(row.get("human hindi products pronunciation") or record.get("name") or "").strip())
            record.setdefault("spoken_short_name", record.get("spoken_name") or record.get("short_name") or "")
            record.setdefault("aliases", [])
            catalog[sku_id] = record
            division_counts[division] += 1
        self._SKU_BY_ID = catalog
        self._build_search_index()
        self._build_category_index()

    def _build_search_index(self) -> None:
        seen: set[tuple[str, str]] = set()
        index: list[tuple[set[str], str, str]] = []
        for sku_id, record in self._SKU_BY_ID.items():
            aliases: list[str] = []
            for field in ("name", "short_name", "spoken_name", "spoken_short_name", "sku_id", "unit_metric", "category", "sub_category"):
                value = record.get(field)
                if value:
                    aliases.append(str(value))
            aliases.extend(str(alias) for alias in record.get("aliases") or [] if alias)
            for alias in aliases:
                normalized = self._normalize_text(alias)
                if not normalized:
                    continue
                key = (normalized, sku_id)
                if key in seen:
                    continue
                seen.add(key)
                index.append((set(normalized.split()), normalized, sku_id))
        self._SEARCH_INDEX = index

    def _build_category_index(self) -> None:
        category_map: dict[str, dict[str, Any]] = {}
        sub_category_map: dict[str, dict[str, Any]] = {}
        for sku_id, record in self._SKU_BY_ID.items():
            category = str(record.get("category") or "").strip()
            sub_category = str(record.get("sub_category") or "").strip()
            division = str(record.get("division") or record.get("company") or "").strip()
            if category:
                key = self._normalize_text(category)
                bucket = category_map.setdefault(key, {"category": category, "divisions": set(), "sample_sku_ids": [], "total_products": 0})
                bucket["total_products"] += 1
                if division:
                    bucket["divisions"].add(division)
                if len(bucket["sample_sku_ids"]) < 8:
                    bucket["sample_sku_ids"].append(sku_id)
            if sub_category:
                key = self._normalize_text(sub_category)
                bucket = sub_category_map.setdefault(key, {"sub_category": sub_category, "divisions": set(), "sample_sku_ids": [], "total_products": 0})
                bucket["total_products"] += 1
                if division:
                    bucket["divisions"].add(division)
                if len(bucket["sample_sku_ids"]) < 8:
                    bucket["sample_sku_ids"].append(sku_id)
        self._CATEGORY_INDEX = category_map
        self._SUB_CATEGORY_INDEX = sub_category_map

    def _serialize_sku(self, record: dict[str, Any], confidence: float, matched_on: str) -> dict[str, Any]:
        return {
            "sku_id": str(record.get("sku_id", "")).strip(),
            "name": record.get("spoken_name") or record.get("name") or "",
            "short_name": record.get("spoken_short_name") or record.get("short_name") or record.get("name") or "",
            "confidence": round(confidence, 3),
            "matched_on": matched_on,
        }

    def _text_similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() if a and b else 0.0

    def _search_catalog(self, query: str, limit: int = 3) -> dict[str, Any]:
        query_norm = self._normalize_text(query)
        query_tokens = set(query_norm.split())
        best: dict[str, dict[str, Any]] = {}
        direct = self._SKU_BY_ID.get(str(query or "").strip())
        if direct:
            best[direct["sku_id"]] = self._serialize_sku(direct, 1.0, "sku_id")
        for alias_tokens, alias_norm, sku_id in self._SEARCH_INDEX:
            if not query_tokens:
                continue
            overlap = len(query_tokens & alias_tokens) / max(len(query_tokens), 1)
            score = (0.65 * overlap) + (0.35 * self._text_similarity(query_norm, alias_norm))
            if query_tokens <= alias_tokens:
                score += 0.18
            query_numbers = {token for token in query_tokens if token.isdigit()}
            alias_numbers = {token for token in alias_tokens if token.isdigit()}
            if query_numbers and alias_numbers and query_numbers.isdisjoint(alias_numbers):
                score -= 0.28
            if score < 0.36:
                continue
            record = self._SKU_BY_ID.get(sku_id)
            if not record:
                continue
            existing = best.get(sku_id)
            if not existing or score > existing.get("confidence", 0):
                best[sku_id] = self._serialize_sku(record, max(0.0, min(score, 1.0)), alias_norm)
        results = sorted(best.values(), key=lambda row: row.get("confidence", 0), reverse=True)[:limit]
        return {"query": query, "query_normalized": query_norm, "results": results, "count": len(results)}

    def _search_group_index(self, query: str, search_type: str, limit: int = 3) -> dict[str, Any]:
        index = self._CATEGORY_INDEX if search_type == "category" else self._SUB_CATEGORY_INDEX
        query_norm = self._normalize_text(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for key, payload in index.items():
            score = self._text_similarity(query_norm, key)
            if query_norm and query_norm in key:
                score += 0.2
            if score >= 0.45:
                scored.append((score, payload))
        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, payload in scored[:limit]:
            sample_id = (payload.get("sample_sku_ids") or [""])[0]
            record = self._SKU_BY_ID.get(sample_id, {})
            results.append(self._serialize_sku(record, score, search_type))
        return {"query": query, "query_normalized": query_norm, "results": results, "count": len(results)}

    def _lookup_with_fallbacks(self, query: str, search_type: str = "sku", limit: int = 3) -> dict[str, Any]:
        normalized_type = str(search_type or "sku").strip().lower()
        search_order = {
            "sku": ["sku", "sub_category", "category"],
            "category": ["category", "sub_category", "sku"],
            "sub_category": ["sub_category", "category", "sku"],
        }.get(normalized_type, ["sku", "sub_category", "category"])
        attempts = []
        for candidate in search_order:
            result = self._search_catalog(query, limit) if candidate == "sku" else self._search_group_index(query, candidate, limit)
            attempts.append({"search_type": candidate, "count": result.get("count", 0)})
            if result.get("count"):
                result.update({"search_type": candidate, "matched_on": candidate, "requested_search_type": normalized_type, "fallback_attempts": attempts})
                return result
        return {
            "query": query,
            "query_normalized": self._normalize_text(query),
            "requested_search_type": normalized_type,
            "matched_on": None,
            "fallback_attempts": attempts,
            "results": [],
            "count": 0,
        }


catalog_lookup = _StandaloneCatalog()


# ---------------------------------------------------------------------------
# Demo catalog
# ---------------------------------------------------------------------------

DEMO_CATALOG = [
    {
        "sku_id": "830220",
        "name": "9W LED Bulb E27",
        "short_name": "9W LED Bulb E27",
        "spoken_name": "9 watt LED bulb E27",
        "spoken_short_name": "9 watt LED bulb E27",
        "category": "Lighting",
        "sub_category": "LED Bulb",
        "unit_metric": "9 W",
        "case_pack": 10,
        "aliases": ["9 watt bulb", "9w led bulb", "led bulb e27", "9 watt led bulb e27"],
    },
    {
        "sku_id": "CF1200BR",
        "name": "Chetak Plus 1200mm Brown Ceiling Fan",
        "short_name": "Chetak Plus 1200mm Brown",
        "spoken_name": "Chetak Plus 1200 millimeter brown ceiling fan",
        "spoken_short_name": "Chetak Plus 1200 millimeter brown fan",
        "category": "Fans",
        "sub_category": "Ceiling Fan",
        "unit_metric": "1200 mm",
        "case_pack": 1,
        "aliases": ["chetak plus fan", "1200 mm brown fan", "ceiling fan brown"],
    },
    {
        "sku_id": "MX500P",
        "name": "Pluto Mixer Grinder 500W",
        "short_name": "Pluto Mixer Grinder 500W",
        "spoken_name": "Pluto mixer grinder 500 watt",
        "spoken_short_name": "Pluto mixer grinder 500 watt",
        "category": "Kitchen Appliances",
        "sub_category": "Mixer Grinder",
        "unit_metric": "500 W",
        "case_pack": 1,
        "aliases": ["pluto mixer", "pluto mixer grinder", "500 watt mixer grinder"],
    },
    {
        "sku_id": "GYS15L",
        "name": "15 Litre Storage Geyser",
        "short_name": "15L Geyser",
        "spoken_name": "15 litre geyser",
        "spoken_short_name": "geyser",
        "category": "Water Heater",
        "sub_category": "Geyser",
        "unit_metric": "15 L",
        "case_pack": 1,
        "aliases": ["geyser", "bas geyser", "geyser", "water heater", "storage geyser"],
    },
]

# ---------------------------------------------------------------------------
# Quantity helpers
# ---------------------------------------------------------------------------

QUANTITY_WORDS = {
    "ek": 1, "one": 1,
    "do": 2, "two": 2,
    "teen": 3, "three": 3,
    "char": 4, "four": 4,
    "paanch": 5, "panch": 5, "five": 5,
    "chhe": 6, "six": 6,
    "saat": 7, "seven": 7,
    "aath": 8, "eight": 8,
    "nau": 9, "nine": 9,
    "das": 10, "ten": 10,
    "barah": 12, "twelve": 12,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10, "बारह": 12,
}
QUANTITY_WORD_PATTERN = "|".join(
    re.escape(word) for word in sorted(QUANTITY_WORDS, key=len, reverse=True)
)
QUANTITY_VALUE_PATTERN = rf"(?:\d+|{QUANTITY_WORD_PATTERN})"

QUANTITY_RE = re.compile(
    r"\b(\d+)\s*(?:pcs?|pieces?|piece|units?|box|boxes|cartons?|qty|quantity| नग|पीस)?\b",
    re.IGNORECASE,
)

ORDER_FILLERS_RE = re.compile(
    r"\b(?:mujhe|humein|humko|chahiye|bhej do|bhej dena|order|add|daal do|"
    r"kar do|kar dijiye|dijiye|kardo|piece|pieces|pcs|unit|units|box|boxes|carton|cartons|qty|quantity|ka|ke|ki)\b",
    re.IGNORECASE,
)

HINDI_FILLERS_RE = re.compile(
    r"(?:मुझे|हमें|हमको|चाहिए|कर दो|कर दीजिए|दीजिए|भेज दो|भेज देना|ऑर्डर|जोड़ दो|डाल दो|पीस|नग|यूनिट|बॉक्स|कार्टन|मात्रा|की|का|के)"
)

STT_NORMALIZATION_PATTERNS = [
    (re.compile(r"\b9\s*v\s+eligible\b", re.IGNORECASE), "9 watt LED bulb"),
    (re.compile(r"\b9\s*वी\s+eligible\b", re.IGNORECASE), "9 watt LED bulb"),
    (re.compile(r"\beligible\b", re.IGNORECASE), "LED bulb"),
    (re.compile(r"\bbaraso\b", re.IGNORECASE), "1200"),
    (re.compile(r"\bbarah\s+sau\b", re.IGNORECASE), "1200"),
    (re.compile(r"\bbara\s+sau\b", re.IGNORECASE), "1200"),
    (re.compile(r"\bbasu\b", re.IGNORECASE), "1200"),
    (re.compile(r"\bthe\s+(?=quantity|piece|pieces|pcs|unit|units|box|boxes|cartons?)", re.IGNORECASE), "2 "),
    (re.compile(r"\bor\b", re.IGNORECASE), "aur"),
    (re.compile(r"\bbaaki\s+kar\s+dena\b", re.IGNORECASE), "aur"),
    (re.compile(r"\bkar\s+dena\b", re.IGNORECASE), "quantity"),
    (re.compile(r"\bw\s+ka\s+bulb\b", re.IGNORECASE), "watt bulb"),
    (re.compile(r"\bspy\s+guard\b", re.IGNORECASE), "spike guard"),
    (re.compile(r"\bspike\s+god\b", re.IGNORECASE), "spike guard"),
    (re.compile(r"\bpoorva\b", re.IGNORECASE), "purva"),
    (re.compile(r"(?<!\d)1200(?!\s*(?:mm|millimeter|millimetre))", re.IGNORECASE), "1200 mm"),
]

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class VoiceOrderRequest(BaseModel):
    voice_message: str = Field(..., min_length=1)
    limit: int = Field(default=3, ge=1, le=5)


class ProductOrderRequest(BaseModel):
    product_name: str = Field(..., min_length=1)
    quantity: int = Field(..., gt=0)
    quantity_unit: str = Field(default="pieces", pattern="^(pieces|box)$")
    search_type: str = Field(default="sku", pattern="^(sku|category|sub_category)$")
    limit: int = Field(default=3, ge=1, le=5)


class OrderLookupResponse(BaseModel):
    sku_code: str
    Product_name: str
    quantity: int


class CatalogProductResponse(BaseModel):
    sku_code: str
    Product_name: str
    category: str | None = None
    sub_category: str | None = None
    division: str | None = None
    case_pack: int | str | None = None
    quantity: int = 0


class CatalogProductsResponse(BaseModel):
    items: list[CatalogProductResponse]
    total: int


class CatalogCategoryResponse(BaseModel):
    category: str
    total_products: int
    sample_product: str | None = None


class CatalogCategoriesResponse(BaseModel):
    items: list[CatalogCategoryResponse]
    total: int


class MultiOrderLookupResponse(BaseModel):
    items: list[OrderLookupResponse]


class SarvamOrderLookupResponse(BaseModel):
    transcript: str
    language_code: str | None = None
    items: list[OrderLookupResponse]


class ComparisonLookupResponse(BaseModel):
    transcript: str
    transcript_hindi: str | None = None
    normal_items: list[OrderLookupResponse]
    normal_error: str | None = None
    llm_items: list[OrderLookupResponse] = Field(default_factory=list)
    llm_extracted: list[ProductOrderRequest] = Field(default_factory=list)
    llm_unmatched: list[ProductOrderRequest] = Field(default_factory=list)
    llm_error: str | None = None


class TranscriptOnlyResponse(BaseModel):
    transcript: str


class SttComparisonResponse(BaseModel):
    sarvam_transcript: str | None = None
    sarvam_transcript_hindi: str | None = None
    deepgram_transcript: str | None = None
    deepgram_transcript_hindi: str | None = None
    indus_transcript: str | None = None
    indus_transcript_hindi: str | None = None
    sarvam_result: ComparisonLookupResponse | None = None
    deepgram_result: ComparisonLookupResponse | None = None
    indus_result: ComparisonLookupResponse | None = None
    sarvam_error: str | None = None
    deepgram_error: str | None = None
    indus_error: str | None = None


# ---------------------------------------------------------------------------
# App + startup checks
# ---------------------------------------------------------------------------

app = FastAPI(title="Voice Order Lookup POC")


@app.on_event("startup")
async def _startup_checks() -> None:
    missing: list[str] = []

    if not (os.getenv("SARVAM_API_KEY") or os.getenv("SARVAM_API_SUBSCRIPTION_KEY")):
        missing.append("SARVAM_API_KEY / SARVAM_API_SUBSCRIPTION_KEY  → /sarvam-order, /stt-compare-order")

    if not os.getenv("DEEPGRAM_API_KEY"):
        missing.append("DEEPGRAM_API_KEY  → /deepgram-order, /stt-compare-order")

    if not (os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS")):
        # FIX: mention Hindi display dependency too — was only saying LLM extraction
        missing.append(
            "GROQ_API_KEY / GROQ_API_KEYS  → LLM extraction in /compare-order "
            "AND Hindi display transcript conversion (romanized → Devanagari)"
        )

    if missing:
        logger.warning(
            "⚠ Missing env vars — affected endpoints will return HTTP 500:\n  • %s",
            "\n  • ".join(missing),
        )

    _ensure_catalog()


# ---------------------------------------------------------------------------
# Catalog helpers
# ---------------------------------------------------------------------------

def _catalog_source() -> str:
    local_catalog = getattr(catalog_lookup, "SKU_KNOWLEDGE_BASE_PATH", None)
    fallback_catalog = getattr(catalog_lookup, "_FALLBACK_SKU_KNOWLEDGE_BASE_PATH", None)
    if local_catalog and local_catalog.exists() and len(catalog_lookup._SKU_BY_ID) > len(DEMO_CATALOG):
        return str(local_catalog)
    if fallback_catalog and fallback_catalog.exists() and len(catalog_lookup._SKU_BY_ID) > len(DEMO_CATALOG):
        return str(fallback_catalog)
    return "demo_catalog"


def _ensure_catalog() -> None:
    if catalog_lookup._SKU_BY_ID:
        return
    catalog_lookup._load_catalog()
    if catalog_lookup._SKU_BY_ID:
        return
    catalog_lookup._SKU_BY_ID = {row["sku_id"]: dict(row) for row in DEMO_CATALOG}
    catalog_lookup._build_search_index()
    catalog_lookup._build_category_index()


# ---------------------------------------------------------------------------
# Text / quantity extraction helpers
# ---------------------------------------------------------------------------

def _extract_quantity(text: str) -> int:
    explicit_match = re.search(
        rf"(?:\b(?:quantity|qty)\s*(?:is\s*)?|(?:मात्रा|क्वांटिटी)\s*)({QUANTITY_VALUE_PATTERN})\b",
        text or "",
        re.IGNORECASE,
    )
    if explicit_match:
        return _coerce_quantity_value(explicit_match.group(1))

    matches = [int(match.group(1)) for match in QUANTITY_RE.finditer(text or "")]
    if matches:
        return matches[-1]

    normalized = catalog_lookup._normalize_text(text)
    for token in reversed(normalized.split()):
        if token in QUANTITY_WORDS:
            return QUANTITY_WORDS[token]

    raise HTTPException(status_code=422, detail="Quantity not found in voice_message")


def _coerce_quantity_value(value: str) -> int:
    normalized = str(value or "").strip().lower()
    if normalized.isdigit():
        return int(normalized)
    if normalized in QUANTITY_WORDS:
        return QUANTITY_WORDS[normalized]
    raise HTTPException(status_code=422, detail=f"Unsupported quantity value: {value}")


def _normalize_stt_text(text: str) -> str:
    normalized = text or ""
    for pattern, replacement in STT_NORMALIZATION_PATTERNS:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def _build_product_query(text: str) -> str:
    without_quantities = QUANTITY_RE.sub(" ", text or "")
    without_fillers = ORDER_FILLERS_RE.sub(" ", without_quantities)
    without_fillers = HINDI_FILLERS_RE.sub(" ", without_fillers)
    cleaned = re.sub(r"\s+", " ", without_fillers).strip()
    return cleaned or text


def _prepare_lookup_query(query: str) -> str:
    cleaned = str(query or "").strip()
    cleaned = re.sub(r"\bcolou?r\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:ke|ka|ki|wala|wali)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or str(query or "").strip()


def _clean_product_phrase(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:and|aur|और|,|;)+\s*", " ", text or "", flags=re.IGNORECASE)
    cleaned = ORDER_FILLERS_RE.sub(" ", cleaned)
    cleaned = HINDI_FILLERS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;")
    return cleaned


def _split_chahiye_order_lines(text: str) -> list[tuple[str, int]]:
    raw_text = text or ""
    pattern = re.compile(
        rf"(.+?)(?:\bchahiye\b|चाहिए)\s+({QUANTITY_VALUE_PATTERN})\s*(?:quantity|qty|मात्रा|क्वांटिटी|pieces?|piece|pcs?|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)?\b",
        re.IGNORECASE,
    )
    lines: list[tuple[str, int]] = []
    for match in pattern.finditer(raw_text):
        product_query = _clean_product_phrase(match.group(1))
        if product_query:
            lines.append((product_query, _coerce_quantity_value(match.group(2))))
    return lines


def _extract_single_order_line(segment: str) -> Optional[tuple[str, int]]:
    raw_segment = (segment or "").strip()
    if not raw_segment:
        return None

    patterns = [
        re.compile(
            rf"(.+?)(?:\bchahiye\b|चाहिए)\s+({QUANTITY_VALUE_PATTERN})\s*(?:quantity|qty|मात्रा|क्वांटिटी|pieces?|piece|pcs?|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)?\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"(.+?)\b({QUANTITY_VALUE_PATTERN})\s*(?:pcs?|pieces?|piece|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)\b"
            r"(?:\s*(?:kar do|kar dijiye|dijiye|kardo|कर दो|कर दीजिए|दीजिए))?",
            re.IGNORECASE,
        ),
        re.compile(
            rf"(.+?)\b(?:kar do|kar dijiye|dijiye|kardo|कर दो|कर दीजिए|दीजिए)\s+({QUANTITY_VALUE_PATTERN})\s*"
            r"(?:pcs?|pieces?|piece|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)\b",
            re.IGNORECASE,
        ),
    ]

    for pattern in patterns:
        match = pattern.search(raw_segment)
        if not match:
            continue
        product_query = _clean_product_phrase(match.group(1))
        if product_query:
            return product_query, _coerce_quantity_value(match.group(2))
    return None


def _extract_order_lines(text: str) -> list[tuple[str, int]]:
    raw_text = _normalize_stt_text(text or "")
    segments = [
        segment.strip()
        for segment in re.split(r"\s+(?:and|aur|और)\s+|[,;]+", raw_text, flags=re.IGNORECASE)
        if segment.strip()
    ]
    if len(segments) > 1:
        segment_lines = []
        for segment in segments:
            line = _extract_single_order_line(segment)
            if line:
                segment_lines.append(line)
        if segment_lines:
            return segment_lines

    explicit_pattern = re.compile(
        rf"(.+?)(?:\b(?:quantity|qty)\s*(?:is\s*)?|(?:मात्रा|क्वांटिटी)\s*)({QUANTITY_VALUE_PATTERN})\b(?=\s*(?:,|;|and|aur|और|$))",
        re.IGNORECASE,
    )
    lines: list[tuple[str, int]] = []

    for match in explicit_pattern.finditer(raw_text):
        product_query = _clean_product_phrase(match.group(1))
        if product_query:
            lines.append((product_query, _coerce_quantity_value(match.group(2))))

    if lines:
        return lines

    chahiye_lines = _split_chahiye_order_lines(raw_text)
    if chahiye_lines:
        return chahiye_lines

    unit_pattern = re.compile(
        rf"(.+?)\b({QUANTITY_VALUE_PATTERN})\s*(?:pcs?|pieces?|piece|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)\b"
        r"(?:\s*(?:kar do|kar dijiye|dijiye|kardo|कर दो|कर दीजिए|दीजिए))?"
        r"(?=\s*(?:,|;|and|aur|और|$))",
        re.IGNORECASE,
    )
    for match in unit_pattern.finditer(raw_text):
        product_query = _clean_product_phrase(match.group(1))
        if product_query:
            lines.append((product_query, _coerce_quantity_value(match.group(2))))

    trailing_unit_pattern = re.compile(
        rf"(.+?)\b(?:kar do|kar dijiye|dijiye|kardo|कर दो|कर दीजिए|दीजिए)\s+({QUANTITY_VALUE_PATTERN})\s*"
        r"(?:pcs?|pieces?|piece|units?|unit|box|boxes|cartons?|पीस|नग|यूनिट|बॉक्स)\b"
        r"(?=\s*(?:,|;|and|aur|और|$))",
        re.IGNORECASE,
    )
    for match in trailing_unit_pattern.finditer(raw_text):
        product_query = _clean_product_phrase(match.group(1))
        if product_query:
            lines.append((product_query, _coerce_quantity_value(match.group(2))))

    if lines:
        return lines

    quantity = _extract_quantity(raw_text)
    product_query = _build_product_query(raw_text)
    return [(product_query, quantity)]


# ---------------------------------------------------------------------------
# LLM extraction (Groq)
# ---------------------------------------------------------------------------

async def _extract_order_lines_with_groq(text: str) -> list[ProductOrderRequest]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        keys_str = os.getenv("GROQ_API_KEYS", "")
        api_keys = [key.strip() for key in keys_str.split(",") if key.strip()]
        api_key = api_keys[0] if api_keys else ""
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Set GROQ_API_KEY or GROQ_API_KEYS to use Groq LLM extraction.",
        )

    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    normalized_text = _normalize_stt_text(text)
    prompt = (
        "Extract retail order line items from a Hindi, English, or Hinglish STT transcript.\n"
        "Behave like a planner for these tools:\n"
        "1. lookup_products(query, search_type, limit): search_type is 'sku' for product/model/color/watt/litre queries, 'category' for broad category browsing, 'sub_category' for sub-category browsing. query MUST be English catalog words.\n"
        "2. add_or_update_order_item(sku_id, quantity, quantity_unit): only after product and quantity are present. quantity_unit is 'pieces' or 'box'.\n"
        "Return only JSON with this exact shape: {\"items\":[{\"product_name\":\"english lookup query\",\"quantity\":number,\"quantity_unit\":\"pieces|box\",\"search_type\":\"sku|category|sub_category\"}]}.\n"
        "Rules:\n"
        "1. Split into one item per product request. Separators may be 'and', 'aur', 'or', 'और', commas, repeated 'chahiye/चाहिए', or filler phrases like 'kar dena'.\n"
        "2. product_name must contain only English product/model/spec/color words needed for lookup. Translate Hindi words into English catalog words: bhura/brown/brown color => brown, pankha/fan => fan, bulb => bulb, geyser => geyser. Remove filler words like color, mujhe, chahiye, चाहिए, quantity, मात्रा, bhej do, kar do, dijiye, कर दो, दीजिए.\n"
        "3. Quantity is the ordered count/boxes/pieces. It can be English/Hinglish/Hindi digits or words: one/ek/एक, two/do/दो, three/teen/तीन, ten/das/दस, twelve/barah/बारह.\n"
        "4. Never use product specification numbers as quantity: 1200 mm, 9 watt, 500 watt, E27, B22, litre, volt, amp are specs.\n"
        "5. If phrase says '<product> chahiye <number/word> quantity' or '<product> चाहिए <number/word> मात्रा', quantity is the value after chahiye/चाहिए.\n"
        "6. Do not treat a leading word like 'ek/एक' before a product name as quantity when another explicit quantity appears after chahiye/चाहिए.\n"
        "7. Use search_type='sku' for attribute/product requests like 'brown color fan', '1200 mm fan', '9 watt bulb', '15 litre geyser'. Use category only for broad browsing like 'fan ke options dikhao'.\n"
        "8. Use quantity_unit='box' only when the caller explicitly says box/carton/peti; otherwise use 'pieces'.\n"
        "Examples:\n"
        "- 'brown color fan ke 2 piece' => product_name='brown fan', quantity=2, quantity_unit='pieces', search_type='sku'.\n"
        "- 'ek 9 W LED bulb chahiye 10 quantity' => product_name='9 W LED bulb', quantity=10, quantity_unit='pieces', search_type='sku'.\n"
        "- 'fan ke options dikhao' => product_name='fan', quantity=1, quantity_unit='pieces', search_type='category'.\n"
        "- 'चेतक 1200 एम एम चाहिए दस मात्रा और 9 वाट LED bulb चाहिए 12 quantity' => two sku items, quantities 10 and 12.\n"
        "- 'Chetak 1200 MM 10 pieces kar do and 9 W LED bulb five piece aur Bas geyser kar dijiye Panch piece' => three sku items: Chetak 1200 MM qty 10, 9 W LED bulb qty 5, Bas geyser qty 5.\n"
        "STT correction hint: if transcript says '9 V eligible', treat it as '9 W LED bulb'.\n"
        "STT correction hint: STT often mishears short Hindi numbers. If transcript says 'The piece' or 'The quantity', interpret 'The' as the number 2 (Hindi 'दो').\n"
        "STT correction hint: If the transcript says 'baraso', 'barah sau', 'bara sau', or 'Basu', interpret it as '1200'.\n"
        "STT correction hint: If the transcript says 'dope', interpret it as '2 pieces' (Hindi 'दो पीस').\n"
        "STT correction hint: If transcript says 'spy guard', interpret it as 'spike guard'. If it says 'Poorva', interpret as 'Purva' only when looking for a spike/surge guard.\n"
        "STT correction hint: If a product phrase has a quantity word immediately before the next product starts, attach that quantity to the previous product.\n"
        "Example: 'Chetak 1200 MM The quantity aur 9 W bulb quantity Poorva spy guard four quantity' => Chetak qty 2, 9 W bulb qty 1 if no explicit number is present for bulb, Poorva spike guard qty 4.\n"
        f"Transcript: {normalized_text!r}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a strict JSON extractor for retail order lines."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc

    if response.status_code >= 500:
        raise HTTPException(
            status_code=502,
            detail=f"Groq LLM service error {response.status_code}. Retry the parser request.",
        )
    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=f"LLM error: {response.text[:500]}")

    content = response.json()["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail=f"LLM returned invalid JSON: {content[:500]}") from exc

    items = parsed.get("items")
    if not isinstance(items, list):
        raise HTTPException(status_code=502, detail=f"LLM JSON missing items list: {parsed}")

    extracted: list[ProductOrderRequest] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        product_name = str(item.get("product_name") or "").strip()
        quantity = item.get("quantity")
        quantity_unit = str(item.get("quantity_unit") or "pieces").strip().lower()
        search_type = str(item.get("search_type") or "sku").strip().lower()
        if quantity_unit not in {"pieces", "box"}:
            quantity_unit = "pieces"
        if search_type not in {"sku", "category", "sub_category"}:
            search_type = "sku"
        try:
            quantity_int = int(quantity)
        except (TypeError, ValueError):
            continue
        if product_name and quantity_int > 0:
            extracted.append(ProductOrderRequest(
                product_name=product_name,
                quantity=quantity_int,
                quantity_unit=quantity_unit,
                search_type=search_type,
            ))

    if not extracted:
        raise HTTPException(status_code=422, detail=f"LLM did not extract valid order items: {parsed}")
    return extracted


# ---------------------------------------------------------------------------
# Hindi display transcript (Groq transliteration)
# ---------------------------------------------------------------------------

async def _to_hindi_display_transcript(text: str) -> str:
    raw_text = str(text or "").strip()
    if not raw_text:
        return ""
    if re.search(r"[\u0900-\u097F]", raw_text):
        return raw_text

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        keys_str = os.getenv("GROQ_API_KEYS", "")
        api_keys = [key.strip() for key in keys_str.split(",") if key.strip()]
        api_key = api_keys[0] if api_keys else ""
    if not api_key:
        # FIX: was silently returning raw text; now logs so operator knows why
        # the Hindi display card shows romanized text.
        logger.warning(
            "Hindi display transcript: GROQ_API_KEY not set — "
            "returning raw romanized text unchanged. "
            "Set GROQ_API_KEY to enable Devanagari conversion."
        )
        return raw_text

    prompt = (
        "Convert this romanized Hindi/Hinglish STT transcript into readable Devanagari Hindi.\n"
        "Keep brand names, product model names, SKU-like tokens, watt/mm/litre units, and numbers readable.\n"
        "Do not add or remove order items. Do not correct product lookup. Return only the converted transcript.\n\n"
        f"Transcript: {raw_text}"
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": "You only transliterate/rewrite transcripts into Hindi script for display."},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"].strip()
            return content or raw_text
    except Exception as exc:
        # FIX: was swallowing the error completely; now logs it so it's visible
        # in the server log. The raw romanized text is returned as fallback.
        logger.warning(
            "Hindi display transcript conversion failed — returning raw text. Error: %s", exc
        )
        return raw_text


# ---------------------------------------------------------------------------
# STT helpers
# ---------------------------------------------------------------------------

async def _transcribe_with_sarvam(
    *,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    language_code: str = "hi-IN",
    mode: str = "codemix",
) -> dict[str, Any]:
    api_key = os.getenv("SARVAM_API_KEY") or os.getenv("SARVAM_API_SUBSCRIPTION_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Sarvam API key not configured. Set SARVAM_API_KEY or SARVAM_API_SUBSCRIPTION_KEY.",
        )
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="No audio received")

    sarvam_content_type = (content_type or "audio/webm").split(";", 1)[0].strip()

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                "https://api.sarvam.ai/speech-to-text",
                headers={"api-subscription-key": api_key},
                data={"model": "saaras:v3", "language_code": language_code or "hi-IN", "mode": mode},
                files={"file": (filename, audio_bytes, sarvam_content_type)},
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Sarvam STT request failed: {exc}") from exc

    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=f"Sarvam STT error: {response.text[:500]}")
    return response.json()


async def _transcribe_with_deepgram(
    *,
    audio_bytes: bytes,
    content_type: str,
    language: str = "hi",
    model: str = "nova-3",
) -> dict[str, Any]:
    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Deepgram API key not configured. Set DEEPGRAM_API_KEY.")
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="No audio received")

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                "https://api.deepgram.com/v1/listen",
                headers={"Authorization": f"Token {api_key}", "Content-Type": content_type or "audio/webm"},
                params={"model": model or "nova-3", "language": language or "hi"},
                content=audio_bytes,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Deepgram STT request failed: {exc}") from exc

    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=f"Deepgram STT error: {response.text[:500]}")
    return response.json()


def _deepgram_transcript(payload: dict[str, Any]) -> str:
    channels = (payload.get("results") or {}).get("channels") or []
    if not channels:
        return ""
    alternatives = channels[0].get("alternatives") or []
    if not alternatives:
        return ""
    return str(alternatives[0].get("transcript") or "").strip()


async def _transcribe_with_indus(
    *,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
    api_key: str = "test",
    model: str = "indus-stt-hi",
    language: str = "hi",
) -> dict[str, Any]:
    """
    Normalize browser audio to WAV/PCM (the format Indus accepted fastest in
    direct tests) then POST via curl.

    Direct curl equivalent that this function replicates:
        curl -X POST http://164.52.213.72:8957/v1/audio/transcribe
             -F file=@audio.wav
             -F api_key=test
             -F model=indus-stt-hi
             -F language=hi
    """
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="No audio received")

    suffix = os.path.splitext(filename or "")[1] or ".webm"
    tmp_path = ""
    upload_path = ""
    started_at = time.perf_counter()

    # ── Indus curl wrapper ────────────────────────────────────────────────
    async def _run_curl(audio_path: str) -> tuple[list[dict[str, Any]], str]:
        cmd = [
            "curl",
            "-s",
            "-w", "\nHTTP_STATUS:%{http_code}\n",
            "-X", "POST",
            "http://164.52.213.72:8957/v1/audio/transcribe",
            "-F", f"file=@{audio_path}",
            "-F", f"api_key={api_key or 'test'}",
            "-F", f"model={model or 'indus-stt-hi'}",
            "-F", f"language={language or 'hi'}",
        ]

        completed = await asyncio.to_thread(
            subprocess.run,
            cmd,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )

        response_text = completed.stdout or ""
        status_match = re.search(r"\nHTTP_STATUS:(\d+)\s*$", response_text)
        status_code = int(status_match.group(1)) if status_match else 0
        response_body = re.sub(r"\nHTTP_STATUS:\d+\s*$", "", response_text).strip()

        if completed.returncode != 0 or status_code >= 400 or status_code == 0:
            detail = response_body or completed.stderr or f"curl exit code {completed.returncode}"
            if completed.returncode == 28:
                detail = (
                    "Indus STT connection timed out (curl code 28). "
                    "The server did not respond within the timeout window. "
                    f"Debug file: {_INDUS_DEBUG_PATH}"
                )
            elif completed.returncode == 56:
                detail = (
                    "Indus STT upstream server closed the connection (curl code 56). "
                    f"Debug file: {_INDUS_DEBUG_PATH}"
                )
            raise HTTPException(status_code=502, detail=f"Indus STT request failed: {detail[:600]}")

        # Parse SSE response (data: <json> lines)
        events: list[dict[str, Any]] = []
        for line in response_body.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload_text = line.removeprefix("data:").strip()
            if not payload_text:
                continue
            try:
                events.append(json.loads(payload_text))
            except json.JSONDecodeError:
                continue

        return events, response_body

    # ── Main body ─────────────────────────────────────────────────────────
    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise HTTPException(
                status_code=500,
                detail="ffmpeg is required to normalize audio for Indus STT.",
            )

        # Write raw browser audio to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        # Target: WAV PCM 16 kHz mono. Direct curl accepted this browser-derived
        # audio in ~0.2s, while OGG/Opus and OGG/FLAC were rejected for the same
        # content.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_file:
            upload_path = wav_file.name

        convert_started = time.perf_counter()
        convert_cmd = [
            ffmpeg_bin, "-y",
            "-i", tmp_path,
            "-vn",
            "-ar", "16000",
            "-ac", "1",
            "-f", "wav",
            upload_path,
        ]
        converted = await asyncio.to_thread(
            subprocess.run,
            convert_cmd,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        logger.info(
            "Indus: ffmpeg normalize → WAV/PCM in %.2fs  input=%d bytes",
            time.perf_counter() - convert_started,
            len(audio_bytes),
        )
        if converted.returncode != 0:
            detail = converted.stderr or converted.stdout or "unknown ffmpeg error"
            raise HTTPException(
                status_code=422,
                detail=f"Could not normalize audio for Indus STT: {detail[:500]}",
            )

        # Save a debug copy for manual re-test with the exact curl command
        # FIX: was /private/tmp/ which is macOS-only; tempfile.gettempdir()
        # returns /tmp on Linux and the real /private/tmp on macOS.
        try:
            shutil.copyfile(upload_path, _INDUS_DEBUG_PATH)
            logger.info(
                "Indus: debug copy saved → %s  size=%d bytes",
                _INDUS_DEBUG_PATH,
                os.path.getsize(_INDUS_DEBUG_PATH),
            )
        except OSError as exc:
            logger.warning("Indus: could not save debug copy: %s", exc)

        events, response_body = await _run_curl(upload_path)

        # Pick the final event; fall back to last event if no explicit type
        final_event = next(
            (e for e in events if e.get("type") == "final"),
            events[-1] if events else {},
        )
        transcript = str(
            final_event.get("text") or final_event.get("transcript") or ""
        ).strip()

        # If SSE parsing yielded nothing, try treating the whole body as JSON
        if not transcript and response_body:
            try:
                body_json = json.loads(response_body)
                transcript = str(
                    body_json.get("transcript")
                    or body_json.get("text")
                    or body_json.get("transcription")
                    or ""
                ).strip()
            except json.JSONDecodeError:
                pass

        logger.info(
            "Indus STT done in %.2fs  upload=%d bytes  transcript=%r",
            time.perf_counter() - started_at,
            os.path.getsize(upload_path),
            transcript[:80],
        )
        return {"events": events, "transcript": transcript, "raw_response": response_body}

    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=502, detail="Indus STT ffmpeg/curl timed out") from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail=f"Indus STT OS error: {exc}") from exc
    finally:
        for path in (tmp_path, upload_path):
            if path and path != upload_path or path == upload_path:
                try:
                    if path:
                        os.unlink(path)
                except OSError:
                    pass


def _indus_transcript(payload: dict[str, Any]) -> str:
    for key in ("transcript", "text", "transcription"):
        value = payload.get(key)
        if value:
            return str(value).strip()
    data = payload.get("data")
    if isinstance(data, dict):
        for key in ("transcript", "text", "transcription"):
            value = data.get(key)
            if value:
                return str(value).strip()
    return ""


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def _first_lookup_result(raw_lookup: dict[str, Any]) -> dict[str, Any]:
    results = raw_lookup.get("results") or []
    for result in results:
        if result.get("sku_id"):
            return result
    if not results or raw_lookup.get("matched_on") in {"category", "sub_category"}:
        raise HTTPException(status_code=404, detail={"message": "Product not found", "lookup": raw_lookup})
    raise HTTPException(status_code=404, detail={"message": "Product result did not include SKU code", "lookup": raw_lookup})


def _lookup_product_response(
    product_query: str, quantity: int, limit: int, search_type: str = "sku"
) -> OrderLookupResponse:
    product_query = _prepare_lookup_query(product_query)
    lookup = catalog_lookup._lookup_with_fallbacks(query=product_query, search_type=search_type, limit=limit)
    result = _first_lookup_result(lookup)
    return OrderLookupResponse(
        sku_code=str(result.get("sku_id") or ""),
        Product_name=str(result.get("name") or result.get("short_name") or ""),
        quantity=quantity,
    )


def _resolve_voice_order(payload: VoiceOrderRequest) -> MultiOrderLookupResponse:
    _ensure_catalog()
    order_lines = _extract_order_lines(payload.voice_message)
    items: list[OrderLookupResponse] = []
    errors: list[str] = []
    for product_query, quantity in order_lines:
        try:
            items.append(_lookup_product_response(product_query, quantity, payload.limit))
        except HTTPException as exc:
            errors.append(str((exc.detail or {}).get("message", exc.detail) if isinstance(exc.detail, dict) else exc.detail))
    if not items:
        raise HTTPException(status_code=404, detail=errors[0] if errors else "Product not found")
    return MultiOrderLookupResponse(items=items)


def _resolve_product_order(payload: ProductOrderRequest) -> OrderLookupResponse:
    _ensure_catalog()
    return _lookup_product_response(payload.product_name, payload.quantity, payload.limit, payload.search_type)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    _ensure_catalog()
    return {
        "status": "ok",
        "catalog_size": len(catalog_lookup._SKU_BY_ID),
        "catalog_source": _catalog_source(),
        "stt_providers": {
            "sarvam": bool(os.getenv("SARVAM_API_KEY") or os.getenv("SARVAM_API_SUBSCRIPTION_KEY")),
            "deepgram": bool(os.getenv("DEEPGRAM_API_KEY")),
            "indus": True,
        },
        "llm_extraction": bool(os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS")),
    }


@app.post("/test-order", response_model=MultiOrderLookupResponse)
def test_order(payload: VoiceOrderRequest) -> MultiOrderLookupResponse:
    """Text-only endpoint. No STT — use /sarvam-order, /deepgram-order,
    /indus-order, or /stt-compare-order for raw audio."""
    return _resolve_voice_order(payload)


@app.post("/compare-order", response_model=ComparisonLookupResponse)
async def compare_order(payload: VoiceOrderRequest) -> ComparisonLookupResponse:
    normal_items: list[OrderLookupResponse] = []
    normal_error = None
    llm_items: list[OrderLookupResponse] = []
    llm_extracted: list[ProductOrderRequest] = []
    llm_unmatched: list[ProductOrderRequest] = []
    llm_error = None

    try:
        normal_items = _resolve_voice_order(payload).items
    except HTTPException as exc:
        normal_error = str(exc.detail if isinstance(exc.detail, str) else (exc.detail or {}).get("message", exc.detail))

    try:
        llm_extracted = await _extract_order_lines_with_groq(payload.voice_message)
        llm_lookup_errors: list[str] = []
        for item in llm_extracted:
            try:
                llm_items.append(_resolve_product_order(
                    ProductOrderRequest(product_name=item.product_name, quantity=item.quantity, limit=payload.limit)
                ))
            except HTTPException as exc:
                llm_unmatched.append(item)
                llm_lookup_errors.append(
                    f"{item.product_name} qty {item.quantity}: "
                    + str((exc.detail or {}).get("message", exc.detail) if isinstance(exc.detail, dict) else exc.detail)
                )
        if llm_lookup_errors:
            llm_error = "; ".join(llm_lookup_errors)
    except HTTPException as exc:
        llm_error = str(exc.detail)

    return ComparisonLookupResponse(
        transcript=payload.voice_message,
        transcript_hindi=await _to_hindi_display_transcript(payload.voice_message),
        normal_items=normal_items,
        normal_error=normal_error,
        llm_items=llm_items,
        llm_extracted=llm_extracted,
        llm_unmatched=llm_unmatched,
        llm_error=llm_error,
    )


@app.post("/lookup-order", response_model=OrderLookupResponse)
def lookup_order(payload: ProductOrderRequest) -> OrderLookupResponse:
    return _resolve_product_order(payload)


@app.get("/catalog-products", response_model=CatalogProductsResponse)
def catalog_products(
    q: str | None = Query(default=None),
    limit: int = Query(default=12, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
) -> CatalogProductsResponse:
    _ensure_catalog()

    query = (q or "").strip()
    records = list(catalog_lookup._SKU_BY_ID.values())
    if query:
        query_norm = catalog_lookup._normalize_text(query)
        records = [
            record for record in records
            if query_norm in catalog_lookup._normalize_text(
                " ".join(str(record.get(key) or "") for key in (
                    "sku_id", "name", "short_name", "spoken_name", "category", "sub_category", "division"
                ))
            )
        ]

    total = len(records)
    page = records[offset: offset + limit]

    return CatalogProductsResponse(
        total=total,
        items=[
            CatalogProductResponse(
                sku_code=str(record.get("sku_id") or ""),
                Product_name=str(record.get("name") or record.get("short_name") or ""),
                category=str(record.get("category") or "") or None,
                sub_category=str(record.get("sub_category") or "") or None,
                division=str(record.get("division") or "") or None,
                case_pack=record.get("case_pack"),
            )
            for record in page
        ],
    )


@app.get("/catalog-categories", response_model=CatalogCategoriesResponse)
def catalog_categories(
    limit: int = Query(default=12, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
) -> CatalogCategoriesResponse:
    _ensure_catalog()
    grouped: dict[str, dict[str, Any]] = {}
    for record in catalog_lookup._SKU_BY_ID.values():
        division = str(record.get("division") or record.get("company") or record.get("category") or "Uncategorized").strip()
        if not division:
            division = "Uncategorized"
        bucket = grouped.setdefault(division, {"category": division, "total_products": 0, "sample_product": None})
        bucket["total_products"] += 1
        if not bucket["sample_product"]:
            bucket["sample_product"] = str(record.get("name") or record.get("short_name") or "")

    rows = sorted(grouped.values(), key=lambda item: item["total_products"], reverse=True)
    page = rows[offset: offset + limit]
    return CatalogCategoriesResponse(
        total=len(rows),
        items=[CatalogCategoryResponse(**row) for row in page],
    )


@app.post("/sarvam-order", response_model=ComparisonLookupResponse)
async def sarvam_order(
    file: UploadFile = File(...),
    language_code: str = Form(default="hi-IN"),
    mode: str = Form(default="codemix"),
) -> ComparisonLookupResponse:
    audio_bytes = await file.read()
    transcript_payload = await _transcribe_with_sarvam(
        audio_bytes=audio_bytes,
        filename=file.filename or "order.webm",
        content_type=file.content_type or "audio/webm",
        language_code=language_code,
        mode=mode,
    )
    transcript = str(transcript_payload.get("transcript") or "").strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="Sarvam did not return a transcript")
    return await compare_order(VoiceOrderRequest(voice_message=transcript))


@app.post("/deepgram-order", response_model=ComparisonLookupResponse)
async def deepgram_order(
    file: UploadFile = File(...),
    language: str = Form(default="hi"),
    model: str = Form(default="nova-3"),
) -> ComparisonLookupResponse:
    audio_bytes = await file.read()
    transcript_payload = await _transcribe_with_deepgram(
        audio_bytes=audio_bytes,
        content_type=file.content_type or "audio/webm",
        language=language,
        model=model,
    )
    transcript = _deepgram_transcript(transcript_payload)
    if not transcript:
        raise HTTPException(status_code=422, detail="Deepgram did not return a transcript")
    return await compare_order(VoiceOrderRequest(voice_message=transcript))


@app.post("/indus-order", response_model=ComparisonLookupResponse)
async def indus_order(
    file: UploadFile = File(...),
    api_key: str = Form(default="test"),
    model: str = Form(default="indus-stt-hi"),
    language: str = Form(default="hi"),
) -> ComparisonLookupResponse:
    """Upload audio → normalize to OGG/Opus → Indus STT → rule + LLM comparison."""
    audio_bytes = await file.read()
    transcript_payload = await _transcribe_with_indus(
        audio_bytes=audio_bytes,
        filename=file.filename or "order.webm",
        content_type=file.content_type or "audio/webm",
        api_key=api_key,
        model=model,
        language=language,
    )
    transcript = _indus_transcript(transcript_payload)
    if not transcript:
        raise HTTPException(status_code=422, detail="Indus did not return a transcript")
    return await compare_order(VoiceOrderRequest(voice_message=transcript))


@app.post("/indus-transcribe-order", response_model=TranscriptOnlyResponse)
async def indus_transcribe_order(
    file: UploadFile = File(...),
    api_key: str = Form(default="test"),
    model: str = Form(default="indus-stt-hi"),
    language: str = Form(default="hi"),
) -> TranscriptOnlyResponse:
    """Upload audio → Indus STT → return transcript only (no order lookup)."""
    audio_bytes = await file.read()
    transcript_payload = await _transcribe_with_indus(
        audio_bytes=audio_bytes,
        filename=file.filename or "order.webm",
        content_type=file.content_type or "audio/webm",
        api_key=api_key,
        model=model,
        language=language,
    )
    transcript = _indus_transcript(transcript_payload)
    if not transcript:
        raise HTTPException(status_code=422, detail="Indus did not return a transcript")
    return TranscriptOnlyResponse(transcript=transcript)


@app.post("/stt-compare-order", response_model=SttComparisonResponse)
async def stt_compare_order(
    file: UploadFile = File(...),
    sarvam_language_code: str = Form(default="hi-IN"),
    sarvam_mode: str = Form(default="codemix"),
    deepgram_language: str = Form(default="hi"),
    deepgram_model: str = Form(default="nova-3"),
    indus_api_key: str = Form(default="test"),
    indus_model: str = Form(default="indus-stt-hi"),
    indus_language: str = Form(default="hi"),
) -> SttComparisonResponse:
    """Upload audio → run Sarvam, Deepgram, and Indus in parallel → compare."""
    audio_bytes = await file.read()
    filename = file.filename or "order.webm"
    content_type = file.content_type or "audio/webm"
    result = SttComparisonResponse()

    async def run_sarvam() -> None:
        try:
            payload = await _transcribe_with_sarvam(
                audio_bytes=audio_bytes, filename=filename, content_type=content_type,
                language_code=sarvam_language_code, mode=sarvam_mode,
            )
            transcript = str(payload.get("transcript") or "").strip()
            result.sarvam_transcript = transcript
            result.sarvam_transcript_hindi = await _to_hindi_display_transcript(transcript)
            if transcript:
                result.sarvam_result = await compare_order(VoiceOrderRequest(voice_message=transcript))
            else:
                result.sarvam_error = "Sarvam did not return a transcript"
        except HTTPException as exc:
            result.sarvam_error = str(exc.detail)
        except Exception as exc:
            # FIX: only caught HTTPException before — unexpected errors crashed
            # the whole asyncio.gather, preventing the other two results.
            logger.exception("Sarvam STT unexpected error")
            result.sarvam_error = f"Unexpected error: {exc}"

    async def run_deepgram() -> None:
        try:
            payload = await _transcribe_with_deepgram(
                audio_bytes=audio_bytes, content_type=content_type,
                language=deepgram_language, model=deepgram_model,
            )
            transcript = _deepgram_transcript(payload)
            result.deepgram_transcript = transcript
            result.deepgram_transcript_hindi = await _to_hindi_display_transcript(transcript)
            if transcript:
                result.deepgram_result = await compare_order(VoiceOrderRequest(voice_message=transcript))
            else:
                result.deepgram_error = "Deepgram did not return a transcript"
        except HTTPException as exc:
            result.deepgram_error = str(exc.detail)
        except Exception as exc:
            logger.exception("Deepgram STT unexpected error")
            result.deepgram_error = f"Unexpected error: {exc}"

    async def run_indus() -> None:
        try:
            payload = await _transcribe_with_indus(
                audio_bytes=audio_bytes, filename=filename, content_type=content_type,
                api_key=indus_api_key, model=indus_model, language=indus_language,
            )
            transcript = _indus_transcript(payload)
            result.indus_transcript = transcript
            result.indus_transcript_hindi = await _to_hindi_display_transcript(transcript)
            if transcript:
                result.indus_result = await compare_order(VoiceOrderRequest(voice_message=transcript))
            else:
                result.indus_error = "Indus did not return a transcript"
        except HTTPException as exc:
            result.indus_error = str(exc.detail)
        except Exception as exc:
            # FIX: only caught HTTPException before — unexpected errors crashed
            # the whole asyncio.gather, preventing Sarvam/Deepgram results.
            logger.exception("Indus STT unexpected error")
            result.indus_error = f"Unexpected error: {exc}"

    await asyncio.gather(run_sarvam(), run_deepgram(), run_indus())

    if not any([result.sarvam_transcript, result.deepgram_transcript, result.indus_transcript]):
        raise HTTPException(status_code=502, detail={
            "sarvam_error": result.sarvam_error,
            "deepgram_error": result.deepgram_error,
            "indus_error": result.indus_error,
        })

    return result


@app.post("/debug-order")
def debug_order(payload: VoiceOrderRequest) -> dict[str, Any]:
    _ensure_catalog()
    quantity = _extract_quantity(payload.voice_message)
    product_query = _build_product_query(payload.voice_message)
    lookup = catalog_lookup._lookup_with_fallbacks(query=product_query, search_type="sku", limit=payload.limit)
    return {
        "voice_message": payload.voice_message,
        "product_query": product_query,
        "quantity": quantity,
        "lookup": json.loads(json.dumps(lookup, ensure_ascii=False)),
    }


# ---------------------------------------------------------------------------
# Browser test page
# ---------------------------------------------------------------------------

@app.get("/")
def test_order_home():
    return HTMLResponse(_voice_test_page(), headers={"Cache-Control": "no-store"})


@app.get("/test-order")
def test_order_from_browser(
    voice_message: str | None = Query(default=None),
    limit: int = Query(default=3, ge=1, le=5),
):
    if not voice_message:
        return HTMLResponse(_voice_test_page(), headers={"Cache-Control": "no-store"})
    return _resolve_voice_order(VoiceOrderRequest(voice_message=voice_message, limit=limit))


def _voice_test_page() -> str:
    """Load the production HTML template from voice_test_page.html."""
    import pathlib
    tpl = pathlib.Path(__file__).parent / "voice_test_page.html"
    if tpl.exists():
        return tpl.read_text(encoding="utf-8")
    return "<html><body><h1>Template not found</h1><p>voice_test_page.html missing next to app.py</p></body></html>"
