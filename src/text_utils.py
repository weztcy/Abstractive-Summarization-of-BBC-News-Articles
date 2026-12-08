"""Deterministic text normalization, sentence segmentation, and Lead-1 helpers."""

from __future__ import annotations

import re
import unicodedata

SENTENCE_SEGMENTATION_RULE = (
    "Rule-based deterministic splitter: NFKC Unicode normalization + whitespace collapse, "
    "protecting common English abbreviations (Mr., Mrs., Ms., Dr., Prof., Sr., Jr., St., No., "
    "Co., Inc., Ltd., Corp., vs., etc., e.g., i.e., U.S., U.K., E.U., a.m., p.m., months), "
    "decimal numbers, and single-letter initials; splitting on [.!?] (plus optional closing "
    "quotes/brackets) followed by whitespace and an uppercase letter, digit, or opening quote; "
    "falling back to the full normalized text if no boundary matches."
)

_ABBREVIATIONS = (
    "Mr",
    "Mrs",
    "Ms",
    "Dr",
    "Prof",
    "Sr",
    "Jr",
    "St",
    "No",
    "Co",
    "Inc",
    "Ltd",
    "Corp",
    "vs",
    "etc",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Aug",
    "Sept",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
    "Gov",
    "Sen",
    "Rep",
    "Gen",
    "Col",
    "Lt",
    "Sgt",
    "Capt",
    "Rev",
    "Hon",
    "Fig",
    "Vol",
    "pp",
)

_DOT_PLACEHOLDER = "<DOT>"
_ABBR_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")\.",
    flags=re.IGNORECASE,
)
_MULTI_DOT_ABBR_RE = re.compile(
    r"\b(?:U\.S\.A?|U\.K|E\.U|e\.g|i\.e|a\.m|p\.m|B\.B\.C)\.",
    flags=re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SPLIT_RE = re.compile(r'(?<=[.!?])(?:["\'\)\]]+)?\s+(?=[A-Z0-9"\'(£$])')


def normalize_whitespace(text: str | None) -> str:
    """Apply Unicode NFKC normalization and collapse whitespace runs."""
    if text is None:
        return ""
    nfkc = unicodedata.normalize("NFKC", str(text))
    return " ".join(nfkc.split())


def canonical_doc_key(text: str | None) -> str:
    """Canonical key for duplicate/leakage detection (NFKC + collapsed whitespace)."""
    return normalize_whitespace(text)


def segment_sentences(text: str | None) -> list[str]:
    """Segment normalized English text into sentences with deterministic rules."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    protected = _DECIMAL_RE.sub(rf"\1{_DOT_PLACEHOLDER}\2", cleaned)
    protected = _MULTI_DOT_ABBR_RE.sub(
        lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), protected
    )
    protected = _ABBR_RE.sub(rf"\1{_DOT_PLACEHOLDER}", protected)
    protected = _INITIAL_RE.sub(rf"\1{_DOT_PLACEHOLDER}", protected)

    parts = [p.strip() for p in _SPLIT_RE.split(protected) if p.strip()]
    restored = [p.replace(_DOT_PLACEHOLDER, ".") for p in parts]
    return restored if restored else [cleaned]


def extract_lead1(text: str | None) -> str:
    """Extract the first sentence from cleaned source text with fallback."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""
    sentences = segment_sentences(cleaned)
    return sentences[0] if sentences else cleaned


def word_count(text: str | None) -> int:
    """Count whitespace-delimited words in normalized text."""
    cleaned = normalize_whitespace(text)
    return len(cleaned.split()) if cleaned else 0


def count_sentences(text: str | None) -> int:
    """Count segmented sentences in normalized text."""
    return len(segment_sentences(text))


def format_model_input(text: str | None, model_name: str) -> str:
    """Format cleaned document text with model-specific prefix when required."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""
    lowered = model_name.lower()
    if "t5" in lowered:
        return f"summarize: {cleaned}"
    return cleaned

