"""Arabic text normalization and tokenization utilities for TutorAI."""
from __future__ import annotations

import re


# ── Tashkeel (diacritics) removal ────────────────────────────────────────
# Covers: Fathatan..Sukun, superscript Alef, and a few extra combining marks.
_TASHKEEL_RE = re.compile(
    r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)

# ── Tatweel (kashida) ────────────────────────────────────────────────────
_TATWEEL = "\u0640"  # ـ

# ── Alef variants → bare Alef (ا) ────────────────────────────────────────
_ALEF_MAP = str.maketrans({
    "\u0622": "\u0627",  # آ → ا  (Alef with Madda)
    "\u0623": "\u0627",  # أ → ا  (Alef with Hamza Above)
    "\u0625": "\u0627",  # إ → ا  (Alef with Hamza Below)
    "\u0671": "\u0627",  # ٱ → ا  (Alef Wasla)
})

# ── Yaa normalization: Alef Maksura → Yeh ────────────────────────────────
_YAA_MAP = str.maketrans({"\u0649": "\u064A"})  # ى → ي

# ── Taa Marbuta → Haa ────────────────────────────────────────────────────
_TAA_MARBUTA_MAP = str.maketrans({"\u0629": "\u0647"})  # ة → ه

# ── Eastern Arabic-Indic digits → Western digits ─────────────────────────
_EASTERN_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# ── Tokenizer regex ──────────────────────────────────────────────────────
# Captures runs of Arabic letters, Latin letters (incl. underscore for v_0),
# or digit sequences.
_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[a-zA-Z_]+|[0-9]+")


def normalize_arabic(text: str) -> str:
    """Apply standard Arabic normalization.

    - Remove tashkeel (diacritics / harakat)
    - Remove tatweel (kashida)
    - Normalize alef variants  (أ إ آ ٱ → ا)
    - Normalize yaa            (ى → ي)
    - Normalize taa marbuta    (ة → ه)
    - Convert Eastern Arabic-Indic digits (٠-٩ → 0-9)
    """
    text = _TASHKEEL_RE.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_ALEF_MAP)
    text = text.translate(_YAA_MAP)
    text = text.translate(_TAA_MARBUTA_MAP)
    text = text.translate(_EASTERN_DIGIT_MAP)
    return text


def tokenize_arabic(text: str) -> list[str]:
    """Regex-based tokenizer that preserves Arabic, Latin, and numeric tokens.

    Applies :func:`normalize_arabic` + lowercasing before extraction.
    """
    normalized = normalize_arabic(text).lower()
    return _TOKEN_RE.findall(normalized)
