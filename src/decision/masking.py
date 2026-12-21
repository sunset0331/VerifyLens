"""
Aadhaar masking: only the last four digits are ever shown or logged.

This is the layout of the official "masked Aadhaar" (XXXX XXXX 1234). Anything
that looks like an Aadhaar number is masked wherever it appears, so a wrongly
detected document type or a number inside an address cannot leak one.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

from src.decision.id_numbers import doc_kind, normalise_number

_TWELVE_DIGITS = re.compile(r"(?<!\d)(?:\d[ \-]?){8}(\d{4})(?!\d)")


def mask_aadhaar(number: str) -> str:
    text = normalise_number(number)
    return "XXXX XXXX " + (text[-4:] if len(text) >= 8 else "XXXX")


def mask_text(text: Optional[str]) -> Optional[str]:
    return None if text is None else _TWELVE_DIGITS.sub(lambda m: "XXXX XXXX " + m.group(1), text)


def mask_fields(fields: Dict[str, Optional[str]], detected_type: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Copy of the extracted fields that is safe to return or log."""
    out = {k: mask_text(v) for k, v in fields.items()}
    number = fields.get("doc_number")
    if number and "aadhaar" in (doc_kind(fields.get("doc_type")), doc_kind(detected_type)):
        out["doc_number"] = mask_aadhaar(number)
    return out
