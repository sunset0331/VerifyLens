"""
Is each value the reader returned actually printed on the document?

The fine-tuned reader sometimes rewrites what it reads instead of copying it: a rare
surname becomes a common one, or a document number changes. A changed number can
still pass its check digit by chance (one time in ten for Aadhaar), so the format
rules alone do not catch it: in the first end-to-end run a card with a broken check
digit was read as a different, valid number and approved. Here every name word, the
date of birth and the document number must appear in the document's OCR text.

Comparison rules:
  name     every word of the name is a word of the text (case ignored)
  dob      its digits appear among the text's digits (separators and zero-padding ignored)
  number   it appears in the text, ignoring case, spaces and punctuation, and treating
           look-alike characters as equal (O and 0, I and 1, ...), which OCR confuses
"""

from __future__ import annotations

import re
from typing import List, Mapping, Optional

from src.decision.dates import parse_dob

# Look-alikes folded to one character, on both sides of the comparison.
_FOLD = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"})


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.casefold())


def _folded(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", text.upper()).translate(_FOLD)


def name_in_text(name: str, text: str) -> bool:
    words = set(_words(text))
    return all(w in words for w in _words(name))


def dob_in_text(dob: str, text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    forms = {re.sub(r"\D", "", dob)}
    parsed = parse_dob(dob)
    if parsed:
        forms |= {parsed.strftime("%d%m%Y"), f"{parsed.day}{parsed.month}{parsed.year}"}
    return any(f and f in digits for f in forms)


def number_in_text(number: str, text: str) -> bool:
    folded = _folded(number)
    return bool(folded) and folded in _folded(text)


def text_problems(doc: Mapping[str, Optional[str]], text: str) -> List[str]:
    """Reason codes for the fields that were read but are not in the text. Missing fields are skipped."""
    found = []
    if doc.get("name") and not name_in_text(doc["name"], text):
        found.append("NAME_NOT_IN_TEXT")
    if doc.get("dob") and not dob_in_text(doc["dob"], text):
        found.append("DOB_NOT_IN_TEXT")
    if doc.get("doc_number") and not number_in_text(doc["doc_number"], text):
        found.append("NUMBER_NOT_IN_TEXT")
    return found
