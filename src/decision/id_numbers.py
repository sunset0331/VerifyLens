"""
Indian ID numbers: published formats, the Aadhaar check digit, and repair of
look-alike characters. Public rules only; nothing is looked up in any registry,
so a number that passes is well-formed, not proven to exist.

  Aadhaar   12 digits, first digit 2-9, last digit is a Verhoeff check digit
  PAN       AAAAA9999A; 4th letter is the holder type (P = individual), 5th is the
            first letter of the holder's surname (individuals)
  Passport  one letter followed by 7 digits
  Driving   state code + 2-digit office + year + 7 digits, 15 characters (older
  licence   licences can differ, so a failure is only ever a review reason)

The Verhoeff code catches every single wrong digit and every swap of two
neighbouring digits. A random 12-digit number passes it 1 time in 10.
"""

from __future__ import annotations

import random
import re
from typing import Dict, Optional, Tuple

# ── Verhoeff check digit ─────────────────────────────────────────────────────

_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5), (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7), (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3), (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4), (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7), (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


# ── Formats ──────────────────────────────────────────────────────────────────

STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split()
)
PAN_HOLDER_TYPES = frozenset("ABCFGHJLPT")

_AADHAAR_RE = re.compile(r"^[2-9]\d{11}$")
_PAN_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
_PASSPORT_RE = re.compile(r"^[A-Z]\d{7}$")
_LICENCE_RE = re.compile(r"^([A-Z]{2})\d{2}(19|20)\d{2}\d{7}$")

# What each position of a number holds: A = letter, 9 = digit.
LAYOUTS: Dict[str, str] = {"aadhaar": "9" * 12, "pan": "AAAAA9999A", "passport": "A9999999", "driving_license": "AA" + "9" * 13}

_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}

_KINDS = {
    "aadhaar": ("aadhaar", "aadhar", "uidai"),
    "pan": ("pan", "permanent account"),
    "passport": ("passport",),
    "driving_license": ("driving", "licence", "license"),
}


def doc_kind(label: Optional[str]) -> Optional[str]:
    """Map a document-type label ('PAN Card', 'Aadhaar Card', ...) to its key."""
    text = (label or "").casefold()
    for kind, words in _KINDS.items():
        if any(re.search(rf"\b{re.escape(w)}", text) for w in words):
            return kind
    return None


def normalise_number(number: Optional[str]) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", number or "").upper()


def repair_number(number: Optional[str], kind: str) -> Tuple[str, bool]:
    """Fix look-alike characters using the position's type (O in a digit slot is 0).

    Only applied when the length is right. Returns (number, was_repaired).
    """
    text = normalise_number(number)
    layout = LAYOUTS[kind]
    if len(text) != len(layout):
        return text, False
    fixed = "".join(
        _TO_DIGIT.get(ch, ch) if slot == "9" else _TO_LETTER.get(ch, ch) for ch, slot in zip(text, layout)
    )
    return fixed, fixed != text


def aadhaar_problem(number: str) -> Optional[str]:
    if not _AADHAAR_RE.match(number):
        return "AADHAAR_FORMAT_INVALID"
    return None if verhoeff_valid(number) else "AADHAAR_CHECKSUM_INVALID"


def pan_problem(number: str, name: Optional[str] = None) -> Optional[str]:
    if not _PAN_RE.match(number) or number[3] not in PAN_HOLDER_TYPES:
        return "PAN_FORMAT_INVALID"
    if number[3] != "P":
        return "PAN_NOT_INDIVIDUAL"
    # The 5th letter is the surname's initial. Documents order names differently, so it
    # is compared with every part of the name rather than only the last one.
    initials = {part[0].upper() for part in re.findall(r"[A-Za-z]+", name or "")}
    if initials and number[4] not in initials:
        return "PAN_INITIAL_MISMATCH"
    return None


def passport_problem(number: str) -> Optional[str]:
    return None if _PASSPORT_RE.match(number) else "PASSPORT_FORMAT_INVALID"


def licence_problem(number: str) -> Optional[str]:
    m = _LICENCE_RE.match(number)
    return None if m and m.group(1) in STATE_CODES else "LICENCE_FORMAT_INVALID"


def number_problem(kind: str, number: str, name: Optional[str] = None) -> Optional[str]:
    """Reason code for a malformed number, or None if it passes every rule."""
    if kind == "aadhaar":
        return aadhaar_problem(number)
    if kind == "pan":
        return pan_problem(number, name)
    if kind == "passport":
        return passport_problem(number)
    if kind == "driving_license":
        return licence_problem(number)
    raise ValueError(f"unknown document kind: {kind}")


# ── Synthetic numbers that satisfy the rules (tests, training data) ──────────

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(rng.choices("0123456789", k=10))
    n = body + verhoeff_check_digit(body)
    return f"{n[:4]} {n[4:8]} {n[8:]}"


def make_pan(rng: random.Random, surname: str) -> str:
    initial = next((c.upper() for c in surname if c.isascii() and c.isalpha()), rng.choice(_LETTERS))
    return "".join(rng.choices(_LETTERS, k=3)) + "P" + initial + "".join(rng.choices("0123456789", k=4)) + rng.choice(_LETTERS)


def make_passport(rng: random.Random) -> str:
    return rng.choice(_LETTERS) + str(rng.randint(1000000, 9999999))


def make_driving_licence(rng: random.Random) -> str:
    state = rng.choice(["MH", "DL", "KA", "TN", "UP", "GJ", "RJ"])
    return f"{state}{rng.randint(1, 99):02d}{rng.randint(1990, 2025)}{rng.randint(0, 9999999):07d}"
