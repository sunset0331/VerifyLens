"""
Name matching for Indian identity documents.

The same person's name is rarely written identically on two documents: parts are
reordered, shortened to initials, dropped, joined or spelled differently
(Lakshmi / Laxmi, Choudhary / Chowdhury). Different people can also have names
one letter apart (Ramesh / Rakesh). The score separates the two as follows:

1. Clean-up: case, punctuation, leading titles (Shri, Smt, Dr), "S/O ..." and
   standard short forms (Mohd, Kr).
2. Sound key per name part, so common spellings of one sound agree (sh/s, ph/f,
   ksh/x, ee/i, v/w). Keys are compared with an edit distance in which a vowel
   change costs about a third of a consonant change.
3. Best one-to-one pairing of the parts in any order. An initial matches a full
   part that starts with it, at reduced credit. Missing parts cost a little,
   and less for common fillers such as Kumar or Devi.
4. The average is scaled down by the worst pair, so one clearly different part
   is not hidden by a shared surname.

Scores are in [0, 1]. They are not probabilities; thresholds come from
scripts/evaluate_name_matching.py.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from itertools import permutations
from typing import List, Optional, Sequence, Tuple

TITLES = frozenset("mr mrs ms miss dr prof shri sri shree smt kumari km late er adv".split())
SHORT_FORMS = {"mohd": "mohammad", "md": "mohammad", "mohammed": "mohammad", "muhammad": "mohammad", "kr": "kumar", "pd": "prasad"}
# Very common second parts: they say little about identity and are often left out.
FILLERS = frozenset("kumar kumari singh devi lal prasad bai begum nath chand".split())

_RELATION = re.compile(r"\b[sdwc]\s*/\s*o\b.*", re.I)
_SOUNDS: Tuple[Tuple[str, str], ...] = (
    ("ksh", "ks"), ("x", "ks"), ("chh", "C"), ("ch", "C"), ("sh", "s"), ("ph", "f"), ("th", "t"), ("dh", "d"),
    ("bh", "b"), ("gh", "g"), ("kh", "k"), ("jh", "j"), ("ck", "k"), ("q", "k"), ("c", "k"), ("w", "v"), ("z", "j"),
    ("ee", "i"), ("oo", "u"), ("ou", "o"), ("ow", "o"), ("ov", "o"), ("au", "o"), ("ai", "e"), ("ay", "e"), ("ei", "e"), ("ey", "e"), ("y", "i"),
)
_VOWELS = frozenset("aeiou")
_VOWEL_COST, _CONSONANT_COST, _SWAP_COST = 0.35, 1.0, 0.7
_INITIAL_CREDIT, _INITIAL_WEIGHT, _FILLER_WEIGHT = 0.8, 0.6, 0.5
_MISSING_PART, _MISSING_FILLER = 0.35, 0.15
_MAX_PARTS = 6


def name_parts(name: Optional[str]) -> List[str]:
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    parts = re.findall(r"[a-z]+", _RELATION.sub("", text).lower())
    while len(parts) > 1 and parts[0] in TITLES:
        parts = parts[1:]
    out: List[str] = []
    for p in parts:
        if p in SHORT_FORMS:
            out.append(SHORT_FORMS[p])
        elif 2 <= len(p) <= 3 and not set(p) & (_VOWELS | {"y"}):
            out.extend(p)  # "RK" is two initials
        else:
            out.append(p)
    return out[:_MAX_PARTS]


@lru_cache(maxsize=20_000)
def sound_key(part: str) -> str:
    key = part
    for spelling, sound in _SOUNDS:
        key = key.replace(spelling, sound)
    key = re.sub(r"(.)\1+", r"\1", key)
    return key[:-1] if len(key) > 2 and key.endswith("h") else key


def _cost(ch: str) -> float:
    return _VOWEL_COST if ch in _VOWELS else _CONSONANT_COST


def _distance(a: str, b: str) -> float:
    rows = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        rows[i][0] = rows[i - 1][0] + _cost(a[i - 1])
    for j in range(1, len(b) + 1):
        rows[0][j] = rows[0][j - 1] + _cost(b[j - 1])
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            x, y = a[i - 1], b[j - 1]
            best = min(
                rows[i - 1][j] + _cost(x),
                rows[i][j - 1] + _cost(y),
                rows[i - 1][j - 1] + (0.0 if x == y else max(_cost(x), _cost(y))),
            )
            if i > 1 and j > 1 and x == b[j - 2] and y == a[i - 2]:
                best = min(best, rows[i - 2][j - 2] + _SWAP_COST)
            rows[i][j] = best
    return rows[-1][-1]


@lru_cache(maxsize=50_000)
def part_similarity(a: str, b: str) -> float:
    if a == b:
        return _INITIAL_CREDIT if len(a) == 1 else 1.0
    if len(a) == 1 or len(b) == 1:
        return _INITIAL_CREDIT if a[0] == b[0] else 0.0
    ka, kb = sound_key(a), sound_key(b)
    if ka == kb:
        return 0.97
    return max(0.0, 1.0 - 1.6 * _distance(ka, kb) / max(len(ka), len(kb)))


def _weight(a: str, b: str) -> float:
    if len(a) == 1 or len(b) == 1:
        return _INITIAL_WEIGHT
    return _FILLER_WEIGHT if a in FILLERS and b in FILLERS else 1.0


def _aligned_score(a: Sequence[str], b: Sequence[str]) -> float:
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    best = 0.0
    for order in permutations(range(len(long)), len(short)):
        sims = [part_similarity(s, long[j]) for s, j in zip(short, order)]
        weights = [_weight(s, long[j]) for s, j in zip(short, order)]
        missing = sum(_MISSING_FILLER if long[j] in FILLERS or len(long[j]) == 1 else _MISSING_PART
                      for j in range(len(long)) if j not in order)
        average = sum(s * w for s, w in zip(sims, weights)) / (sum(weights) + missing)
        best = max(best, average * (0.5 + 0.5 * min(sims)))
    return best


def _joined(parts: Sequence[str]) -> List[List[str]]:
    """Versions with one neighbouring pair written together ("Ram Kumar" / "Ramkumar")."""
    return [list(parts[:i]) + [parts[i] + parts[i + 1]] + list(parts[i + 2:]) for i in range(len(parts) - 1)
            if len(parts[i]) > 1 and len(parts[i + 1]) > 1]


def name_similarity(a: Optional[str], b: Optional[str]) -> Optional[float]:
    """Similarity of two names in [0, 1], or None if either has no readable part."""
    pa, pb = name_parts(a), name_parts(b)
    if not pa or not pb:
        return None
    score = _aligned_score(pa, pb)
    if len(pa) != len(pb):
        longer, shorter = (pa, pb) if len(pa) > len(pb) else (pb, pa)
        score = max([score] + [0.98 * _aligned_score(j, shorter) for j in _joined(longer)])
    return round(score, 4)
