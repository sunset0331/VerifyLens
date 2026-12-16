"""Tests for the name matcher (src/decision/name_match.py)."""

import pytest

from src.decision.name_match import name_parts, name_similarity, sound_key


@pytest.mark.parametrize(
    "name, parts",
    [
        ("Shri Ravi Sharma", ["ravi", "sharma"]),
        ("RAVI  SHARMA S/O Mohan Sharma", ["ravi", "sharma"]),
        ("R.K. Sharma", ["r", "k", "sharma"]),
        ("RK Sharma", ["r", "k", "sharma"]),
        ("Mohd Yusuf", ["mohammad", "yusuf"]),
        ("Anita Kumari", ["anita", "kumari"]),  # a title only when it comes first
        ("Shri", ["shri"]),
        ("1234", []),
        (None, []),
    ],
)
def test_name_parts(name, parts):
    assert name_parts(name) == parts


def test_sound_keys_agree_for_common_spellings():
    for a, b in (("lakshmi", "laxmi"), ("deepak", "dipak"), ("vijay", "vijai"), ("waseem", "vasim")):
        assert sound_key(a) == sound_key(b)


def test_same_person_scores_above_different_person():
    same = [("Ravi Sharma", "SHARMA RAVI"), ("Rajesh Kumar Sharma", "Rajesh Sharma"), ("Lakshmi Iyer", "Laxmi Iyer"),
            ("Ram Kumar Verma", "Ramkumar Verma"), ("Smt. Asha Rao", "Asha Rao")]
    different = [("Ramesh Sharma", "Rakesh Sharma"), ("Ravi Sharma", "Ravi Verma"), ("Suresh Nair", "Asha Nair"), ("R Sharma", "Suresh Sharma")]
    assert min(name_similarity(a, b) for a, b in same) > max(name_similarity(a, b) for a, b in different)


def test_symmetric_bounded_and_none_when_unreadable():
    for a, b in (("Ravi Sharma", "R. Sharma"), ("Asha", "Asha Rao"), ("Meera Menon", "Mira Nair")):
        s = name_similarity(a, b)
        assert s == name_similarity(b, a) and 0.0 <= s <= 1.0
    assert name_similarity("Ravi Sharma", "ravi sharma") == 1.0
    assert name_similarity(None, "Ravi") is None and name_similarity("", "Ravi") is None
