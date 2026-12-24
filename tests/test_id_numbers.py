"""Tests for the ID-number rules (src/decision/id_numbers.py)."""

import random

import pytest

from src.decision import id_numbers as ids


def test_verhoeff_published_examples():
    assert ids.verhoeff_check_digit("236") == "3"
    assert ids.verhoeff_check_digit("12345") == "1"
    assert ids.verhoeff_valid("2363") and not ids.verhoeff_valid("2364")


def test_aadhaar_check_digit_catches_every_single_digit_error_and_neighbour_swap():
    rng = random.Random(0)
    for _ in range(200):
        n = ids.normalise_number(ids.make_aadhaar(rng))
        assert ids.aadhaar_problem(n) is None
        for i in range(12):
            for d in "0123456789":
                if d != n[i]:
                    assert ids.aadhaar_problem(n[:i] + d + n[i + 1:]) is not None
        for i in range(11):
            if n[i] != n[i + 1]:
                assert ids.aadhaar_problem(n[:i] + n[i + 1] + n[i] + n[i + 2:]) is not None


@pytest.mark.parametrize("number", ["123412341234", "0234 1234 1234", "23412341234", "2341234123456", ""])
def test_aadhaar_format(number):
    assert ids.aadhaar_problem(ids.normalise_number(number)) == "AADHAAR_FORMAT_INVALID"


@pytest.mark.parametrize(
    "number, name, expected",
    [
        ("ABCPS1234K", "Ravi Sharma", None),
        ("ABCPS1234K", "Sharma Ravi", None),             # surname first
        ("ABCPR1234K", "Ravi", None),                    # single name
        ("ABCPK1234K", "Ravi Sharma", "PAN_INITIAL_MISMATCH"),
        ("ABCCS1234K", "Ravi Sharma", "PAN_NOT_INDIVIDUAL"),
        ("ABCXS1234K", "Ravi Sharma", "PAN_FORMAT_INVALID"),  # X is no holder type
        ("ABCPS12345", "Ravi Sharma", "PAN_FORMAT_INVALID"),
        ("ABCPS1234K", None, None),                      # no name to compare with
    ],
)
def test_pan_rules(number, name, expected):
    assert ids.pan_problem(number, name) == expected


def test_passport_and_licence_formats():
    assert ids.passport_problem("R1064545") is None
    assert ids.passport_problem("1R064545") == "PASSPORT_FORMAT_INVALID"
    assert ids.licence_problem("MH1220190001234") is None
    assert ids.licence_problem("XX1220190001234") == "LICENCE_FORMAT_INVALID"
    assert ids.licence_problem("MH12201900012") == "LICENCE_FORMAT_INVALID"


def test_repair_fixes_look_alikes_by_position_only():
    assert ids.repair_number("A8CPS I234K", "pan") == ("ABCPS1234K", True)
    assert ids.repair_number("ABCPS1234K", "pan") == ("ABCPS1234K", False)
    assert ids.repair_number("2O41 2341 234S", "aadhaar") == ("204123412345", True)
    assert ids.repair_number("ABCPS123", "pan") == ("ABCPS123", False)  # wrong length: left alone


@pytest.mark.parametrize(
    "label, kind",
    [("Aadhaar Card", "aadhaar"), ("PAN Card", "pan"), ("Passport", "passport"), ("Driving License", "driving_license"),
     ("indian passport", "passport"), ("Company letter", None), (None, None)],
)
def test_doc_kind(label, kind):
    assert ids.doc_kind(label) == kind


def test_generated_numbers_pass_their_own_rules():
    rng = random.Random(1)
    for _ in range(300):
        for kind, number, name in (
            ("aadhaar", ids.make_aadhaar(rng), None),
            ("pan", ids.make_pan(rng, "Kulkarni"), "Asha Kulkarni"),
            ("passport", ids.make_passport(rng), None),
            ("driving_license", ids.make_driving_licence(rng), None),
        ):
            assert ids.number_problem(kind, ids.normalise_number(number), name) is None
