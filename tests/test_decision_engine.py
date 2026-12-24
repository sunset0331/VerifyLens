"""Tests for the decision engine, date handling and masking."""

import json
from datetime import date

import pytest

from src.decision.dates import age_on, parse_dob
from src.decision.engine import APPROVED, REJECTED, REVIEW, FaceSignal, Policy, decide
from src.decision.id_numbers import verhoeff_check_digit
from src.decision.masking import mask_fields, mask_text
from src.decision.reasons import CATALOGUE

TODAY = date(2026, 12, 16)
GOOD_FACE = FaceSignal(True, 0.82)
BODY = "23412341234"
AADHAAR = {"name": "Ravi Kumar Sharma", "dob": "09/05/1992", "doc_number": BODY + verhoeff_check_digit(BODY),
           "doc_type": "Aadhaar Card", "gender": "Male"}
PAN = {"name": "RAVI SHARMA", "dob": "09/05/1992", "doc_number": "ABCPS1234K", "doc_type": "PAN Card", "gender": None}


def run(*docs, face=GOOD_FACE):
    d = decide(docs, face, today=TODAY)
    return d.verdict, {r.code for r in d.reasons}


def test_good_applications_are_approved():
    assert run(AADHAAR) == (APPROVED, set())
    assert run(AADHAAR, PAN) == (APPROVED, set())


@pytest.mark.parametrize(
    "change, verdict, code",
    [
        ({"doc_number": "234123412341"}, REVIEW, "AADHAAR_CHECKSUM_INVALID"),
        ({"doc_number": "1234"}, REVIEW, "AADHAAR_FORMAT_INVALID"),
        ({"doc_number": None}, REVIEW, "DOC_NUMBER_MISSING"),
        ({"name": None}, REVIEW, "NAME_MISSING"),
        ({"dob": None}, REVIEW, "DOB_MISSING"),
        ({"dob": "31/02/1990"}, REVIEW, "DOB_INVALID"),
        ({"dob": "01/01/2030"}, REVIEW, "DOB_INVALID"),
        ({"dob": "01/01/2012"}, REVIEW, "UNDERAGE"),
        ({"doc_type": "Library card"}, REVIEW, "DOC_TYPE_UNKNOWN"),
    ],
)
def test_document_problems(change, verdict, code):
    assert run({**AADHAAR, **change}) == (verdict, {code})


def test_a_matching_face_no_longer_approves_an_invalid_id():
    bad = {**AADHAAR, "doc_number": "234123412341"}
    assert run(bad, face=FaceSignal(True, 0.99))[0] == REVIEW


def test_face_outcomes():
    assert run(AADHAAR, face=FaceSignal(False)) == (REVIEW, {"FACE_NOT_DETECTED"})
    assert run(AADHAAR, face=FaceSignal(True, 0.55)) == (REVIEW, {"FACE_UNCERTAIN"})
    assert run(AADHAAR, face=FaceSignal(True, 0.10)) == (REJECTED, {"FACE_MISMATCH"})


def test_two_document_checks():
    assert run(AADHAAR, {**PAN, "name": "Suresh Verma", "doc_number": "ABCPV1234K"}) == (REJECTED, {"NAME_MISMATCH"})
    assert run({**AADHAAR, "name": "Ramesh Sharma"}, {**PAN, "name": "Rakesh Sharma"}) == (REVIEW, {"NAME_DIFFERS"})
    assert run(AADHAAR, {**PAN, "dob": "09/05/1993"}) == (REVIEW, {"DOB_MISMATCH"})
    assert run(AADHAAR, {**PAN, "gender": "Female"}) == (REVIEW, {"GENDER_MISMATCH"})
    assert run(AADHAAR, AADHAAR) == (REVIEW, {"SAME_DOCUMENT_TWICE"})


def test_only_two_agreeing_documents_reject_for_age():
    young = "01/01/2012"
    assert run({**AADHAAR, "dob": young}, {**PAN, "dob": young}) == (REJECTED, {"UNDERAGE_CONFIRMED"})
    assert run({**AADHAAR, "dob": young}, PAN) == (REVIEW, {"UNDERAGE", "DOB_MISMATCH"})


def test_look_alike_characters_are_repaired_and_recorded():
    assert run({**PAN, "doc_number": "A8CPS1Z34K"}) == (APPROVED, {"DOC_NUMBER_REPAIRED"})


def test_classifier_label_is_used_when_the_type_was_not_read():
    assert run({**AADHAAR, "doc_type": None, "detected_type": "aadhaar card"}) == (APPROVED, set())


def test_document_count_and_thresholds():
    with pytest.raises(ValueError):
        decide([], GOOD_FACE)
    strict = Policy(face_approve_from=0.9)
    assert decide([AADHAAR], GOOD_FACE, strict, TODAY).verdict == REVIEW


def test_audit_record_has_no_personal_data():
    record = json.dumps(decide([AADHAAR, PAN], GOOD_FACE, today=TODAY).audit_record())
    for secret in ("Ravi", "RAVI", "1992", AADHAAR["doc_number"], PAN["doc_number"], AADHAAR["doc_number"][-4:]):
        assert secret not in record


def test_every_reason_has_a_message():
    assert all(message.endswith(".") for _, message in CATALOGUE.values())


def test_dates():
    assert parse_dob("9-5-1992") == parse_dob("1992-05-09") == date(1992, 5, 9)
    assert parse_dob("May 1992") is None
    assert age_on(date(2008, 12, 17), TODAY) == 17 and age_on(date(2008, 12, 16), TODAY) == 18


def test_masking_hides_aadhaar_everywhere():
    number = AADHAAR["doc_number"]
    masked = mask_fields({**AADHAAR, "address": f"Flat 4, Pune 411001, UID {number[:4]} {number[4:8]} {number[8:]}"})
    assert masked["doc_number"] == f"XXXX XXXX {number[-4:]}"
    assert number[:8] not in json.dumps(masked).replace(" ", "") and "411001" in masked["address"]
    assert mask_fields(PAN)["doc_number"] == PAN["doc_number"]
    assert mask_fields({"doc_number": number, "doc_type": "PAN Card"})["doc_number"].startswith("XXXX")  # wrong type
    assert mask_fields({"doc_number": "2341 234", "doc_type": "Aadhaar Card"})["doc_number"] == "XXXX XXXX XXXX"
    # Any 12-digit run is masked, so a phone number with its country code is too: the safe direction.
    assert mask_text("Phone +91 98765 43210") == "Phone +XXXX XXXX 3210"
    assert mask_text("Pune 411001") == "Pune 411001" and mask_text(None) is None
