"""Values the reader returns must be printed on the document."""

from src.decision.engine import FaceSignal, decide
from src.decision.id_numbers import verhoeff_check_digit
from src.decision.text_check import dob_in_text, name_in_text, number_in_text, text_problems

BODY = "33301130861"
VALID = BODY + verhoeff_check_digit(BODY)
TEXT = f"Government of India | Darpan Bansal | DOB:16/05/1993 | Male | {VALID[:4]} {VALID[4:8]} {VALID[8:]}"
DOC = {"name": "Darpan Bansal", "dob": "16/05/1993", "doc_number": VALID, "doc_type": "Aadhaar Card"}


def test_values_copied_from_the_text_pass():
    assert text_problems(DOC, TEXT) == []


def test_a_rewritten_surname_is_caught_word_by_word():
    assert not name_in_text("Chadda Ravi", "Name: Ravi Chad")
    assert name_in_text("RAVI CHAD", "Name: Ravi Chad")


def test_a_changed_number_is_caught_even_when_it_is_valid():
    body = "23330113011"
    other = body + verhoeff_check_digit(body)  # a different number with a valid check digit
    assert text_problems({**DOC, "doc_number": other}, TEXT) == ["NUMBER_NOT_IN_TEXT"]


def test_look_alike_characters_and_spacing_do_not_count_as_changes():
    assert number_in_text("ABCPS1234K", "PAN: ABCP5 I234K")
    assert number_in_text(VALID, TEXT.replace(VALID[:4], VALID[:4].replace("0", "O")))


def test_dates_match_on_digits_whatever_the_separator_or_padding():
    assert dob_in_text("16/05/1993", "DOB 16-05-1993")
    assert dob_in_text("16/5/1993", "DOB:16/05/1993")
    assert not dob_in_text("16/05/1994", "DOB:16/05/1993")


def test_missing_fields_are_left_to_their_own_reasons():
    assert text_problems({"name": None, "dob": None, "doc_number": None}, TEXT) == []


def test_engine_sends_a_changed_number_to_review_and_ignores_text_when_absent():
    body = "23330113011"
    changed = {**DOC, "doc_number": body + verhoeff_check_digit(body)}
    with_text = decide([{**changed, "ocr_text": TEXT}], FaceSignal(True, 0.9))
    assert with_text.verdict == "MANUAL_REVIEW" and [r.code for r in with_text.reasons] == ["NUMBER_NOT_IN_TEXT"]
    assert decide([changed], FaceSignal(True, 0.9)).verdict == "APPROVED"  # no text, no check
