"""Tests for the extraction scorer (src/training/scoring.py)."""

import pytest

from src.training import scoring as sc


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"name": "Asha Rao"}', {"name": "Asha Rao"}),
        ('```json\n{"dob": "01/02/1990"}\n```', {"dob": "01/02/1990"}),
        ('Here you go: {"doc_type": "PAN Card"} done', {"doc_type": "PAN Card"}),
        ("not json", None),
        ("[1, 2]", None),
        ("", None),
    ],
)
def test_parse_json_output(raw, expected):
    assert sc.parse_json_output(raw) == expected


def test_normalise_dob_handles_padding_and_separators():
    assert sc.normalise("dob", "9/9/1997") == "09/09/1997"
    assert sc.normalise("dob", "09-09-1997") == "09/09/1997"
    assert sc.normalise("dob", "09.09.1997") == "09/09/1997"
    assert sc.normalise("dob", "Sept 1997") == "sept 1997"


def test_normalise_doc_number_ignores_spaces_hyphens_and_case():
    assert sc.normalise("doc_number", "1234 5678 9012") == sc.normalise("doc_number", "123456789012")
    assert sc.normalise("doc_number", "abcde1234f") == sc.normalise("doc_number", "ABCDE1234F")
    assert sc.normalise("doc_number", "MH-12-2019") == "mh122019"


def test_normalise_name_collapses_whitespace_only():
    assert sc.normalise("name", "  Asha   RAO ") == "asha rao"
    assert sc.normalise("name", "Asha Rao") != sc.normalise("name", "Asha Roa")


def test_field_correct_missing_or_none():
    gold = {"name": "Asha Rao"}
    assert sc.field_correct(None, gold, "name") is False
    assert sc.field_correct({}, gold, "name") is False
    assert sc.field_correct({"name": None}, gold, "name") is False
    assert sc.field_correct({"name": "asha rao"}, gold, "name") is True


def test_wilson_interval():
    assert sc.wilson(0, 0) == (0.0, 0.0)
    lo, hi = sc.wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35
    lo, hi = sc.wilson(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.8
    lo, hi = sc.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def _rows():
    gold = {"name": "Asha Rao", "dob": "01/02/1990", "doc_number": "1234 5678 9012", "doc_type": "Aadhaar Card"}
    good = dict(gold, doc_number="123456789012")
    half = dict(gold, name="Asha")
    return [
        {"meta": {"doc_kind": "aadhaar"}, "score": sc.score_row(good, gold)},
        {"meta": {"doc_kind": "aadhaar"}, "score": sc.score_row(half, gold)},
        {"meta": {"doc_kind": "pan"}, "score": sc.score_row(None, gold)},
    ]


def test_summarise_counts():
    s = sc.summarise(_rows())
    assert s["n"] == 3
    assert s["valid_json"]["k"] == 2
    assert s["all_fields_exact"]["k"] == 1
    assert s["per_field"]["name"]["k"] == 1
    assert s["per_field"]["doc_number"]["k"] == 2
    assert s["by_doc_kind"]["aadhaar"]["n"] == 2
    assert s["by_doc_kind"]["pan"]["all_fields_exact"]["k"] == 0


def test_markdown_report_has_every_system_and_split():
    s = sc.summarise(_rows())
    md = sc.markdown_report({"base": {"test_unseen": s}, "lora": {"test_unseen": s}})
    assert "| test_unseen | 3 |" in md
    assert "base" in md and "lora" in md
    assert "## Per field: test_unseen" in md
