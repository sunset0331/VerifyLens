"""The end-to-end test set: right files, valid identities, and the verdict each kind should get."""

import json
from datetime import date

from PIL import Image

from src.decision.id_numbers import aadhaar_problem, normalise_number, pan_problem
from src.evaluation import e2e_cases as e2e

TODAY = date(2026, 12, 21)


def _faces(root, people=12):
    for p in range(people):
        folder = root / f"Person_{p:02d}"
        folder.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (250, 250), (10 * p, 20 * i, 90)).save(folder / f"Person_{p:02d}_{i + 1:04d}.jpg")
    (root / "Only_One").mkdir()
    Image.new("RGB", (250, 250)).save(root / "Only_One" / "Only_One_0001.jpg")
    return root


def test_smoke_set_has_one_application_of_each_kind(tmp_path):
    cases = e2e.build(_faces(tmp_path / "lfw"), tmp_path / "out", size="smoke", today=TODAY)
    assert [c["kind"] for c in cases] == list(e2e.KINDS)
    for c in cases:
        for path in c["files"].values():
            assert Image.open(tmp_path / "out" / path).size[0] > 400
        assert sorted(c["order"]) == ["aadhaar", "pan"]
        assert c["faces"]["card"] != "Only_One"
    written = [json.loads(line) for line in (tmp_path / "out" / "cases.jsonl").read_text().splitlines()]
    assert written == cases


def test_identities_are_valid_except_where_broken_on_purpose(tmp_path):
    cases = {c["kind"]: c for c in e2e.build(_faces(tmp_path / "lfw"), tmp_path / "out", size="smoke", today=TODAY)}
    for kind, c in cases.items():
        aadhaar, pan = c["gold"]["aadhaar"], c["gold"]["pan"]
        assert pan_problem(normalise_number(pan["doc_number"]), pan["name"]) is None
        problem = aadhaar_problem(normalise_number(aadhaar["doc_number"]))
        assert (problem == "AADHAAR_CHECKSUM_INVALID") if kind == "bad_checksum" else problem is None


def test_expected_verdicts_follow_the_decision_rules(tmp_path):
    cases = {c["kind"]: c for c in e2e.build(_faces(tmp_path / "lfw"), tmp_path / "out", size="smoke", today=TODAY)}
    assert cases["genuine"]["expected_verdict"] == "APPROVED" and cases["genuine"]["expected_reasons"] == []
    assert cases["face_impostor"]["expected_reasons"] == ["FACE_MISMATCH"]
    assert cases["underage"]["expected_reasons"] == ["UNDERAGE_CONFIRMED"]
    assert cases["bad_checksum"]["expected_verdict"] == "MANUAL_REVIEW"
    assert cases["name_mismatch"]["expected_verdict"] in ("REJECTED", "MANUAL_REVIEW")
    assert cases["face_impostor"]["faces"]["card"] != cases["face_impostor"]["faces"]["selfie"]


def test_one_changed_digit_always_breaks_the_check_digit():
    import random

    rng = random.Random(0)
    for _ in range(200):
        number = e2e.ids.make_aadhaar(rng)
        broken = e2e.break_check_digit(number, rng)
        assert broken[0] == number[0] and aadhaar_problem(normalise_number(broken)) == "AADHAAR_CHECKSUM_INVALID"


def test_cards_come_in_turns_from_every_kind():
    from src.evaluation.e2e_cases import cards_in_turns

    cases = [{"id": f"{k}{i}", "kind": k} for k in ("genuine", "underage") for i in range(3)]
    cards = cards_in_turns(cases, 5)
    assert [(c["id"], kind) for c, kind in cards] == [
        ("genuine0", "aadhaar"), ("genuine0", "pan"), ("underage0", "aadhaar"), ("underage0", "pan"), ("genuine1", "aadhaar")]
