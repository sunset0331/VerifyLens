"""Scoring an end-to-end run from cases and server responses (no models)."""

from src.decision.id_numbers import normalise_number
from src.evaluation import e2e_report as rep

AADHAAR = {"name": "Nitesh Dar", "dob": "11/01/1969", "doc_number": "8004 8126 9534", "doc_type": "Aadhaar Card"}
PAN = {"name": "Nitesh Dar", "dob": "11/01/1969", "doc_number": "BWHPD1138F", "doc_type": "PAN Card"}


def _case(cid, kind, expected, order=("aadhaar", "pan")):
    return {"id": cid, "kind": kind, "order": list(order), "gold": {"aadhaar": AADHAAR, "pan": PAN},
            "expected_verdict": expected}


def _response(cid, verdict, reasons=(), face=0.8, first=None, second=None, doc_type="aadhaar", ms=1000.0):
    masked = {**AADHAAR, "doc_number": "XXXX XXXX " + normalise_number(AADHAAR["doc_number"])[-4:]}
    body = {"status": "success", "verdict": verdict, "reasons": [{"code": c} for c in reasons],
            "extracted_fields": first or masked, "second_document_fields": second or PAN, "doc_type": doc_type,
            "face_score": face, "timings_ms": {"doc1_llm": ms / 2, "total": ms}}
    return {"id": cid, "status_code": 200, "client_ms": ms, "body": body}


def test_verdicts_fields_faces_and_time_are_scored():
    cases = [_case("a", "genuine", "APPROVED"), _case("b", "genuine", "APPROVED"),
             _case("c", "face_impostor", "REJECTED"), _case("d", "bad_checksum", "MANUAL_REVIEW")]
    responses = [
        _response("a", "APPROVED"),
        _response("b", "MANUAL_REVIEW", ["NAME_DIFFERS"], second={**PAN, "name": "Nitesh Darr"}, doc_type="pan"),
        _response("c", "REJECTED", ["FACE_MISMATCH"], face=0.1),
        {"id": "d", "status_code": 500, "client_ms": 50.0, "body": {"status": "error", "verdict": "MANUAL_REVIEW"}},
    ]
    m = rep.summarise(cases, responses, cold_start_ms=9000.0)
    assert m["applications"] == 4 and m["errors"] == 1
    genuine = m["by_kind"]["genuine"]
    assert genuine["approved"]["k"] == 1 and genuine["held_up_by"] == {"NAME_DIFFERS": 1}
    assert m["by_kind"]["face_impostor"]["expected_reason_found"]["k"] == 1
    assert m["by_kind"]["bad_checksum"]["verdicts"] == {"ERROR": 1}
    assert m["by_kind"]["bad_checksum"]["not_approved"]["k"] == 0  # an error is not a catch
    # The masked Aadhaar number counts as read when its last four digits match.
    assert m["fields_via_api"]["aadhaar"]["doc_number"]["k"] == 3
    assert m["fields_via_api"]["pan"]["name"]["k"] == 2
    assert m["classifier_first_document"]["k"] == 2
    assert m["face"]["different_person"]["p50"] == 0.1 and m["face"]["same_person"]["not_detected"] == 1
    assert m["latency_ms"]["cold_start"] == 9000.0 and m["latency_ms"]["steps"]["total"]["n"] == 3
    text = rep.markdown(m, {"commit": "abc1234"})
    assert "| genuine | 2 | 1 | 1 | 0 |" in text and "abc1234" in text


def test_separator_comparison_is_summarised_per_join():
    def row(join, ok):
        fields = {f: ok for f in rep.FIELDS}
        return {"join": join, "score": {"all_fields": ok, "fields": fields, "valid_json": True}, "llm_ms": 100.0}

    m = rep.summarise([], [], ablation=[row(" ", False), row(" ", True), row(" | ", True), row(" | ", True)])
    sep = m["separator_comparison"]
    assert sep[" "]["all_four"]["k"] == 1 and sep[" | "]["all_four"]["k"] == 2
    assert "joined with spaces" in rep.markdown(m)


def test_percentile_interpolates():
    assert rep.percentile([1, 2, 3, 4], 50) == 2.5 and rep.percentile([], 50) is None


def test_document_type_line_names_its_source():
    cases = [_case("a", "genuine", "APPROVED")]
    text_only = rep.summarise(cases, [_response("a", "APPROVED")], cold_start_ms=1.0)
    assert text_only["document_type_from"] == "text"
    assert "Document type read from the text (no image classifier) right about the first card" in rep.markdown(text_only, {})
    with_clip = _response("a", "APPROVED")
    with_clip["body"]["doc_scores"] = {"aadhaar": 0.3, "pan": 0.2}
    m = rep.summarise(cases, [with_clip], cold_start_ms=1.0)
    assert m["document_type_from"] == "clip" and "Image classifier (CLIP) right about" in rep.markdown(m, {})
