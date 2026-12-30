"""API tests: the real server and pipeline with stand-in models."""

import io
import json

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api import server  # noqa: E402
from src.api.pipeline import pipeline  # noqa: E402
from src.decision.id_numbers import verhoeff_check_digit  # noqa: E402
from src.document.schema import DocumentFields, ExtractionResult  # noqa: E402

BODY = "23412341234"
NUMBER = BODY + verhoeff_check_digit(BODY)
AADHAAR = {"name": "Ravi Sharma", "dob": "09/05/1992", "doc_number": NUMBER, "doc_type": "Aadhaar Card"}
PAN = {"name": "Sharma Ravi", "dob": "09/05/1992", "doc_number": "ABCPS1234K", "doc_type": "PAN Card"}


class Models:
    """Returns the queued documents in order, and one fixed face result."""

    model_name = "stand-in"

    def __init__(self, docs, face):
        self.docs, self.face = list(docs), face

    def classify(self, image):
        return "aadhaar card", {"aadhaar card": 1.0}

    def extract(self, image):
        doc = self.docs.pop(0)
        if isinstance(doc, Exception):
            raise doc
        return ExtractionResult(fields=DocumentFields(**doc), extraction_mode="ocr_llm", model="stand-in", json_valid=True)

    def verify_pipeline(self, *_):
        return self.face


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def post(monkeypatch, tmp_path):
    log = tmp_path / "decisions.jsonl"

    def _post(*docs, face=None, files=None):
        m = Models(docs, face or {"match": True, "score": 0.9, "error": None})
        for attr in ("_doc_classifier", "_extractor", "_face_detector", "_face_embedder", "_face_matcher"):
            monkeypatch.setattr(pipeline, attr, m)
        monkeypatch.setattr(pipeline.config.api, "audit_log", str(log))
        files = files or {"id_image": _png(), "selfie_image": _png(), **({"second_id_image": _png()} if len(docs) > 1 else {})}
        return TestClient(server.app).post("/verify", files=files), log

    return _post


def test_valid_document_is_approved_with_a_masked_number(post):
    res, log = post(AADHAAR)
    body = res.json()
    assert res.status_code == 200 and body["verdict"] == "APPROVED" and body["reasons"] == []
    assert body["extracted_fields"]["doc_number"] == f"XXXX XXXX {NUMBER[-4:]}"
    assert NUMBER not in res.text
    record = json.loads(log.read_text())
    assert record["decision_id"] == body["decision_id"] and "Ravi" not in log.read_text()


def test_invalid_number_goes_to_review_even_with_a_matching_face(post):
    body = post({**AADHAAR, "doc_number": "234123412341"})[0].json()
    assert body["verdict"] == "MANUAL_REVIEW"
    assert [r["code"] for r in body["reasons"]] == ["AADHAAR_CHECKSUM_INVALID"]


def test_two_documents_are_cross_checked(post):
    assert post(AADHAAR, PAN)[0].json()["verdict"] == "APPROVED"
    body = post(AADHAAR, {**PAN, "name": "Suresh Verma", "doc_number": "ABCPV1234K"})[0].json()
    assert body["verdict"] == "REJECTED" and body["second_document_fields"]["name"] == "Suresh Verma"


def test_no_face_found_is_a_review_not_a_rejection(post):
    body = post(AADHAAR, face={"match": False, "score": 0.0, "error": "No face detected in image 2"})[0].json()
    assert body["verdict"] == "MANUAL_REVIEW" and body["face_match"] is False and body["face_score"] is None


def test_a_server_failure_never_rejects_or_leaks(post):
    res, _ = post(RuntimeError(f"bad value {NUMBER}"))
    assert res.status_code == 500 and res.json()["verdict"] == "MANUAL_REVIEW"
    assert res.json()["reasons"][0]["code"] == "SYSTEM_ERROR" and NUMBER not in res.text


def test_bad_uploads_are_client_errors(post, monkeypatch):
    res, _ = post(AADHAAR, files={"id_image": b"not an image", "selfie_image": _png()})
    assert res.status_code == 400 and "id_image" in res.json()["detail"]
    monkeypatch.setattr(server.config.api, "max_image_size_mb", 0)
    assert post(AADHAAR)[0].status_code == 413


def test_response_reports_time_per_step(post, monkeypatch):
    monkeypatch.setattr(pipeline.config.extraction, "doc_classifier", "clip")
    body = post(AADHAAR, PAN)[0].json()
    steps = body["timings_ms"]
    assert {"doc1_classify", "doc2_classify", "face", "decision", "total"} <= steps.keys()
    assert all(isinstance(ms, float) and ms >= 0 for ms in steps.values())


def test_without_a_classifier_the_type_comes_from_the_text(post, monkeypatch):
    monkeypatch.setattr(pipeline.config.extraction, "doc_classifier", "none")
    body = post(AADHAAR, PAN)[0].json()
    assert body["verdict"] == "APPROVED" and body["doc_type"] == "aadhaar" and body["doc_scores"] is None
    assert body["extracted_fields"]["doc_number"] == f"XXXX XXXX {NUMBER[-4:]}"   # still masked
    assert not any(step.endswith("_classify") for step in body["timings_ms"])


def test_classifier_setting_comes_from_the_environment(monkeypatch):
    from src.utils.config import load_config

    assert load_config().extraction.doc_classifier == "none"   # CLIP is off unless asked for
    monkeypatch.setenv("VERIFYLENS_DOC_CLASSIFIER", "clip")
    assert load_config().extraction.doc_classifier == "clip"
