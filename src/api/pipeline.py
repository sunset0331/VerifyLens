"""
api/pipeline.py
---------------
End-to-end Verification Pipeline that orchestrates all ML models.

Extraction mode is controlled by config.extraction.mode:
  "ocr_llm"  →  OCRLLMExtractor  (Approach 1: image → PaddleOCR → text LLM → JSON)
  "vlm"      →  VLMExtractor     (Approach 2: image → VLM → JSON)

Face verification is independent of the extraction mode. The verdict comes from
the rule-based decision engine (src/decision/engine.py), with reason codes.

Model libraries are imported on first use, so the server starts (and its tests
run) without loading them.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional

from PIL import Image

from src.decision import audit
from src.decision.engine import FaceSignal, Policy, decide
from src.decision.id_numbers import doc_kind
from src.decision.masking import mask_fields
from src.utils.config import config


class VerificationPipeline:
    """
    Singleton orchestrator for all ML models.
    Lazy-loads models on first request to speed up server boot time.

    Document extraction is routed via extraction_mode:
      "ocr_llm"  →  OCRLLMExtractor  (Approach 1)
      "vlm"      →  VLMExtractor     (Approach 2)

    The extraction mode is read from config at first call to
    _init_document_models().  To switch modes, restart the server.
    """

    def __init__(self):
        self._doc_classifier = None
        self._extractor = None           # DocumentExtractor (OCRLLMExtractor or VLMExtractor)
        self._face_detector = None
        self._face_embedder = None
        self._face_matcher = None
        self._threads_set = False
        self.config = config
        # One face threshold for the whole service: the matcher's and the policy's.
        self.policy = Policy(face_approve_from=config.face.similarity_threshold)

    def _uses_classifier(self) -> bool:
        return self.config.extraction.doc_classifier.strip().lower() != "none"

    def _init_document_models(self):
        if not self._threads_set:
            from src.utils.runtime import apply_cpu_threads

            apply_cpu_threads(self.config.runtime.cpu_threads)
            self._threads_set = True
        if self._uses_classifier() and not self._doc_classifier:
            from src.document.classifier import DocumentClassifier

            self._doc_classifier = DocumentClassifier()
        if not self._extractor:
            from src.document.extractor_router import get_extractor

            ex = self.config.extraction
            print(f"[Pipeline] Initializing document extractor: mode='{ex.mode}'")
            # Pass the configured models through; before, the router always used its defaults.
            self._extractor = get_extractor(
                mode=ex.mode,
                vlm_model=ex.vlm_model,
                vlm_max_new_tokens=ex.vlm_max_new_tokens,
                vlm_temperature=ex.vlm_temperature,
                vlm_resize_max_px=ex.vlm_resize_max_px,
                ocr_llm_model=ex.ocr_llm_model,
                ocr_llm_adapter_path=ex.ocr_llm_adapter_path,
                ocr_llm_max_tokens=ex.ocr_llm_max_tokens,
                hf_model=ex.hf_model,
                hf_adapter=ex.hf_adapter or None,
                gguf_model=ex.gguf_model or None,
                cpu_threads=self.config.runtime.cpu_threads,
            )
            print(f"[Pipeline] Document extractor ready: {self._extractor.model_name}")

    def _init_face_models(self):
        if not self._face_detector:
            from src.face.detector import FaceDetector

            self._face_detector = FaceDetector()
        if not self._face_embedder:
            from src.face.embedder import FaceEmbedder

            self._face_embedder = FaceEmbedder()
        if not self._face_matcher:
            from src.face.matcher import FaceMatcher

            self._face_matcher = FaceMatcher()

    def _read_document(self, image: Image.Image) -> Dict[str, Any]:
        """Classify one ID image (if a classifier is configured) and extract its fields, timing each step.

        Without a classifier the document type is the language model's reading of the
        text, which the end-to-end test found right on 97-100 % of cards against CLIP's
        59 %.
        """
        classify_ms, scores, detected_type = None, None, None
        if self._uses_classifier():
            t0 = time.perf_counter()
            detected_type, scores = self._doc_classifier.classify(image)
            classify_ms = _ms_since(t0)
        extraction = self._extractor.extract(image)
        fields = extraction.fields.to_dict()
        if not self._uses_classifier():
            detected_type = doc_kind(fields.get("doc_type"))
        timings = {"classify": classify_ms, "ocr": extraction.ocr_latency_ms, "llm": extraction.latency_ms}
        return {"detected_type": detected_type, "scores": scores, "extraction": extraction,
                "fields": fields, "timings": timings}

    def _compare_faces(self, id_image: Image.Image, selfie_image: Image.Image) -> Dict[str, Any]:
        t0 = time.perf_counter()
        face = self._face_matcher.verify_pipeline(self._face_detector, self._face_embedder, id_image, selfie_image)
        return {**face, "ms": _ms_since(t0)}

    async def run(
        self,
        id_image: Image.Image,
        selfie_image: Image.Image,
        second_id_image: Optional[Image.Image] = None,
    ) -> Dict[str, Any]:
        """
        Run the full KYC pipeline on one or two ID documents and a selfie.

        Returns the fields of VerificationResponse. Aadhaar numbers are masked in
        everything returned; the selfie is compared with the first document.
        """
        loop = asyncio.get_running_loop()
        self._init_document_models()
        self._init_face_models()
        start = time.perf_counter()

        # Face comparison runs alongside document reading; the two documents are read
        # one after the other because they share one model.
        face_task = loop.run_in_executor(None, self._compare_faces, id_image, selfie_image)
        first = await loop.run_in_executor(None, self._read_document, id_image)
        second = await loop.run_in_executor(None, self._read_document, second_id_image) if second_id_image else None
        face = await face_task

        documents = [{**d["fields"], "detected_type": d["detected_type"], "ocr_text": d["extraction"].ocr_text}
                     for d in (first, second) if d]
        detected = face.get("error") is None
        face_score = face.get("score") if detected else None
        t0 = time.perf_counter()
        decision = decide(documents, FaceSignal(detected=detected, score=face_score), self.policy)
        audit.append(decision.audit_record(), self.config.api.audit_log)
        timings = {f"doc{i}_{step}": ms for i, d in enumerate((first, second), start=1) if d
                   for step, ms in d["timings"].items() if ms is not None}
        timings.update(face=face["ms"], decision=_ms_since(t0), total=_ms_since(start))

        extraction = first["extraction"]
        return {
            "status": "success",
            "verdict": decision.verdict,
            "decision_id": decision.decision_id,
            "reasons": [r.to_dict() for r in decision.reasons],
            "checks": decision.checks,
            "confidence": face_score or 0.0,
            "doc_type": first["detected_type"],
            "doc_scores": first["scores"],
            "extracted_fields": mask_fields(first["fields"], first["detected_type"]),
            "second_document_fields": mask_fields(second["fields"], second["detected_type"]) if second else None,
            # Extraction transparency fields (first document)
            "extraction_mode": extraction.extraction_mode,
            "extractor_fallback": extraction.extractor_fallback,
            "model_used": extraction.model,
            "extraction_json_valid": extraction.json_valid,
            "extraction_latency_ms": extraction.latency_ms,
            "extraction_error": extraction.error,
            # Face
            "face_match": detected and face_score >= self.policy.face_approve_from,
            "face_score": face_score,
            "error_message": face.get("error"),
            # Milliseconds per step; the face step runs alongside the documents, so the
            # steps add up to more than "total".
            "timings_ms": timings,
        }


def _ms_since(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


pipeline = VerificationPipeline()

