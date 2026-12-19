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
from typing import Any, Dict, Optional

from PIL import Image

from src.decision import audit
from src.decision.engine import FaceSignal, Policy, decide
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
        self.config = config
        # One face threshold for the whole service: the matcher's and the policy's.
        self.policy = Policy(face_approve_from=config.face.similarity_threshold)

    def _init_document_models(self):
        if not self._doc_classifier:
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
        """Classify one ID image and extract its fields."""
        detected_type, scores = self._doc_classifier.classify(image)
        extraction = self._extractor.extract(image)
        return {"detected_type": detected_type, "scores": scores, "extraction": extraction,
                "fields": extraction.fields.to_dict()}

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

        # Face comparison runs alongside document reading; the two documents are read
        # one after the other because they share one model.
        face_task = loop.run_in_executor(
            None, self._face_matcher.verify_pipeline, self._face_detector, self._face_embedder, id_image, selfie_image
        )
        first = await loop.run_in_executor(None, self._read_document, id_image)
        second = await loop.run_in_executor(None, self._read_document, second_id_image) if second_id_image else None
        face = await face_task

        documents = [{**d["fields"], "detected_type": d["detected_type"]} for d in (first, second) if d]
        detected = face.get("error") is None
        face_score = face.get("score") if detected else None
        decision = decide(documents, FaceSignal(detected=detected, score=face_score), self.policy)
        audit.append(decision.audit_record(), self.config.api.audit_log)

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
        }


pipeline = VerificationPipeline()

