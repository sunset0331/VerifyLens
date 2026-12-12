"""
src/document/hybrid/merger.py
-----------------------------
Merges OCR+LoRA extraction result with VLM doc_type classification.
"""

from typing import Optional
import json

from src.document.schema import ExtractionResult, DocumentFields

def merge(
    ocr_result: ExtractionResult,
    vlm_doc_type: Optional[str],
    vlm_latency_ms: float,
    total_latency_ms: float,
) -> ExtractionResult:
    """
    Merges VLM classification with OCR+LoRA extraction.
    
    Rules:
    - name, dob, doc_number, gender, address come from OCR+LoRA.
    - doc_type comes from VLM.
    - If VLM classification fails (vlm_doc_type is None), preserve the VLM doc_type as None (or fallback to OCR? 
      "If OCR+LoRA fails: preserve the VLM doc_type if available. If VLM classification fails: doc_type = null").
    """
    # Create a new fields object with OCR data
    fields = DocumentFields(
        name=ocr_result.fields.name,
        dob=ocr_result.fields.dob,
        doc_number=ocr_result.fields.doc_number,
        gender=ocr_result.fields.gender,
        address=ocr_result.fields.address,
        doc_type=vlm_doc_type if vlm_doc_type is not None else None
    )

    # If the OCR+LLM step failed completely (all fields None), vlm_doc_type is still kept.

    # Latency: ocr_result.latency_ms covers only the LLM generation step, not OCR.
    # The hybrid extractor measures end-to-end time itself.

    # Modify raw output to reflect the merge for debugging
    try:
        merged_raw = fields.model_dump()
        raw_output_str = json.dumps(merged_raw)
    except Exception:
        raw_output_str = "{}"

    # json_valid is taken from the OCR+LLM step: did the LLM return parseable JSON.
    # The merged fields are always schema-shaped. gender and address stay in the
    # schema; the benchmark reporter treats them as non-discriminative fields.

    return ExtractionResult(
        fields=fields,
        extraction_mode="hybrid",
        model="Hybrid(Qwen2.5-VL + Qwen2.5-1.5B-LoRA)",
        base_model=ocr_result.base_model, # Track the base model used by OCR
        adapter_loaded=ocr_result.adapter_loaded,
        json_valid=ocr_result.json_valid, # Consider the OCR JSON validity as the primary structure validity
        extractor_fallback=ocr_result.extractor_fallback,
        latency_ms=total_latency_ms,
        parse_error=ocr_result.parse_error,
        raw_output=raw_output_str,
    )
