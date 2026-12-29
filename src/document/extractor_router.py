"""
src/document/extractor_router.py
----------------------------------
Factory that selects and returns the appropriate DocumentExtractor
based on the configured extraction_mode.

Supported modes
---------------
  "ocr_llm"  →  OCRLLMExtractor  (Approach 1: image → OCR → text LLM → JSON)
  "vlm"      →  VLMExtractor     (Approach 2: image → VLM → JSON)
  "hybrid"   →  HybridExtractor  (Approach 3: VLM doc_type + OCR+LoRA text)
  "ocr_llm_hf" → HFOCRLLMExtractor (Approach 1 on PyTorch/Transformers with a PEFT
                 adapter: Linux, Docker, CUDA)
  "ocr_llm_gguf" → GGUFOCRLLMExtractor (Approach 1 on llama.cpp: the fine-tuned model
                 merged into one GGUF file, for CPU serving)

"ocr_llm", "vlm" and "hybrid" use Apple MLX and run only on Apple Silicon.

Usage
-----
    from src.document.extractor_router import get_extractor
    extractor = get_extractor(mode="vlm")
    result = extractor.extract(pil_image)

The router performs lazy imports so that loading Qwen2.5 (text) does not
incur the cost of loading Qwen2.5-VL and vice versa.
"""

from __future__ import annotations

from typing import Optional

from src.document.base_extractor import DocumentExtractor

SUPPORTED_MODES = ("ocr_llm", "vlm", "hybrid", "ocr_llm_hf", "ocr_llm_gguf")


def get_extractor(
    mode: str,
    *,
    vlm_model: Optional[str] = None,
    vlm_max_new_tokens: int = 256,
    vlm_temperature: float = 0.0,
    vlm_resize_max_px: int = 1120,
    ocr_llm_model: Optional[str] = None,
    ocr_llm_adapter_path: Optional[str] = None,
    ocr_llm_max_tokens: int = 128,
    hf_model: Optional[str] = None,
    hf_adapter: Optional[str] = None,
    gguf_model: Optional[str] = None,
    cpu_threads: int = 0,
) -> DocumentExtractor:
    """
    Instantiate and return the extractor for the requested mode.

    Parameters
    ----------
    mode : str
        "ocr_llm", "vlm", or "hybrid".
    vlm_model : str, optional
        Override the default VLM model path.
    ocr_llm_model : str, optional
        Override the default OCR+LLM model path.
    ocr_llm_adapter_path : str, optional
        Override the LoRA adapter path for Approach 1.
    ... (other kwargs forwarded to the selected extractor)

    Returns
    -------
    DocumentExtractor
        Fully initialized extractor, ready to call .extract(image).

    Raises
    ------
    ValueError
        If mode is not one of the supported strings.
    """
    mode = mode.strip().lower()

    if mode == "ocr_llm_gguf":
        if not gguf_model:
            raise ValueError("Mode 'ocr_llm_gguf' needs a GGUF model: set extraction.gguf_model or VERIFYLENS_GGUF_MODEL.")
        from src.document.gguf_ocr_llm_extractor import _DEFAULT_TOKENIZER, GGUFOCRLLMExtractor

        return GGUFOCRLLMExtractor(model_path=gguf_model, tokenizer_model=hf_model or _DEFAULT_TOKENIZER,
                                   max_tokens=ocr_llm_max_tokens, n_threads=cpu_threads)

    if mode == "ocr_llm_hf":
        from src.document.hf_ocr_llm_extractor import _DEFAULT_HF_MODEL, HFOCRLLMExtractor

        return HFOCRLLMExtractor(model_path=hf_model or _DEFAULT_HF_MODEL, adapter_path=hf_adapter,
                                 max_tokens=ocr_llm_max_tokens)

    if mode == "vlm":
        from src.document.vlm.vlm_extractor import VLMExtractor, _DEFAULT_VLM_MODEL

        return VLMExtractor(
            model_path=vlm_model or _DEFAULT_VLM_MODEL,
            max_new_tokens=vlm_max_new_tokens,
            temperature=vlm_temperature,
            resize_max_px=vlm_resize_max_px,
        )

    elif mode == "ocr_llm":
        from src.document.ocr_llm_extractor import (
            OCRLLMExtractor,
            _DEFAULT_MODEL,
            _DEFAULT_ADAPTER,
        )

        return OCRLLMExtractor(
            model_path=ocr_llm_model or _DEFAULT_MODEL,
            adapter_path=ocr_llm_adapter_path or _DEFAULT_ADAPTER,
            max_tokens=ocr_llm_max_tokens,
        )

    elif mode == "hybrid":
        from src.document.hybrid.hybrid_extractor import HybridExtractor
        from src.document.vlm.vlm_extractor import _DEFAULT_VLM_MODEL
        from src.document.ocr_llm_extractor import _DEFAULT_MODEL, _DEFAULT_ADAPTER

        return HybridExtractor(
            vlm_model_path=vlm_model or _DEFAULT_VLM_MODEL,
            vlm_max_tokens=vlm_max_new_tokens,
            vlm_temperature=vlm_temperature,
            vlm_resize_max_px=vlm_resize_max_px,
            ocr_llm_model_path=ocr_llm_model or _DEFAULT_MODEL,
            ocr_llm_adapter_path=ocr_llm_adapter_path or _DEFAULT_ADAPTER,
            ocr_llm_max_tokens=ocr_llm_max_tokens,
        )

    else:
        raise ValueError(
            f"Unknown extraction mode: '{mode}'. "
            f"Supported modes: {SUPPORTED_MODES}"
        )
