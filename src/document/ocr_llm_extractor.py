"""
src/document/ocr_llm_extractor.py
-----------------------------------
Approach 1: Document Image → PaddleOCR → OCR text → Qwen2.5-1.5B (+ LoRA) → JSON

This is the renamed and refactored version of the original VLMFieldExtractor.
The class was misleadingly named "VLM" because it only receives OCR text —
it is not a Vision-Language Model.

Now correctly named OCRLLMExtractor.

A backward-compatible alias `VLMFieldExtractor` is preserved in
field_extractor.py with a deprecation warning.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from src.document.base_extractor import DocumentExtractor
from src.document.schema import DocumentFields, ExtractionResult
from src.document.ocr import OCRExtractor
from src.utils.config import config


# ── Extraction prompt (identical to original for continuity) ─────────────────

_SYSTEM_PROMPT = (
    "You are a document intelligence assistant specializing in Indian identity documents. "
    "You will receive the OCR-extracted text from an identity document and a question. "
    "Respond ONLY with a valid JSON object containing the requested field(s). "
    'Example: {"name": "Ravi Sharma"} or {"dob": "23/04/1990"}. '
    "If a field is not found in the text, use null as the value."
)

_EXTRACTION_QUESTION = "Extract all key fields from this document as JSON."

_DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
_DEFAULT_ADAPTER = "checkpoints/verifylens-adapter"

# The fine-tuned model was trained on OCR text whose pieces are separated by " | "
# (src/training/dataset.py, OCR_TEMPLATES). The OCR blocks are joined the same way
# here, so the model sees text in the form it was trained on.
BLOCK_SEPARATOR = " | "


class OCRLLMExtractor(DocumentExtractor):
    """
    Approach 1 document extractor.

    Pipeline:  PIL Image → PaddleOCR → raw text → Qwen2.5-1.5B+LoRA → JSON

    The text LLM receives OCR text, NOT the image directly.
    The LoRA adapter is loaded when available; falls back to the base model
    with an explicit flag in the result (extractor_fallback=True).

    Parameters
    ----------
    model_path : str
        HuggingFace model ID or local path for the MLX quantized model.
    adapter_path : str
        Path to the trained MLX LoRA adapter weights.
    max_tokens : int
        Maximum tokens to generate.
    """

    _EXTRACTION_MODE = "ocr_llm"

    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL,
        adapter_path: str = _DEFAULT_ADAPTER,
        max_tokens: int = 128,
    ):
        self._model_path = model_path
        self._adapter_path = adapter_path
        self._max_tokens = max_tokens
        self._using_adapter = False

        # Lazy-loaded
        self._ocr: Optional[OCRExtractor] = None
        self._model = None
        self._tokenizer = None

        self._load_llm()

    def _load_llm(self) -> None:
        """Load the MLX text model once at initialization."""
        from mlx_lm import load

        if self._adapter_path:
            adapter_path_obj = Path(self._adapter_path)
            if not adapter_path_obj.exists():
                raise FileNotFoundError(
                    f"Adapter '{self._adapter_path}' not found. "
                    f"LoRA fine-tuning must be run to generate the adapter."
                )
            print(f"[OCRLLMExtractor] Loading model: {self._model_path}")
            print(f"[OCRLLMExtractor] Loading adapter: {self._adapter_path}")
            self._model, self._tokenizer = load(
                self._model_path, adapter_path=self._adapter_path
            )
            self._using_adapter = True
        else:
            print(f"[OCRLLMExtractor] Loading BASE model ONLY: {self._model_path}")
            self._model, self._tokenizer = load(self._model_path)
            self._using_adapter = False

    def _generate(self, prompt: str) -> str:
        """Greedy generation with MLX. Other back ends override this and _load_llm."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        return generate(self._model, self._tokenizer, prompt=prompt, max_tokens=self._max_tokens,
                        verbose=False, sampler=make_sampler(temp=0))

    def _get_ocr(self) -> OCRExtractor:
        if self._ocr is None:
            rt = config.runtime
            self._ocr = OCRExtractor(cpu_threads=rt.cpu_threads, mkldnn=rt.ocr_mkldnn,
                                     doc_preprocess=rt.ocr_doc_preprocess, models=rt.ocr_models)
        return self._ocr

    def read_text(self, image: Image.Image) -> str:
        """OCR the image and join its text blocks the way the training text was joined."""
        return BLOCK_SEPARATOR.join(text for text, _ in self._get_ocr().get_raw_text_blocks(image))

    # ── DocumentExtractor interface ──────────────────────────────────────────

    @property
    def extraction_mode(self) -> str:
        return self._EXTRACTION_MODE

    @property
    def model_name(self) -> str:
        suffix = f"+adapter" if self._using_adapter else "+base_only"
        return f"{self._model_path}{suffix}"

    def _failed(self, error: str, ocr_ms: Optional[float] = None) -> ExtractionResult:
        return ExtractionResult(
            fields=DocumentFields(),
            extraction_mode=self._EXTRACTION_MODE,
            model=self.model_name,
            base_model=self._model_path,
            adapter_loaded=self._using_adapter,
            json_valid=False,
            extractor_fallback=not self._using_adapter,
            ocr_latency_ms=ocr_ms,
            error=error,
        )

    def extract(self, image: Image.Image) -> ExtractionResult:
        """
        Full Approach 1 pipeline: image → OCR → text LLM → DocumentFields.
        """
        t0 = time.perf_counter()
        try:
            raw_text = self.read_text(image)
        except Exception as e:
            return self._failed(f"OCR failed: {e}")
        ocr_ms = round((time.perf_counter() - t0) * 1000, 1)
        if not raw_text.strip():
            return self._failed("OCR produced no text", ocr_ms)
        result = self.extract_text(raw_text)
        result.ocr_latency_ms = ocr_ms
        result.ocr_text = raw_text
        return result

    def extract_text(self, raw_text: str) -> ExtractionResult:
        """The language-model step alone: OCR text → DocumentFields."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Document OCR text:\n{raw_text}\n\nQuestion: {_EXTRACTION_QUESTION}"
                ),
            },
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        t0 = time.perf_counter()
        try:
            raw_output = self._generate(prompt)
        except Exception as e:
            return self._failed(f"LLM generation failed: {e}")
        latency_ms = (time.perf_counter() - t0) * 1000

        parsed, json_valid, parse_error = _parse_json(raw_output)
        fields = _validate_fields(parsed)

        return ExtractionResult(
            fields=fields,
            extraction_mode=self._EXTRACTION_MODE,
            model=self.model_name,
            base_model=self._model_path,
            adapter_loaded=self._using_adapter,
            json_valid=json_valid,
            extractor_fallback=not self._using_adapter,
            latency_ms=round(latency_ms, 1),
            parse_error=parse_error,
            raw_output=raw_output,
        )


# ── Shared JSON helpers (used by both extractors) ────────────────────────────

def _parse_json(raw: str) -> tuple[Optional[dict], bool, Optional[str]]:
    """
    Robustly extract a JSON object from a model output string.

    Returns
    -------
    (parsed_dict, json_valid, parse_error)
    """
    text = raw.strip()

    # 1. Direct parse
    try:
        return json.loads(text), True, None
    except json.JSONDecodeError:
        pass

    # 2. Strip Markdown code fences
    fenced = re.sub(r"```(?:json)?\s*(.*?)```", r"\1", text, flags=re.DOTALL).strip()
    try:
        return json.loads(fenced), True, None
    except json.JSONDecodeError:
        pass

    # 3. Extract first {...} block (handles surrounding explanation text)
    match = re.search(r"\{[^{}]*\}", fenced, re.DOTALL)
    if match:
        try:
            return json.loads(match.group()), True, None
        except json.JSONDecodeError as e:
            return None, False, f"JSON block found but unparseable: {e}"

    return None, False, f"No JSON object found in output: {repr(text[:200])}"


def _validate_fields(parsed: Optional[dict]) -> DocumentFields:
    """
    Map a raw parsed dict to DocumentFields using Pydantic validation.
    Unknown keys are silently ignored; missing keys become null.
    """
    if not parsed:
        return DocumentFields()

    # Only pass known schema keys
    known_keys = set(DocumentFields.model_fields.keys())
    filtered = {k: v for k, v in parsed.items() if k in known_keys}
    return DocumentFields(**filtered)
