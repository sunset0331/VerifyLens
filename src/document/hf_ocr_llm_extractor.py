"""
src/document/hf_ocr_llm_extractor.py
------------------------------------
Approach 1 on PyTorch / Hugging Face Transformers, for Linux, Docker and CUDA.

Same pipeline, prompt and output parsing as OCRLLMExtractor (image -> PaddleOCR
-> Qwen2.5-1.5B -> JSON); only the language-model back end differs. It loads
LoRA adapters in PEFT format, which is what src/training/train_peft.py
produces, from a local folder or a Hugging Face Hub repository.

Runs on a GPU in half precision when one is available, otherwise on CPU in
float32.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from src.document.ocr_llm_extractor import OCRLLMExtractor

_DEFAULT_HF_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def _is_hub_id(path: str) -> bool:
    """Same rule as Hugging Face: an existing folder is local; otherwise "user/repo" is a Hub id."""
    return not Path(path).exists() and bool(_HUB_ID.match(path))


class HFOCRLLMExtractor(OCRLLMExtractor):
    """Approach 1 with a Transformers model and an optional PEFT LoRA adapter."""

    _EXTRACTION_MODE = "ocr_llm_hf"

    def __init__(self, model_path: str = _DEFAULT_HF_MODEL, adapter_path: Optional[str] = None, max_tokens: int = 128):
        super().__init__(model_path=model_path, adapter_path=adapter_path or "", max_tokens=max_tokens)

    def _load_llm(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._device == "cuda":
            # bfloat16 only where the hardware has it (Ampere, 8.0+); a T4 only emulates it, slowly
            dtype = torch.bfloat16 if tuple(torch.cuda.get_device_capability(0)) >= (8, 0) else torch.float16
        else:
            dtype = torch.float32
        print(f"[HFOCRLLMExtractor] Loading model: {self._model_path} on {self._device}")
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        model = AutoModelForCausalLM.from_pretrained(self._model_path, dtype=dtype).to(self._device)
        if self._adapter_path:
            if not Path(self._adapter_path).exists() and not _is_hub_id(self._adapter_path):
                raise FileNotFoundError(f"Adapter '{self._adapter_path}' is neither a folder nor a Hub repository id.")
            from peft import PeftModel

            print(f"[HFOCRLLMExtractor] Loading PEFT adapter: {self._adapter_path}")
            model = PeftModel.from_pretrained(model, self._adapter_path)
            self._using_adapter = True
        else:
            self._using_adapter = False
        self._model = model.eval()

    def _generate(self, prompt: str) -> str:
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self._device)
        with torch.inference_mode():
            out = self._model.generate(
                **inputs, max_new_tokens=self._max_tokens, do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
