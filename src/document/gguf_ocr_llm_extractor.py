"""
src/document/gguf_ocr_llm_extractor.py
--------------------------------------
Approach 1 on llama.cpp: the fine-tuned model, with its LoRA adapter merged in, stored
as one GGUF file and run on CPU.

Same OCR, prompt and output parsing as OCRLLMExtractor. The prompt is built with the
base model's own chat template (from its Hugging Face tokenizer), so the GGUF model
sees exactly the text the PyTorch back end sends; only the weights' format and
precision change. scripts/speed_study.py makes the GGUF files and measures what each
precision costs in accuracy and saves in time.

model_path: a local .gguf file, or "owner/repo/file.gguf" on the Hugging Face Hub.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.document.ocr_llm_extractor import OCRLLMExtractor

_DEFAULT_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
_HUB_FILE = re.compile(r"^([A-Za-z0-9][\w.-]*/[\w.-]+)/([\w./-]+\.gguf)$")


def resolve_gguf(path: str) -> str:
    """A local file as it is; "owner/repo/file.gguf" downloaded from the Hub (cached)."""
    if Path(path).exists():
        return path
    match = _HUB_FILE.match(path)
    if not match:
        raise FileNotFoundError(f"GGUF model '{path}' is neither a file nor 'owner/repo/file.gguf' on the Hub.")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=match.group(1), filename=match.group(2))


class GGUFOCRLLMExtractor(OCRLLMExtractor):
    """Approach 1 with a GGUF model on llama.cpp (llama-cpp-python)."""

    _EXTRACTION_MODE = "ocr_llm_gguf"

    def __init__(self, model_path: str, tokenizer_model: str = _DEFAULT_TOKENIZER, max_tokens: int = 128,
                 n_threads: int = 0, n_ctx: int = 2048, fine_tuned: bool = True):
        self._tokenizer_model = tokenizer_model
        self._n_threads = n_threads  # 0 = llama.cpp's default (all cores)
        self._n_ctx = n_ctx
        self._fine_tuned = fine_tuned
        super().__init__(model_path=model_path, adapter_path="", max_tokens=max_tokens)

    def _load_llm(self) -> None:
        from llama_cpp import Llama
        from transformers import AutoTokenizer

        path = resolve_gguf(self._model_path)
        print(f"[GGUFOCRLLMExtractor] Loading {path} (chat template from {self._tokenizer_model})")
        self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_model)
        threads = self._n_threads or None
        self._model = Llama(model_path=path, n_ctx=self._n_ctx, n_threads=threads, n_threads_batch=threads,
                            verbose=False)
        self._using_adapter = self._fine_tuned  # the fine-tune is merged into the file

    def _generate(self, prompt: str) -> str:
        out = self._model.create_completion(prompt=prompt, max_tokens=self._max_tokens, temperature=0.0,
                                            top_k=1, repeat_penalty=1.0)
        return out["choices"][0]["text"]

    @property
    def model_name(self) -> str:
        return f"{self._model_path}{'+merged' if self._fine_tuned else '+base_only'}"
