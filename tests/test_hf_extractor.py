"""Tests for the PyTorch/Transformers extraction back end, with stand-in libraries."""

import contextlib
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from src.document.extractor_router import get_extractor
from src.document.hf_ocr_llm_extractor import HFOCRLLMExtractor

OUTPUT = '{"name": "Ravi Sharma", "dob": "09/05/1992", "doc_number": "ABCPS1234K", "doc_type": "PAN Card"}'


class _Batch(dict):
    def to(self, device):
        return self


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PROMPT:" + messages[-1]["content"]

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return _Batch(input_ids=np.zeros((1, 5), dtype=int))

    def decode(self, ids, skip_special_tokens=True):
        assert list(ids) == [7, 8]  # only the new tokens are decoded
        return OUTPUT


class _Model:
    def __init__(self):
        self.adapter = None

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kw):
        assert kw["do_sample"] is False
        return np.array([[0, 0, 0, 0, 0, 7, 8]])


@pytest.fixture
def libs(monkeypatch):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False)
    torch.float32, torch.float16, torch.bfloat16 = "float32", "float16", "bfloat16"
    torch.inference_mode = contextlib.nullcontext
    loaded = {}

    def load_model(path, dtype=None):
        loaded["model"], loaded["dtype"] = path, dtype
        return _Model()

    def load_adapter(model, path):
        model.adapter = path
        return model

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path: _Tokenizer())
    transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=load_model)
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(from_pretrained=load_adapter)
    for name, mod in (("torch", torch), ("transformers", transformers), ("peft", peft)):
        monkeypatch.setitem(sys.modules, name, mod)
    return loaded


def _with_ocr(extractor, text="INCOME TAX DEPARTMENT | Name: Ravi Sharma | ABCPS1234K"):
    extractor._ocr = types.SimpleNamespace(extract=lambda image: {"raw_text": text})
    return extractor


def test_base_model_extracts_on_cpu(libs):
    ex = _with_ocr(HFOCRLLMExtractor())
    result = ex.extract(Image.new("RGB", (4, 4)))
    assert libs == {"model": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "float32"}
    assert result.extraction_mode == "ocr_llm_hf" and result.json_valid
    assert result.fields.to_dict() | {"gender": None, "address": None} == json.loads(OUTPUT) | {"gender": None, "address": None}
    assert result.adapter_loaded is False and result.extractor_fallback is True


def test_peft_adapter_from_folder_or_hub(libs, tmp_path):
    ex = HFOCRLLMExtractor(adapter_path=str(tmp_path))
    assert ex._model.adapter == str(tmp_path) and ex._using_adapter and ex.model_name.endswith("+adapter")
    assert HFOCRLLMExtractor(adapter_path="someone/verifylens-qlora")._model.adapter == "someone/verifylens-qlora"


@pytest.mark.parametrize("path", ["checkpoints/missing/adapter", "./missing-adapter", "/no/such/adapter"])
def test_missing_adapter_folder_is_an_error(libs, path):
    # A missing "user/repo"-shaped path is tried on the Hub, as Hugging Face does; anything
    # else that does not exist is a local folder that is missing.
    with pytest.raises(FileNotFoundError):
        HFOCRLLMExtractor(adapter_path=path)


def test_empty_ocr_and_generation_failure_are_reported(libs):
    assert _with_ocr(HFOCRLLMExtractor(), text="  ").extract(Image.new("RGB", (4, 4))).error == "OCR produced no text"
    ex = _with_ocr(HFOCRLLMExtractor())
    ex._model.generate = lambda **kw: (_ for _ in ()).throw(RuntimeError("out of memory"))
    assert ex.extract(Image.new("RGB", (4, 4))).error.startswith("LLM generation failed")


def test_router_and_environment_select_the_backend(libs, monkeypatch):
    assert isinstance(get_extractor("ocr_llm_hf", hf_adapter=None), HFOCRLLMExtractor)
    from src.utils.config import load_config

    monkeypatch.setenv("VERIFYLENS_EXTRACTION_MODE", "ocr_llm_hf")
    monkeypatch.setenv("VERIFYLENS_HF_ADAPTER", "someone/verifylens-qlora")
    monkeypatch.setenv("VERIFYLENS_AUDIT_LOG", "")
    cfg = load_config()
    assert cfg.extraction.mode == "ocr_llm_hf" and cfg.extraction.hf_adapter == "someone/verifylens-qlora"
    assert cfg.api.audit_log == ""
