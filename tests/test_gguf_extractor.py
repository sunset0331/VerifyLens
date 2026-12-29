"""The llama.cpp (GGUF) back end, with stand-in libraries: prompt, generation, Hub paths, wiring."""

import sys
import types

import pytest

from src.document.extractor_router import SUPPORTED_MODES, get_extractor
from src.document.gguf_ocr_llm_extractor import GGUFOCRLLMExtractor, resolve_gguf

OUTPUT = '{"name": "Ravi Sharma", "dob": "09/05/1992", "doc_number": "ABCPS1234K", "doc_type": "PAN Card"}'


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    seen = {}

    class Llama:
        def __init__(self, **kw):
            seen["llama"] = kw

        def create_completion(self, **kw):
            seen["completion"] = kw
            return {"choices": [{"text": OUTPUT}]}

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "PROMPT:" + messages[-1]["content"]

    llama_cpp = types.ModuleType("llama_cpp")
    llama_cpp.Llama = Llama
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda name: seen.setdefault("tokenizer", name) and Tokenizer())
    monkeypatch.setitem(sys.modules, "llama_cpp", llama_cpp)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    model = tmp_path / "verifylens-q4_k_m.gguf"
    model.write_bytes(b"GGUF")
    return seen, str(model)


def test_reads_fields_greedily_with_the_base_models_chat_template(fakes):
    seen, model = fakes
    ex = GGUFOCRLLMExtractor(model_path=model, n_threads=2)
    res = ex.extract_text("INCOME TAX DEPARTMENT | Ravi Sharma | ABCPS1234K")
    assert res.json_valid and res.fields.name == "Ravi Sharma" and res.fields.doc_number == "ABCPS1234K"
    assert seen["completion"]["prompt"].startswith("PROMPT:Document OCR text:\nINCOME TAX DEPARTMENT | Ravi Sharma")
    assert seen["completion"]["temperature"] == 0.0 and seen["completion"]["max_tokens"] == 128
    assert seen["llama"]["model_path"] == model and seen["llama"]["n_threads"] == 2
    assert seen["tokenizer"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert res.extraction_mode == "ocr_llm_gguf" and not res.extractor_fallback and ex.model_name.endswith("+merged")


def test_all_cores_when_threads_are_unset(fakes):
    seen, model = fakes
    GGUFOCRLLMExtractor(model_path=model)
    assert seen["llama"]["n_threads"] is None and seen["llama"]["n_threads_batch"] is None


def test_hub_paths_are_downloaded_and_anything_else_is_refused(monkeypatch, tmp_path):
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo_id, filename: f"/cache/{repo_id}/{filename}"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert resolve_gguf("someone/verifylens-gguf/q4_k_m.gguf") == "/cache/someone/verifylens-gguf/q4_k_m.gguf"
    local = tmp_path / "m.gguf"
    local.write_bytes(b"GGUF")
    assert resolve_gguf(str(local)) == str(local)
    with pytest.raises(FileNotFoundError):
        resolve_gguf("not-a-model")


def test_router_builds_it_and_needs_a_model(fakes):
    seen, model = fakes
    assert "ocr_llm_gguf" in SUPPORTED_MODES
    ex = get_extractor(mode="ocr_llm_gguf", gguf_model=model, hf_model="Qwen/Qwen2.5-1.5B-Instruct", cpu_threads=2)
    assert isinstance(ex, GGUFOCRLLMExtractor) and seen["llama"]["n_threads"] == 2
    with pytest.raises(ValueError, match="needs a GGUF model"):
        get_extractor(mode="ocr_llm_gguf")


def test_gguf_model_comes_from_the_environment(monkeypatch):
    from src.utils.config import load_config

    assert load_config().extraction.gguf_model == ""
    monkeypatch.setenv("VERIFYLENS_GGUF_MODEL", "/models/verifylens-q4_k_m.gguf")
    assert load_config().extraction.gguf_model == "/models/verifylens-q4_k_m.gguf"
