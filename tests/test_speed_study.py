"""The speed study's report and quantize step, on hand-made run files and a stand-in llama-cpp."""

import ctypes
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("speed_study", ROOT / "scripts" / "speed_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def _row(doc, ok, ms, llm="gguf_q4_k_m", ocr="default"):
    fields = {f: ok for f in study.FIELDS}
    return {"doc": doc, "kind": "pan", "llm": llm, "ocr": ocr, "pred": {}, "ms": ms,
            "score": {"valid_json": True, "fields": fields, "all_fields": ok}}


def test_report_scores_each_run_and_times_it(tmp_path):
    rows = [_row("a", True, 4000.0), _row("b", True, 5000.0), _row("c", False, 6000.0)]
    (tmp_path / "llm__gguf_q4_k_m__default.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "llm__gguf_q4_k_m__default.meta.json").write_text(json.dumps({"load_s": 1.5, "file_mb": 940, "peak_rss_mb": 1800}))
    ocr = [{"doc": "a", "kind": "pan", "setting": "default", "blocks": ["x"], "ms": 17000.0, "gold": {}, "gold_not_in_text": []},
           {"doc": "b", "kind": "pan", "setting": "default", "blocks": ["y"], "ms": 18000.0, "gold": {},
            "gold_not_in_text": ["NAME_NOT_IN_TEXT"]}]
    (tmp_path / "ocr__default.jsonl").write_text("\n".join(json.dumps(r) for r in ocr))

    s = study.summarise(tmp_path)
    [llm] = s["llm"]
    assert llm["all_four"]["k"] == 2 and llm["all_four"]["n"] == 3 and llm["ms_p50"] == 5000.0
    assert llm["file_mb"] == 940 and llm["load_s"] == 1.5
    [o] = s["ocr"]
    assert o["gold_all_in_text"]["k"] == 1 and o["ms_p50"] == 17500.0
    text = study.markdown(s, {"cores": 2})
    assert "| gguf_q4_k_m | default | 3 | 66.7% (2/3)" in text and "| 5.0 |" in text and "PaddleOCR default" in text


def test_quantize_asks_llama_cpp_for_each_type(monkeypatch, tmp_path):
    calls = []

    class Params(ctypes.Structure):
        _fields_ = [("ftype", ctypes.c_int), ("nthread", ctypes.c_int)]

    fake = types.ModuleType("llama_cpp")
    fake.llama_model_quantize_default_params = Params
    for i, q in enumerate(study.QUANTS):
        setattr(fake, f"LLAMA_FTYPE_MOSTLY_{q}", 100 + i)

    def quantize(src, dst, params):
        calls.append((src, Path(dst.decode()).name, params._obj.ftype))
        Path(dst.decode()).write_bytes(b"GGUF")
        return 0

    fake.llama_model_quantize = quantize
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    out = study.quantize(tmp_path / "verifylens-f16.gguf", tmp_path)
    assert [c[1] for c in calls] == ["verifylens-q8_0.gguf", "verifylens-q5_k_m.gguf", "verifylens-q4_k_m.gguf"]
    assert [c[2] for c in calls] == [100, 101, 102] and set(out) == set(study.QUANTS)

    fake.llama_model_quantize = lambda *a: 1
    with pytest.raises(SystemExit, match="failed"):
        study.quantize(tmp_path / "verifylens-f16.gguf", tmp_path, quants=("Q8_0",))
