"""PaddleOCR gets the configured thread count and oneDNN setting on CPU, and neither on GPU."""

import sys
import types

from src.document.ocr import OCRExtractor


def _engine_kwargs(monkeypatch, **init):
    seen = {}
    fake = types.ModuleType("paddleocr")
    fake.PaddleOCR = lambda **kw: seen.update(kw) or object()
    monkeypatch.setitem(sys.modules, "paddleocr", fake)
    OCRExtractor(**init)._get_engine()
    return seen


def test_thread_count_is_passed_on_cpu(monkeypatch):
    assert _engine_kwargs(monkeypatch, cpu_threads=2)["cpu_threads"] == 2


def test_library_default_when_unset_or_on_gpu(monkeypatch):
    assert "cpu_threads" not in _engine_kwargs(monkeypatch)
    on_gpu = _engine_kwargs(monkeypatch, cpu_threads=2, use_gpu=True)
    assert "cpu_threads" not in on_gpu and "enable_mkldnn" not in on_gpu


def test_onednn_is_off_on_cpu_unless_asked_for(monkeypatch):
    assert _engine_kwargs(monkeypatch)["enable_mkldnn"] is False
    assert _engine_kwargs(monkeypatch, mkldnn=True)["enable_mkldnn"] is True


def test_onednn_setting_comes_from_the_environment(monkeypatch):
    from src.utils.config import load_config

    assert load_config().runtime.ocr_mkldnn is False
    monkeypatch.setenv("VERIFYLENS_OCR_MKLDNN", "1")
    assert load_config().runtime.ocr_mkldnn is True
