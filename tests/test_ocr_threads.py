"""PaddleOCR gets the configured thread count, and only when one is set."""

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
    assert "cpu_threads" not in _engine_kwargs(monkeypatch, cpu_threads=2, use_gpu=True)
