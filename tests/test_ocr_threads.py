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


def test_page_preprocessing_is_left_to_paddleocr_unless_set(monkeypatch):
    default = _engine_kwargs(monkeypatch, doc_preprocess=None)
    assert "use_doc_orientation_classify" not in default and "use_doc_unwarping" not in default
    off = _engine_kwargs(monkeypatch, doc_preprocess=False)
    assert off["use_doc_orientation_classify"] is False and off["use_doc_unwarping"] is False


def test_mobile_models_fall_back_to_the_next_known_pair(monkeypatch):
    tried = []

    def engine(**kw):
        tried.append(kw.get("text_recognition_model_name"))
        if kw.get("text_recognition_model_name") == "en_PP-OCRv5_mobile_rec":
            raise ValueError("unknown model")
        return object()

    fake = types.ModuleType("paddleocr")
    fake.PaddleOCR = engine
    monkeypatch.setitem(sys.modules, "paddleocr", fake)
    ocr = OCRExtractor(models="mobile")
    ocr._get_engine()
    assert tried == ["en_PP-OCRv5_mobile_rec", "PP-OCRv5_mobile_rec"]
    assert ocr.model_names == {"detection": "PP-OCRv5_mobile_det", "recognition": "PP-OCRv5_mobile_rec"}
    assert "text_detection_model_name" not in _engine_kwargs(monkeypatch)   # "default": PaddleOCR chooses


def test_ocr_settings_come_from_the_environment(monkeypatch):
    from src.utils.config import load_config

    cfg = load_config()
    assert cfg.runtime.ocr_doc_preprocess is False and cfg.runtime.ocr_models == "mobile"   # the speed study's choice
    monkeypatch.setenv("VERIFYLENS_OCR_DOC_PREPROCESS", "1")
    monkeypatch.setenv("VERIFYLENS_OCR_MODELS", "default")
    cfg = load_config()
    assert cfg.runtime.ocr_doc_preprocess is True and cfg.runtime.ocr_models == "default"
