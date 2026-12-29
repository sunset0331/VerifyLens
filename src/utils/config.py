"""
utils/config.py — Central config loader for VerifyLens.
Reads configs/training_config.yaml and exposes typed config objects.
"""

import os

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "training_config.yaml"


@dataclass
class LoraConfig:
    r: int = 16
    lora_alpha: int = 32
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class VLMConfig:
    name: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = False


@dataclass
class FaceConfig:
    # Note: actual implementation uses MTCNN + InceptionResnetV1 (facenet-pytorch).
    # These fields are stored for documentation; the face code does not read them yet.
    detector: str = "mtcnn"
    embedder: str = "inceptionresnetv1"
    similarity_threshold: float = 0.65


@dataclass
class ExtractionConfig:
    """
    Controls which document extraction approach is active.

    mode : str
        'ocr_llm' — Approach 1: image → PaddleOCR → Qwen2.5-1.5B text LLM → JSON
        'vlm'     — Approach 2: image → Qwen2.5-VL-3B (MLX) → JSON
        'hybrid'  — Approach 3: VLM for doc_type + OCR+LoRA for identity fields
    """
    mode: str = "ocr_llm"
    # ── VLM (Approach 2) settings ────────────────────────────────────────────
    vlm_model: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    vlm_max_new_tokens: int = 256
    vlm_temperature: float = 0.0
    vlm_resize_max_px: int = 1120
    # ── OCR + LLM (Approach 1) settings ─────────────────────────────────────
    ocr_llm_model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    ocr_llm_adapter_path: str = "checkpoints/verifylens-adapter"
    ocr_llm_max_tokens: int = 128

    # ── OCR + LLM on PyTorch (mode "ocr_llm_hf": Linux, Docker, CUDA) ────────
    hf_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    hf_adapter: str = ""  # PEFT adapter folder or Hub repo id; empty = base model

    # ── OCR + LLM on llama.cpp (mode "ocr_llm_gguf": CPU serving) ─────────────
    gguf_model: str = ""  # a .gguf file, or "owner/repo/file.gguf" on the Hub; hf_model gives the chat template

    # Document type from the CLIP image classifier ("clip"), or from the language model's
    # own reading of the text ("none": no classifier is loaded). "none" by default: CLIP
    # named the type right on 57.5 % of end-to-end cards, the language model on 96-100 %.
    doc_classifier: str = "none"


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    max_image_size_mb: int = 10
    audit_log: str = "logs/decisions.jsonl"  # decision log without personal data; empty turns it off


@dataclass
class RuntimeConfig:
    # CPU threads for PyTorch and PaddleOCR. 0 keeps each library's default, which is
    # sized for a whole machine (PaddleOCR asks for 10): on a 2-core container that
    # oversubscribes the CPU. Set it to the cores the server actually has.
    cpu_threads: int = 0
    # PaddleOCR's oneDNN (MKL-DNN) CPU path. Off by default: with paddlepaddle 3.3 it fails
    # on the PP-OCRv6 detection model ("ConvertPirAttribute2RuntimeAttribute not support",
    # https://github.com/PaddlePaddle/Paddle/issues/77340), so every document fails OCR.
    ocr_mkldnn: bool = False
    # PaddleOCR's page preprocessing (whole-page orientation and unwarping) before the text
    # is found. None keeps the library's default; False skips it, for photos of cards that
    # are already upright and flat.
    # Off by default: on the end-to-end test cards the speed study (results/speed) found the
    # mobile models without it read every true field (60/60) in 4.4 s, against 16.0 s.
    ocr_doc_preprocess: Optional[bool] = False
    # "default" keeps PaddleOCR's own text detection and recognition models; "mobile" asks
    # for its small ones, which are built for CPUs.
    ocr_models: str = "mobile"


@dataclass
class AppConfig:
    vlm: VLMConfig = field(default_factory=VLMConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    api: APIConfig = field(default_factory=APIConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _filter(dc_class, d: dict) -> dict:
    """Return only keys that are valid fields of a dataclass."""
    import dataclasses
    valid = {f.name for f in dataclasses.fields(dc_class)}
    return {k: v for k, v in d.items() if k in valid}


def _flag(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes")


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    """Load and parse YAML config into typed dataclasses."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    cfg = AppConfig()
    if "model" in raw:
        m = raw["model"]
        if "vlm" in m:
            cfg.vlm = VLMConfig(**_filter(VLMConfig, m["vlm"]))
        if "face" in m:
            cfg.face = FaceConfig(**_filter(FaceConfig, m["face"]))
    if "training" in raw and "lora" in raw["training"]:
        cfg.lora = LoraConfig(**_filter(LoraConfig, raw["training"]["lora"]))
    if "api" in raw:
        cfg.api = APIConfig(**_filter(APIConfig, raw["api"]))
    if "extraction" in raw:
        cfg.extraction = ExtractionConfig(**_filter(ExtractionConfig, raw["extraction"]))

    # Environment overrides, so a container can be configured without editing files.
    env = {"VERIFYLENS_EXTRACTION_MODE": "mode", "VERIFYLENS_HF_MODEL": "hf_model", "VERIFYLENS_HF_ADAPTER": "hf_adapter",
           "VERIFYLENS_GGUF_MODEL": "gguf_model", "VERIFYLENS_DOC_CLASSIFIER": "doc_classifier"}
    for var, attr in env.items():
        if os.environ.get(var) is not None:
            setattr(cfg.extraction, attr, os.environ[var])
    if os.environ.get("VERIFYLENS_AUDIT_LOG") is not None:
        cfg.api.audit_log = os.environ["VERIFYLENS_AUDIT_LOG"]
    if os.environ.get("VERIFYLENS_CPU_THREADS"):
        cfg.runtime.cpu_threads = int(os.environ["VERIFYLENS_CPU_THREADS"])
    if os.environ.get("VERIFYLENS_OCR_MKLDNN"):
        cfg.runtime.ocr_mkldnn = _flag(os.environ["VERIFYLENS_OCR_MKLDNN"])
    if os.environ.get("VERIFYLENS_OCR_DOC_PREPROCESS"):
        cfg.runtime.ocr_doc_preprocess = _flag(os.environ["VERIFYLENS_OCR_DOC_PREPROCESS"])
    if os.environ.get("VERIFYLENS_OCR_MODELS"):
        cfg.runtime.ocr_models = os.environ["VERIFYLENS_OCR_MODELS"].strip().lower()

    return cfg



# Singleton for import convenience
config = load_config()
