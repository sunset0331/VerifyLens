# conftest.py
# -----------
# Pytest configuration for VerifyLens.
#
# 1. Adds the repo root to sys.path so that `src.*` imports work
#    regardless of where pytest is invoked from.
# 2. Registers stand-in modules for the heavy, platform-specific model
#    libraries (MLX is Apple-Silicon only; PaddleOCR is large). Unit tests
#    never run these libraries: they patch `mlx_lm.load`, `mlx_vlm.generate`
#    and so on. `patch()` still needs the module to be importable, so on a
#    machine without them (CI, Linux, a light venv) we register a MagicMock
#    in its place. A library that *is* installed is never replaced.

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

_HEAVY_OPTIONAL_MODULES = {
    "mlx_lm": ["mlx_lm.sample_utils"],
    "mlx_vlm": ["mlx_vlm.prompt_utils"],
    "paddleocr": [],
}


def _is_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


for _top, _submodules in _HEAVY_OPTIONAL_MODULES.items():
    if _is_installed(_top):
        continue
    _stub = MagicMock(name=_top)
    sys.modules[_top] = _stub
    for _sub in _submodules:
        _child = MagicMock(name=_sub)
        sys.modules[_sub] = _child
        setattr(_stub, _sub.rsplit(".", 1)[1], _child)
