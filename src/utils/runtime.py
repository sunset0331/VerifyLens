"""
utils/runtime.py
----------------
Process-wide settings for the model libraries.
"""

from __future__ import annotations


def apply_cpu_threads(n: int) -> None:
    """Size PyTorch's thread pool to the cores the server has; 0 keeps the library default.

    PaddleOCR takes its own setting (OCRExtractor's cpu_threads).
    """
    if n and n > 0:
        import torch

        torch.set_num_threads(n)
