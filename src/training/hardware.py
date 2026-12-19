"""
src/training/hardware.py
------------------------
Precision choice for the GPU scripts.
"""


def native_bf16() -> bool:
    """True only on GPUs with hardware bfloat16: compute capability 8.0 and up (Ampere and newer).

    torch.cuda.is_bf16_supported() also says True on older GPUs such as the T4 (7.5), where bfloat16 is emulated.
    The first full training run picked bfloat16 that way on a T4 and took 3.3 hours for 500 steps; float16 is the
    right choice there.
    """
    import torch

    return bool(torch.cuda.is_available() and tuple(torch.cuda.get_device_capability(0)) >= (8, 0))
