"""Tests for the precision choice (src/training/hardware.py), with a stand-in torch."""

import sys
import types

import pytest

from src.training.hardware import native_bf16


def _fake_torch(available, capability):
    cuda = types.SimpleNamespace(is_available=lambda: available, get_device_capability=lambda i=0: capability,
                                 is_bf16_supported=lambda: True)  # what newer torch says even on a T4
    return types.SimpleNamespace(cuda=cuda)


@pytest.mark.parametrize("available, capability, expected", [
    (True, (7, 5), False),  # T4: bfloat16 only emulated
    (True, (8, 0), True),   # A100
    (True, (8, 9), True),   # L4
    (False, (0, 0), False),  # no GPU
])
def test_native_bf16_only_from_ampere(monkeypatch, available, capability, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(available, capability))
    assert native_bf16() is expected
