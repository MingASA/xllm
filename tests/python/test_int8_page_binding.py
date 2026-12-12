# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Validate page bindings before the first Ascend writer or graph capture."""

from dataclasses import replace

import pytest
import torch

from xllm.python.attention.backend import LayerCache


def _pages() -> LayerCache:
    key, value = [torch.empty(3, 2, 32, 128, dtype=torch.int8).transpose(1, 2) for _ in range(2)]
    ks, vs = [torch.empty(3, 2, 32) for _ in range(2)]
    return LayerCache(key, value, key_scale=ks, value_scale=vs)


def test_int8_hybrid_binding_preserves_linear_state_and_physical_addresses() -> None:
    pytest.importorskip("triton")
    from xllm.python.attention.npu_int8_attention import validate_int8_pages

    full = _pages()
    linear = LayerCache(None, None, conv=torch.ones(3, 4), ssm=torch.ones(3, 8))
    tensors = (full.key, full.value, full.key_scale, full.value_scale, linear.conv, linear.ssm)
    addresses = [t.data_ptr() for t in tensors]
    validate_int8_pages([linear, full], 3, 32, 2, 128)
    assert addresses == [
        t.data_ptr() for t in (full.key, full.value, full.key_scale, full.value_scale, linear.conv, linear.ssm)
    ]


@pytest.mark.parametrize(
    "component",
    ["key", "value", "key_scale", "value_scale", "token_major", "fp16", "wrong_stride", "other_device"],
)
def test_int8_rejects_incomplete_or_incompatible_bindings(component: str) -> None:
    pytest.importorskip("triton")
    from xllm.python.attention.npu_int8_attention import validate_int8_pages

    full = _pages()
    if component == "token_major":
        full = replace(full, key=full.key.contiguous())
    elif component == "fp16":
        full = replace(full, key_scale=full.key_scale.half())
    elif component == "wrong_stride":
        full = replace(full, value_scale=torch.empty(3, 32, 2).transpose(1, 2))
    elif component == "other_device":
        full = replace(full, value_scale=torch.empty_like(full.value_scale, device="meta"))
    else:
        full = replace(full, **{component: None})
    with pytest.raises(ValueError, match="INT8"):
        validate_int8_pages([full], 3, 32, 2, 128)
