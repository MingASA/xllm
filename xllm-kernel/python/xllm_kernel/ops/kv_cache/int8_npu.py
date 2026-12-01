# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The xLLM Authors.
# Adapted from vLLM contributors' _reshape_cache_per_token_head in
# vllm/v1/attention/ops/triton_reshape_and_cache_flash.py.
"""Dynamic GQA K/V quantization into head-major Ascend FIA pages."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

from xllm_kernel.ops.kv_cache import WRITE_INT8_KV_CONTRACT
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


@triton.jit
def _write_int8_head(
    key,
    value,
    slots,
    key_pages,
    value_pages,
    key_scales,
    value_scales,
    key_stride_t: tl.constexpr,
    key_stride_h: tl.constexpr,
    key_stride_d: tl.constexpr,
    value_stride_t: tl.constexpr,
    value_stride_h: tl.constexpr,
    value_stride_d: tl.constexpr,
    slot_stride: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    page_size: tl.constexpr,
    capacity: tl.constexpr,
    channels: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    component = tl.program_id(2)
    slot = tl.load(slots + token * slot_stride).to(tl.int64)
    if slot >= 0 and slot < capacity:
        lane = tl.arange(0, channels)
        row = slot + ((slot // page_size) * (heads - 1) + head) * page_size
        # Independent K/V programs expose more parallel work at decode batch sizes.
        if component == 0:
            data = tl.load(key + token * key_stride_t + head * key_stride_h + lane * key_stride_d, lane < dim, 0).to(
                tl.float32
            )
        else:
            data = tl.load(
                value + token * value_stride_t + head * value_stride_h + lane * value_stride_d, lane < dim, 0
            ).to(tl.float32)
        scale = tl.max(tl.abs(data), 0) / 127.0
        quantized = libdevice.rint(data / tl.where(scale > 0, scale, 1.0)).to(tl.int8)
        if component == 0:
            tl.store(key_pages + row * dim + lane, quantized, lane < dim)
            tl.store(key_scales + row, scale)
        else:
            tl.store(value_pages + row * dim + lane, quantized, lane < dim)
            tl.store(value_scales + row, scale)


@triton.jit
def _classify_runs(indices, runs, tokens, heads: tl.constexpr, tile_rows: tl.constexpr):
    group = tl.program_id(0)
    lane = tl.arange(0, tile_rows)
    token = group * tile_rows + lane
    first = tl.load(indices + group * tile_rows * heads).to(tl.int64)
    actual = tl.load(indices + token * heads, token < tokens, 0).to(tl.int64)
    fragmented = tl.max(((token < tokens) & (actual != first + lane)).to(tl.int32), 0)
    tl.store(runs + group, tl.where(fragmented != 0, -1, first))


def _tile_rows(channels: int) -> int:
    # Limit the vector tile to 8 KiB per INT8 input for wide KV heads.
    return min(32, max(1, 8192 // channels))


def prepare_quantized_kv_runs(indices: torch.Tensor, heads: int, dim: int) -> torch.Tensor:
    """Certify runs in head-major FIA indices with one page stride between heads."""
    tokens = indices.numel() // heads
    rows = _tile_rows(triton.next_power_of_2(dim))
    runs = indices.new_empty((triton.cdiv(tokens, rows),))
    if tokens:
        _classify_runs[(runs.numel(),)](indices, runs, tokens, heads, rows)
    return runs


@triton.jit
def _store_rows(
    key,
    value,
    key_scales,
    value_scales,
    key_pages,
    value_pages,
    key_scale_pages,
    value_scale_pages,
    row,
    dest,
    live,
    dim: tl.constexpr,
    channels: tl.constexpr,
):
    channel = tl.arange(0, channels)
    valid = live[:, None] & (channel[None, :] < dim)
    src_offset = row.to(tl.int64)[:, None] * dim + channel[None, :]
    dst_offset = dest[:, None] * dim + channel[None, :]
    k = tl.load(key + src_offset, valid, 0)
    v = tl.load(value + src_offset, valid, 0)
    ks = tl.load(key_scales + row, live, 0)
    vs = tl.load(value_scales + row, live, 0)
    tl.store(key_pages + dst_offset, k, valid)
    tl.store(value_pages + dst_offset, v, valid)
    tl.store(key_scale_pages + dest, ks, live)
    tl.store(value_scale_pages + dest, vs, live)


@triton.jit
def _copy_quantized_rows(
    indices,
    key,
    value,
    ks,
    vs,
    kp,
    vp,
    ksp,
    vsp,
    rows,
    dim: tl.constexpr,
    channels: tl.constexpr,
    tile_rows: tl.constexpr,
):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    live = row < rows
    dest = tl.load(indices + row, live, 0).to(tl.int64)
    _store_rows(key, value, ks, vs, kp, vp, ksp, vsp, row, dest, live, dim, channels)


@triton.jit
def _copy_run_rows(
    indices,
    runs,
    key,
    value,
    ks,
    vs,
    kp,
    vp,
    ksp,
    vsp,
    tokens,
    heads: tl.constexpr,
    dim: tl.constexpr,
    page: tl.constexpr,
    channels: tl.constexpr,
    tile_rows: tl.constexpr,
):
    program = tl.program_id(0)
    group = program // heads
    lane = tl.arange(0, tile_rows)
    first = tl.load(runs + group).to(tl.int64)
    if first >= 0:
        # Every head shares the certified run, at a fixed page-stride offset.
        head = program % heads
        token = group * tile_rows + lane
        row = token * heads + head
        dest = first + head * page + lane
        _store_rows(key, value, ks, vs, kp, vp, ksp, vsp, row, dest, token < tokens, dim, channels)
    else:
        row = program * tile_rows + lane
        live = row < tokens * heads
        dest = tl.load(indices + row, live, 0).to(tl.int64)
        _store_rows(key, value, ks, vs, kp, vp, ksp, vsp, row, dest, live, dim, channels)


def copy_quantized_kv(
    indices: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    key_scale_pages: torch.Tensor,
    value_scale_pages: torch.Tensor,
    *,
    runs: torch.Tensor | None = None,
) -> None:
    """Scatter contiguous CANN DynamicQuant rows and FP32 scales to their physical FIA rows."""
    dim = key.size(-1)
    rows = indices.numel()
    channels = triton.next_power_of_2(dim)
    tile_rows = _tile_rows(channels)
    pages = (key, value, key_scales, value_scales, key_pages, value_pages, key_scale_pages, value_scale_pages)
    if runs is None:
        _copy_quantized_rows[(triton.cdiv(rows, tile_rows),)](indices, *pages, rows, dim, channels, tile_rows)
    else:
        tokens, heads, _ = key.shape
        _copy_run_rows[(runs.numel() * heads,)](
            indices, runs, *pages, tokens, heads, dim, key_pages.size(2), channels, tile_rows
        )


@register_kernel(
    name="npu.triton.write_int8_kv",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Strided floating-point [token, head, dim] K/V and contiguous head-major FIA pages on Ascend 910C.",
    solution="triton",
    binding="python",
    contract=WRITE_INT8_KV_CONTRACT,
)
def _write_int8_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
) -> None:
    tokens, heads, dim = key.shape
    if tokens:
        _write_int8_head[(tokens, heads, 2)](
            key,
            value,
            slots,
            key_pages,
            value_pages,
            key_scales,
            value_scales,
            *key.stride(),
            *value.stride(),
            slots.stride(0),
            heads,
            dim,
            key_pages.size(2),
            key_pages.size(0) * key_pages.size(2),
            triton.next_power_of_2(dim),
        )
