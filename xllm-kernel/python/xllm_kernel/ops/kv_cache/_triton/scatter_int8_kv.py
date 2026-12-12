# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Scatter prequantized token rows into Ascend FIA pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _classify_runs(slots, runs, tokens, page: tl.constexpr, capacity: tl.constexpr, tile_rows: tl.constexpr):
    group = tl.program_id(0)
    lane = tl.arange(0, tile_rows)
    token = group * tile_rows + lane
    first = tl.load(slots + group * tile_rows).to(tl.int64)
    actual = tl.load(slots + token, token < tokens, 0).to(tl.int64)
    contiguous = (actual == first + lane) & (actual >= 0) & (actual < capacity) & (actual // page == first // page)
    fragmented = tl.max(((token < tokens) & ~contiguous).to(tl.int32), 0)
    tl.store(runs + group, tl.where(fragmented != 0, -1, first))


def _tile_rows(channels: int) -> int:
    # Limit the vector tile to 8 KiB per INT8 input for wide KV heads.
    return min(32, max(1, 8192 // channels))


def prepare_quantized_kv_runs(slots: torch.Tensor, page: int, capacity: int, dim: int) -> torch.Tensor:
    """Mark page-local contiguous runs once for every layer in a forward."""
    tokens = slots.numel()
    rows = _tile_rows(triton.next_power_of_2(dim))
    runs = slots.new_empty((triton.cdiv(tokens, rows),))
    if tokens:
        _classify_runs[(runs.numel(),)](slots, runs, tokens, page, capacity, rows)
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
def _copy_run_rows(
    slots,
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
    capacity: tl.constexpr,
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
        dest = first + ((first // page) * (heads - 1) + head) * page + lane
        _store_rows(key, value, ks, vs, kp, vp, ksp, vsp, row, dest, token < tokens, dim, channels)
    else:
        row = program * tile_rows + lane
        live = row < tokens * heads
        slot = tl.load(slots + row // heads, live, 0).to(tl.int64)
        live = live & (slot >= 0) & (slot < capacity)
        dest = slot + ((slot // page) * (heads - 1) + row % heads) * page
        _store_rows(key, value, ks, vs, kp, vp, ksp, vsp, row, dest, live, dim, channels)


def copy_quantized_kv(
    slots: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    key_scale_pages: torch.Tensor,
    value_scale_pages: torch.Tensor,
    *,
    runs: torch.Tensor,
) -> None:
    """Scatter contiguous CANN DynamicQuant rows and FP32 scales to their physical FIA rows."""
    tokens, heads, dim = key.shape
    channels = triton.next_power_of_2(dim)
    tile_rows = _tile_rows(channels)
    pages = (key, value, key_scales, value_scales, key_pages, value_pages, key_scale_pages, value_scale_pages)
    _copy_run_rows[(runs.numel() * heads,)](
        slots,
        runs,
        *pages,
        tokens,
        heads,
        dim,
        key_pages.size(2),
        key_pages.size(0) * key_pages.size(2),
        channels,
        tile_rows,
    )
