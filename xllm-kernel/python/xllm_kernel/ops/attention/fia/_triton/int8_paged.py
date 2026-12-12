# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged INT8 attention for Ascend queries whose visible range changes on device."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention(
    query,
    key,
    value,
    key_scale,
    value_scale,
    table,
    lengths,
    ends,
    output,
    lse,
    scale,
    requests: tl.constexpr,
    heads: tl.constexpr,
    kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    pages: tl.constexpr,
    columns: tl.constexpr,
    table_stride: tl.constexpr,
    dim: tl.constexpr,
    channels: tl.constexpr,
    tile: tl.constexpr,
    width: tl.constexpr,
    causal: tl.constexpr,
    window: tl.constexpr,
    prefix_only: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    if width > 0:
        request = token // width
        end = (request + 1) * width
        count = width
    else:
        # Packed chunks share request-level tables. Locate the row without
        # materializing a token x page table for long prompts.
        low = token * 0
        high = low + requests
        while low < high:
            mid = (low + high) // 2
            before = tl.load(ends + mid) <= token
            low = tl.where(before, mid + 1, low)
            high = tl.where(before, high, mid)
        # Padding after the final packed query has no request. Keep the
        # address valid, then mask the entire attention interval below.
        request = tl.minimum(low, requests - 1)
        end = tl.load(ends + request)
        count = end - tl.load(ends + request - 1, request > 0, 0)

    length = tl.minimum(tl.load(lengths + request), columns * page_size)
    visible = length - (end - token - 1)
    stop = length
    if prefix_only:
        stop = length - count
    elif causal:
        stop = visible
    if width == 0:
        stop = tl.where(token < end, stop, 0)
    start = token * 0
    if window > 0:
        start = tl.maximum(visible - window, 0)

    lane = tl.arange(0, channels)
    offset = (token.to(tl.int64) * heads + head) * dim + lane
    q = tl.load(query + offset, lane < dim, 0).to(tl.float32)
    acc = tl.full((channels,), 0.0, tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0.0, tl.float32)
    kv_head = head // (heads // kv_heads)
    pos = start
    while pos < stop:
        positions = pos + tl.arange(0, tile)
        live = positions < stop
        block = tl.load(table + request * table_stride + positions // page_size, live, -1)
        live = live & (block >= 0) & (block < pages)
        row = (block.to(tl.int64) * kv_heads + kv_head) * page_size + positions % page_size
        index = row[:, None] * dim + lane[None, :]
        mask = live[:, None] & (lane[None, :] < dim)
        k = tl.load(key + index, mask, 0).to(tl.float32)
        ks = tl.load(key_scale + row, live, 0.0)
        # Apply the two per-token scales to scalars, never to whole KV pages.
        logits = tl.sum(k * q[None, :], axis=1) * ks * scale
        logits = tl.where(live, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, axis=0))
        origin = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(maximum - origin)
        weights = tl.exp(logits - origin)
        total = total * alpha + tl.sum(weights, axis=0)
        vs = tl.load(value_scale + row, live, 0.0)
        v = tl.load(value + index, mask, 0).to(tl.float32)
        acc = acc * alpha + tl.sum(v * (weights * vs)[:, None], axis=0)
        maximum = new_max
        pos += tile
    divisor = tl.where(total > 0, total, 1.0)
    tl.store(output + offset, acc / divisor, lane < dim)
    if lse is not None:
        tl.store(lse + token * heads + head, maximum + tl.log(divisor))


def int8_paged_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    *,
    causal: bool,
    window: int = 0,
    query_ends: torch.Tensor | None = None,
    prefix_only: bool = False,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Read head-major pages directly. Uniform decode needs no query offsets."""
    tokens, heads, dim = query.shape
    pages, kv_heads, page_size, _ = key.shape
    requests, columns = table.shape
    if requests == 0 or heads % kv_heads or key.size(-1) != dim:
        raise ValueError("paged INT8 attention requires nonempty request rows and matching grouped heads")
    if lengths.shape != (requests,) or not lengths.is_contiguous() or table.stride(1) != 1:
        raise ValueError("paged INT8 attention requires one live length per request and dense page columns")
    if query_ends is None:
        if tokens % requests:
            raise ValueError("uniform INT8 decode requires complete query groups")
        width = tokens // requests
    else:
        if query_ends.shape != (requests,) or not query_ends.is_contiguous():
            raise ValueError("packed INT8 attention requires one cumulative query end per request")
        width = 0
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    lse = torch.empty((tokens, heads, 1), dtype=torch.float32, device=query.device) if return_lse else None
    channels = triton.next_power_of_2(dim)
    _paged_attention[(tokens, heads)](
        query.contiguous(),
        key,
        value,
        key_scale,
        value_scale,
        table,
        lengths,
        query_ends,
        output,
        lse,
        scale,
        requests,
        heads,
        kv_heads,
        page_size,
        pages,
        columns,
        table.stride(0),
        dim,
        channels,
        min(32, max(1, 4096 // channels)),
        width,
        causal,
        window,
        prefix_only,
    )
    return output, lse


@torch.library.custom_op("xllm_kernel::int8_paged_decode", mutates_args=())
def int8_paged_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    causal: bool,
    window: int,
    query_ends: torch.Tensor | None,
) -> torch.Tensor:
    """Read-only Inductor boundary. Page IDs and visible lengths stay on device."""
    output, _ = int8_paged_attention(
        query,
        key,
        value,
        key_scale,
        value_scale,
        table,
        lengths,
        scale,
        causal=causal,
        window=window,
        query_ends=query_ends,
    )
    return output


@int8_paged_decode.register_fake
def _decode_shape(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    causal: bool,
    window: int,
    query_ends: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty_like(query, memory_format=torch.contiguous_format)
