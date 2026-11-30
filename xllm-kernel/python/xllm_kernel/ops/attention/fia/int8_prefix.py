# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Use paged CANN IFA to extend native-precision suffix attention with ordinary GQA history."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.fia import FusedAttention


class PrefixRows(NamedTuple):
    gather: torch.Tensor
    scatter: torch.Tensor
    pages: torch.Tensor
    lengths: list[int]
    group: int


def prepare_prefix_rows(ends: list[int], lengths: list[int], ratio: int, pages: torch.Tensor) -> PrefixRows | None:
    # IFA permits up to 64 query heads per KV head. Queries for the same
    # sequence attend an identical, fully visible history, so they can share a row.
    group = max(1, 64 // ratio)
    starts, counts, sequences, prefix_lengths = [], [], [], []
    start = 0
    for seq, (end, length) in enumerate(zip(ends, lengths, strict=True)):
        n = end - start
        history = length - n
        if history < 0:
            raise ValueError("KV length must include every current query token")
        if history:
            for offset in range(start, end, group):
                size = min(group, end - offset)
                starts.append(offset)
                counts.append(size)
                sequences.append(seq)
                prefix_lengths.append(history)
        start = end
    if not sequences:
        return None
    # Upload only one short row per group, and gather its block table once for all layers.
    plan = torch.tensor([starts, counts, sequences], dtype=torch.int32, device=pages.device)
    lane = torch.arange(group, dtype=torch.int32, device=pages.device)
    rows = plan[0, :, None] + lane
    valid = lane < plan[1, :, None]
    gather = torch.where(valid, rows, plan[0, :, None]).flatten()
    scatter = torch.where(valid, rows, -1).flatten()
    return PrefixRows(gather, scatter, pages.index_select(0, plan[2]), prefix_lengths, group)


@triton.jit
def _merge_prefix(
    OUT,
    LSE,
    PREFIX,
    PREFIX_LSE,
    ROWS,
    NROWS,
    H: tl.constexpr,
    HK: tl.constexpr,
    DIM: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    WIDE: tl.constexpr,
):
    row = tl.program_id(0) * M + tl.arange(0, M)
    pos = row // H
    head = row % H
    token = tl.load(ROWS + pos, row < NROWS, -1)
    live = token >= 0
    # CANN returns prefix heads in (KV head, query lane, GQA head) order.
    if WIDE:
        token, pos = token.to(tl.int64), pos.to(tl.int64)
    a = token * H + head
    b = ((pos // G * HK + head // (H // HK)) * G + pos % G) * (H // HK) + head % (H // HK)
    d = tl.arange(0, D)
    mask = live[:, None] & (d[None, :] < DIM)
    suffix = tl.load(OUT + a[:, None] * DIM + d[None, :], mask, 0).to(tl.float32)
    prior = tl.load(PREFIX + b[:, None] * DIM + d[None, :], mask, 0).to(tl.float32)
    l0 = tl.load(LSE + a, live, 0)
    l1 = tl.load(PREFIX_LSE + b, live, 0)
    # exp(l1) / (exp(l0) + exp(l1)) is the prefix share of the joint softmax.
    weight = tl.sigmoid(l1 - l0)
    tl.store(OUT + a[:, None] * DIM + d[None, :], suffix + (prior - suffix) * weight[:, None], mask)


def extend_prefix_attention(
    fia: FusedAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    options: dict[str, object],
    plan: PrefixRows,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    _, h, d = q.shape
    kv, group = k.size(1), plan.group
    grouped = q.index_select(0, plan.gather).view(-1, group, kv, h // kv, d)
    grouped = grouped.transpose(1, 2).reshape(-1, group * h, 1, d)
    options = dict(
        options, num_heads=group * h, block_table=plan.pages, actual_seq_lengths_kv=plan.lengths, softmax_lse_flag=True
    )
    prior, prior_lse = fia(grouped, k, v, **options)
    rows = plan.scatter.numel() * h
    _merge_prefix[(triton.cdiv(rows, 16),)](
        out,
        lse,
        prior,
        prior_lse,
        plan.scatter,
        rows,
        h,
        kv,
        d,
        group,
        triton.next_power_of_2(d),
        16,
        max(q.numel(), prior.numel()) > 2**31 - 1,
    )
