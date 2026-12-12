# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Combine CANN suffix and paged-prefix attention in packed token order."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.fia import FusedAttention


class PrefixRows(NamedTuple):
    query: torch.Tensor | None
    unpad: torch.Tensor | None
    active: torch.Tensor | None
    pages: torch.Tensor
    lengths: list[int]
    group: int


def prepare_prefix_rows(ends: list[int], lengths: list[int], ratio: int, pages: torch.Tensor) -> PrefixRows | None:
    spans = []
    start = active_count = 0
    for i, (end, length) in enumerate(zip(ends, lengths, strict=True)):
        count = end - start
        history = length - count
        if count < 0 or history < 0:
            raise ValueError("KV length must include every current query token")
        if count and history:
            spans.append((start, count, i, history))
            active_count += count
        start = end
    if not spans:
        return None

    # Only queries with a cached prefix consume IFA lanes. In a batch
    # containing one long fresh prompt and short continuations, padding
    # every continuation to 64 heads can multiply the prefix reads.
    group = min(max(count for _, count, _, _ in spans), max(1, 64 // ratio))
    sequences, histories = [], []
    for _, count, request, history in spans:
        groups = (count + group - 1) // group
        sequences.extend([request] * groups)
        histories.extend([history] * groups)

    def indices(items: list[int]) -> torch.Tensor:
        return torch.tensor(items, dtype=torch.long, device=pages.device)

    active = None
    if active_count != ends[-1]:
        active = indices([row for start, count, _, _ in spans for row in range(start, start + count)])
    query = active
    unpad = None
    if active_count != len(sequences) * group:
        packed, valid = [], []
        for start, count, _, _ in spans:
            valid.extend(range(len(packed), len(packed) + count))
            packed.extend(range(start, start + count))
            packed.extend([start] * (-count % group))
        query, unpad = indices(packed), indices(valid)
    # A single group per request preserves the scheduler's physical table.
    if len(spans) != len(ends) or len(sequences) != len(ends):
        pages = pages.index_select(0, indices(sequences))
    return PrefixRows(query, unpad, active, pages, histories, group)


def extend_prefix_attention(
    fia: FusedAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    options: dict[str, object],
    plan: PrefixRows,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> torch.Tensor:
    _, h, d = q.shape
    kv, group = k.size(1), plan.group
    packed = q if plan.query is None else q.index_select(0, plan.query)
    grouped = packed.reshape(-1, group, kv, h // kv, d).transpose(1, 2).reshape(-1, group * h, 1, d)
    # Use CANN's high-performance IFA mode on the nonempty, unmasked history.
    options = dict(
        options,
        num_heads=group * h,
        block_table=plan.pages,
        actual_seq_lengths_kv=plan.lengths,
        softmax_lse_flag=True,
        inner_precise=1,
    )
    prefix, prefix_lse = fia(grouped, k, v, **options)

    def unpack(x: torch.Tensor, width: int) -> torch.Tensor:
        tokens = x.view(-1, kv, group, h // kv, width).transpose(1, 2).reshape(-1, h, width)
        return tokens if plan.unpad is None else tokens.index_select(0, plan.unpad)

    prefix, prefix_lse = unpack(prefix, d), unpack(prefix_lse, 1)
    # Compact rows let CANN perform a contiguous log-sum-exp merge. Only active
    # tokens are written back when the batch also contains fresh requests.
    current = out if plan.active is None else out.index_select(0, plan.active)
    current_lse = lse if plan.active is None else lse.index_select(0, plan.active)
    merged = merge_prefix_attention(current, current_lse, prefix, prefix_lse)
    return merged if plan.active is None else out.index_copy_(0, plan.active, merged)


def merge_prefix_attention(
    current: torch.Tensor, current_lse: torch.Tensor, prefix: torch.Tensor, prefix_lse: torch.Tensor
) -> torch.Tensor:
    d = current.size(-1)
    if 8 <= d <= 512 and d % 8 == 0:
        merged, _ = torch.ops.npu.npu_attention_update(
            [current_lse.reshape(-1), prefix_lse.reshape(-1)], [current.reshape(-1, d), prefix.reshape(-1, d)], 0
        )
        merged = merged.view_as(current)
    else:
        weight = torch.sigmoid(prefix_lse - current_lse.view_as(prefix_lse))
        merged = torch.lerp(current.float(), prefix.float(), weight).to(current.dtype)
    return merged
