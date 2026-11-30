# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Extend CANN causal suffix attention over resident INT8 GQA prefix pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _extend_prefix(
    Q,
    K,
    V,
    KS,
    VS,
    TABLE,
    JOBS,
    OUT,
    LSE,
    WIDTH: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    BD: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    WIDE: tl.constexpr,
):
    job = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.load(JOBS + job * 5)
    start = tl.load(JOBS + job * 5 + 1)
    length = tl.load(JOBS + job * 5 + 2)
    history = tl.load(JOBS + job * 5 + 3)
    first = tl.load(JOBS + job * 5 + 4)
    row = first + tl.arange(0, M)
    ratio: tl.constexpr = HQ // HK
    live = row < length * ratio
    qrow = (start + row // ratio) * HQ + head * ratio + row % ratio
    d = tl.arange(0, BD)
    offsets = qrow[:, None] * D + d[None, :]
    ok = live[:, None] & (d[None, :] < D)
    query = tl.load(Q + offsets, ok, 0)
    acc = tl.load(OUT + offsets, ok, 0).to(tl.float32)
    mx = tl.load(LSE + qrow, live, 0).to(tl.float32)
    total = tl.full((M,), 1.0, tl.float32)
    col = tl.arange(0, N)
    for i in range(0, tl.cdiv(history, N)):
        n = i * N + col
        # Tiles divide a page. The same translated block-table entry serves every column.
        block = tl.load(TABLE + seq * WIDTH + (i * N) // P)
        kr = (block * HK + head) * P + (i * N) % P + col
        if WIDE:
            kr = kr.to(tl.int64)
        kv = kr[:, None] * D + d[None, :]
        key = tl.load(K + kv, d[None, :] < D, 0).to(query.dtype)
        sk = tl.load(KS + kr, n < history, 0)
        scores = tl.dot(query, tl.trans(key)) * SCALE * sk[None, :]
        scores = tl.where(n[None, :] < history, scores, -float("inf"))
        nxt = tl.maximum(mx, tl.max(scores, 1))
        weights = tl.exp(scores - nxt[:, None])
        correction = tl.exp(mx - nxt)
        sv = tl.load(VS + kr, n < history, 0)
        value = tl.load(V + kv, d[None, :] < D, 0).to(query.dtype)
        pv = tl.dot((weights * sv[None, :]).to(query.dtype), value)
        acc = acc * correction[:, None] + pv
        total = total * correction + tl.sum(weights, 1)
        mx = nxt
    tl.store(OUT + offsets, acc / total[:, None], ok)


def prepare_prefix_tiles(
    query_ends: list[int], kv_lengths: list[int], group_size: int, device: torch.device
) -> torch.Tensor | None:
    """Enumerate tiles for sequences with cached context once per scheduler step."""
    tile = 32
    jobs = []
    start = 0
    for seq, (end, kv) in enumerate(zip(query_ends, kv_lengths, strict=True)):
        n = end - start
        hist = kv - n
        if hist < 0:
            raise ValueError("KV length must include every current query token")
        if hist > 0:
            jobs.extend((seq, start, n, hist, i) for i in range(0, n * group_size, tile))
        start = end
    return torch.tensor(jobs, dtype=torch.int32, device=device) if jobs else None


def extend_prefix_attention(
    q: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    table: torch.Tensor,
    jobs: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
) -> None:
    """Merge cached keys/values directly into CANN's suffix result using online softmax."""
    m, n = 32, 32
    _, hq, dim = q.shape
    _, hk, p, _ = kp.shape
    n = min(n, p & -p)
    _extend_prefix[(jobs.shape[0], hk)](
        q,
        kp,
        vp,
        ks,
        vs,
        table,
        jobs,
        out,
        lse,
        table.stride(0),
        hq,
        hk,
        dim,
        p,
        triton.next_power_of_2(dim),
        scale,
        m,
        n,
        kp.numel() > 2**31 - 1,
    )
