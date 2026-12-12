# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Run on Ascend or with TRITON_INTERPRET=1 on a CPU developer host."""

import os

import pytest
import torch


@pytest.mark.parametrize(
    ("widths", "causal", "window", "prefix_only", "ratio"),
    [
        ([1, 1], True, 0, False, 1),
        ([3, 3], True, 0, False, 3),
        ([5, 5], False, 0, False, 2),
        ([4, 4], True, 17, False, 1),
        ([5, 2], True, 4, True, 2),
        ([2, 7], False, 0, False, 2),
    ],
)
def test_live_int8_pages(widths: list[int], causal: bool, window: int, prefix_only: bool, ratio: int) -> None:
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    else:
        pytest.importorskip("torch_npu")
        device = torch.device("npu")
    from xllm_kernel.ops.attention.fia._triton.int8_paged import int8_paged_attention

    rng = torch.Generator().manual_seed(2026)
    dim, heads, page = 96, 2, 32
    data = [torch.randint(-127, 128, (5, heads, page, dim), dtype=torch.int8, generator=rng) for _ in range(2)]
    scales = [torch.rand((5, heads, page), generator=rng) * 0.025 for _ in range(2)]
    for scale in scales:
        scale[0] = float("nan")
    table = torch.tensor([[3, 1, 0], [3, 2, 4]], dtype=torch.int32)
    q = torch.randn((sum(widths), heads * ratio, dim), generator=rng)
    ends = torch.tensor(widths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    live = torch.empty(2, dtype=torch.int32, device=device)
    operands = [t.to(device) for t in (q, *data, *scales, table[:, :2])]
    for lengths in ([37, 51], [33, 9]):
        live.copy_(torch.tensor(lengths, dtype=torch.int32))
        actual, lse = int8_paged_attention(
            *operands,
            live,
            dim**-0.5,
            causal=causal,
            window=window,
            prefix_only=prefix_only,
            query_ends=ends.to(device) if widths[0] != widths[1] else None,
            return_lse=True,
        )
        assert lse is not None
        for request, (length, width) in enumerate(zip(lengths, widths, strict=True)):
            k, v = [
                (tensor.float() * scale[..., None])[table[request].long()]
                .transpose(1, 2)
                .reshape(-1, heads, dim)
                .repeat_interleave(ratio, 1)
                for tensor, scale in zip(data, scales, strict=True)
            ]
            for i in range(width):
                token = int(ends[request]) - width + i
                visible = length - width + i + 1
                start = max(0, visible - window) if window else 0
                stop = length - width if prefix_only else visible if causal else length
                logits = torch.einsum("hd,shd->hs", q[token], k[start:stop]) * dim**-0.5
                expected = torch.einsum("hs,shd->hd", logits.softmax(-1), v[start:stop])
                torch.testing.assert_close(actual[token].cpu(), expected, rtol=1e-4, atol=5e-6)
                torch.testing.assert_close(lse[token, :, 0].cpu(), logits.logsumexp(-1), rtol=1e-4, atol=5e-6)


@pytest.mark.parametrize("heads", [1, 3])
def test_scatter_skips_invalid_slots_and_preserves_paired_scales(heads: int) -> None:
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    else:
        pytest.importorskip("torch_npu")
        device = torch.device("npu")
    from xllm_kernel.ops.kv_cache._triton.scatter_int8_kv import copy_quantized_kv, prepare_quantized_kv_runs

    page, dim = 32, 96
    slots = torch.tensor([*range(32), *range(49, 81), -1, 128, 117, 93], dtype=torch.int32)
    rng = torch.Generator().manual_seed(8)
    inputs = [torch.randint(-127, 128, (slots.numel(), heads, dim), dtype=torch.int8, generator=rng) for _ in range(2)]
    inputs += [torch.rand((slots.numel(), heads), generator=rng) for _ in range(2)]
    expected = [torch.full((4, heads, page, *x.shape[2:]), -1, dtype=x.dtype) for x in inputs]
    targets = [t.clone().to(device) for t in expected]
    for i, slot in enumerate(slots.tolist()):
        if 0 <= slot < 4 * page:
            for dest, src in zip(expected, inputs, strict=True):
                dest[slot // page, :, slot % page] = src[i]
    slots = slots.to(device)
    runs = prepare_quantized_kv_runs(slots, page, 4 * page, dim)
    assert runs.cpu().tolist() == [0, -1, -1]
    copy_quantized_kv(slots, *(t.to(device) for t in inputs), *targets, runs=runs)
    for page_tensor, reference in zip(targets, expected, strict=True):
        torch.testing.assert_close(page_tensor.cpu(), reference, rtol=0, atol=0)


def test_packed_padding_and_empty_shards_have_no_softmax_mass() -> None:
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    else:
        pytest.importorskip("torch_npu")
        device = torch.device("npu")
    from xllm_kernel.ops.attention.fia._triton.int8_paged import int8_paged_attention

    q = torch.zeros(6, 1, 64, device=device)
    pages = torch.ones(2, 1, 32, 64, dtype=torch.int8, device=device)
    scales = torch.ones(2, 1, 32, device=device)
    scales[0].fill_(float("nan"))
    table = torch.tensor([[0], [-1], [1]], dtype=torch.int32, device=device)
    lengths = torch.tensor([0, 7, 4], dtype=torch.int32, device=device)
    ends = torch.tensor([1, 3, 4], dtype=torch.int32, device=device)
    out, lse = int8_paged_attention(
        q, pages, pages, scales, scales, table, lengths, 0.125, causal=False, query_ends=ends, return_lse=True
    )
    expected = torch.zeros_like(q)
    expected[3] = 1.0
    torch.testing.assert_close(out, expected)
    assert lse is not None
    assert torch.isneginf(lse.cpu()).flatten().tolist() == [True, True, True, False, True, True]


def test_compiled_reader_keeps_page_table_lengths_and_scales_live() -> None:
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    else:
        pytest.importorskip("torch_npu")
        device = torch.device("npu")
    from xllm_kernel.ops.attention.fia._triton.int8_paged import int8_paged_decode

    def decode(q, k, v, ks, vs, table, lengths):
        return int8_paged_decode(q, k, v, ks, vs, table, lengths, 0.125, True, 0, None).flatten(1) + 1

    run = torch.compile(decode, backend="inductor", fullgraph=True)
    q = torch.zeros(1, 2, 64, device=device)
    k = torch.ones(2, 1, 32, 64, dtype=torch.int8, device=device)
    v = torch.ones_like(k)
    ks = torch.ones(2, 1, 32, device=device)
    vs = torch.full_like(ks, float("nan"))
    table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    lengths = torch.ones(1, dtype=torch.int32, device=device)
    for block, count, magnitude in [(0, 3, 8), (1, 5, 2), (0, 1, 4)]:
        table.fill_(block)
        lengths.fill_(count)
        vs[block].fill_(float("nan"))
        vs[block, :, :count].fill_(magnitude)
        output = run(q, k, v, ks, vs, table, lengths)
        torch.testing.assert_close(output, torch.full_like(output, magnitude + 1))


def test_mixed_prefix_groups_exclude_fresh_prompt_and_reuse_identity_table() -> None:
    from xllm_kernel.ops.attention.fia.int8_prefix import prepare_prefix_rows

    pages = torch.tensor([[3, 4], [3, 6], [1, 5]], dtype=torch.int32)
    # Two requests share a prefix, while the long fresh request has none.
    plan = prepare_prefix_rows([1, 2, 4098], [129, 129, 4096], 1, pages)
    assert plan.group == 1 and plan.unpad is None
    assert plan.query is plan.active
    assert plan.active.tolist() == [0, 1]
    assert plan.lengths == [128, 128]
    torch.testing.assert_close(plan.pages, pages[:2])
    plan = prepare_prefix_rows([3, 6, 9], [131, 131, 11], 4, pages)
    assert plan.group == 3 and plan.pages is pages
    assert plan.query is plan.active is plan.unpad is None
    assert plan.lengths == [128, 128, 8]


def test_ragged_prefix_group_round_trip_and_empty_history() -> None:
    from xllm_kernel.ops.attention.fia.int8_prefix import prepare_prefix_rows

    pages = torch.arange(12, dtype=torch.int32).view(3, 4)
    assert prepare_prefix_rows([1, 3, 6], [1, 2, 3], 8, pages) is None
    plan = prepare_prefix_rows([9, 12, 14], [41, 3, 66], 8, pages)
    assert plan.group == 8
    assert plan.lengths == [32, 32, 64]
    assert plan.query[plan.unpad].tolist() == [*range(9), 12, 13]
    assert plan.active.tolist() == plan.query[plan.unpad].tolist()
    torch.testing.assert_close(plan.pages, pages[[0, 0, 2]])
    with pytest.raises(ValueError, match="KV length"):
        prepare_prefix_rows([1, 0, 6], [1, 2, 6], 8, pages)
