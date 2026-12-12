# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Ascend GQA with paged INT8 K/V and per-token, per-head dequantization scales."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.fia._triton.int8_paged import int8_paged_attention, int8_paged_decode
from xllm_kernel.ops.attention.fia.int8_prefix import (
    PrefixRows,
    extend_prefix_attention,
    merge_prefix_attention,
    prepare_prefix_rows,
)
from xllm_kernel.ops.kv_cache import write_int8_kv
from xllm_kernel.ops.kv_cache._triton.scatter_int8_kv import copy_quantized_kv, prepare_quantized_kv_runs
from xllm_kernel.ops.quantization import dynamic_quant
from xllm_kernel.platform import current_platform

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.model_executor.cp_utils import cp_gather_kv
from xllm.python.model_executor.forward_context import (
    borrow_acl_graph_tensor,
    get_forward_context_or_none,
    in_acl_graph,
)

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.layers.attention import Attention


def validate_int8_pages(
    kv_caches: list[LayerCache], num_kv_blocks: int, page_size: int, num_kv_heads: int, head_dim: int
) -> None:
    expected = (num_kv_blocks, page_size, num_kv_heads, head_dim)
    scale_shape = (num_kv_blocks, num_kv_heads, page_size)
    for cache in kv_caches:
        if cache.key is None:
            if cache.value is not None or cache.key_scale is not None or cache.value_scale is not None:
                raise ValueError("INT8 cache components must be bound together")
            continue
        if any(
            page is None
            or page.device != cache.key.device
            or page.dtype != torch.int8
            or page.shape != expected
            or not page.transpose(1, 2).is_contiguous()
            for page in (cache.key, cache.value)
        ):
            raise ValueError("INT8 GQA requires head-major signed INT8 K/V pages")
        if any(
            scale is None
            or scale.device != cache.key.device
            or scale.dtype != torch.float32
            or scale.shape != scale_shape
            or not scale.is_contiguous()
            for scale in (cache.key_scale, cache.value_scale)
        ):
            raise ValueError("INT8 GQA requires contiguous FP32 scale pages shaped [block, head, token]")


class NpuInt8AttentionBackend(NpuPagedAttentionBackend):
    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        super().bind_kv_caches(kv_caches)
        self._a3_mrope = current_platform.get_ascend_soc_generation() == "a3"
        self._prefix_rows: PrefixRows | None = None
        self._bulk_runs: tuple[torch.Tensor, torch.Tensor] | None = None
        validate_int8_pages(kv_caches, self.num_kv_blocks, self.page_size, self.num_kv_heads, self.head_dim)

    def prepare(self, metadata: AttentionMetadata, *, graph_mode: bool = False) -> None:
        super().prepare(metadata, graph_mode=graph_mode)
        self._prefix_rows = None
        self._bulk_runs = None
        # Uniform verification and block-diffusion drafts use the same request
        # table as decode, including when the upstream dense backend would
        # select its packed prefill operator for grouped queries.
        self._paged_prefill = metadata.is_prefill or metadata.is_chunked_prefill or getattr(metadata, "is_mixed", False)
        self._causal = self.causal and getattr(metadata, "is_causal", True)
        self._query_ends = None
        if not self._paged_prefill:
            if self._block_table_i32 is None or metadata.kv_seq_lens is None:
                raise ValueError("INT8 decode requires request pages and device KV lengths")
            ends = self._actual_seq_q
            if ends and any(end != (i + 1) * ends[0] for i, end in enumerate(ends)):
                self._query_ends = self._query_sequence_ends(metadata.q_cu_seq_lens, len(ends))
                if self._query_ends is None:
                    raise ValueError("ragged INT8 decode requires packed query ends")
            return
        if graph_mode:
            raise ValueError("INT8 KV supports ACL graphs for decode only")
        slots = self._full_slot_mapping(metadata)
        if self.sliding_window > 0 and self._block_table_i32 is not None:
            ends = self._actual_seq_lens or [slots.numel()]
            if any(
                length > end - start
                for length, start, end in zip(self._actual_seq_kv, [0, *ends[:-1]], ends, strict=True)
            ):
                self._query_ends = self._query_sequence_ends(metadata.q_cu_seq_lens, len(ends))
                if self._query_ends is None or metadata.kv_seq_lens is None:
                    raise ValueError("windowed INT8 continuation requires packed query ends and device lengths")
        elif self._block_table_i32 is not None:
            self._prefix_rows = prepare_prefix_rows(
                self._actual_seq_lens or [slots.numel()],
                self._actual_seq_kv,
                self.num_heads // self.num_kv_heads,
                self._block_table_i32,
            )
        # At 4096 token/head rows CANN's bulk quantization overtakes the scalar scatter.
        if slots.numel() * self.num_kv_heads >= 4096:
            capacity = self.num_kv_blocks * self.page_size
            slots = slots.contiguous()
            self._bulk_runs = slots, prepare_quantized_kv_runs(slots, self.page_size, capacity, self.head_dim)

    def _fia_options(self, cache: LayerCache) -> dict:
        return dict(
            input_layout="BNSD",
            num_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            scale=self.scale,
            block_size=self.page_size,
            key_antiquant_scale=cache.key_scale,
            value_antiquant_scale=cache.value_scale,
            key_antiquant_mode=5,
            value_antiquant_mode=5,
        )

    def _prepare_paged_graph(self, *, workspace_kv_length: int | None = None) -> None:
        # FIA antiquant mode 5 is used only for ordinary one-query decode.
        # Live lengths, wider groups and non-causal queries use the device
        # kernel and need neither a dummy FIA workspace nor Host task updates.
        if (
            self._actual_seq_q[-1] != len(self._actual_seq_q)
            or self.sliding_window > 0
            or not self.causal
            or not getattr(self._metadata, "is_causal", True)
        ):
            self._paged_graph_state = None
            return
        super()._prepare_paged_graph(workspace_kv_length=workspace_kv_length)

    def _allocate_graph_workspace(
        self, graph_batch_size: int, block_table: torch.Tensor, *, actual_seq_kv: list[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        # All full-attention layers have the same page and scale descriptors.
        cache = next(cache for cache in self._kv_caches if cache.key is not None)
        query = torch.empty(graph_batch_size, self.num_heads, 1, self.head_dim, device=self.device, dtype=self.dtype)
        return self._fused_attention.workspace(
            query=query,
            key=cache.key.transpose(1, 2),
            value=cache.value.transpose(1, 2),
            block_table=block_table,
            actual_seq_lengths_kv=self._actual_seq_kv if actual_seq_kv is None else actual_seq_kv,
            **self._fia_options(cache),
        )

    def execute(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: Attention) -> torch.Tensor:
        cache = self._kv_caches[layer.layer_id]
        query = q.view(-1, self.num_heads, self.head_dim).contiguous()
        key_pages = cache.key.transpose(1, 2)
        value_pages = cache.value.transpose(1, 2)
        # AOT functionalization of an in-place scatter can clone the entire
        # page pool. Keep the writer and host-list FIA prefill outside FX.
        update = self._compiled_update if torch.compiler.is_compiling() else self._update
        output = update(query, k, v, cache, key_pages, value_pages)
        if output is not None:
            return output
        if torch.compiler.is_compiling():
            return int8_paged_decode(
                query,
                key_pages,
                value_pages,
                cache.key_scale,
                cache.value_scale,
                self._block_table_i32,
                self._metadata.kv_seq_lens,
                self.scale,
                self._causal,
                self.sliding_window,
                self._query_ends,
            ).flatten(1)
        return self._decode_stored(query, cache, key_pages, value_pages)

    def _update(
        self,
        query: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cache: LayerCache,
        key_pages: torch.Tensor,
        value_pages: torch.Tensor,
    ) -> torch.Tensor | None:
        metadata = cast("AttentionMetadata | None", self._metadata)
        assert metadata is not None
        key = k.view(-1, self.num_kv_heads, self.head_dim)
        value = v.view_as(key)
        context = get_forward_context_or_none()
        cp = context.cp_context if context is not None else None
        if cp is not None:
            if cp.has_prefix or not self._causal or self.sliding_window:
                raise NotImplementedError("Ascend INT8 CP requires a fresh causal full-attention prompt")
            key = cp_gather_kv(key.contiguous(), cp)
            value = cp_gather_kv(value.contiguous(), cp)
        if self._bulk_runs is None:
            write_int8_kv(
                key,
                value,
                self._full_slot_mapping(metadata),
                key_pages,
                value_pages,
                cache.key_scale,
                cache.value_scale,
            )
        else:
            slots, runs = self._bulk_runs
            key, value = key.contiguous(), value.contiguous()
            ki, ks = dynamic_quant(key)
            vi, vs = dynamic_quant(value)
            copy_quantized_kv(
                slots, ki, vi, ks, vs, key_pages, value_pages, cache.key_scale, cache.value_scale, runs=runs
            )

        if cp is not None:
            return self._attend_cp_segments(query, key, value, cp)
        if self._paged_prefill:
            # Current K/V are still in model precision. Only a cached prefix needs antiquantization.
            ends = self._actual_seq_lens or [query.shape[0]]
            output, lse = self._fused_attention(
                query,
                key.contiguous(),
                value.contiguous(),
                input_layout="TND",
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                scale=self.scale,
                **self._fia_visibility.packed(causal=self._causal, sliding_window=self.sliding_window),
                actual_seq_lengths=ends,
                actual_seq_lengths_kv=ends,
                softmax_lse_flag=self._prefix_rows is not None or self._query_ends is not None,
            )
            if self._query_ends is not None:
                # Each successive token evicts one more prefix key. Retain
                # full precision within the current chunk and only stream
                # the still-visible part of each compressed history.
                prefix, prefix_lse = int8_paged_attention(
                    query,
                    key_pages,
                    value_pages,
                    cache.key_scale,
                    cache.value_scale,
                    self._block_table_i32,
                    metadata.kv_seq_lens,
                    self.scale,
                    causal=self._causal,
                    window=self.sliding_window,
                    query_ends=self._query_ends,
                    prefix_only=True,
                    return_lse=True,
                )
                output = merge_prefix_attention(output, lse, prefix, prefix_lse)
            elif self._prefix_rows is not None:
                output = extend_prefix_attention(
                    self._fused_attention,
                    query,
                    key_pages,
                    value_pages,
                    self._fia_options(cache),
                    self._prefix_rows,
                    output,
                    lse,
                )
            return output.reshape(query.shape[0], self.num_heads * self.head_dim)
        return None

    _compiled_update = torch.compiler.disable(_update)

    def try_execute_qkv_mrope(
        self,
        qkvg: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin: torch.Tensor,
        gather_pattern: torch.Tensor,
        eps: float,
        layer: Attention,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        metadata = cast("AttentionMetadata | None", self._metadata)
        if metadata is None or self._paged_prefill or not self._a3_mrope or not in_acl_graph():
            return None
        slots = self._full_slot_mapping(metadata)
        # The standalone writer parallelizes more than two KV heads across
        # subcores when a decode batch only uses one vector-core pair.
        if slots.numel() <= 2 and self.num_kv_heads > 2:
            return None

        from xllm_kernel.ops.positional_encoding.tilelang import try_split_qkv_rmsnorm_mrope_to_int8_cache

        cache = self._kv_caches[layer.layer_id]
        key_pages = cache.key.transpose(1, 2)
        value_pages = cache.value.transpose(1, 2)
        projected = try_split_qkv_rmsnorm_mrope_to_int8_cache(
            qkvg,
            q_weight,
            k_weight,
            cos_sin,
            gather_pattern,
            eps,
            self.num_heads,
            slots=slots,
            key_pages=key_pages,
            value_pages=value_pages,
            key_scales=cache.key_scale,
            value_scales=cache.value_scale,
        )
        if projected is None:
            return None
        query, gate = projected
        return self._decode_stored(query, cache, key_pages, value_pages), gate

    def _decode_stored(
        self, query: torch.Tensor, cache: LayerCache, key_pages: torch.Tensor, value_pages: torch.Tensor
    ) -> torch.Tensor:
        metadata = self._metadata
        assert metadata is not None
        prepared = getattr(metadata, "prepared_attention_state", None)
        live_lengths = getattr(prepared, "device_kv_lengths", None)
        if (
            live_lengths is not None
            or query.size(0) != len(self._actual_seq_kv)
            or self.sliding_window > 0
            or not self._causal
            or self._query_ends is not None
        ):
            # The accepted length can shrink after Host preparation. Every
            # query reads the live bound, so rejected bytes and scales remain
            # unreachable until the writer replaces them together.
            output, _ = int8_paged_attention(
                query,
                key_pages,
                value_pages,
                cache.key_scale,
                cache.value_scale,
                self._block_table_i32,
                metadata.kv_seq_lens if live_lengths is None else live_lengths,
                self.scale,
                causal=self._causal,
                window=self.sliding_window,
                query_ends=self._query_ends,
            )
            return output.flatten(1)
        query = query.unsqueeze(2)
        options = self._fia_options(cache)
        context = get_forward_context_or_none()
        if context is None or context.execution_state is None:
            output, _ = self._fused_attention(
                query,
                key_pages,
                value_pages,
                block_table=self._block_table_i32,
                actual_seq_lengths_kv=self._actual_seq_kv,
                **options,
            )
        else:
            state = self._paged_graph_state
            if state is None:
                raise RuntimeError("INT8 decode graph requires prepared FIA workspace")
            output = state.output.view_as(query) if state.output is not None else torch.empty_like(query)
            capture = context.acl_graph
            borrow = capture is not None and state.output is None
            options.update(
                block_table=state.block_table,
                actual_seq_lengths_kv=state.kv,
                workspace=state.workspace,
                out=[borrow_acl_graph_tensor(output) if borrow else output, state.lse],
            )
            if capture is None:
                self._fused_attention.out(query, key_pages, value_pages, **options)
            else:
                capture.capture_task(
                    self._fused_attention.out,
                    borrow_acl_graph_tensor(query) if borrow else query,
                    key_pages,
                    value_pages,
                    **options,
                )
        return output.reshape(query.size(0), self.num_heads * self.head_dim)
