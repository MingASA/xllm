/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/kv_cache/layout/vmm_kv_layout.h"

#include <glog/logging.h>

#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

VmmKVLayout::VmmKVLayout(const KVCacheCapacity& capacity) {
  const ModelCacheLayout& model_layout = *capacity.model_layout();
  const bool separate_scales = model_layout.scale_slot_size() != 0;
  const torch::ScalarType dtype =
      separate_scales ? torch::kInt8 : model_layout.dtype();
  const KVCacheShape shape(capacity, model_layout);
  CHECK(shape.has_value_cache_shape());
  CHECK_EQ(capacity.scale_slot_size(), model_layout.scale_slot_size());
#if defined(USE_NPU)
  CHECK_EQ(model_layout.enable_kv_cache_quant(), separate_scales)
      << "INT8 virtual memory requires a separate FP32 scale budget";
  CHECK(!separate_scales ||
        (!model_layout.enable_mla() && !shape.has_index_cache_shape() &&
         shape.key_cache_shape() == shape.value_cache_shape()));
#else
  CHECK(!separate_scales)
      << "Virtual memory does not support quantized KV cache";
#endif
  CHECK(!capacity.enable_mla_kv_cache_quant());
  CHECK(!shape.has_grouped_cache_layout());
  CHECK(!capacity.enable_indexer_cache_quant() &&
        !shape.has_index_cache_scale_shape())
      << "Virtual memory does not support quantized indexer cache";
  CHECK(!model_layout.enable_kpool_cache())
      << "Virtual memory does not support KPool cache";
#if defined(USE_NPU)
  CHECK(!model_layout.use_npu_nz_layout())
      << "Virtual memory does not support the NPU NZ KV cache layout.";
#endif
  const size_t full_attention_layers = model_layout.full_layers().size();
  const size_t indexer_count = model_layout.indexer_layers().size();
  CHECK_GT(full_attention_layers, 0)
      << "Virtual memory requires at least one full-attention layer";
  const size_t element_size = torch::elementSize(dtype);
  tensor_block_bytes_.reserve(separate_scales ? 4 : 3);
  tensor_counts_.reserve(separate_scales ? 4 : 3);
  tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
      shape.key_cache_shape(), element_size));
  tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
      shape.value_cache_shape(), element_size));
  tensor_counts_.assign(2, full_attention_layers);
  if (separate_scales) {
    // The two scale planes share the block IDs of K and V. Using their
    // actual widths keeps the logical page geometry in sync with the mapper.
    const size_t scale_bytes =
        static_cast<size_t>(model_layout.scale_slot_size() / 2) *
        static_cast<size_t>(model_layout.block_size());
    tensor_block_bytes_.insert(tensor_block_bytes_.end(), 2, scale_bytes);
    tensor_counts_.insert(tensor_counts_.end(), 2, full_attention_layers);
  }
  if (shape.has_index_cache_shape()) {
    CHECK_EQ(dtype, torch::kBFloat16)
        << "Virtual memory indexer cache requires BF16";
    CHECK_EQ(shape.index_cache_shape().front(),
             shape.key_cache_shape().front());
    if (indexer_count > 0) {
      tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
          shape.index_cache_shape(), element_size));
      tensor_counts_.emplace_back(indexer_count);
    }
  }
}

void VmmKVLayout::append(VmmKVLayout layout) {
  tensor_block_bytes_.reserve(tensor_block_bytes_.size() +
                              layout.tensor_block_bytes_.size());
  tensor_counts_.reserve(tensor_counts_.size() + layout.tensor_counts_.size());
  tensor_block_bytes_.insert(tensor_block_bytes_.end(),
                             layout.tensor_block_bytes_.begin(),
                             layout.tensor_block_bytes_.end());
  tensor_counts_.insert(tensor_counts_.end(),
                        layout.tensor_counts_.begin(),
                        layout.tensor_counts_.end());
}

VmmKVPageLayout VmmKVLayout::page_layout(size_t page_size) const {
  return VmmKVPageLayout(tensor_block_bytes_, page_size);
}

size_t VmmKVLayout::physical_pages(size_t page_size) const {
  return page_layout(page_size).physical_pages(tensor_counts_);
}

size_t VmmKVLayout::block_capacity(size_t physical_page_budget,
                                   size_t page_size) const {
  return page_layout(page_size).block_capacity(physical_page_budget,
                                               tensor_counts_);
}

void VmmKVLayout::validate_pd_page_size(size_t page_size) const {
  for (size_t bytes : tensor_block_bytes_) {
    CHECK_LE(bytes, page_size)
        << "Virtual memory PD requires each tensor block to fit one page";
    CHECK_EQ(page_size % bytes, 0)
        << "Virtual memory PD tensor blocks must divide the page size";
  }
}

}  // namespace xllm
