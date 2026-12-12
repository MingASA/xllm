/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/kv_cache/storage/quantized_kv_cache_impl.h"

#include <utility>

#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/storage/host_cache_layout.h"
#include "core/kv_cache/storage/kv_cache_tensor_factory.h"

namespace xllm {

QuantizedKVCacheImpl::QuantizedKVCacheImpl(
    const QuantizedKVCacheTensors& tensors)
    : KVCacheImpl(tensors.kv_cache_tensors),
      key_cache_scale_(tensors.key_cache_scale),
      value_cache_scale_(tensors.value_cache_scale) {}

QuantizedKVCacheImpl::QuantizedKVCacheImpl(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options)
    : QuantizedKVCacheImpl(
          create_quantized_kv_cache_tensors(kv_cache_shape, create_options)) {}

#if defined(USE_NPU)
QuantizedKVCacheImpl::QuantizedKVCacheImpl(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options,
    int64_t layer_count) {
  const auto& shape = kv_cache_shape.key_cache_shape();
  CHECK(shape.size() == 4 && shape == kv_cache_shape.value_cache_shape())
      << "INT8 Host KV requires matching [block, token, head, dim] shapes.";
  // Keep FIA's physical order. DMA and Store operate on contiguous blocks
  // across the Full layers without transposing or dequantizing the payload.
  auto pages = build_host_group_tensor_shape(
      shape, create_options.host_blocks_factor(), layer_count);
  std::swap(pages[2], pages[3]);
  host_page_aligned_regions_.reserve(4);
  create_host_tensor(create_options,
                     KVCacheTensorRole::KEY,
                     pages,
                     torch::kInt8,
                     &key_cache_,
                     &key_cache_shape_);
  create_host_tensor(create_options,
                     KVCacheTensorRole::VALUE,
                     pages,
                     torch::kInt8,
                     &value_cache_,
                     &value_cache_shape_);
  pages.pop_back();
  create_host_tensor(create_options,
                     KVCacheTensorRole::KEY_SCALE,
                     pages,
                     torch::kFloat32,
                     &key_cache_scale_,
                     nullptr);
  create_host_tensor(create_options,
                     KVCacheTensorRole::VALUE_SCALE,
                     pages,
                     torch::kFloat32,
                     &value_cache_scale_,
                     nullptr);
}
#endif

std::optional<torch::Tensor> QuantizedKVCacheImpl::get_k_cache_scale() const {
  if (!key_cache_scale_.defined() || key_cache_scale_.numel() == 0) {
    return std::nullopt;
  }
  return key_cache_scale_;
}

std::optional<torch::Tensor> QuantizedKVCacheImpl::get_v_cache_scale() const {
  if (!value_cache_scale_.defined() || value_cache_scale_.numel() == 0) {
    return std::nullopt;
  }
  return value_cache_scale_;
}

#if defined(USE_NPU)
std::vector<KVCacheTensor> QuantizedKVCacheImpl::get_cache_tensors() const {
  auto tensors = KVCacheImpl::get_cache_tensors();
  // The model sees token-major views. DMA and shard descriptors need the
  // contiguous physical order. Host groups already include a layer axis.
  for (auto& component : tensors) {
    if ((component.role == KVCacheTensorRole::KEY ||
         component.role == KVCacheTensorRole::VALUE) &&
        component.tensor.dim() == 4) {
      component.tensor = component.tensor.transpose(1, 2);
    }
    CHECK(component.tensor.is_contiguous());
  }
  return tensors;
}

BlockTypeTensorMap QuantizedKVCacheImpl::get_block_type_tensors(
    BlockType type) const {
  BlockTypeTensorMap tensors;
  if (type == BlockType::KV) {
    for (const auto& component : get_cache_tensors()) {
      tensors.emplace(component.role, component.tensor);
    }
  }
  return tensors;
}
#endif

}  // namespace xllm
