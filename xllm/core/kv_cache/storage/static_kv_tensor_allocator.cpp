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

#include "core/kv_cache/storage/static_kv_tensor_allocator.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>

#include "core/kv_cache/layout/vmm_kv_page_layout.h"

namespace xllm {

class StaticDraftKVTensorAllocator final : public KVTensorAllocator {
 public:
  explicit StaticDraftKVTensorAllocator(
      std::shared_ptr<StaticKVTensorAllocator> arena)
      : arena_(std::move(arena)) {
    CHECK(arena_ != nullptr);
    CHECK_GT(arena_->layout().draft_layer_count(), 0u);
  }

  void begin_layer(int64_t layer_id) override {
    CHECK_GE(layer_id, 0);
    CHECK_LT(static_cast<size_t>(layer_id),
             arena_->layout().draft_layer_count());
    CHECK(started_layers_.emplace(layer_id).second)
        << "Static draft cache layer cannot be allocated twice";
    current_layer_id_ = layer_id;
    allocated_roles_ = 0;
  }

  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    CHECK_GE(current_layer_id_, 0)
        << "Static draft cache allocation requires an explicit layer";
    const auto& layout =
        arena_->layout().draft_tensor_layout(current_layer_id_, role);
    const uint32_t role_mask = 1u << static_cast<uint32_t>(
                                   static_cast<KVCacheTensorRole::Value>(role));
    CHECK_EQ(allocated_roles_ & role_mask, 0u)
        << "Static draft cache role cannot be allocated twice in one layer";
    torch::Tensor tensor =
        arena_->allocate_tensor(layout, role, shape, dtype, device);
    allocated_roles_ |= role_mask;
    return tensor;
  }

 private:
  std::shared_ptr<StaticKVTensorAllocator> arena_;
  std::unordered_set<int64_t> started_layers_;
  int64_t current_layer_id_ = -1;
  uint32_t allocated_roles_ = 0;
};

StaticKVTensorAllocator::StaticKVTensorAllocator(StaticKVLayout layout,
                                                 const torch::Device& device)
    : layout_(std::move(layout)),
      initialized_full_block_epochs_(layout_.num_slots(), 0) {
  CHECK_GT(layout_.bytes_used(), 0u)
      << "Static tensor storage requires an arena capacity";
  const int64_t data_bytes =
      static_cast<int64_t>(layout_.bank_count() * layout_.bank_bytes());
  const auto options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);
  arena_ = torch::zeros({data_bytes}, options);
  if (layout_.full_scale_row_bytes() != 0) {
    scale_arena_ = torch::zeros(
        {static_cast<int64_t>(layout_.bytes_used()) - data_bytes}, options);
  }
  LOG(INFO) << "Static shared KV arena: logical_slots=" << layout_.num_slots()
            << ", physical_slabs=" << layout_.num_slabs()
            << ", slab_bytes=" << layout_.slab_bytes()
            << ", banks=" << layout_.bank_count()
            << ", draft_layers=" << layout_.draft_layer_count()
            << ", bank_bytes=" << layout_.bank_bytes()
            << ", slice_bytes=" << layout_.slice_bytes()
            << ", arena_bytes=" << layout_.bytes_used()
            << ", Full_pair_bytes=" << layout_.full_pair_bytes()
            << ", Conv_bytes=" << layout_.conv_row_bytes()
            << ", SSM_bundle_bytes=" << layout_.ssm_bundle_bytes()
            << ", checkpoint_stride=" << layout_.checkpoint_stride();
}

bool StaticKVTensorAllocator::needs_full_block_initialization(
    const std::vector<int32_t>& rows,
    const std::vector<uint64_t>& lease_epochs) const {
  const size_t row_width = layout_.full_layer_count() + 1;
  CHECK_EQ(rows.size() % row_width, 0u);
  CHECK_EQ(lease_epochs.size(), rows.size() / row_width);
  bool needs_initialization = false;
  for (size_t i = 0; i < lease_epochs.size(); ++i) {
    const int32_t id = rows[i * row_width];
    CHECK_GE(id, 0);
    CHECK_LT(static_cast<size_t>(id), layout_.num_slots());
    if (id != 0) {
      CHECK_GT(lease_epochs[i], 0u);
      needs_initialization |=
          initialized_full_block_epochs_[id] != lease_epochs[i];
    }
  }
  return needs_initialization;
}

void StaticKVTensorAllocator::initialize_full_blocks(
    const std::vector<int32_t>& rows,
    const std::vector<uint64_t>& lease_epochs) {
  const size_t row_width = layout_.full_layer_count() + 1;
  std::vector<int64_t> bundle_indices;
  bundle_indices.reserve(lease_epochs.size());
  for (size_t i = 0; i < lease_epochs.size(); ++i) {
    const int32_t* entry = rows.data() + i * row_width;
    const int32_t id = entry[0];
    if (id == 0 || initialized_full_block_epochs_[id] == lease_epochs[i]) {
      continue;
    }
    bundle_indices.emplace_back(
        static_cast<int64_t>(entry[1]) /
        static_cast<int64_t>(2 * layout_.full_layers_per_bank()));
    initialized_full_block_epochs_[id] = lease_epochs[i];
  }
  if (bundle_indices.empty()) {
    return;
  }
  std::sort(bundle_indices.begin(), bundle_indices.end());
  const int64_t bundle_bytes =
      static_cast<int64_t>(layout_.full_bundle_bytes());
  const int64_t bank_count = static_cast<int64_t>(layout_.bank_count());
  const torch::Tensor banks = arena_.view({bank_count, -1});
  const int64_t scale_bundle_bytes = static_cast<int64_t>(
      2 * layout_.full_layers_per_bank() * layout_.full_scale_row_bytes());
  const torch::Tensor scale_banks = scale_arena_.defined()
                                        ? scale_arena_.view({bank_count, -1})
                                        : torch::Tensor();
  size_t range_begin = 0;
  while (range_begin < bundle_indices.size()) {
    size_t range_end = range_begin + 1;
    while (range_end < bundle_indices.size() &&
           bundle_indices[range_end] <= bundle_indices[range_end - 1] + 1) {
      ++range_end;
    }
    const int64_t first = bundle_indices[range_begin];
    const int64_t count = bundle_indices[range_end - 1] - first + 1;
    // Keep cached leases untouched when retyping a slab from Conv or SSM.
    banks.narrow(/*dim=*/1, first * bundle_bytes, count * bundle_bytes).zero_();
    if (scale_banks.defined()) {
      scale_banks
          .narrow(
              /*dim=*/1, first * scale_bundle_bytes, count * scale_bundle_bytes)
          .zero_();
    }
    range_begin = range_end;
  }
}

void StaticKVTensorAllocator::begin_layer(int64_t layer_id) {
  CHECK(layout_.has_layer(layer_id)) << "Unknown static cache layer";
  CHECK(started_layers_.emplace(layer_id).second)
      << "Static cache layer cannot be allocated twice";
  current_layer_id_ = layer_id;
  allocated_roles_ = 0;
}

torch::Tensor StaticKVTensorAllocator::allocate(
    KVCacheTensorRole role,
    const std::vector<int64_t>& shape,
    torch::ScalarType dtype,
    const torch::Device& device) {
  CHECK_GE(current_layer_id_, 0)
      << "Static cache allocation requires an explicit layer";
  const StaticKVTensorLayout& tensor =
      layout_.tensor_layout(current_layer_id_, role);
  const uint32_t role_mask =
      1u << static_cast<uint32_t>(static_cast<KVCacheTensorRole::Value>(role));
  CHECK_EQ(allocated_roles_ & role_mask, 0u)
      << "Static cache role cannot be allocated twice in one layer";
  torch::Tensor view = allocate_tensor(tensor, role, shape, dtype, device);
  allocated_roles_ |= role_mask;
  return view;
}

torch::Tensor StaticKVTensorAllocator::allocate_tensor(
    const StaticKVTensorLayout& tensor,
    KVCacheTensorRole role,
    const std::vector<int64_t>& shape,
    torch::ScalarType dtype,
    const torch::Device& device) const {
  CHECK_EQ(device, arena_.device());
  CHECK_EQ(dtype, layout_.dtype(role));
  CHECK(!shape.empty());
  CHECK_LE(layout_.num_slots(),
           static_cast<size_t>(std::numeric_limits<int64_t>::max()) /
               tensor.rows_per_slot);
  const size_t expected_slots = layout_.num_slots() * tensor.rows_per_slot;
  CHECK_EQ(shape.front(), static_cast<int64_t>(expected_slots))
      << "Static cache logical capacity does not match the layout";
  CHECK_EQ(
      VmmKVPageLayout::tensor_block_bytes(shape, torch::elementSize(dtype)),
      tensor.row_bytes)
      << "Static cache inner row geometry does not match the layout";

  std::vector<int64_t> view_shape = shape;
  view_shape.front() = static_cast<int64_t>(tensor.view_rows);
  const int64_t view_bytes =
      static_cast<int64_t>(tensor.view_rows * tensor.row_bytes);
  const bool scale = role == KVCacheTensorRole::KEY_SCALE ||
                     role == KVCacheTensorRole::VALUE_SCALE;
  torch::Tensor view =
      (scale ? scale_arena_ : arena_)
          .narrow(
              /*dim=*/0, static_cast<int64_t>(tensor.offset_bytes), view_bytes)
          .view(dtype)
          .view(view_shape);
  CHECK(view.is_contiguous());
  return view;
}

std::shared_ptr<KVTensorAllocator> create_static_draft_kv_tensor_allocator(
    std::shared_ptr<StaticKVTensorAllocator> arena) {
  return std::make_shared<StaticDraftKVTensorAllocator>(std::move(arena));
}

}  // namespace xllm
