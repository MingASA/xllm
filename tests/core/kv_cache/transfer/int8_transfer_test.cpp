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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/kv_cache/storage/cache_layout_builder.h"
#include "core/kv_cache/transfer/reshard_planner.h"

namespace xllm {
namespace {

struct Int8Peer {
  WorkerCacheLayoutManifest manifest;
  std::vector<torch::Tensor> buffers;
};

Int8Peer make_peer(int32_t tp_rank, int32_t tp_size) {
  Int8Peer peer;
  WorkerCacheLayoutManifest& manifest = peer.manifest;
  manifest.incarnation_id =
      std::to_string(tp_size) + "-" + std::to_string(tp_rank);
  manifest.layout_generation = 1;
  manifest.addr = manifest.incarnation_id;
  manifest.fingerprint = "int8-transfer-test";
  manifest.backend = "npu";
  manifest.layout_family = kHeadMajorInt8Layout;
  manifest.coordinates.tp_rank = tp_rank;
  manifest.coordinates.tp_size = tp_size;

  CacheTensorLayoutContext context;
  context.tp_rank = tp_rank;
  context.tp_size = tp_size;
  context.head_major_layout = true;
  context.kv_head_count = 4;
  context.block_token_capacity = 32;
  const int64_t heads = context.kv_head_count / tp_size;
  constexpr std::array<KVCacheTensorRole, 4> kRoles = {
      KVCacheTensorRole::KEY,
      KVCacheTensorRole::VALUE,
      KVCacheTensorRole::KEY_SCALE,
      KVCacheTensorRole::VALUE_SCALE};
  peer.buffers.reserve(kRoles.size());
  manifest.tensors.reserve(kRoles.size());
  for (KVCacheTensorRole role : kRoles) {
    const bool scale = role == KVCacheTensorRole::KEY_SCALE ||
                       role == KVCacheTensorRole::VALUE_SCALE;
    torch::Tensor& page = peer.buffers.emplace_back(
        scale ? torch::zeros({3, heads, 32}, torch::kFloat32)
              : torch::zeros({3, heads, 32, 128}, torch::kInt8));
    KVCacheTensor tensor{role, page};
    std::string error;
    EXPECT_TRUE(describe_cache_tensor(context, &tensor, &error)) << error;
    CacheTensorManifest& entry = manifest.tensors.emplace_back();
    entry.role = static_cast<int32_t>(role);
    entry.group_id = tensor.group_id;
    entry.mooncake_buffer_id = static_cast<int64_t>(peer.buffers.size() - 1);
    entry.scalar_type = static_cast<int32_t>(page.scalar_type());
    entry.element_bytes = page.element_size();
    entry.shape = page.sizes().vec();
    entry.stride = page.strides().vec();
    entry.contiguous = page.is_contiguous();
    entry.resource_count = page.size(0);
    entry.resource_stride_bytes = page[0].nbytes();
    entry.buffer_bytes = page.nbytes();
    entry.block_token_capacity = context.block_token_capacity;
    entry.shard = std::move(tensor.shard_descriptor.value());
  }
  return peer;
}

TEST(Int8TransferTest, ReshardsHeadsAndScalesFromTwoWorkers) {
  Int8Peer dst = make_peer(/*tp_rank=*/0, /*tp_size=*/1);
  std::vector<WorkerCacheLayoutManifest> manifests;
  manifests.reserve(2);
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {2};
  mapping.remote_ids = {1};
  ReshardPlanner planner;
  for (int32_t rank = 0; rank < 2; ++rank) {
    Int8Peer src = make_peer(rank, /*tp_size=*/2);
    for (size_t role = 0; role < src.buffers.size(); ++role) {
      auto block = src.buffers[role][2];
      block.copy_(torch::arange(block.numel()).view_as(block) + rank * 13 +
                  role);
    }

    proto::WorkerCacheLayoutManifest wire;
    cache_layout_to_proto(src.manifest, &wire);
    ASSERT_TRUE(cache_layout_from_proto(wire, &manifests.emplace_back()).ok());
    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner.build_outgoing_plan(manifests.back(), dst.manifest, &plan)
            .ok());
    ASSERT_EQ(plan.regions.size(), 4U);
    for (const auto& region : plan.regions) {
      EXPECT_EQ(region.repeat_count, 2U);
    }

    std::vector<ByteRegion> regions;
    ASSERT_TRUE(
        RequestRegionBinder()
            .bind(
                plan, {mapping}, CacheNamespace::MAIN, /*layer_id=*/0, &regions)
            .ok());
    ASSERT_EQ(regions.size(), 4U);
    for (const ByteRegion& region : regions) {
      std::memcpy(static_cast<uint8_t*>(
                      dst.buffers.at(region.remote_buffer_id).data_ptr()) +
                      region.remote_offset,
                  static_cast<const uint8_t*>(
                      src.buffers.at(region.local_buffer_id).data_ptr()) +
                      region.local_offset,
                  region.length);
    }
    for (size_t role = 0; role < src.buffers.size(); ++role) {
      EXPECT_TRUE(torch::equal(dst.buffers[role][1].narrow(0, rank * 2, 2),
                               src.buffers[role][2]));
      EXPECT_EQ(dst.buffers[role][0].count_nonzero().item<int64_t>(), 0);
    }
  }
  EXPECT_TRUE(
      planner.validate_destination_coverage(manifests, dst.manifest).ok());
}

TEST(Int8TransferTest, CpPushSelectsOneWriterForAllFourPlanes) {
  std::vector<Int8Peer> workers;
  std::vector<WorkerCacheLayoutManifest> sources;
  for (int32_t cp = 0; cp < 2; ++cp) {
    auto& worker = workers.emplace_back(make_peer(0, 1));
    worker.manifest.coordinates.cp_size = 2;
    worker.manifest.coordinates.cp_rank = cp;
    worker.manifest.incarnation_id += "-" + std::to_string(cp);
    worker.manifest.addr = worker.manifest.incarnation_id;
    for (size_t role = 0; role < worker.buffers.size(); ++role) {
      worker.buffers[role][1].fill_(1 + role + cp * 4);
    }
    sources.push_back(worker.manifest);
  }
  ReshardPlanner planner;
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  for (int32_t cp_size : {1, 2}) {
    auto dst = make_peer(0, 1);
    dst.manifest.coordinates.cp_size = cp_size;
    dst.manifest.coordinates.cp_rank = cp_size - 1;
    std::vector<size_t> selected;
    ASSERT_TRUE(planner.select_sources(sources, dst.manifest, &selected).ok());
    ASSERT_EQ(selected, std::vector<size_t>{static_cast<size_t>(cp_size - 1)});
    const auto& src = workers[selected.front()];
    ReshardPlanTemplate plan;
    ASSERT_TRUE(
        planner.build_outgoing_plan(src.manifest, dst.manifest, &plan).ok());
    std::vector<ByteRegion> regions;
    ASSERT_TRUE(RequestRegionBinder()
                    .bind(plan, {mapping}, CacheNamespace::MAIN, 0, &regions)
                    .ok());
    ASSERT_EQ(regions.size(), 4U);
    for (const auto& region : regions) {
      auto& target = dst.buffers.at(region.remote_buffer_id);
      const auto& source = src.buffers.at(region.local_buffer_id);
      ASSERT_EQ(region.length, source[1].nbytes());
      ASSERT_EQ(region.remote_offset, 2 * target[0].nbytes());
      ASSERT_EQ(region.local_offset, source[0].nbytes());
      std::memcpy(target[2].data_ptr(), source[1].data_ptr(), region.length);
      EXPECT_TRUE(torch::equal(target[2], source[1]));
    }
  }
}

TEST(Int8TransferTest, SameTpNegotiationRejectsOldFamilyAndWrongDtype) {
  const auto dst = make_peer(/*tp_rank=*/0, /*tp_size=*/1).manifest;
  auto src = dst;
  src.addr = "source";
  src.incarnation_id = "source";
  ReshardPlanner planner;
  ASSERT_TRUE(planner.validate_destination_coverage({src}, dst).ok());
  src.layout_family = "token_head_dim";
  EXPECT_FALSE(planner.validate_destination_coverage({src}, dst).ok());
  src.layout_family = dst.layout_family;
  src.tensors.back().scalar_type = static_cast<int32_t>(torch::kInt32);
  EXPECT_FALSE(planner.validate_destination_coverage({src}, dst).ok());
}

TEST(Int8TransferTest, VirtualPullBindsFourIndependentArenaOffsets) {
  auto dst = make_peer(/*tp_rank=*/0, /*tp_size=*/1).manifest;
  dst.layout_family += "_virtual_memory_v2";
  for (auto& tensor : dst.tensors) {
    tensor.explicit_resource_offsets = true;
    tensor.mooncake_buffer_id = 0;
    tensor.buffer_bytes = 1U << 20;
  }
  auto src = dst;
  src.incarnation_id = "prefill";
  src.addr = "prefill";
  ReshardPlanTemplate plan;
  ASSERT_TRUE(ReshardPlanner().build_native_pull_plan(dst, src, &plan).ok());
  std::vector<ExplicitResourceMapping> mappings;
  mappings.reserve(dst.tensors.size());
  constexpr std::array<uint64_t, 4> kLocal = {16384, 65536, 512, 3584};
  constexpr std::array<uint64_t, 4> kRemote = {131072, 98304, 2048, 7680};
  for (size_t i = 0; i < dst.tensors.size(); ++i) {
    const auto& entry = dst.tensors[i];
    mappings.emplace_back(ExplicitResourceMapping{
        entry.group_id, entry.role, {1}, {2}, {kLocal[i]}, {kRemote[i]}});
  }
  std::vector<ByteRegion> regions;
  const auto bind = [&]() {
    return RequestRegionBinder().bind_explicit(
        plan, mappings, CacheNamespace::MAIN, /*layer_id=*/0, &regions);
  };
  ASSERT_TRUE(bind().ok());
  ASSERT_EQ(regions.size(), 4U);
  for (size_t i = 0; i < dst.tensors.size(); ++i) {
    EXPECT_TRUE(std::any_of(
        regions.begin(), regions.end(), [&](const ByteRegion& region) {
          return region.local_offset == kLocal[i] &&
                 region.remote_offset == kRemote[i] &&
                 region.length == dst.tensors[i].resource_stride_bytes;
        }));
  }
  mappings.back().remote_offsets.front() = dst.tensors.back().buffer_bytes;
  EXPECT_FALSE(bind().ok());
  mappings.pop_back();
  EXPECT_FALSE(bind().ok());
  src.tensors.pop_back();
  EXPECT_FALSE(ReshardPlanner().build_native_pull_plan(dst, src, &plan).ok());
}

TEST(Int8TransferTest, RejectsIncompleteAndReorderedScaleBuffers) {
  const auto peer = make_peer(/*tp_rank=*/0, /*tp_size=*/1);
  auto manifest = peer.manifest;
  ASSERT_TRUE(validate_worker_cache_layout(manifest).ok());
  std::swap(manifest.tensors[2].mooncake_buffer_id,
            manifest.tensors[3].mooncake_buffer_id);
  EXPECT_FALSE(validate_worker_cache_layout(manifest).ok());
  manifest = peer.manifest;
  ++manifest.tensors[2].group_id;
  EXPECT_FALSE(validate_worker_cache_layout(manifest).ok());
  manifest = peer.manifest;
  manifest.tensors.pop_back();
  EXPECT_FALSE(validate_worker_cache_layout(manifest).ok());
}

}  // namespace
}  // namespace xllm
