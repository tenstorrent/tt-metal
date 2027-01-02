// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// interleaved_to_sharded_partial into a DRAM-sharded output. The public ttnn::interleaved_to_sharded_partial always
// asks for an L1-sharded output, so only a direct call to the prim reaches the DRAM-output writer. That writer reads
// its destination through TensorAccessorArgs, and the factory must hand it matching compile-time args.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/data_movement/sharded_partial/interleaved_to_sharded_partial/device/interleaved_to_sharded_partial_op.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::prim::test {

class InterleavedToShardedPartialDramOutputTest
    : public TTNNFixtureWithSuiteDevice<InterleavedToShardedPartialDramOutputTest> {};

// Each slice of a DRAM-interleaved tiled input lands, unchanged, in a height-sharded DRAM output. Slice 0 builds the
// program and slice 1 reuses it (slice_index is not in the program hash), so both the fresh build and the cache-hit
// path are checked. Every output is kept alive, so slice 1's output sits at a different address than slice 0's and
// the cache hit has to re-point the writer at it. The output holds only its own slice, so the writer must address it
// from page 0; run under TT_METAL_WATCHER=1 to have the accessor's bounds check catch a writer that does not.
TEST_F(InterleavedToShardedPartialDramOutputTest, HeightShardedDramOutputMatchesInputSlice) {
    constexpr uint32_t height = 256;
    constexpr uint32_t width = 64;
    constexpr uint32_t num_slices = 2;
    constexpr uint32_t slice_height = height / num_slices;
    constexpr uint32_t shard_height = 32;
    constexpr uint32_t num_shards = slice_height / shard_height;

    // Small integers are exact in bfloat16, so the round trip can be compared exactly.
    std::vector<float> values(height * width);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 251) - 125);
    }
    const Tensor input = Tensor::from_vector(
        values,
        TensorSpec(
            ttnn::Shape{1, 1, height, width},
            TensorLayout(
                DataType::BFLOAT16, Layout::TILE, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM})),
        device_);

    // One shard per DRAM bank, on banks 0..num_shards-1.
    const ShardSpec shard_spec(
        CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{num_shards - 1, 0})),
        {shard_height, width},
        ShardOrientation::ROW_MAJOR);
    const MemoryConfig output_mem_config{TensorMemoryLayout::HEIGHT_SHARDED, BufferType::DRAM};
    const auto grid = device_->compute_with_storage_grid_size();

    auto run_slice = [&](uint32_t slice_index) {
        return ttnn::prim::interleaved_to_sharded_partial(
            input, grid, shard_spec, num_slices, slice_index, output_mem_config, DataType::BFLOAT16);
    };
    std::vector<Tensor> outputs;
    outputs.reserve(num_slices);
    outputs.push_back(run_slice(0));
    {
        // One program serves every slice, so the later slices run on the cache-hit path.
        const auto forbid = forbid_program_cache_misses(*device_);
        for (uint32_t slice_index = 1; slice_index < num_slices; ++slice_index) {
            outputs.push_back(run_slice(slice_index));
        }
    }
    ASSERT_NE(outputs[0].mesh_buffer().address(), outputs[1].mesh_buffer().address());

    for (uint32_t slice_index = 0; slice_index < num_slices; ++slice_index) {
        const Tensor& output = outputs[slice_index];
        ASSERT_TRUE(output.memory_config().is_dram());
        ASSERT_TRUE(output.memory_config().is_sharded());

        const std::vector<float> got = output.to_vector<float>();
        const std::vector<float> expected(
            values.begin() + (slice_index * slice_height * width),
            values.begin() + ((slice_index + 1) * slice_height * width));
        ASSERT_EQ(got.size(), expected.size());
        size_t mismatches = 0;
        size_t first_mismatch = got.size();
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expected[i]) {
                if (mismatches++ == 0) {
                    first_mismatch = i;
                }
            }
        }
        EXPECT_EQ(mismatches, 0u) << "slice " << slice_index << ": " << mismatches << " of " << got.size()
                                  << " values differ; first at index " << first_mismatch;
    }
}

}  // namespace ttnn::prim::test
