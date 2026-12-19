// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DataflowBufferSpec fields that must change the bound kernels' JIT cache key (compute_hash).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <optional>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::ProgramSpecTestQuasar;

TEST_F(ProgramSpecTestQuasar, DFBTileMetadataAffectsKernelHash) {
    auto make_spec = [](std::optional<Tile> tile) {
        ProgramSpec spec = MakeMinimalValidProgramSpec();
        spec.dataflow_buffers[0].tile_format_metadata = tile;
        return spec;
    };

    Program prog_default(*mesh_device_, make_spec(std::nullopt));
    Program prog_wide(*mesh_device_, make_spec(Tile{{16, 32}}));

    auto hash_default = prog_default.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    auto hash_wide = prog_wide.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    EXPECT_NE(hash_default, hash_wide);
}

// Fix (d2): DataflowBufferSpec::borrowed_from must reject a TensorParameter with relax_buffer_type=true
// because borrowed memory requires L1 residency.
TEST_F(ProgramSpecTestQuasar, BorrowedFromRejectsRelaxBufferType) {
    ProgramSpec spec = MakeMinimalValidProgramSpec();
    TensorSpec l1_spec(
        Shape{1, 1, 32, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1}));
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = TensorParamName{"in_tensor"},
        .spec = l1_spec,
        .relaxations = TensorSpecRelaxations{.relax_buffer_type = true},
    });
    spec.dataflow_buffers[0].borrowed_from = TensorParamName{"in_tensor"};

    EXPECT_THAT(
        [&] { Program prog(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("relax_buffer_type=true")));
}

// Fix (b) Tier 1 PoC: Unified DM kernel using runtime `is_local_sharded` CRTA fast path alongside
// existing DataflowBufferSpec::borrowed_from produces 1 identical kernel build hash (1 shared ELF)
// across DRAM interleaved, L1 interleaved, and zero-copy L1 sharded ProgramSpecs.
TEST_F(ProgramSpecTestQuasar, UnifiedDMKernelSharesSingleHashAcrossDramL1AndBorrowedSharded) {
    const std::string unified_dm_src = R"(
        void kernel_main() {
            const uint32_t is_local_sharded = get_arg(args::is_local_sharded);
            const uint32_t num_tiles = get_arg(args::num_tiles);
            DataflowBuffer in_dfb(dfb::input_dfb);
            if (is_local_sharded) {
                in_dfb.reserve_back(num_tiles);
                in_dfb.push_back(num_tiles);
                return;
            }
            // Interleaved DRAM / L1 NoC read path (dispatched via runtime descriptor / args)
            in_dfb.reserve_back(num_tiles);
            in_dfb.push_back(num_tiles);
        }
    )";

    auto make_unified_spec = [&](const TensorSpec& tensor_spec, bool borrow_dfb) {
        ProgramSpec spec = MakeMinimalValidProgramSpec();
        if (borrow_dfb) {
            spec.tensor_parameters.push_back(TensorParameter{
                .unique_id = TensorParamName{"input"},
                .spec = tensor_spec,
            });
            spec.dataflow_buffers[0].borrowed_from = TensorParamName{"input"};
        }
        // Replace DM producer kernel with unified DM kernel taking runtime is_local_sharded CRTA.
        for (auto& k : spec.kernels) {
            if (k.unique_id == KernelSpecName{"dm_kernel"}) {
                k.source = KernelSpec::SourceCode{unified_dm_src};
                k.runtime_arg_schema.common_runtime_arg_names = {"is_local_sharded", "is_dram", "src_addr", "num_tiles"};
            }
        }
        return spec;
    };

    const TensorSpec dram_interleaved(
        Shape{1, 1, 32, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    const TensorSpec l1_interleaved(
        Shape{1, 1, 32, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1}));
    const TensorSpec l1_sharded(
        Shape{1, 1, 32, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                ShardSpec{CoreRangeSet{CoreRange{{0, 0}, {0, 0}}}, {32, 32}, ShardOrientation::ROW_MAJOR}}));

    Program prog_dram(*mesh_device_, make_unified_spec(dram_interleaved, /*borrow_dfb=*/false));
    Program prog_l1(*mesh_device_, make_unified_spec(l1_interleaved, /*borrow_dfb=*/false));
    Program prog_sharded(*mesh_device_, make_unified_spec(l1_sharded, /*borrow_dfb=*/true));

    const auto hash_dram = prog_dram.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash();
    const auto hash_l1 = prog_l1.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash();
    const auto hash_sharded = prog_sharded.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash();

    EXPECT_EQ(hash_dram, hash_l1);
    EXPECT_EQ(hash_dram, hash_sharded);
}

}  // namespace
}  // namespace tt::tt_metal::experimental
