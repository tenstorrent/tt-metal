// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The ring joint SDPA program built on a fabric mesh, read back from its descriptor:
// - ccl_row_sdpa_start_x gives the CCL row's free cores Q work and keeps every head chain unicast, where the rectangle
//   alone, with the same per-head chunk layout, multicasts (the multicast plan does not depend on the compute path);
// - streaming_fp32_dest takes the streaming compute path under fp32 dest, which the legacy path does not;
// - the two refusals no Python call reaches fire on their own input.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "tt_metal/test_utils/env_vars.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_chain_layout.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::GlobalSemaphore;
using tt::tt_metal::ProgramDescriptor;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using MeshMapperConfig = ttnn::distributed::MeshMapperConfig;

// Reader runtime args: global_q_start, global_q_end, kv_cache_batch_idx, then the head chain
// (ChainConfig::append_to_args)
constexpr uint32_t kQStart = 0;
constexpr uint32_t kQEnd = 1;
constexpr uint32_t kChainParticipates = 3;
constexpr uint32_t kChainMcastNumDests =
    kChainParticipates + ttnn::operations::transformer::sdpa::ring_joint::kChainConfigRuntimeArgCount - 1;
constexpr uint32_t kQChunk = 128;
constexpr uint32_t kChunksPerHead = 4;
constexpr uint32_t kNumLinks = 2;

class RingJointSdpaCclRowTest : public ::testing::Test {
protected:
    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
        }
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

// The one streaming-only CB: compute's one-page UInt16 signal to the writer
bool has_streaming_signal_cb(const ProgramDescriptor& program) {
    return std::any_of(program.cbs.begin(), program.cbs.end(), [](const auto& cb) {
        return cb.format_descriptors.size() == 1 && cb.format_descriptors[0].data_format == tt::DataFormat::UInt16;
    });
}

TEST_F(RingJointSdpaCclRowTest, CclRowCoresTakeQWorkUnicastAndStreamingFp32DestStreams) {
    const size_t num_devices = tt::tt_metal::GetNumAvailableDevices();
    if (tt::test_utils::get_umd_arch_name() != "blackhole" || num_devices < 4) {
        GTEST_SKIP() << "ring joint SDPA runs on Blackhole meshes of 4 or more chips";
    }
    // A Galaxy is 4 rings of 8 along axis 1, anything else one ring of every chip.
    const uint32_t tp = num_devices == 32 ? 4 : 1;
    const uint32_t sp = num_devices / tp;
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
    mesh_device_ = MeshDevice::create(MeshDeviceConfig(ttnn::MeshShape{tp, sp}));
    auto& mesh_device = mesh_device_;

    // Heads of kChunksPerHead Q chunks, one chunk per core: each head's chain fills kChunksPerHead cores of one row, so
    // the rectangle multicasts every chain. The all-gather takes the first 2 * kNumLinks cores of the row below.
    const auto device_grid = mesh_device->compute_with_storage_grid_size();
    const CoreCoord grid(device_grid.x / kChunksPerHead * kChunksPerHead, device_grid.y - 1);
    const uint32_t x0 = 2 * kNumLinks;
    ASSERT_EQ((grid.x - x0) % kChunksPerHead, 0u);
    const uint32_t rect_heads = grid.x * grid.y / kChunksPerHead;
    const uint32_t ccl_row_heads = rect_heads + (grid.x - x0) / kChunksPerHead;
    const uint32_t seq = kQChunk * kChunksPerHead * sp;

    const CoreRangeSet all_cores(CoreRange({0, 0}, {device_grid.x - 1, device_grid.y - 1}));
    std::vector<GlobalSemaphore> semaphores;
    semaphores.reserve(3);
    for (int i = 0; i < 3; ++i) {
        semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device.get(), all_cores, 0));
    }
    struct Call {
        ttnn::prim::RingJointSDPAParams args;
        ttnn::prim::RingJointSDPAInputs inputs;
    };
    const auto make = [&](uint32_t local_heads, std::optional<uint32_t> ccl_row_start_x, bool streaming_fp32_dest) {
        const auto tensor = [&](bool sequence_sharded) {
            const ttnn::Shape shape{1, local_heads * tp, seq, 128};
            const tt::tt_metal::TensorSpec spec(
                shape,
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    ttnn::DRAM_MEMORY_CONFIG));
            const auto host = ttnn::Tensor::from_vector(std::vector<float>(shape.volume()), spec);
            const MeshMapperConfig::Placement heads =
                tp > 1 ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{1}} : MeshMapperConfig::Replicate{};
            const MeshMapperConfig::Placement sequence = sequence_sharded
                                                             ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{2}}
                                                             : MeshMapperConfig::Replicate{};
            return ttnn::distributed::distribute_tensor(
                host,
                *ttnn::distributed::create_mesh_mapper(*mesh_device, MeshMapperConfig{.placements = {heads, sequence}}),
                *mesh_device);
        };
        const auto q = tensor(true);
        const auto k = tensor(true);
        const auto v = tensor(true);
        const auto gathered_k = tensor(false);
        const auto gathered_v = tensor(false);
        ttnn::prim::RingJointSDPAParams args(
            /*joint_strategy=*/"rear",
            /*scale=*/std::nullopt,
            /*is_causal=*/false,
            /*is_balanced=*/false,
            /*is_cross=*/false,
            /*logical_n=*/seq,
            /*logical_l=*/0,
            /*ring_size=*/sp,
            ttnn::DRAM_MEMORY_CONFIG,
            ttnn::operations::transformer::SDPAProgramConfig{
                .compute_with_storage_grid_size = grid,
                .q_chunk_size = kQChunk,
                .k_chunk_size = kQChunk,
                .exp_approx_mode = false,
                .streaming_fp32_dest = streaming_fp32_dest,
                .ccl_row_sdpa_start_x = ccl_row_start_x},
            ttnn::init_device_compute_kernel_config(
                mesh_device->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, false),
            ttnn::experimental::prim::RingAttentionAllGatherAsyncParams(
                /*dim=*/2,
                kNumLinks,
                /*ring_size=*/sp,
                ttnn::DRAM_MEMORY_CONFIG,
                ttnn::ccl::Topology::Ring,
                semaphores,
                tt::tt_metal::SubDeviceId{0},
                /*cluster_axis=*/1,
                ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR),
            ttnn::experimental::prim::RingAttentionAllGatherAsyncInputs{{k, v}, {gathered_k, gathered_v}},
            /*ccl_core_grid_offset=*/CoreCoord(0, grid.y));
        ttnn::prim::RingJointSDPAInputs inputs{
            .input_q = q, .input_k = k, .input_v = v, .gathered_k = gathered_k, .gathered_v = gathered_v};
        return Call{std::move(args), std::move(inputs)};
    };
    const auto build = [&](uint32_t local_heads, std::optional<uint32_t> ccl_row_start_x, bool streaming_fp32_dest) {
        const auto [args, inputs] = make(local_heads, ccl_row_start_x, streaming_fp32_dest);
        ttnn::prim::RingJointSDPADeviceOperation::validate_on_program_cache_miss(args, inputs);
        auto outputs = ttnn::prim::RingJointSDPADeviceOperation::create_output_tensors(args, inputs);
        auto workload = ttnn::prim::RingJointSDPAProgramFactory::create_workload_descriptor(
            args, inputs, outputs, ttnn::MeshCoordinateRangeSet(ttnn::MeshCoordinateRange(ttnn::MeshCoordinate(0, 0))));
        return std::move(workload.programs.at(0).descriptor);
    };

    // The rectangle alone, legacy fp32 dest: every head chain multicasts.
    const auto rectangle = build(rect_heads, std::nullopt, false);
    EXPECT_FALSE(has_streaming_signal_cb(rectangle)) << "fp32 dest without streaming_fp32_dest took the streaming path";
    ASSERT_FALSE(rectangle.kernels.empty());
    const auto& rect_reader = rectangle.kernels.front().runtime_args;
    EXPECT_EQ(rect_reader.size(), grid.x * grid.y);
    EXPECT_TRUE(std::any_of(rect_reader.begin(), rect_reader.end(), [](const auto& core_args) {
        return core_args.second.at(kChainMcastNumDests) > 0;
    })) << "the rectangle's head chains did not multicast";

    // The served flags: the CCL row's free cores own Q chunks, no chain multicasts, the compute streams.
    const auto ccl_row = build(ccl_row_heads, x0, true);
    EXPECT_TRUE(has_streaming_signal_cb(ccl_row)) << "streaming_fp32_dest did not take the streaming path";
    ASSERT_FALSE(ccl_row.kernels.empty());
    const auto& ccl_reader = ccl_row.kernels.front().runtime_args;
    EXPECT_EQ(ccl_reader.size(), grid.x * grid.y + grid.x - x0);
    uint32_t ccl_row_cores = 0;
    for (const auto& [core, core_args] : ccl_reader) {
        EXPECT_EQ(core_args.at(kChainMcastNumDests), 0u) << "core " << core.str() << " multicasts";
        if (core.y == grid.y) {
            ++ccl_row_cores;
            EXPECT_GE(core.x, x0) << "an SDPA core on the all-gather's cores";
            EXPECT_GT(core_args.at(kQEnd), core_args.at(kQStart)) << "CCL row core " << core.str() << " has no Q work";
            EXPECT_EQ(core_args.at(kChainParticipates), 1u) << "CCL row core " << core.str() << " is off its chain";
        }
    }
    EXPECT_EQ(ccl_row_cores, grid.x - x0);

    // The two refusals only a C++ caller reaches: the Python call always passes V and has no latent V head dim.
    const auto expect_refusal = [](const Call& call, const std::string& message) {
        try {
            ttnn::prim::RingJointSDPADeviceOperation::validate_on_program_cache_miss(call.args, call.inputs);
            ADD_FAILURE() << "not refused: " << message;
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
        }
    };
    auto latent_v = make(rect_heads, std::nullopt, false);
    latent_v.args.output_concat_heads = true;
    latent_v.args.latent_v_head_dim = 128;
    expect_refusal(latent_v, "output_concat_heads: not with a latent V head dim");
    auto no_v = make(rect_heads, std::nullopt, false);
    no_v.args.v_heads_in_row = true;
    no_v.inputs.input_v = std::nullopt;
    expect_refusal(no_v, "v_heads_in_row: needs a V tensor");
}

}  // namespace
