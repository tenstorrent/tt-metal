// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensor prefetcher requests recorded into a CommandList.
//
// The consumer is the PrefetcherPipe validator, which checks every delivered entry against the weight in DRAM and
// hangs on a mismatch. A replay that did not re-send the recorded request would leave it waiting on an empty pipe, so
// every replay finishing is what shows the request went out again.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_validator.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::test::command_list_tensor_prefetcher {
namespace {

namespace metal_exp = ::tt::tt_metal::experimental;
using ::tt::constants::TILE_HEIGHT;
using ::tt::constants::TILE_WIDTH;
using ::tt::tt_metal::BufferType;
using ::tt::tt_metal::CommandListBuilder;
using ::tt::tt_metal::CoreCoord;
using ::tt::tt_metal::CoreRange;
using ::tt::tt_metal::CoreRangeSet;
using ::tt::tt_metal::DataType;
using ::tt::tt_metal::EnqueueCommandList;
using ::tt::tt_metal::Layout;
using ::tt::tt_metal::MemoryConfig;
using ::tt::tt_metal::PageConfig;
using ::tt::tt_metal::ShardOrientation;
using ::tt::tt_metal::ShardSpec;
using ::tt::tt_metal::TensorLayout;
using ::tt::tt_metal::TensorMemoryLayout;
using ::tt::tt_metal::TensorSpec;

constexpr uint32_t kTilesPerReceiver = 2;
constexpr uint32_t kKBlockTiles = 2;
// Ring depth in entries. Smaller than the weight's block count, so a replay only finishes if the consumer and the
// prefetcher keep trading credits.
constexpr uint32_t kRingEntries = 4;
constexpr uint32_t kBfloat16TileBytes = TILE_HEIGHT * TILE_WIDTH * sizeof(uint16_t);
constexpr uint32_t kReplayCount = 3;
// CommandList command buffers come out of the trace region.
constexpr int kTraceRegionSize = 64 << 20;

class CommandListTensorPrefetcherFixture : public TTNNFixtureWithDevice {
protected:
    CommandListTensorPrefetcherFixture() : TTNNFixtureWithDevice(kTraceRegionSize, DEFAULT_L1_SMALL_SIZE) {}

    void SetUp() override {
        if (!check_dispatch_mode()) {
            GTEST_SKIP() << "Command lists require fast dispatch";
        }
        TTNNFixtureWithDevice::SetUp();
        if (!metal_exp::IsTensorPrefetcherSupported(*device_)) {
            GTEST_SKIP() << "Tensor prefetcher unsupported: needs Blackhole with firmware >= 19.12.0.0 and the "
                            "streaming profiler off";
        }
    }
};

// A K-row-major weight with one receiver per bank, so ring position == bank, and the pipes that deliver it.
struct PrefetchCase {
    explicit PrefetchCase(tt::tt_metal::distributed::MeshDevice* device) {
        const uint32_t num_banks = device->dram_grid_size().x;
        ring_size = num_banks;
        const uint32_t k = ring_size * kKBlockTiles * TILE_HEIGHT;
        const uint32_t n = num_banks * kTilesPerReceiver * TILE_WIDTH;

        CoreRangeSet receiver_domain;
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            const CoreRangeSet receiver(CoreRange(CoreCoord(bank, 0), CoreCoord(bank, 0)));
            bank_to_receivers.emplace_back(bank, receiver);
            receiver_domain = receiver_domain.merge(receiver);
        }

        // Pipe rings come from the persistent L1 arena, which refuses a core a live Program holds, so carve them
        // before anything runs.
        const uint32_t entry_bytes = kKBlockTiles * kTilesPerReceiver * kBfloat16TileBytes;
        space = std::make_unique<metal_exp::PrefetcherPipeSpace>(metal_exp::CreatePrefetcherPipeSpace(
            device->mesh_command_queue(0),
            {.num_dram_senders = 2 * num_banks,
             .receiver_domain = receiver_domain,
             .ring_size = kRingEntries * entry_bytes,
             .max_receivers_per_pipe = 1}));
        for (auto& pipe : metal_exp::CreatePrefetcherPipesForTensorPrefetcher(
                 *space, bank_to_receivers, /*support_multi_receiver_shards=*/true)) {
            pipes.push_back(std::make_shared<metal_exp::PrefetcherPipe>(std::move(pipe)));
        }

        std::mt19937 rng(0xC0FFEE);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<::bfloat16> values(static_cast<size_t>(k) * n);
        for (auto& value : values) {
            value = ::bfloat16(dist(rng));
        }
        const MemoryConfig weight_memory_config(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::DRAM,
            ShardSpec(
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_banks - 1, 0))),
                {k, n / num_banks},
                ShardOrientation::ROW_MAJOR));
        const TensorSpec weight_spec(
            ttnn::Shape({1, 1, k, n}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), weight_memory_config));
        weight = Tensor::from_vector(std::move(values), weight_spec).to_device(device);
    }

    std::vector<std::reference_wrapper<const metal_exp::PrefetcherPipe>> pipe_refs() const {
        std::vector<std::reference_wrapper<const metal_exp::PrefetcherPipe>> refs;
        refs.reserve(pipes.size());
        for (const auto& pipe : pipes) {
            refs.emplace_back(*pipe);
        }
        return refs;
    }

    // One layer: the weight's K split into one block per ring position.
    std::vector<metal_exp::TensorPrefetcherInput> inputs() const { return {{weight.mesh_tensor(), ring_size}}; }

    uint32_t ring_size = 0;
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    // Must outlive the pipes carved from it.
    std::unique_ptr<metal_exp::PrefetcherPipeSpace> space;
    std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>> pipes;
    Tensor weight;
};

TEST_F(CommandListTensorPrefetcherFixture, EveryReplayResendsTheRecordedRequest) {
    PrefetchCase prefetch(device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_, prefetch.weight, /*num_layers=*/1, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
        builder.add(device_->mesh_command_queue(0), validator);
        auto command_list = builder.build(device_->mesh_command_queue(0));

        for (uint32_t i = 0; i < kReplayCount; ++i) {
            EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true);
        }
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, RecordedRequestsDoNotOutliveThePrefetcherRun) {
    PrefetchCase prefetch(device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    CommandListBuilder builder(*device_);
    metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
    auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
        device_, prefetch.weight, /*num_layers=*/1, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
    builder.add(device_->mesh_command_queue(0), validator);
    auto command_list = builder.build(device_->mesh_command_queue(0));
    metal_exp::StopTensorPrefetcher(*device_);

    metal_exp::StartTensorPrefetcher(*device_, {});
    // The list's requests were serialized for the stopped run, so replay refuses before enqueueing anything.
    EXPECT_ANY_THROW(EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true));
    // So does recording more next to them, until clear() drops them.
    EXPECT_ANY_THROW(
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs()));
    builder.clear();
    metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
    builder.add(device_->mesh_command_queue(0), validator);
    command_list = builder.build(device_->mesh_command_queue(0));

    EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true);
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, ReplayUnderAnotherSubDeviceManagerSendsNoRequests) {
    PrefetchCase prefetch(device_);
    const auto worker_grid = device_->compute_with_storage_grid_size();
    const tt::tt_metal::SubDevice full_grid_sub_device(
        std::array{CoreRangeSet(CoreRange({0, 0}, {worker_grid.x - 1, worker_grid.y - 1}))});
    const auto other_manager = device_->create_sub_device_manager({full_grid_sub_device}, 3200);
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        // The builder must be destroyed before loading another sub-device manager.
        auto command_list = [&] {
            CommandListBuilder builder(*device_);
            metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
            auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
                device_,
                prefetch.weight,
                /*num_layers=*/1,
                /*print_stride=*/0,
                prefetch.pipes,
                prefetch.bank_to_receivers);
            builder.add(device_->mesh_command_queue(0), validator);
            return builder.build(device_->mesh_command_queue(0));
        }();

        device_->load_sub_device_manager(other_manager);
        EXPECT_ANY_THROW(EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true));
        device_->clear_loaded_sub_device_manager();

        // Had the rejected replay sent its request, this replay's consumer would read the stale copy, and the copy
        // it leaves behind would still be in the pipes at stop.
        EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true);
    }
    metal_exp::StopTensorPrefetcher(*device_);
    device_->remove_sub_device_manager(other_manager);
}

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayRejectsDestroyedPrefetcherPipe) {
    auto prefetch = std::make_optional<PrefetchCase>(device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch->pipe_refs(), std::nullopt, prefetch->inputs());
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_,
            prefetch->weight,
            /*num_layers=*/1,
            /*print_stride=*/0,
            prefetch->pipes,
            prefetch->bank_to_receivers);
        builder.add(device_->mesh_command_queue(0), validator);
        auto command_list = builder.build(device_->mesh_command_queue(0));

        // While pipes and weight are live, checked replay succeeds.
        EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true);

        // Destroying the pipes (even while the space or prefetcher stays active) must fail checked replay.
        prefetch->pipes.clear();
        EXPECT_ANY_THROW(EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayRejectsAuxiliaryPrefetcherInputAndSelectorOverlap) {
    constexpr uint32_t kNumGroups = 4;
    auto prefetch = std::make_optional<PrefetchCase>(device_);
    const uint32_t num_dram_banks = device_->allocator()->get_num_banks(BufferType::DRAM);
    const uint32_t k = prefetch->ring_size * kKBlockTiles * TILE_HEIGHT;
    const uint32_t n = num_dram_banks * kTilesPerReceiver * TILE_WIDTH;

    // A grouped receiver-contiguous DRAM weight is required to attach a group_selector.
    const MemoryConfig grouped_weight_mem_config(
        BufferType::DRAM,
        tt::tt_metal::NdShardSpec{
            ttnn::Shape({kNumGroups, k, n / num_dram_banks}),
            CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_dram_banks - 1, 0))),
            ShardOrientation::ROW_MAJOR,
            tt::tt_metal::ShardDistributionStrategy::ROUND_ROBIN_1D});
    const TensorSpec grouped_weight_spec(
        ttnn::Shape({1, kNumGroups, k, n}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), grouped_weight_mem_config));
    std::optional<Tensor> grouped_weight =
        Tensor::from_vector(
            std::vector<::bfloat16>(static_cast<size_t>(kNumGroups) * k * n, ::bfloat16(1.0f)), grouped_weight_spec)
            .to_device(device_);

    const MemoryConfig dram_interleaved(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    const TensorSpec mask_spec(
        ttnn::Shape({1, 1, 1, kNumGroups}),
        TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), dram_interleaved));
    std::optional<Tensor> selector_mask =
        Tensor::from_vector(std::vector<uint16_t>{1, 1, 1, 1}, mask_spec).to_device(device_);

    // Build a minimal workload that does NOT bind grouped_weight or selector_mask as program TensorParameters,
    // so only AddTensorPrefetcherRequest's auxiliary_buffer_regions track them.
    tt::tt_metal::Program blank_program = tt::tt_metal::CreateProgram(*device_);
    tt::tt_metal::CreateKernel(
        blank_program,
        "tt_metal/kernels/dataflow/blank.cpp",
        CoreRange({0, 0}, {0, 0}),
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default});
    tt::tt_metal::distributed::MeshWorkload blank_workload;
    blank_workload.add_program(
        tt::tt_metal::distributed::MeshCoordinateRange(device_->shape()), std::move(blank_program));

    const tt::tt_metal::DeviceAddr weight_addr = grouped_weight->mesh_tensor().mesh_buffer().address();
    const tt::tt_metal::DeviceAddr weight_size = grouped_weight->mesh_tensor().mesh_buffer().aligned_size_per_bank();
    const tt::tt_metal::DeviceAddr mask_addr = selector_mask->mesh_tensor().mesh_buffer().address();
    const tt::tt_metal::DeviceAddr mask_size = selector_mask->mesh_tensor().mesh_buffer().aligned_size_per_bank();

    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
            {.tensor = grouped_weight->mesh_tensor(),
             .block_count = prefetch->ring_size,
             .group_selector = metal_exp::TensorPrefetcherGroupSelector{selector_mask->mesh_tensor()}}};
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch->pipe_refs(), std::nullopt, inputs);
        builder.add(device_->mesh_command_queue(0), blank_workload);
        auto command_list = builder.build(device_->mesh_command_queue(0));

        // Free request-only weight and place a smaller DRAM buffer inside its freed range -> must throw.
        grouped_weight.reset();
        const tt::tt_metal::DeviceAddr small_page = device_->allocator()->get_alignment(BufferType::DRAM);
        auto weight_intruder = tt::tt_metal::distributed::MeshBuffer::create(
            tt::tt_metal::distributed::ReplicatedBufferConfig{.size = small_page * num_dram_banks},
            tt::tt_metal::distributed::DeviceLocalBufferConfig{
                .page_size = small_page, .buffer_type = BufferType::DRAM},
            device_);
        ASSERT_LT(weight_intruder->aligned_size_per_bank(), weight_size);
        ASSERT_LT(weight_intruder->address(), weight_addr + weight_size);
        ASSERT_GT(weight_intruder->address() + weight_intruder->aligned_size_per_bank(), weight_addr);
        EXPECT_ANY_THROW(EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true));
        weight_intruder.reset();

        // Free selector mask and place a larger DRAM buffer overlapping its freed range -> must throw.
        selector_mask.reset();
        auto mask_intruder = tt::tt_metal::distributed::MeshBuffer::create(
            tt::tt_metal::distributed::ReplicatedBufferConfig{.size = 2 * mask_size * num_dram_banks},
            tt::tt_metal::distributed::DeviceLocalBufferConfig{.page_size = mask_size, .buffer_type = BufferType::DRAM},
            device_);
        ASSERT_GT(mask_intruder->aligned_size_per_bank(), mask_size);
        ASSERT_LT(mask_intruder->address(), mask_addr + mask_size);
        ASSERT_GT(mask_intruder->address() + mask_intruder->aligned_size_per_bank(), mask_addr);
        EXPECT_ANY_THROW(EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayRejectsProgramDerivedDestroyedPrefetcherPipe) {
    auto prefetch = std::make_optional<PrefetchCase>(device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        // Do NOT call AddTensorPrefetcherRequest on the builder, so pipe liveness records must come solely
        // from program_impl.get_per_core_prefetcher_pipes() in CommandListBuilderImpl::add().
        CommandListBuilder builder(*device_);
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_,
            prefetch->weight,
            /*num_layers=*/1,
            /*print_stride=*/0,
            prefetch->pipes,
            prefetch->bank_to_receivers);
        builder.add(device_->mesh_command_queue(0), validator);
        auto command_list = builder.build(device_->mesh_command_queue(0));

        // While pipes are live, queuing the prefetcher request externally lets checked replay pass and complete.
        metal_exp::QueueTensorPrefetcherRequest(
            *device_, prefetch->pipe_refs(), std::nullopt, prefetch->inputs(), &device_->mesh_command_queue(0));
        EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true);

        // Destroying the pipes must cause checked replay to fail via the program-derived liveness record.
        prefetch->pipes.clear();
        EXPECT_ANY_THROW(EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_dram_overlap=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

}  // namespace
}  // namespace ttnn::test::command_list_tensor_prefetcher
