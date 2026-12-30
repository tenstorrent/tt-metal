// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensor prefetcher requests recorded into a CommandList.
//
// The consumer is the PrefetcherPipe validator, which checks every delivered entry against the weight in DRAM and
// hangs on a mismatch. A replay that did not re-send the recorded request would leave it waiting on an empty pipe, so
// every replay finishing is what shows the request went out again.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/cleanup.hpp>
#include <internal/mesh_device.hpp>
#include <internal/service/service_core_manager.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/experimental/command_list.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_validator.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::test::command_list_tensor_prefetcher {
namespace {

namespace m2 = ::tt::tt_metal;
namespace metal_exp = ::tt::tt_metal::experimental;
using metal_exp::CmdListPrefetcherPipeArgInfo;
using metal_exp::CmdListPrefetcherPipeArgName;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using ::tt::constants::TILE_HEIGHT;
using ::tt::constants::TILE_WIDTH;
using ::tt::tt_metal::BufferType;
using ::tt::tt_metal::CmdListArgPatch;
using ::tt::tt_metal::CmdListParameters;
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
    explicit PrefetchCase(
        tt::tt_metal::distributed::MeshDevice* device,
        CoreCoord first_receiver = CoreCoord(0, 0),
        std::optional<CoreCoord> unused_receiver = std::nullopt) {
        const uint32_t num_banks = device->dram_grid_size().x;
        ring_size = num_banks;
        const uint32_t k = ring_size * kKBlockTiles * TILE_HEIGHT;
        const uint32_t n = num_banks * kTilesPerReceiver * TILE_WIDTH;

        CoreRangeSet receiver_domain;
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            const CoreCoord core = bank == 0 ? first_receiver : CoreCoord(bank, 0);
            const CoreRangeSet receiver(CoreRange(core, core));
            bank_to_receivers.emplace_back(bank, receiver);
            receiver_domain = receiver_domain.merge(receiver);
        }
        if (unused_receiver.has_value()) {
            receiver_domain = receiver_domain.merge(CoreRangeSet(CoreRange(*unused_receiver, *unused_receiver)));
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

m2::distributed::MeshWorkload make_pipe_free_workload(m2::distributed::MeshDevice& device) {
    const m2::KernelSpecName blank_kernel_name{"blank"};
    const m2::ProgramSpec blank_spec{
        .name = "request_only_prefetcher",
        .kernels = {m2::KernelSpec{
            .unique_id = blank_kernel_name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            .num_threads = 1,
            .hw_config =
                m2::DataMovementHardwareConfig{
                    .config_1xx =
                        m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = m2::DataMovementProcessor::RISCV_0, .noc = m2::NOC::NOC_0}}}},
        .work_units = {
            m2::WorkUnitSpec{.name = "blank", .kernels = {blank_kernel_name}, .target_nodes = m2::NodeCoord{0, 0}}}};
    return m2::distributed::MeshWorkload(device, blank_spec);
}

std::vector<CoreCoord> claimable_request_receivers(
    m2::distributed::MeshDevice& mesh_device, m2::IDevice* physical_device) {
    const auto grid = mesh_device.compute_with_storage_grid_size();
    const uint32_t num_banks = mesh_device.dram_grid_size().x;
    std::vector<CoreCoord> cores;
    try {
        cores = m2::internal::service_core_manager(mesh_device).get_claimable_cores(physical_device);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find("No claimable dispatch-column cores") == std::string::npos) {
            throw;
        }
        return {};
    }
    std::erase_if(cores, [&](const CoreCoord& core) {
        return core.x >= grid.x || core.y >= grid.y || (core.y == 0 && core.x < num_banks);
    });
    return cores;
}

std::string service_core_diagnostic(const char* caller, CoreCoord core, m2::IDevice* device) {
    return std::string(caller) + " targets core " + core.str() + " on device " + std::to_string(device->id()) +
           ", which is now claimed as a service core";
}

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

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayRejectsDestroyedRequestOnlyPrefetcherPipe) {
    PrefetchCase prefetch(device_);
    ASSERT_FALSE(prefetch.pipes.empty());
    const auto pipe_identity = prefetch.pipes.front()->identity();
    auto blank_workload = make_pipe_free_workload(*device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    bool running = true;
    auto stop_prefetcher = ttsl::make_cleanup([&] {
        if (running) {
            EXPECT_NO_THROW(metal_exp::StopTensorPrefetcher(*device_));
        }
    });
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
        builder.add(device_->mesh_command_queue(0), blank_workload);
        auto command_list = builder.build(device_->mesh_command_queue(0));

        // A missing liveness check must fail on the stopped run, never submit requests to destroyed pipes.
        metal_exp::StopTensorPrefetcher(*device_);
        running = false;
        prefetch.pipes.clear();
        EXPECT_THAT(
            [&] {
                EnqueueCommandList(
                    device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_memory_hazards=*/true);
            },
            ThrowsMessage<std::runtime_error>(HasSubstr(
                "Command-list replay relies on PrefetcherPipe (id " + std::to_string(*pipe_identity) +
                ") which has been destroyed or detached from its space since build")));
    }
}

TEST_F(CommandListTensorPrefetcherFixture, RequestOnlyReceiverClaimsRespectEmptyScopeAndRecover) {
    if (arch_ != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Service-core claims require Blackhole";
    }
    auto* physical_device = m2::internal::get_device(*device_, m2::distributed::MeshCoordinate(0, 0));
    auto& service = m2::internal::service_core_manager(*device_);
    const auto claimable = claimable_request_receivers(*device_, physical_device);
    if (claimable.empty()) {
        GTEST_SKIP() << "Requires a claimable receiver core distinct from bank-row receivers";
    }
    const CoreCoord receiver = claimable[0];
    const std::optional<CoreCoord> unused_receiver =
        claimable.size() > 1 ? std::optional<CoreCoord>(claimable[1]) : std::nullopt;
    PrefetchCase prefetch(device_, receiver, unused_receiver);
    auto blank_workload = make_pipe_free_workload(*device_);
    auto& cq = device_->mesh_command_queue(0);
    CommandListBuilder builder(*device_);
    builder.add(cq, blank_workload);

    metal_exp::StartTensorPrefetcher(*device_, {});
    bool running = true;
    auto stop_prefetcher = ttsl::make_cleanup([&] {
        if (running) {
            EXPECT_NO_THROW(metal_exp::StopTensorPrefetcher(*device_));
        }
    });
    EXPECT_THAT(
        [&] { metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, {}); },
        ThrowsMessage<std::runtime_error>(HasSubstr("QueueTensorPrefetcherRequest requires at least one tensor")));
    {
        service.claim(physical_device, {receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(physical_device, {receiver}); });
        EXPECT_THAT(
            [&] {
                metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
            },
            ThrowsMessage<std::runtime_error>(
                HasSubstr(service_core_diagnostic("Command list build", receiver, physical_device))));

        metal_exp::StopTensorPrefetcher(*device_);
        running = false;
        // A rejected addition leaves neither a captured request nor receiver metadata in the builder.
        auto unchanged_list = builder.build(cq);
        EXPECT_NO_THROW(EnqueueCommandList(cq, unchanged_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }

    metal_exp::StartTensorPrefetcher(*device_, {});
    running = true;
    EXPECT_NO_THROW(
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs()));
    auto command_list = builder.build(cq);
    const m2::distributed::MeshCoordinateRangeSet empty_subset;
    CommandListBuilder empty_builder(*device_);
    {
        service.claim(physical_device, {receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(physical_device, {receiver}); });
        EXPECT_NO_THROW(metal_exp::AddTensorPrefetcherRequest(
            empty_builder, prefetch.pipe_refs(), empty_subset, prefetch.inputs()));
        empty_builder.add(cq, blank_workload);
        auto empty_list = empty_builder.build(cq);

        // Request-only lists have no consumer; stopped-run errors prove checks passed without submitting requests.
        metal_exp::StopTensorPrefetcher(*device_);
        running = false;
        EXPECT_THAT(
            [&] { EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
            ThrowsMessage<std::runtime_error>(
                HasSubstr(service_core_diagnostic("Command-list replay", receiver, physical_device))));
        EXPECT_THAT(
            [&] { EnqueueCommandList(cq, empty_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
            ThrowsMessage<std::runtime_error>(HasSubstr("is no longer running. Rebuild the command list")));
    }
    EXPECT_THAT(
        [&] { EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is no longer running. Rebuild the command list")));
    if (unused_receiver.has_value()) {
        // The space reserves this core, but no request writes to it.
        service.claim(physical_device, {*unused_receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(physical_device, {*unused_receiver}); });
        EXPECT_THAT(
            [&] { EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
            ThrowsMessage<std::runtime_error>(HasSubstr("is no longer running. Rebuild the command list")));
    }
    {
        service.claim(physical_device, {receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(physical_device, {receiver}); });
        builder.clear();
        builder.add(cq, blank_workload);
        auto cleared_list = builder.build(cq);
        EXPECT_NO_THROW(EnqueueCommandList(cq, cleared_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }
}

class CommandListTensorPrefetcherMeshFixture : public CommandListTensorPrefetcherFixture {
protected:
    void SetUp() override {
        if (!check_dispatch_mode() || arch_ != tt::ARCH::BLACKHOLE || num_devices_ < 3) {
            GTEST_SKIP() << "Requires fast dispatch and at least three Blackhole devices";
        }
        device_holder_ = m2::distributed::MeshDevice::create(
            m2::distributed::MeshDeviceConfig(std::nullopt), DEFAULT_L1_SMALL_SIZE, kTraceRegionSize);
        device_ = device_holder_.get();
        if (!metal_exp::IsTensorPrefetcherSupported(*device_)) {
            GTEST_SKIP() << "Tensor prefetcher unsupported on this mesh";
        }
    }
};

TEST_F(CommandListTensorPrefetcherMeshFixture, RequestOnlyReceiverClaimsRespectDisjointDeviceScope) {
    const m2::distributed::MeshCoordinateRange full_range(device_->shape());
    const std::vector<m2::distributed::MeshCoordinate> coordinates(full_range.begin(), full_range.end());
    if (coordinates.size() < 3) {
        GTEST_SKIP() << "Requires three mesh coordinates";
    }
    if (device_->coowner_context().has_value()) {
        GTEST_SKIP() << "Requires a fully local mesh";
    }
    auto* first_device = m2::internal::get_device(*device_, coordinates.front());
    auto* excluded_device = m2::internal::get_device(*device_, coordinates[1]);
    auto* last_device = m2::internal::get_device(*device_, coordinates.back());
    auto& service = m2::internal::service_core_manager(*device_);
    auto claimable = claimable_request_receivers(*device_, first_device);
    for (auto* physical_device : {excluded_device, last_device}) {
        const auto other_claimable = claimable_request_receivers(*device_, physical_device);
        std::erase_if(claimable, [&](const CoreCoord& core) {
            return std::find(other_claimable.begin(), other_claimable.end(), core) == other_claimable.end();
        });
    }
    if (claimable.empty()) {
        GTEST_SKIP() << "Requires a common claimable receiver on the selected devices";
    }
    const CoreCoord receiver = claimable.front();
    PrefetchCase prefetch(device_, receiver);
    auto blank_workload = make_pipe_free_workload(*device_);
    auto& cq = device_->mesh_command_queue(0);
    m2::distributed::MeshCoordinateRangeSet subset(m2::distributed::MeshCoordinateRange(coordinates.front()));
    subset.merge(m2::distributed::MeshCoordinateRange(coordinates.back()));
    ASSERT_EQ(subset.size(), 2u);
    ASSERT_EQ(subset.coords().size(), 2u);

    metal_exp::StartTensorPrefetcher(*device_, {});
    bool running = true;
    auto stop_prefetcher = ttsl::make_cleanup([&] {
        if (running) {
            EXPECT_NO_THROW(metal_exp::StopTensorPrefetcher(*device_));
        }
    });
    CommandListBuilder scoped_builder(*device_);
    CommandListBuilder full_builder(*device_);
    full_builder.add(cq, blank_workload);
    {
        service.claim(excluded_device, {receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(excluded_device, {receiver}); });
        EXPECT_NO_THROW(
            metal_exp::AddTensorPrefetcherRequest(scoped_builder, prefetch.pipe_refs(), subset, prefetch.inputs()));
        scoped_builder.add(cq, blank_workload);
        EXPECT_THAT(
            [&] {
                metal_exp::AddTensorPrefetcherRequest(
                    full_builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
            },
            ThrowsMessage<std::runtime_error>(
                HasSubstr(service_core_diagnostic("Command list build", receiver, excluded_device))));
        metal_exp::StopTensorPrefetcher(*device_);
        running = false;
        auto scoped_list = scoped_builder.build(cq);
        EXPECT_THAT(
            [&] { EnqueueCommandList(cq, scoped_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
            ThrowsMessage<std::runtime_error>(HasSubstr("is no longer running. Rebuild the command list")));
        auto unchanged_list = full_builder.build(cq);
        EXPECT_NO_THROW(EnqueueCommandList(cq, unchanged_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }
    auto scoped_list = scoped_builder.build(cq);
    for (auto* physical_device : {first_device, last_device}) {
        service.claim(physical_device, {receiver});
        auto release_core = ttsl::make_cleanup([&] { service.release(physical_device, {receiver}); });
        EXPECT_THAT(
            [&] { EnqueueCommandList(cq, scoped_list, /*blocking=*/true, /*check_memory_hazards=*/true); },
            ThrowsMessage<std::runtime_error>(
                HasSubstr(service_core_diagnostic("Command-list replay", receiver, physical_device))));
    }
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

    const tt::tt_metal::DeviceAddr weight_addr = grouped_weight->mesh_tensor().mesh_buffer().address();
    const tt::tt_metal::DeviceAddr weight_size = grouped_weight->mesh_tensor().mesh_buffer().aligned_size_per_bank();
    const tt::tt_metal::DeviceAddr mask_addr = selector_mask->mesh_tensor().mesh_buffer().address();
    const tt::tt_metal::DeviceAddr mask_size = selector_mask->mesh_tensor().mesh_buffer().aligned_size_per_bank();
    auto mask_padding = m2::distributed::MeshBuffer::create(
        m2::distributed::ReplicatedBufferConfig{.size = mask_size * num_dram_banks},
        m2::distributed::DeviceLocalBufferConfig{.page_size = mask_size, .buffer_type = BufferType::DRAM},
        device_);
    ASSERT_EQ(mask_addr, weight_addr + weight_size);
    ASSERT_EQ(mask_padding->address(), mask_addr + mask_size);
    ASSERT_EQ(mask_padding->aligned_size_per_bank(), mask_size);

    // Neither tensor is bound by the program: only the request's auxiliary footprints can reject their overlaps.
    const m2::KernelSpecName blank_kernel_name{"blank"};
    const m2::ProgramSpec blank_spec{
        .name = "auxiliary_prefetcher_overlap",
        .kernels = {m2::KernelSpec{
            .unique_id = blank_kernel_name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            .num_threads = 1,
            .hw_config =
                m2::DataMovementHardwareConfig{
                    .config_1xx =
                        m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = m2::DataMovementProcessor::RISCV_0, .noc = m2::NOC::NOC_0}}}},
        .work_units = {
            m2::WorkUnitSpec{.name = "blank", .kernels = {blank_kernel_name}, .target_nodes = m2::NodeCoord{0, 0}}}};
    m2::distributed::MeshWorkload blank_workload(*device_, blank_spec);

    metal_exp::StartTensorPrefetcher(*device_, {});
    auto stop_prefetcher = ttsl::make_cleanup([&] { EXPECT_NO_THROW(metal_exp::StopTensorPrefetcher(*device_)); });
    {
        auto command_list = [&] {
            CommandListBuilder builder(*device_);
            const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
                {.tensor = grouped_weight->mesh_tensor(),
                 .block_count = prefetch->ring_size,
                 .group_selector = metal_exp::TensorPrefetcherGroupSelector{selector_mask->mesh_tensor()}}};
            metal_exp::AddTensorPrefetcherRequest(builder, prefetch->pipe_refs(), std::nullopt, inputs);
            builder.add(device_->mesh_command_queue(0), blank_workload);
            return builder.build(device_->mesh_command_queue(0));
        }();

        // Free request-only weight and place a smaller DRAM buffer inside its freed range -> must throw.
        grouped_weight.reset();
        const tt::tt_metal::DeviceAddr small_page = device_->allocator()->get_alignment(BufferType::DRAM);
        auto weight_intruder = tt::tt_metal::distributed::MeshBuffer::create(
            tt::tt_metal::distributed::ReplicatedBufferConfig{.size = small_page * num_dram_banks},
            tt::tt_metal::distributed::DeviceLocalBufferConfig{
                .page_size = small_page, .buffer_type = BufferType::DRAM},
            device_);
        ASSERT_EQ(weight_intruder->address(), weight_addr);
        ASSERT_LT(weight_intruder->aligned_size_per_bank(), weight_size);
        ASSERT_LT(weight_intruder->address(), weight_addr + weight_size);
        ASSERT_GT(weight_intruder->address() + weight_intruder->aligned_size_per_bank(), weight_addr);
        EXPECT_THAT(
            [&] {
                EnqueueCommandList(
                    device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_memory_hazards=*/true);
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("Command-list DRAM range")));
        weight_intruder.reset();

        // Fill the weight hole exactly so the selector intruder cannot land in it or fail on the weight footprint.
        auto weight_replacement = m2::distributed::MeshBuffer::create(
            m2::distributed::ReplicatedBufferConfig{.size = weight_size * num_dram_banks},
            m2::distributed::DeviceLocalBufferConfig{.page_size = small_page, .buffer_type = BufferType::DRAM},
            device_);
        ASSERT_EQ(weight_replacement->address(), weight_addr);
        ASSERT_EQ(weight_replacement->aligned_size_per_bank(), weight_size);

        // Free selector mask and place a larger DRAM buffer overlapping its freed range -> must throw.
        selector_mask.reset();
        mask_padding.reset();
        auto mask_intruder = tt::tt_metal::distributed::MeshBuffer::create(
            tt::tt_metal::distributed::ReplicatedBufferConfig{.size = 2 * mask_size * num_dram_banks},
            tt::tt_metal::distributed::DeviceLocalBufferConfig{.page_size = mask_size, .buffer_type = BufferType::DRAM},
            device_);
        ASSERT_EQ(mask_intruder->address(), mask_addr);
        ASSERT_GT(mask_intruder->aligned_size_per_bank(), mask_size);
        ASSERT_LT(mask_intruder->address(), mask_addr + mask_size);
        ASSERT_GT(mask_intruder->address() + mask_intruder->aligned_size_per_bank(), mask_addr);
        ASSERT_GE(
            mask_intruder->address(), weight_replacement->address() + weight_replacement->aligned_size_per_bank());
        EXPECT_THAT(
            [&] {
                EnqueueCommandList(
                    device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_memory_hazards=*/true);
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("Command-list DRAM range")));
    }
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
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_memory_hazards=*/true);

        // Destroying the pipes must cause checked replay to fail via the program-derived liveness record.
        prefetch->pipes.clear();
        EXPECT_ANY_THROW(EnqueueCommandList(
            device_->mesh_command_queue(0), command_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// The validator's PrefetcherPipeParameter for pipe i.
std::string validator_pipe_name(size_t i) { return "pipe_" + std::to_string(i); }

TEST_F(CommandListTensorPrefetcherFixture, PatchedPipesCarryTheRecordedRequest) {
    PrefetchCase prefetch(device_);
    PrefetchCase moved(device_);
    auto& cq = device_->mesh_command_queue();
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, prefetch.inputs());
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_, prefetch.weight, /*num_layers=*/1, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
        const auto& program = validator.get_programs().begin()->second;
        CmdListParameters parameters;
        for (size_t i = 0; i < prefetch.pipes.size(); ++i) {
            parameters.advanced_options.prefetcher_pipe_parameters.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                std::vector<CmdListPrefetcherPipeArgInfo>{
                    {.program = program, .param_name = metal_exp::PrefetcherPipeParamName{validator_pipe_name(i)}}});
        }
        builder.add(cq, validator, parameters);
        auto patched = builder.build(cq);
        auto unpatched = builder.build(cq);
        EnqueueCommandList(cq, patched, /*blocking=*/true);

        // The pipes share their space's addresses, and the request targets all of them, so moving one is rejected.
        CmdListArgPatch partial;
        partial.advanced_options.prefetcher_pipe_args.emplace(
            CmdListPrefetcherPipeArgName{validator_pipe_name(0)}, metal_exp::PrefetcherPipeArgument{*moved.pipes[0]});
        EXPECT_ANY_THROW(patched.update_args(partial));

        // The validator reads the pipes it was patched to, so a replay only finishes if the request followed them.
        CmdListArgPatch patch;
        for (size_t i = 0; i < moved.pipes.size(); ++i) {
            patch.advanced_options.prefetcher_pipe_args.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                metal_exp::PrefetcherPipeArgument{*moved.pipes[i]});
        }
        patched.update_args(patch);
        for (uint32_t i = 0; i < kReplayCount; ++i) {
            EnqueueCommandList(cq, patched, /*blocking=*/true);
        }
        // A list built from the same recording keeps the old pipes and request.
        EnqueueCommandList(cq, unpatched, /*blocking=*/true);
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayTracksPatchedPrefetcherPipeLiveness) {
    auto original = std::make_optional<PrefetchCase>(device_);
    auto replacement = std::make_optional<PrefetchCase>(device_);
    auto& cq = device_->mesh_command_queue();
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, original->pipe_refs(), std::nullopt, original->inputs());
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_,
            original->weight,
            /*num_layers=*/1,
            /*print_stride=*/0,
            original->pipes,
            original->bank_to_receivers);
        const auto& program = validator.get_programs().begin()->second;
        CmdListParameters parameters;
        for (size_t i = 0; i < original->pipes.size(); ++i) {
            parameters.advanced_options.prefetcher_pipe_parameters.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                std::vector<CmdListPrefetcherPipeArgInfo>{
                    {.program = program, .param_name = metal_exp::PrefetcherPipeParamName{validator_pipe_name(i)}}});
        }
        builder.add(cq, validator, parameters);
        auto command_list = builder.build(cq);

        CmdListArgPatch patch;
        for (size_t i = 0; i < replacement->pipes.size(); ++i) {
            patch.advanced_options.prefetcher_pipe_args.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                metal_exp::PrefetcherPipeArgument{*replacement->pipes[i]});
        }
        command_list.update_args(patch);

        // Destroying the original (now unused) pipes must not fail checked replay.
        original->pipes.clear();
        EXPECT_NO_THROW(EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true));

        // Destroying the active replacement pipes must fail checked replay.
        replacement->pipes.clear();
        EXPECT_ANY_THROW(EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

TEST_F(CommandListTensorPrefetcherFixture, CheckedReplayRejectsDestroyedPatchedPipeWhileOriginalLives) {
    PrefetchCase original(device_);
    auto replacement = std::make_optional<PrefetchCase>(device_);
    auto& cq = device_->mesh_command_queue();
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, original.pipe_refs(), std::nullopt, original.inputs());
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_,
            original.weight,
            /*num_layers=*/1,
            /*print_stride=*/0,
            original.pipes,
            original.bank_to_receivers);
        const auto& program = validator.get_programs().begin()->second;
        CmdListParameters parameters;
        for (size_t i = 0; i < original.pipes.size(); ++i) {
            parameters.advanced_options.prefetcher_pipe_parameters.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                std::vector<CmdListPrefetcherPipeArgInfo>{
                    {.program = program, .param_name = metal_exp::PrefetcherPipeParamName{validator_pipe_name(i)}}});
        }
        builder.add(cq, validator, parameters);
        auto command_list = builder.build(cq);

        CmdListArgPatch patch;
        for (size_t i = 0; i < replacement->pipes.size(); ++i) {
            patch.advanced_options.prefetcher_pipe_args.emplace(
                CmdListPrefetcherPipeArgName{validator_pipe_name(i)},
                metal_exp::PrefetcherPipeArgument{*replacement->pipes[i]});
        }
        command_list.update_args(patch);

        // Keep original pipes alive and destroy only the active replacement pipes -> checked replay must fail.
        replacement->pipes.clear();
        EXPECT_ANY_THROW(EnqueueCommandList(cq, command_list, /*blocking=*/true, /*check_memory_hazards=*/true));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

}  // namespace
}  // namespace ttnn::test::command_list_tensor_prefetcher
