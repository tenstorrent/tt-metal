// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensor prefetcher where fast dispatch runs it on a dispatch engine: the same Start / Queue / Stop and
// the same PrefetcherPipes as on a DRAM-core prefetcher, with a reader and a pusher on the dispatch engine
// streaming a receiver-contiguous weight to the PrefetcherPipe validator, whether the request is queued
// directly, behind a CQ fence or an op signal, or replayed from a trace or a CommandList, and the groups a
// mask selects of a grouped weight. The validator checks
// every entry against the weight in DRAM and hangs on a mismatch, so a run that finishes delivered every block
// intact. MeasuresDeliveryCycles times delivery instead, with receivers that drop each block unread.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <unistd.h>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/tensor_prefetcher_bench.hpp"
#include "impl/buffers/tensor_prefetcher_fifo.hpp"
#include "impl/buffers/tensor_prefetcher_manager.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/dispatch/dispatch_mem_map.hpp"
#include "impl/dispatch/kernel_config/tensor_prefetcher.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"
#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_consumer.hpp"
#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_validator.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::test::tensor_prefetcher_dispatch_engine {
namespace {

namespace metal_exp = ::tt::tt_metal::experimental;
using ::tt::constants::TILE_HEIGHT;
using ::tt::constants::TILE_WIDTH;
using ::tt::tt_metal::BufferType;
using ::tt::tt_metal::CoreCoord;
using ::tt::tt_metal::CoreRange;
using ::tt::tt_metal::CoreRangeSet;
using ::tt::tt_metal::DataType;
using ::tt::tt_metal::Layout;
using ::tt::tt_metal::MemoryConfig;
using ::tt::tt_metal::NdShardSpec;
using ::tt::tt_metal::PageConfig;
using ::tt::tt_metal::ShardDistributionStrategy;
using ::tt::tt_metal::ShardOrientation;
using ::tt::tt_metal::ShardSpec;
using ::tt::tt_metal::TensorLayout;
using ::tt::tt_metal::TensorMemoryLayout;
using ::tt::tt_metal::TensorSpec;

constexpr uint32_t kTilesPerReceiver = 2;
constexpr uint32_t kKBlockTiles = 2;
constexpr uint32_t kBfloat16TileBytes = TILE_HEIGHT * TILE_WIDTH * sizeof(uint16_t);
constexpr uint32_t kReplayCount = 2;
// Traces and CommandList command buffers come out of the trace region; these hold a request and one
// validator program.
constexpr int kTraceRegionSize = 4 << 20;

class DispatchEngineTensorPrefetcherFixture : public TTNNFixtureWithDevice {
protected:
    DispatchEngineTensorPrefetcherFixture() : TTNNFixtureWithDevice(kTraceRegionSize, DEFAULT_L1_SMALL_SIZE) {}

    void SetUp() override {
        if (!check_dispatch_mode()) {
            GTEST_SKIP() << "The dispatch-engine Tensor prefetcher runs with fast dispatch";
        }
        // Benchmarking: TT_TP_BUILDS ("flags|flags|...") gives each run of a test (--gtest_repeat) the next item as
        // its TT_METAL_TENSOR_PREFETCHER_BENCH flags, so one process measures several builds of the kernels. An empty
        // item is the production build.
        if (const char* builds = std::getenv("TT_TP_BUILDS")) {
            static uint32_t run = 0;
            std::vector<std::string> items;
            for (std::string_view rest = builds;;) {
                const size_t bar = rest.find('|');
                items.emplace_back(rest.substr(0, bar));
                if (bar == std::string_view::npos) {
                    break;
                }
                rest = rest.substr(bar + 1);
            }
            const std::string& flags = items[run++ % items.size()];
            log_info(tt::LogTest, "Tensor prefetcher build: '{}'", flags);
            tt::tt_metal::MetalContext::instance().rtoptions().set_tensor_prefetcher_bench(flags);
        }
        TTNNFixtureWithDevice::SetUp();
        if (device_->arch() != tt::ARCH::QUASAR || !metal_exp::IsTensorPrefetcherSupported(*device_)) {
            GTEST_SKIP() << "Needs fast dispatch on a Quasar dispatch engine serving one command queue";
        }
    }
};

// How a case leaves its weight's write. to_device only enqueues it, and a prefetch request is not ordered against
// the command queue, so the reader could stage DRAM the write has not reached yet. Most tests finish the queue
// first; a test of a device-side ordering (a CQ fence, an op signal raised behind the write) leaves the write in
// flight so that the ordering is what protects the weight.
enum class WeightWrite { Finished, InFlight };

// The blocks of a receiver slab: each `k_block_tiles` tiles of K by `tiles_per_receiver` tiles of N, and
// `blocks_per_receiver` of them per slab. 0 blocks means one block per receiver, the slab the validator expects.
struct BlockShape {
    uint32_t k_block_tiles = kKBlockTiles;
    uint32_t tiles_per_receiver = kTilesPerReceiver;
    uint32_t blocks_per_receiver = 0;

    uint32_t block_bytes() const { return k_block_tiles * tiles_per_receiver * kBfloat16TileBytes; }
};

// A receiver-contiguous weight -- one (K, N / receivers) slab per receiver, round-robin over the DRAM banks --
// and the PrefetcherPipes that deliver it to `receivers_per_bank` receivers of every bank, `ring_entries`
// blocks deep per receiver. A dispatch engine holds one sender endpoint per bank, so each bank's
// receivers share one pipe. With `num_groups` above 1 the weight is grouped, (1, num_groups, K, N), and every
// receiver slab stacks one (K, N / receivers) block per group.
struct ReceiverContiguousCase {
    ReceiverContiguousCase(
        tt::tt_metal::distributed::MeshDevice* device,
        uint32_t receivers_per_bank,
        uint32_t ring_entries,
        uint32_t num_groups = 1,
        WeightWrite weight_write = WeightWrite::Finished,
        const BlockShape& shape = {}) {
        const uint32_t num_banks = device->dram_grid_size().x;
        const uint32_t num_receivers = receivers_per_bank * num_banks;
        const CoreCoord grid = device->compute_with_storage_grid_size();
        TT_FATAL(grid.x * grid.y >= num_receivers, "The test needs {} worker receivers", num_receivers);
        receivers.reserve(num_receivers);
        for (uint32_t i = 0; i < num_receivers; ++i) {
            receivers.emplace_back(i % grid.x, i / grid.x);
        }
        // Round-robin slabs: slab s lives in bank s % num_banks, so bank b serves receivers b, b + num_banks, ...
        CoreRangeSet receiver_domain;
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            CoreRangeSet bank_receivers;
            for (uint32_t r = bank; r < num_receivers; r += num_banks) {
                bank_receivers = bank_receivers.merge(CoreRangeSet(CoreRange(receivers[r])));
            }
            bank_to_receivers.emplace_back(bank, bank_receivers);
            receiver_domain = receiver_domain.merge(bank_receivers);
        }

        block_count = shape.blocks_per_receiver != 0 ? shape.blocks_per_receiver : num_receivers;
        const uint32_t k = block_count * shape.k_block_tiles * TILE_HEIGHT;
        const uint32_t n = num_receivers * shape.tiles_per_receiver * TILE_WIDTH;
        block_bytes = shape.block_bytes();
        space = std::make_unique<metal_exp::PrefetcherPipeSpace>(metal_exp::CreatePrefetcherPipeSpace(
            device->mesh_command_queue(0),
            {.num_dram_senders = num_banks,
             .receiver_domain = receiver_domain,
             .ring_size = ring_entries * block_bytes,
             .max_receivers_per_pipe = num_receivers}));
        for (auto& pipe : metal_exp::CreatePrefetcherPipesForTensorPrefetcher(*space, bank_to_receivers)) {
            pipes.push_back(std::make_shared<metal_exp::PrefetcherPipe>(std::move(pipe)));
        }

        std::mt19937 rng(0xC0FFEE + num_receivers);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<::bfloat16> values(static_cast<size_t>(num_groups) * k * n);
        for (auto& value : values) {
            value = ::bfloat16(dist(rng));
        }
        const MemoryConfig weight_memory_config(
            BufferType::DRAM,
            NdShardSpec{
                num_groups > 1 ? ttnn::Shape({num_groups, k, n / num_receivers}) : ttnn::Shape({k, n / num_receivers}),
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_banks - 1, 0))),
                ShardOrientation::ROW_MAJOR,
                ShardDistributionStrategy::ROUND_ROBIN_1D});
        const TensorSpec weight_spec(
            ttnn::Shape({1, num_groups, k, n}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), weight_memory_config));
        weight = Tensor::from_vector(std::move(values), weight_spec).to_device(device);
        if (weight_write == WeightWrite::Finished) {
            tt::tt_metal::distributed::Finish(device->mesh_command_queue(0));
        }
    }

    std::vector<std::reference_wrapper<const metal_exp::PrefetcherPipe>> pipe_refs() const {
        std::vector<std::reference_wrapper<const metal_exp::PrefetcherPipe>> refs;
        refs.reserve(pipes.size());
        for (const auto& pipe : pipes) {
            refs.emplace_back(*pipe);
        }
        return refs;
    }

    uint32_t block_count = 0;
    uint32_t block_bytes = 0;
    std::vector<CoreCoord> receivers;
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    // Must outlive the pipes carved from it.
    std::unique_ptr<metal_exp::PrefetcherPipeSpace> space;
    std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>> pipes;
    Tensor weight;
};

// Queues one request for the weight `num_layers` times over. It names the device's command queue, which is not
// capturing a trace, so the request is sent at once.
void queue_layers(
    tt::tt_metal::distributed::MeshDevice* device, const ReceiverContiguousCase& prefetch, uint32_t num_layers) {
    const std::vector<metal_exp::TensorPrefetcherInput> inputs(
        num_layers, metal_exp::TensorPrefetcherInput{prefetch.weight.mesh_tensor(), prefetch.block_count});
    metal_exp::QueueTensorPrefetcherRequest(
        *device, prefetch.pipe_refs(), std::nullopt, inputs, &device->mesh_command_queue(0));
}

// Validates every entry of `num_layers` copies of the weight as the receivers consume them: of a grouped
// weight, the `groups` listed, ascending, or every group when none are. Each entry is compared at every
// `compare_word_stride`'th word.
void validate_layers(
    tt::tt_metal::distributed::MeshDevice* device,
    const ReceiverContiguousCase& prefetch,
    uint32_t num_layers,
    const std::vector<uint32_t>& groups = {},
    uint32_t compare_word_stride = 1) {
    ttnn::operations::experimental::test::test_tensor_prefetcher_pipe_validator(
        device,
        prefetch.weight,
        num_layers,
        /*print_stride=*/0,
        prefetch.pipes,
        prefetch.bank_to_receivers,
        /*streaming=*/false,
        /*rotation=*/{},
        groups,
        compare_word_stride);
}

// Pops every entry of `num_layers` copies of the weight as the receivers consume them, without checking any.
void drain_layers(
    tt::tt_metal::distributed::MeshDevice* device, const ReceiverContiguousCase& prefetch, uint32_t num_layers) {
    ttnn::operations::experimental::test::test_tensor_prefetcher_pipe_consumer(
        device, num_layers * prefetch.block_count, prefetch.block_bytes, prefetch.pipes);
}

// A group selector on `device`: one [1, 1, 1, n] row of UINT16 words in `memory_config` -- a mask's word per group,
// or an index list's group ids in order, which may also be TILE (whose first face row holds the ids).
Tensor make_group_selector(
    tt::tt_metal::distributed::MeshDevice* device,
    const std::vector<uint16_t>& words,
    const MemoryConfig& memory_config,
    Layout layout = Layout::ROW_MAJOR) {
    const auto num_words = static_cast<uint32_t>(words.size());
    const TensorSpec spec(
        ttnn::Shape({1, 1, 1, num_words}), TensorLayout(DataType::UINT16, PageConfig(layout), memory_config));
    return Tensor::from_vector(std::vector<uint16_t>(words), spec).to_device(device);
}

// The bytes of the dispatch engine's stage ring, as fast dispatch sizes it for the Tensor prefetcher kernels.
uint32_t stage_ring_bytes(tt::tt_metal::distributed::MeshDevice* device) {
    auto& impl = device->impl();
    auto& metal = impl.metal_context();
    return tt::tt_metal::tensor_prefetcher_stage_ring_capacity(
        tt::tt_metal::tensor_prefetcher_region_layout(impl.metal_env().get_cluster()),
        metal.dispatch_mem_map().unused_l1_size(),
        metal.rtoptions());
}

// Benchmarking: has the next Start lay out at most `bytes` of the stage ring (0: all of it).
void limit_stage_ring(tt::tt_metal::distributed::MeshDevice* device, uint32_t bytes) {
    device->impl().tensor_prefetcher(device).limit_dispatch_engine_stage_ring_for_benchmark(bytes);
}
void set_stage_runs(tt::tt_metal::distributed::MeshDevice* device, uint32_t runs_per_share) {
    device->impl().tensor_prefetcher(device).set_dispatch_engine_stage_runs_for_benchmark(runs_per_share);
}

// Every block of one tensor arrives, through two-entry rings.
TEST_F(DispatchEngineTensorPrefetcherFixture, DeliversReceiverContiguousWeight) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    metal_exp::StartTensorPrefetcher(*device_, {});
    queue_layers(device_, prefetch, /*num_layers=*/1);
    validate_layers(device_, prefetch, /*num_layers=*/1);
    metal_exp::StopTensorPrefetcher(*device_);
}

// One-entry rings, several layers: every block after the first waits on the receiver's ack, which crosses to
// the dispatch engine, and the pipes' cursors wrap and persist across tensors and requests.
TEST_F(DispatchEngineTensorPrefetcherFixture, TradesCreditsAcrossLayersAndRuns) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/1);
    for (uint32_t run = 0; run < 2; ++run) {
        metal_exp::StartTensorPrefetcher(*device_, {});
        queue_layers(device_, prefetch, /*num_layers=*/3);
        validate_layers(device_, prefetch, /*num_layers=*/3);
        metal_exp::StopTensorPrefetcher(*device_);
    }
}

// Back-to-back requests for different receiver counts: the stage ring is laid out per receiver count, so the
// second request waits for the first one's blocks to leave the stage ring before it stages into it.
TEST_F(DispatchEngineTensorPrefetcherFixture, RelaysOutStageRingForFewerReceivers) {
    ReceiverContiguousCase wide(device_, /*receivers_per_bank=*/2, /*ring_entries=*/1);
    ReceiverContiguousCase narrow(device_, /*receivers_per_bank=*/1, /*ring_entries=*/1);
    metal_exp::StartTensorPrefetcher(*device_, {});
    queue_layers(device_, wide, /*num_layers=*/2);
    queue_layers(device_, narrow, /*num_layers=*/2);
    validate_layers(device_, wide, /*num_layers=*/2);
    validate_layers(device_, narrow, /*num_layers=*/2);
    metal_exp::StopTensorPrefetcher(*device_);
}

// Back-to-back requests for one receiver per bank, then two, so every receiver's share of the stage ring halves.
// The first request stages more than a new share for each receiver without filling its own share, so the reader
// never reads the pusher's count again, and that count as last read trails by more than a new share. The second
// request stages more than two new shares for each receiver, through one-entry rings that hold the pusher back, so a
// reader that counted a share's free bytes from that stale count would overwrite blocks before they were sent.
TEST_F(DispatchEngineTensorPrefetcherFixture, RelaysOutStageRingForMoreReceivers) {
    namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
    // queue_layers puts every layer in one request, as the delivery cases below do with eight.
    constexpr uint32_t kMaxLayers = 8;
    const uint32_t narrow_receivers = device_->dram_grid_size().x;
    const uint32_t wide_receivers = 2 * narrow_receivers;
    const uint32_t ring_bytes = stage_ring_bytes(device_);
    const uint32_t narrow_share = fifo::stage_share_bytes(ring_bytes, narrow_receivers);
    const uint32_t wide_share = fifo::stage_share_bytes(ring_bytes, wide_receivers);
    // Blocks of about a third of a new share, so a new share holds three. Each receiver takes one block per receiver
    // of every layer, an even count, so a block overwritten before it was sent differs from the block that
    // overwrote it, although every layer repeats the weight.
    BlockShape shape;
    shape.k_block_tiles = std::max(1u, wide_share / 3 / BlockShape{.k_block_tiles = 1}.block_bytes());
    const uint32_t block_footprint = fifo::stage_block_footprint(shape.block_bytes());
    ASSERT_LE(block_footprint, fifo::max_stage_block_bytes(wide_share));
    ASSERT_NE(wide_share / block_footprint % wide_receivers, 0u);
    // The fewest layers that stage just over one new share per receiver in the first request, within its own share,
    // and just over two in the second.
    const uint32_t narrow_layers = std::min(kMaxLayers, wide_share / (narrow_receivers * block_footprint) + 1);
    const uint32_t wide_layers = std::min(kMaxLayers, 2 * wide_share / (wide_receivers * block_footprint) + 1);
    ASSERT_GT(narrow_layers * narrow_receivers * block_footprint, wide_share);
    ASSERT_LE(narrow_layers * narrow_receivers * block_footprint, narrow_share);
    ASSERT_GT(wide_layers * wide_receivers * block_footprint, 2 * wide_share);

    ReceiverContiguousCase narrow(
        device_, /*receivers_per_bank=*/1, /*ring_entries=*/1, /*num_groups=*/1, WeightWrite::Finished, shape);
    ReceiverContiguousCase wide(
        device_, /*receivers_per_bank=*/2, /*ring_entries=*/1, /*num_groups=*/1, WeightWrite::Finished, shape);
    // Only the second request's blocks can be overwritten before they are sent, so the first one's are only drained.
    // The reader that overwrites one overruns the pusher by whole blocks, and a block differs from the one that
    // overwrote it almost everywhere, so one word in each 256 bytes finds it. Comparing every word of blocks this
    // large takes hours on a slow simulator.
    constexpr uint32_t kCompareWordStride = 256 / sizeof(uint32_t);
    metal_exp::StartTensorPrefetcher(*device_, {});
    queue_layers(device_, narrow, narrow_layers);
    queue_layers(device_, wide, wide_layers);
    drain_layers(device_, narrow, narrow_layers);
    validate_layers(device_, wide, wide_layers, /*groups=*/{}, kCompareWordStride);
    metal_exp::StopTensorPrefetcher(*device_);
}

// Runs of several blocks through shares that hold a count of blocks that is not a whole number of runs, over enough
// requests to stage each share twice: a run that reaches its share's end carries on from the share's start, and every
// block still arrives intact and in order.
TEST_F(DispatchEngineTensorPrefetcherFixture, DeliversRunsAcrossTheShareEnd) {
    namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
    // queue_layers puts every layer in one request, as the delivery cases below do with eight.
    constexpr uint32_t kLayers = 8;
    // The most one of the kernels' NoC transfers moves (TensorStream::kMaxRunBytes).
    constexpr uint32_t kMaxRunBytes = 256 * 1024;
    // Each receiver takes one block per receiver of every layer, and the pusher's runs carry up to half a receiver's
    // ring, so with rings of two blocks per receiver a run can carry all of a layer's blocks.
    const uint32_t num_receivers = 2 * device_->dram_grid_size().x;
    const uint32_t run_blocks = num_receivers;
    const uint32_t share = fifo::stage_share_bytes(stage_ring_bytes(device_), num_receivers);
    // The largest blocks a run of them fits in one transfer, smaller until a share holds a count of them that is not a
    // whole number of runs.
    BlockShape shape;
    shape.k_block_tiles = kMaxRunBytes / run_blocks / BlockShape{.k_block_tiles = 1}.block_bytes();
    const auto block_footprint = [&] { return fifo::stage_block_footprint(shape.block_bytes()); };
    while (shape.k_block_tiles > 1 &&
           (block_footprint() > fifo::max_stage_block_bytes(share) || share / block_footprint() % run_blocks == 0)) {
        --shape.k_block_tiles;
    }
    ASSERT_LE(block_footprint(), fifo::max_stage_block_bytes(share));
    ASSERT_NE(share / block_footprint() % run_blocks, 0u);
    const uint32_t requests = 2 * share / (kLayers * run_blocks * block_footprint()) + 1;
    ReceiverContiguousCase prefetch(
        device_,
        /*receivers_per_bank=*/2,
        /*ring_entries=*/2 * run_blocks,
        /*num_groups=*/1,
        WeightWrite::Finished,
        shape);
    // A run written from the wrong place in its share delivers other blocks, which differ from the right ones almost
    // everywhere, so one word in each 256 bytes finds it.
    constexpr uint32_t kCompareWordStride = 256 / sizeof(uint32_t);
    metal_exp::StartTensorPrefetcher(*device_, {});
    for (uint32_t r = 0; r < requests; ++r) {
        queue_layers(device_, prefetch, kLayers);
        validate_layers(device_, prefetch, kLayers, /*groups=*/{}, kCompareWordStride);
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// A Start that lays out a smaller stage ring than the last one: the kernels lay the ring out again for the new size
// before they stage the next request, and every block still arrives intact.
TEST_F(DispatchEngineTensorPrefetcherFixture, RelaysOutStageRingForSmallerRing) {
    namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    for (const uint32_t ring_bytes : {0u, fifo::kMinStageRingBytes}) {
        limit_stage_ring(device_, ring_bytes);
        metal_exp::StartTensorPrefetcher(*device_, {});
        queue_layers(device_, prefetch, /*num_layers=*/2);
        validate_layers(device_, prefetch, /*num_layers=*/2);
        metal_exp::StopTensorPrefetcher(*device_);
    }
    limit_stage_ring(device_, 0);
}

// Shares cut into several runs, a number that does and one that does not divide the share's blocks evenly: reads and
// writes move at most a run, and every block still arrives intact and in order.
TEST_F(DispatchEngineTensorPrefetcherFixture, DeliversWithSeveralRunsPerShare) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    for (const uint32_t runs : {2u, 3u}) {
        set_stage_runs(device_, runs);
        metal_exp::StartTensorPrefetcher(*device_, {});
        queue_layers(device_, prefetch, /*num_layers=*/2);
        validate_layers(device_, prefetch, /*num_layers=*/2);
        metal_exp::StopTensorPrefetcher(*device_);
    }
    set_stage_runs(device_, 0);
}

// Pipes created while the prefetcher runs are fenced against the command queue that writes their receivers'
// config pages, and an explicit fence holds the next request until the queue reaches it. Both fences are
// dispatcher writes into the dispatch engine's own L1 that every kernel waits on.
TEST_F(DispatchEngineTensorPrefetcherFixture, FencesRequestsAgainstCommandQueue) {
    metal_exp::StartTensorPrefetcher(*device_, {});
    ReceiverContiguousCase prefetch(
        device_, /*receivers_per_bank=*/2, /*ring_entries=*/2, /*num_groups=*/1, WeightWrite::InFlight);
    metal_exp::WaitForCqOnTensorPrefetcher(device_->mesh_command_queue(0), std::nullopt);
    queue_layers(device_, prefetch, /*num_layers=*/1);
    validate_layers(device_, prefetch, /*num_layers=*/1);
    metal_exp::StopTensorPrefetcher(*device_);
}

// A request queued behind a wait on an op signal is served once an op raises the signal: the consumer enqueued
// after the signalling op gets every block intact only if every kernel held at the wait.
TEST_F(DispatchEngineTensorPrefetcherFixture, ServesRequestAfterOpSignal) {
    constexpr uint32_t kSignalId = 1;
    ReceiverContiguousCase prefetch(
        device_, /*receivers_per_bank=*/2, /*ring_entries=*/2, /*num_groups=*/1, WeightWrite::InFlight);
    metal_exp::StartTensorPrefetcher(*device_, {});
    for (uint32_t layer = 0; layer < 2; ++layer) {
        metal_exp::QueueTensorPrefetcherWaitForSignal(*device_, kSignalId, /*trace_capture_cq=*/nullptr);
        queue_layers(device_, prefetch, /*num_layers=*/1);
        ttnn::operations::experimental::signal_tensor_prefetcher(device_, kSignalId, CoreCoord(0, 0));
        validate_layers(device_, prefetch, /*num_layers=*/1);
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// A grouped weight stacks its groups (MoE experts) in every receiver slab. Every group arrives, in ascending
// order; with a group selector only those whose mask word is non-zero do. The reader reads the mask when it
// reaches the request -- from DRAM by bank, or from a worker core's L1 -- and the pusher sends what it read.
// A mask that selects no group sends nothing: the request between two others asks for blocks half the size,
// so had it applied its entry size to the pipes or pushed any credit, the request after it would not arrive
// intact.
TEST_F(DispatchEngineTensorPrefetcherFixture, DeliversTheGroupsAMaskSelects) {
    constexpr uint32_t kNumGroups = 4;
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2, kNumGroups);
    const Tensor dram_mask =
        make_group_selector(device_, {1, 0, 1, 1}, MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
    const Tensor empty_mask =
        make_group_selector(device_, {0, 0, 0, 0}, MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
    // The mask's L1 copy is on the last core of the compute grid, which every device has.
    const CoreCoord grid = device_->compute_with_storage_grid_size();
    const CoreRangeSet mask_core(CoreRange(CoreCoord(grid.x - 1, grid.y - 1)));
    const Tensor l1_mask = make_group_selector(
        device_,
        {0, 1, 0, 0},
        MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(mask_core, {1, kNumGroups})));
    metal_exp::StartTensorPrefetcher(*device_, {});
    // The masks were written through the command queue, which the prefetcher does not follow on its own.
    metal_exp::WaitForCqOnTensorPrefetcher(device_->mesh_command_queue(0), std::nullopt);

    queue_layers(device_, prefetch, /*num_layers=*/1);
    validate_layers(device_, prefetch, /*num_layers=*/1);
    // The groups each request delivers; none for the empty mask, which has nothing to validate (the validator
    // reads an empty list as every group).
    struct Selection {
        const Tensor* mask;
        uint32_t block_count;
        std::optional<std::vector<uint32_t>> groups;
    };
    const std::vector<Selection> selections = {
        {&dram_mask, prefetch.block_count, std::vector<uint32_t>{0, 2, 3}},
        {&empty_mask, prefetch.block_count * 2, std::nullopt},
        {&l1_mask, prefetch.block_count, std::vector<uint32_t>{1}}};
    for (const auto& [mask, block_count, groups] : selections) {
        const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
            {.tensor = prefetch.weight.mesh_tensor(),
             .block_count = block_count,
             .group_selector = metal_exp::TensorPrefetcherGroupSelector{mask->mesh_tensor()}}};
        metal_exp::QueueTensorPrefetcherRequest(
            *device_, prefetch.pipe_refs(), std::nullopt, inputs, &device_->mesh_command_queue(0));
        if (groups.has_value()) {
            validate_layers(device_, prefetch, /*num_layers=*/1, *groups);
        }
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// With an index-list selector the groups the list names arrive in list order -- unsorted and repeated ids
// included -- rather than ascending. The reader reads the list when it reaches the request, from DRAM by bank or
// from the L1 bank of a worker core, and a TILE list is read as its first face row.
TEST_F(DispatchEngineTensorPrefetcherFixture, DeliversTheGroupsAListNames) {
    constexpr uint32_t kNumGroups = 4;
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2, kNumGroups);
    const MemoryConfig dram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    const MemoryConfig l1(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    struct Selection {
        Tensor list;
        std::vector<uint32_t> groups;
    };
    const std::vector<Selection> selections = {
        {make_group_selector(device_, {3, 0, 2}, dram), {3, 0, 2}},
        {make_group_selector(device_, {1, 3}, dram, Layout::TILE), {1, 3}},
        {make_group_selector(device_, {2}, l1), {2}},
        {make_group_selector(device_, {1, 1}, l1, Layout::TILE), {1, 1}}};
    metal_exp::StartTensorPrefetcher(*device_, {});
    // The lists were written through the command queue, which the prefetcher does not follow on its own.
    metal_exp::WaitForCqOnTensorPrefetcher(device_->mesh_command_queue(0), std::nullopt);

    for (const auto& [list, groups] : selections) {
        const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
            {.tensor = prefetch.weight.mesh_tensor(),
             .block_count = prefetch.block_count,
             .group_selector = metal_exp::TensorPrefetcherGroupSelector{
                 list.mesh_tensor(), metal_exp::TensorPrefetcherGroupSelectorMode::IndexList}}};
        metal_exp::QueueTensorPrefetcherRequest(
            *device_, prefetch.pipe_refs(), std::nullopt, inputs, &device_->mesh_command_queue(0));
        validate_layers(device_, prefetch, /*num_layers=*/1, groups);
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// An index list must hold UINT16 ids, and a TILE list at most a face row of them, at a stick's offsets.
TEST_F(DispatchEngineTensorPrefetcherFixture, RejectsMalformedIndexLists) {
    constexpr uint32_t kNumGroups = 4;
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2, kNumGroups);
    const MemoryConfig dram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    // One id more than the first row of tile face 0 holds.
    const Tensor too_wide_tile =
        make_group_selector(device_, std::vector<uint16_t>(tt::constants::FACE_WIDTH + 1, 0), dram, Layout::TILE);
    const TensorSpec bf16_spec(
        ttnn::Shape({1, 1, 1, 2}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), dram));
    const Tensor bf16_list = Tensor::from_vector(std::vector<float>{0.0f, 1.0f}, bf16_spec).to_device(device_);
    // Transposed within its faces, the tile puts the second id a face height after the first.
    const TensorSpec transposed_spec(
        ttnn::Shape({1, 1, 1, 2}),
        TensorLayout(
            DataType::UINT16,
            PageConfig(
                Layout::TILE,
                tt::tt_metal::Tile({tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}, /*transpose_tile=*/true)),
            dram));
    const Tensor transposed_tile_list =
        Tensor::from_vector(std::vector<uint16_t>{1, 2}, transposed_spec).to_device(device_);
    metal_exp::StartTensorPrefetcher(*device_, {});
    for (const Tensor* list : {&too_wide_tile, &bf16_list, &transposed_tile_list}) {
        const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
            {.tensor = prefetch.weight.mesh_tensor(),
             .block_count = prefetch.block_count,
             .group_selector = metal_exp::TensorPrefetcherGroupSelector{
                 list->mesh_tensor(), metal_exp::TensorPrefetcherGroupSelectorMode::IndexList}}};
        EXPECT_ANY_THROW(metal_exp::QueueTensorPrefetcherRequest(
            *device_, prefetch.pipe_refs(), std::nullopt, inputs, &device_->mesh_command_queue(0)));
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// Six-entry rings, so the pusher writes runs of up to three blocks, half a ring, where the tests above, with one-
// and two-entry rings, write one block at a time. Every receiver takes several blocks of each group, so the runs wrap
// the ring and split at its end, and with a mask the reader's runs stop at each group it skips.
TEST_F(DispatchEngineTensorPrefetcherFixture, CoalescesRunsThroughDeepRings) {
    constexpr uint32_t kNumGroups = 4;
    constexpr uint32_t kNumLayers = 2;
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/6, kNumGroups);
    const Tensor mask =
        make_group_selector(device_, {1, 0, 1, 1}, MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
    metal_exp::StartTensorPrefetcher(*device_, {});
    // The mask was written through the command queue, which the prefetcher does not follow on its own.
    metal_exp::WaitForCqOnTensorPrefetcher(device_->mesh_command_queue(0), std::nullopt);

    queue_layers(device_, prefetch, kNumLayers);
    validate_layers(device_, prefetch, kNumLayers);
    const std::vector<metal_exp::TensorPrefetcherInput> inputs(
        kNumLayers,
        metal_exp::TensorPrefetcherInput{
            .tensor = prefetch.weight.mesh_tensor(),
            .block_count = prefetch.block_count,
            .group_selector = metal_exp::TensorPrefetcherGroupSelector{mask.mesh_tensor()}});
    metal_exp::QueueTensorPrefetcherRequest(
        *device_, prefetch.pipe_refs(), std::nullopt, inputs, &device_->mesh_command_queue(0));
    validate_layers(device_, prefetch, kNumLayers, {0, 2, 3});
    metal_exp::StopTensorPrefetcher(*device_);
}

// A request queued while the command queue captures a trace is sent on every replay of the trace.
TEST_F(DispatchEngineTensorPrefetcherFixture, SendsTracedRequestOnEveryReplay) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    metal_exp::StartTensorPrefetcher(*device_, {});
    auto& cq = device_->mesh_command_queue(0);
    auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
        device_, prefetch.weight, /*num_layers=*/1, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
    // A trace cannot load the validator's binaries, so run it once first, on a request sent at once.
    queue_layers(device_, prefetch, /*num_layers=*/1);
    tt::tt_metal::distributed::EnqueueMeshWorkload(cq, validator, /*blocking=*/true);
    const auto trace_id = device_->begin_mesh_trace(cq);
    queue_layers(device_, prefetch, /*num_layers=*/1);
    tt::tt_metal::distributed::EnqueueMeshWorkload(cq, validator, /*blocking=*/false);
    device_->end_mesh_trace(cq, trace_id);
    for (uint32_t i = 0; i < kReplayCount; ++i) {
        device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true);
    }
    device_->release_mesh_trace(trace_id);
    metal_exp::StopTensorPrefetcher(*device_);
}

// A request recorded into a CommandList is sent on every replay of the list.
TEST_F(DispatchEngineTensorPrefetcherFixture, SendsRecordedRequestOnEveryCommandListReplay) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    metal_exp::StartTensorPrefetcher(*device_, {});
    {
        const std::vector<metal_exp::TensorPrefetcherInput> inputs = {
            {prefetch.weight.mesh_tensor(), prefetch.block_count}};
        tt::tt_metal::CommandListBuilder builder(*device_);
        metal_exp::AddTensorPrefetcherRequest(builder, prefetch.pipe_refs(), std::nullopt, inputs);
        auto validator = ttnn::operations::experimental::test::make_tensor_prefetcher_pipe_validator_workload(
            device_, prefetch.weight, /*num_layers=*/1, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
        builder.add(device_->mesh_command_queue(0), validator);
        auto command_list = builder.build(device_->mesh_command_queue(0));
        for (uint32_t i = 0; i < kReplayCount; ++i) {
            tt::tt_metal::EnqueueCommandList(device_->mesh_command_queue(0), command_list, /*blocking=*/true);
        }
    }
    metal_exp::StopTensorPrefetcher(*device_);
}

// The data-movement config the timing kernels below run with: RISCV_0 on NOC_0.
tt::tt_metal::DataMovementHardwareConfig riscv0_noc0_config() {
    using namespace tt::tt_metal;
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
        .config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{}};
}

// A workload that runs `program` on every device of `device`.
tt::tt_metal::distributed::MeshWorkload single_program_workload(
    tt::tt_metal::distributed::MeshDevice* device, tt::tt_metal::Program&& program) {
    tt::tt_metal::distributed::MeshWorkload workload;
    workload.add_program(tt::tt_metal::distributed::MeshCoordinateRange(device->shape()), std::move(program));
    return workload;
}

// A receiver workload that times delivery (prefetcher_pipe_arrival_timer.cpp) on every receiver of `prefetch`:
// receiver `prefetch.receivers[r]` writes the cycle at which each of its `num_entries` entries arrived to row `r`
// of `arrivals`, a row-major UINT32 tensor in DRAM.
tt::tt_metal::distributed::MeshWorkload make_arrival_timer_workload(
    tt::tt_metal::distributed::MeshDevice* device,
    const ReceiverContiguousCase& prefetch,
    uint32_t num_entries,
    uint32_t pop_batch,
    const Tensor& arrivals) {
    using namespace tt::tt_metal;
    std::vector<metal_exp::PrefetcherPipeParamName> names;
    std::vector<metal_exp::PrefetcherPipeParameter> parameters;
    ProgramRunArgs run_args;
    for (size_t i = 0; i < prefetch.pipes.size(); ++i) {
        metal_exp::PrefetcherPipeParamName name{fmt::format("pipe_{}", i)};
        names.push_back(name);
        parameters.push_back(
            {.unique_id = name,
             .receivers = prefetch.pipes[i]->receiver_cores(),
             .ring_size = prefetch.pipes[i]->ring_size(),
             .entry_size = prefetch.block_bytes});
        run_args.advanced_options.prefetcher_pipe_args.emplace(
            name, metal_exp::PrefetcherPipeArgument{*prefetch.pipes[i]});
    }
    const TensorParamName arrivals_name{"arrivals"};
    const ScratchpadSpecName stamps_name{"stamps"};
    KernelSpec timer{
        .unique_id = KernelSpecName{"timer"},
        .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_arrival_timer.cpp"}};
    timer.tensor_bindings = {{.tensor_parameter_name = arrivals_name, .accessor_name = "arrivals"}};
    timer.scratchpad_bindings = {{.scratchpad_spec_name = stamps_name, .accessor_name = "stamps"}};
    timer.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = names, .accessor_name = "in"}};
    timer.compile_time_args = {{"num_entries", num_entries}, {"pop_batch", pop_batch}};
    timer.runtime_arg_schema.runtime_arg_names = {"out_page"};
    timer.hw_config = riscv0_noc0_config();
    ProgramSpec spec{
        .name = "prefetcher_pipe_arrival_timer",
        .kernels = {std::move(timer)},
        .scratchpads =
            {{.unique_id = stamps_name,
              .size_per_node = static_cast<uint32_t>(arrivals.tensor_spec().compute_page_size_bytes())}},
        .tensor_parameters = {{.unique_id = arrivals_name, .spec = arrivals.tensor_spec()}},
        .work_units =
            {{.name = "timer_wu",
              .kernels = {KernelSpecName{"timer"}},
              .target_nodes = metal_exp::GetPrefetcherPipeReceiverCores(prefetch.pipe_refs())}},
        .advanced_options = {.prefetcher_pipe_parameters = std::move(parameters)}};
    Program program(*device, spec);

    ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"timer"}};
    for (uint32_t r = 0; r < prefetch.receivers.size(); ++r) {
        AddRuntimeArgsForNode(kernel_args.runtime_arg_values, prefetch.receivers[r], {{"out_page", r}});
    }
    run_args.kernel_run_args.push_back(std::move(kernel_args));
    run_args.tensor_args.emplace(arrivals_name, TensorArgument{arrivals.mesh_tensor()});
    program.set_program_run_args(run_args);
    return single_program_workload(device, std::move(program));
}

// The fewest batches steady_cycles_per_entry measures: it needs at least one whole batch after the middle one.
constexpr uint32_t kMinTimedBatches = 3;

// Mean cycles per entry at one receiver, over the second half of its batches: `stamps` holds the cycle at which each
// batch of `pop_batch` entries (the last one possibly short) had all arrived, for `num_entries` entries, in at least
// kMinTimedBatches batches. The first batches can arrive back to back, out of the pipe ring and stage ring the
// prefetcher filled before the receiver started.
double steady_cycles_per_entry(const uint32_t* stamps, uint32_t num_entries, uint32_t pop_batch) {
    const uint32_t num_batches = tt::div_up(num_entries, pop_batch);
    const uint32_t first = num_batches / 2;
    const uint32_t last = num_batches - 1;
    // The entries of batches first + 1 through last.
    const uint32_t entries = num_entries - (first + 1) * pop_batch;
    // Unsigned, so a stamp that wrapped still subtracts to the elapsed cycles.
    return static_cast<double>(stamps[last] - stamps[first]) / entries;
}

// One case of MeasuresDeliveryCycles: the blocks each receiver gets, how many of them its pipe ring holds, how many
// receivers each DRAM bank serves, and what fraction of its ring a receiver frees at a time (1 / pop_divisor).
struct DeliveryCase {
    BlockShape shape;
    uint32_t ring_entries = 0;
    uint32_t receivers_per_bank = 1;
    uint32_t pop_divisor = 2;
};

// Each case opens its own device, so no case inherits another's pipes or dispatch-engine state.
class DispatchEngineTensorPrefetcherDeliveryFixture : public DispatchEngineTensorPrefetcherFixture,
                                                      public testing::WithParamInterface<DeliveryCase> {};

// Each tensor is at least kDeliveryMinTensorBytes and kDeliveryMinBlocks blocks per receiver, so a tensor's own setup
// does not set the pace of small blocks.
constexpr uint32_t kDeliveryMinBlocks = 8;
constexpr uint32_t kDeliveryMinTensorBytes = 256 * 1024;
constexpr uint32_t kDeliveryLayers = 8;

// Where the bench area (tensor_prefetcher_bench.hpp) lies on a device's dispatch engine: only with
// TT_METAL_TENSOR_PREFETCHER_BENCH set.
struct BenchArea {
    tt::tt_metal::IDevice* device = nullptr;
    CoreCoord core;
    uint32_t addr = 0;

    std::vector<uint32_t> read(uint32_t offset, uint32_t words) const {
        std::vector<uint32_t> out(words, 0);
        tt::tt_metal::detail::ReadFromDeviceL1(
            device,
            core,
            addr + offset,
            std::span(reinterpret_cast<uint8_t*>(out.data()), words * sizeof(uint32_t)),
            tt::CoreType::DISPATCH);
        return out;
    }
    void write(uint32_t offset, uint32_t value) const {
        std::vector<uint32_t> words{value};
        tt::tt_metal::detail::WriteToDeviceL1(device, core, addr + offset, words, tt::CoreType::DISPATCH);
    }
};
std::optional<BenchArea> bench_area(tt::tt_metal::distributed::MeshDevice* device) {
    auto& impl = device->impl();
    auto& metal = impl.metal_context();
    if (metal.rtoptions().get_tensor_prefetcher_bench().empty()) {
        return std::nullopt;
    }
    const auto layout = tt::tt_metal::tensor_prefetcher_region_layout(impl.metal_env().get_cluster());
    tt::tt_metal::IDevice* first = device->get_devices().front();
    return BenchArea{
        .device = first,
        .core = tt::tt_metal::tensor_prefetcher_dispatch_engine(metal.get_dispatch_core_manager(), first->id()),
        .addr = metal.dispatch_mem_map().unused_l1_base() + layout.stage_ring_offset() + stage_ring_bytes(device)};
}

// With TT_TP_STALL_S set: ends the run when a delivery takes longer than that many seconds, which no delivery that
// makes progress does. A TRACE_RING build answers dump requests (tensor_prefetcher_bench.hpp), so first both kernels
// are asked twice, a while apart, for their newest events and their state, which are logged raw, with each receiver
// core's go-message ring and index (`receivers`), which say whether its kernel is still running, and with gdb's
// backtrace of every host thread.
class StallWatchdog {
public:
    StallWatchdog(const std::optional<BenchArea>& bench, bool answers, std::function<std::string()> receivers) {
        const char* limit = std::getenv("TT_TP_STALL_S");
        if (limit == nullptr || !bench) {
            return;
        }
        thread_ = std::thread([this, area = *bench, answers, receivers, seconds = std::stoul(limit)] {
            namespace tb = tt::tt_metal::tensor_prefetcher_bench;
            {
                std::unique_lock lock(mutex_);
                if (done_cv_.wait_for(lock, std::chrono::seconds(seconds), [this] { return done_; })) {
                    return;
                }
            }
            log_error(tt::LogTest, "stall: the delivery has taken more than {} s", seconds);
            log_error(tt::LogTest, "stall receivers' go messages:{}", receivers());
            // What every host thread is waiting in, on stdout with the log.
            const int status = std::system(
                fmt::format(
                    "gdb -p {} -batch -ex 'thread apply all bt 30' 2>&1 | grep -E '^(Thread|#)' | cut -c1-260",
                    getpid())
                    .c_str());
            log_error(tt::LogTest, "stall backtraces: gdb exit status {}", status);
            const auto words = [&](uint32_t offset, uint32_t count) {
                std::string out;
                for (const uint32_t word : area.read(offset, count)) {
                    out += fmt::format(" {:08x}", word);
                }
                return out;
            };
            for (uint32_t request = 1; answers && request <= 2; ++request) {
                area.write(tb::kDumpRequestOffset, 0x5A110000 + request);
                std::this_thread::sleep_for(std::chrono::seconds(30));
                log_error(
                    tt::LogTest, "stall {} pusher dump:{}", request, words(tb::kPusherDumpOffset, tb::kDumpWords));
                log_error(
                    tt::LogTest, "stall {} reader dump:{}", request, words(tb::kReaderDumpOffset, tb::kDumpWords));
                log_error(
                    tt::LogTest,
                    "stall {} pusher events ({}):{}",
                    request,
                    area.read(tb::kPusherTraceCountOffset, 1)[0],
                    words(tb::kPusherTraceOffset, tb::kTraceEvents));
                log_error(
                    tt::LogTest,
                    "stall {} reader events ({}):{}",
                    request,
                    area.read(tb::kReaderTraceCountOffset, 1)[0],
                    words(tb::kReaderTraceOffset, tb::kTraceEvents));
                log_error(tt::LogTest, "stall {} receivers' go messages:{}", request, receivers());
            }
            // The signal handler releases the simulator; if it cannot, the run still ends.
            kill(getpid(), SIGTERM);
            std::this_thread::sleep_for(std::chrono::seconds(120));
            std::_Exit(3);
        });
    }
    StallWatchdog(const StallWatchdog&) = delete;
    StallWatchdog& operator=(const StallWatchdog&) = delete;
    ~StallWatchdog() {
        if (thread_.joinable()) {
            {
                const std::lock_guard lock(mutex_);
                done_ = true;
            }
            done_cv_.notify_all();
            thread_.join();
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable done_cv_;
    bool done_ = false;
    std::thread thread_;
};

// What one delivery measurement found: each receiver's pace in cycles per block, the total at the slowest receiver's
// pace, and how the kernels' profile counters grew over it (empty without the bench's PROFILE).
struct DeliveryResult {
    uint32_t num_receivers = 0;
    uint32_t block_bytes = 0;
    double fewest_cycles_per_block = 0;
    double most_cycles_per_block = 0;
    double bytes_per_cycle = 0;
    std::vector<uint32_t> pusher_profile;
    std::vector<uint32_t> reader_profile;
    // Where each receiver's time went between batches: the median and largest gap, where the largest fell (batch,
    // and the layer that batch belongs to), how many gaps exceeded 4 medians and what they added past the median, and
    // the pace over the first and second half of its batches.
    std::string gaps;
};

// Times delivery of `case_params` through `prefetch` (made from the same case): each receiver stamps every batch of
// blocks as it arrives and drops them unread, so the pace it sees is the prefetcher's alone. A stamp is the receiver's
// own cycle count, so the result is in cycles, and a simulator's are not silicon times.
DeliveryResult measure_delivery(
    tt::tt_metal::distributed::MeshDevice* device,
    const DeliveryCase& case_params,
    const ReceiverContiguousCase& prefetch) {
    namespace tb = tt::tt_metal::tensor_prefetcher_bench;
    const auto& [shape, ring_entries, receivers_per_bank, pop_divisor] = case_params;
    const uint32_t num_entries = shape.blocks_per_receiver * kDeliveryLayers;
    // A receiver frees a fixed part of its ring at a time, as a consumer that takes several blocks at once does, and
    // stamps each batch as it arrives, so its own per-block cost does not set the pace.
    const uint32_t pop_batch = std::max(1u, ring_entries / pop_divisor);
    const uint32_t num_batches = tt::div_up(num_entries, pop_batch);
    TT_FATAL(num_batches >= kMinTimedBatches, "The pace is timed over the batches after the middle one");
    // A receiver's stamps fill one row-major page of the output, in whole 64 B lines.
    constexpr uint32_t kWordsPerLine = 64 / sizeof(uint32_t);
    const uint32_t row_words = tt::round_up(num_batches, kWordsPerLine);
    const auto num_receivers = static_cast<uint32_t>(prefetch.receivers.size());
    const TensorSpec arrivals_spec(
        ttnn::Shape({num_receivers, row_words}),
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
    const Tensor arrivals =
        Tensor::from_vector(std::vector<uint32_t>(num_receivers * row_words, 0), arrivals_spec).to_device(device);
    auto timer = make_arrival_timer_workload(device, prefetch, num_entries, pop_batch, arrivals);

    const std::optional<BenchArea> bench = bench_area(device);
    std::vector<uint32_t> pusher_before;
    std::vector<uint32_t> reader_before;
    if (bench) {
        pusher_before = bench->read(tb::kPusherProfileOffset, tb::kNumPusherProfile);
        reader_before = bench->read(tb::kReaderProfileOffset, tb::kNumReaderProfile);
    }
    // A TRACE build records each kernel's events for this delivery, after the first TT_TP_TRACE_SKIP of them.
    const bool traces = bench && device->impl().metal_context().rtoptions().get_tensor_prefetcher_bench().find(
                                     "TRACE") != std::string::npos;
    if (traces) {
        static uint32_t generation = 0;
        const char* skip = std::getenv("TT_TP_TRACE_SKIP");
        bench->write(tb::kTraceControlOffset + sizeof(uint32_t), skip != nullptr ? std::stoul(skip) : 200);
        bench->write(tb::kTraceControlOffset, ++generation);
    }
    const auto go_messages = [&] {
        const auto& hal = device->impl().metal_context().hal();
        tt::tt_metal::IDevice* first = device->get_devices().front();
        std::string out;
        for (const CoreCoord& core : prefetch.receivers) {
            out += fmt::format(" ({},{})", core.x, core.y);
            for (const auto type :
                 {tt::tt_metal::HalL1MemAddrType::GO_MSG, tt::tt_metal::HalL1MemAddrType::GO_MSG_INDEX}) {
                std::vector<uint32_t> words(type == tt::tt_metal::HalL1MemAddrType::GO_MSG ? 4 : 1, 0);
                tt::tt_metal::detail::ReadFromDeviceL1(
                    first,
                    core,
                    hal.get_dev_addr(tt::tt_metal::HalProgrammableCoreType::TENSIX, type),
                    std::span(reinterpret_cast<uint8_t*>(words.data()), words.size() * sizeof(uint32_t)),
                    tt::CoreType::WORKER);
                for (const uint32_t word : words) {
                    out += fmt::format(" {:08x}", word);
                }
            }
        }
        return out;
    };
    const StallWatchdog watchdog(
        bench,
        device->impl().metal_context().rtoptions().get_tensor_prefetcher_bench().find("TRACE_RING") !=
            std::string::npos,
        go_messages);
    metal_exp::StartTensorPrefetcher(*device, {});
    // The receivers go first, so that blocks reach receivers that are already waiting for them.
    tt::tt_metal::distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), timer, /*blocking=*/false);
    queue_layers(device, prefetch, kDeliveryLayers);
    tt::tt_metal::distributed::Finish(device->mesh_command_queue(0));
    metal_exp::StopTensorPrefetcher(*device);
    if (traces) {
        const auto dump = [&](const char* kernel, uint32_t count_offset, uint32_t offset) {
            const uint32_t count = std::min(bench->read(count_offset, 1)[0], tb::kTraceEvents);
            std::string words;
            for (const uint32_t word : bench->read(offset, count)) {
                words += fmt::format(" {:08x}", word);
            }
            log_info(tt::LogTest, "trace {} {} events:{}", kernel, count, words);
        };
        dump("pusher", tb::kPusherTraceCountOffset, tb::kPusherTraceOffset);
        dump("reader", tb::kReaderTraceCountOffset, tb::kReaderTraceOffset);
    }

    DeliveryResult result{.num_receivers = num_receivers, .block_bytes = prefetch.block_bytes};
    if (bench) {
        result.pusher_profile = bench->read(tb::kPusherProfileOffset, tb::kNumPusherProfile);
        result.reader_profile = bench->read(tb::kReaderProfileOffset, tb::kNumReaderProfile);
        for (uint32_t i = 0; i < tb::kNumPusherProfile; ++i) {
            result.pusher_profile[i] -= pusher_before[i];
        }
        for (uint32_t i = 0; i < tb::kNumReaderProfile; ++i) {
            result.reader_profile[i] -= reader_before[i];
        }
    }
    const std::vector<uint32_t> stamps = arrivals.cpu().to_vector<uint32_t>();
    std::vector<double> cycles_per_block;
    for (uint32_t r = 0; r < num_receivers; ++r) {
        const uint32_t* row = stamps.data() + static_cast<size_t>(r) * row_words;
        for (uint32_t b = 1; b < num_batches; ++b) {
            TT_FATAL(row[b] != row[b - 1], "receiver {} recorded no time between batches {} and {}", r, b - 1, b);
        }
        cycles_per_block.push_back(steady_cycles_per_entry(row, num_entries, pop_batch));
        std::vector<uint32_t> deltas;
        for (uint32_t b = 1; b < num_batches; ++b) {
            deltas.push_back(row[b] - row[b - 1]);
        }
        std::vector<uint32_t> sorted = deltas;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        const uint32_t median = sorted[sorted.size() / 2];
        const auto max_it = std::max_element(deltas.begin(), deltas.end());
        const uint32_t max_batch = static_cast<uint32_t>(max_it - deltas.begin()) + 1;
        uint32_t long_gaps = 0;
        uint64_t long_excess = 0;
        std::string long_at;
        for (uint32_t b = 0; b < deltas.size(); ++b) {
            if (deltas[b] > 4 * median) {
                ++long_gaps;
                long_excess += deltas[b] - median;
                if (long_gaps <= 8) {
                    long_at += fmt::format(" {}:{}", b + 1, deltas[b]);
                }
            }
        }
        const uint32_t half = num_batches / 2;
        result.gaps += fmt::format(
            "{}r{}: median {} max {} at batch {} (layer {}), {} gaps > 4x median adding {}{}{}; first half {:.0f}, "
            "second half {:.0f} cycles/batch, span {}",
            r == 0 ? "" : " | ",
            r,
            median,
            *max_it,
            max_batch,
            max_batch * pop_batch / shape.blocks_per_receiver,
            long_gaps,
            long_excess,
            long_gaps > 0 ? " at" : "",
            long_at,
            static_cast<double>(row[half] - row[0]) / half,
            static_cast<double>(row[num_batches - 1] - row[half]) / (num_batches - 1 - half),
            row[num_batches - 1] - row[0]);
    }
    const auto [fewest, most] = std::minmax_element(cycles_per_block.begin(), cycles_per_block.end());
    result.fewest_cycles_per_block = *fewest;
    result.most_cycles_per_block = *most;
    // Each receiver's pace comes from its own clock over its own stamps, so the total counts every receiver at the
    // slowest one's pace: summing their paces would overstate it when one receiver finishes ahead of another.
    result.bytes_per_cycle = num_receivers * prefetch.block_bytes / *most;
    return result;
}

// The hardware event selectors a sweep's pmc value programs into counters 3-6 (tensor_prefetcher_bench.hpp,
// kPmcOffset), as (event mask << 8) | event set of the data-movement core's Rocket pipeline. Set 1 counts cycles; set 2
// counts events. 0 programs none.
constexpr std::array<std::array<uint32_t, 4>, 3> kPmcSelections = {{
    {0, 0, 0, 0},
    // I$ blocked cycles, D$ blocked cycles, long-latency interlock cycles, I$ misses.
    {0x801, 0x1001, 0x201, 0x102},
    // D$ misses, load-use interlock cycles, replays, branch/target mispredicts and flushes.
    {0x202, 0x101, 0x10001, 0xE001},
}};

// The hardware counters' counts per pusher run and per reader pass, labelled by their selectors; empty when none was
// programmed.
std::string pmc_summary(
    const std::vector<uint32_t>& p,
    uint32_t p_first,
    double runs,
    const std::vector<uint32_t>& r,
    uint32_t r_first,
    double passes) {
    namespace tb = tt::tt_metal::tensor_prefetcher_bench;
    std::string out;
    for (uint32_t k = 0; k < tb::kNumPmc; ++k) {
        if (p[p_first + k] != 0 || r[r_first + k] != 0) {
            out += fmt::format(" | pmc{} {:.0f}/run {:.0f}/pass", k, p[p_first + k] / runs, r[r_first + k] / passes);
        }
    }
    return out;
}

// The profile counters of a delivery, per pusher run and per reader pass, as one log line; empty without PROFILE.
std::string profile_summary(const DeliveryResult& result) {
    namespace tb = tt::tt_metal::tensor_prefetcher_bench;
    if (result.pusher_profile.empty() || result.pusher_profile[tb::kPushRuns] == 0) {
        return {};
    }
    const auto& p = result.pusher_profile;
    const auto& r = result.reader_profile;
    const double runs = p[tb::kPushRuns];
    const double busy =
        p[tb::kPushCreditCycles] + p[tb::kPushIssueCycles] + p[tb::kPushScanCycles] + p[tb::kPushSpaceCycles];
    const double passes = std::max(1u, r[tb::kStagePasses]);
    return fmt::format(
        " | pusher {} runs, {:.1f} blocks/run, {:.0f} cycles/run in push_tensor, busy {:.0f}/run (credit {:.0f} for {} "
        "credits, of it atomic {:.0f}; issue {:.0f}; scan {:.0f}; space {:.0f}; tail {:.0f} anywhere), idle branch "
        "{:.0f}/run, {} staged reloads, idle loops: {} receiver, {} reader, {} flight of {}, {:.0f} instructions/run "
        "(IPC "
        "{:.2f}) | reader {} passes, {} "
        "reads, {:.0f} cycles/pass in stage_tensor, land {:.0f}/pass, read issue {:.0f}/read, idle loops: {} pusher, "
        "{} ids, {} total, {} pushed reloads, {:.0f} instructions/pass | request: pusher {} cycles (between tensors "
        "{}, of it waiting for the plan {}), reader {} cycles (between tensors {}){}",
        p[tb::kPushRuns],
        p[tb::kPushBlocks] / runs,
        p[tb::kPushTensorCycles] / runs,
        busy / runs,
        p[tb::kPushCreditCycles] / runs,
        p[tb::kPushCredits],
        p[tb::kPushCreditAtomicCycles] / runs,
        p[tb::kPushIssueCycles] / runs,
        p[tb::kPushScanCycles] / runs,
        p[tb::kPushSpaceCycles] / runs,
        p[tb::kPushTailCycles] / runs,
        p[tb::kPushIdleCycles] / runs,
        p[tb::kPushStagedReloads],
        p[tb::kPushWaitReceiverLoops],
        p[tb::kPushWaitReaderLoops],
        p[tb::kPushWaitFlightLoops],
        p[tb::kPushLoops],
        p[tb::kPushTensorInstret] / runs,
        static_cast<double>(p[tb::kPushTensorInstret]) / std::max(1u, p[tb::kPushTensorCycles]),
        r[tb::kStagePasses],
        r[tb::kStageReads],
        r[tb::kStageTensorCycles] / passes,
        r[tb::kStageLandCycles] / passes,
        static_cast<double>(r[tb::kStageReadIssueCycles]) / std::max(1u, r[tb::kStageReads]),
        r[tb::kStageWaitPusherLoops],
        r[tb::kStageQueueFullLoops],
        r[tb::kStageIdleLoops],
        r[tb::kStagePushedReloads],
        r[tb::kStageTensorInstret] / passes,
        p[tb::kPushRequestCycles],
        p[tb::kPushBoundaryCycles],
        p[tb::kPushPlanWaitCycles],
        r[tb::kStageRequestCycles],
        r[tb::kStageBoundaryCycles],
        pmc_summary(p, tb::kPushPmc, runs, r, tb::kStagePmc, passes));
}

// Times delivery from the dispatch-engine Tensor prefetcher to its receivers (measure_delivery). Logs one line.
TEST_P(DispatchEngineTensorPrefetcherDeliveryFixture, MeasuresDeliveryCycles) {
    const DeliveryCase& case_params = GetParam();
    const CoreCoord grid = device_->compute_with_storage_grid_size();
    if (grid.x * grid.y < case_params.receivers_per_bank * device_->dram_grid_size().x) {
        GTEST_SKIP() << "Needs " << case_params.receivers_per_bank << " worker receivers per DRAM bank";
    }
    ReceiverContiguousCase prefetch(
        device_,
        case_params.receivers_per_bank,
        case_params.ring_entries,
        /*num_groups=*/1,
        WeightWrite::Finished,
        case_params.shape);
    const DeliveryResult result = measure_delivery(device_, case_params, prefetch);
    log_info(
        tt::LogTest,
        "{}: dispatch-engine Tensor prefetcher, {} B blocks, {}-entry rings, {} receivers: {:.0f} to {:.0f} cycles "
        "per block per receiver, {:.1f} B/cycle in total at the slowest receiver's pace{}",
        testing::UnitTest::GetInstance()->current_test_info()->name(),
        result.block_bytes,
        case_params.ring_entries,
        result.num_receivers,
        result.fewest_cycles_per_block,
        result.most_cycles_per_block,
        result.bytes_per_cycle,
        profile_summary(result));
}

DeliveryCase delivery_case(
    uint32_t k_block_tiles,
    uint32_t tiles_per_receiver,
    uint32_t ring_entries,
    uint32_t receivers_per_bank,
    uint32_t pop_divisor = 2) {
    return {
        .shape =
            {.k_block_tiles = k_block_tiles,
             .tiles_per_receiver = tiles_per_receiver,
             .blocks_per_receiver = std::max(
                 kDeliveryMinBlocks,
                 kDeliveryMinTensorBytes / BlockShape{k_block_tiles, tiles_per_receiver}.block_bytes())},
        .ring_entries = ring_entries,
        .receivers_per_bank = receivers_per_bank,
        .pop_divisor = pop_divisor};
}

INSTANTIATE_TEST_SUITE_P(
    BlockSizesAndRingDepths,
    DispatchEngineTensorPrefetcherDeliveryFixture,
    testing::Values(
        // Two receivers per bank, both workers of a 2x3 grid, with 256 KiB rings.
        delivery_case(1, 1, 128, 2),
        delivery_case(2, 2, 32, 2),
        delivery_case(4, 4, 8, 2),
        delivery_case(4, 8, 4, 2),
        delivery_case(8, 8, 2, 2),
        // One receiver.
        delivery_case(4, 8, 4, 1),
        // 512 KiB rings that receivers free a quarter at a time, so more of each ring is in flight.
        delivery_case(1, 1, 256, 2, 4),
        delivery_case(2, 2, 64, 2, 4),
        delivery_case(4, 4, 16, 2, 4),
        delivery_case(4, 8, 8, 2, 4)),
    [](const testing::TestParamInfo<DeliveryCase>& info) {
        const BlockShape& shape = info.param.shape;
        return fmt::format(
            "{}KiBBlocks_{}EntryRing_{}PerBank{}",
            shape.block_bytes() / 1024,
            info.param.ring_entries,
            info.param.receivers_per_bank,
            info.param.pop_divisor == 2 ? "" : fmt::format("_PopsOneIn{}", info.param.pop_divisor));
    });

// Benchmarking: reports the microbenchmarks the dispatch-engine kernels ran as they started
// (TT_METAL_TENSOR_PREFETCHER_BENCH=MICRO; tensor_prefetcher_bench.hpp). Cycles are the kernels' own DM cycles, per op,
// with the timing loop's own cost taken out. Skips without the bench.
TEST_F(DispatchEngineTensorPrefetcherFixture, ReportsDataMovementMicrobenchmarks) {
    namespace tb = tt::tt_metal::tensor_prefetcher_bench;
    const std::optional<BenchArea> bench = bench_area(device_);
    if (!bench ||
        device_->impl().metal_context().rtoptions().get_tensor_prefetcher_bench().find("MICRO") == std::string::npos) {
        GTEST_SKIP() << "Set TT_METAL_TENSOR_PREFETCHER_BENCH=MICRO";
    }
    // The kernels run them as fast dispatch starts, which on a simulator may outlast device init. Poll with a sleep:
    // a simulator serves host reads in turn with everything else.
    std::vector<uint32_t> pusher;
    std::vector<uint32_t> reader;
    for (int attempt = 0; attempt < 600; ++attempt) {
        pusher = bench->read(tb::kPusherMicroOffset, tb::kNumPusherMicro);
        reader = bench->read(tb::kReaderMicroOffset, tb::kNumReaderMicro);
        if (pusher[tb::kPusherMagic] == tb::kMicroMagic && reader[tb::kReaderMagic] == tb::kMicroMagic) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    ASSERT_EQ(pusher[tb::kPusherMagic], tb::kMicroMagic) << "The pusher's microbenchmarks did not finish";
    ASSERT_EQ(reader[tb::kReaderMagic], tb::kMicroMagic) << "The reader's microbenchmarks did not finish";
    const double iters = pusher[tb::kPusherIters];
    const double loop = pusher[tb::kEmptyLoop] / iters;
    const auto per_op = [&](uint32_t index, double n = 0) { return pusher[index] / (n == 0 ? iters : n) - loop; };
    struct Named {
        const char* name;
        uint32_t index;
        double iters = 0;
    };
    const Named timed[] = {
        {"cached load (L1 D$ hit, dependent chain)", tb::kCachedLoadChain},
        {"cached store (L1 D$ hit)", tb::kCachedStore},
        {"uncached load (dependent chain)", tb::kUncachedLoadChain},
        {"uncached store", tb::kUncachedStore},
        {"uncached store + uncached load of it", tb::kUncachedStoreLoad},
        {"fence", tb::kFence},
        {"cached store + flush_l1_dcache(line)", tb::kL1FlushDirty},
        {"flush_l1_dcache(line), clean", tb::kL1FlushClean},
        {"invalidate_l1_dcache(line)", tb::kL1Invalidate},
        {"cached store + flush_l2_cache_line", tb::kL2FlushDirty},
        {"flush_l2_cache_line, clean", tb::kL2FlushClean},
        {"invalidate_l2_cache_line (fenced)", tb::kL2Invalidate},
        {"invalidate_l2_cache_line_async", tb::kL2InvalidateAsync},
        {"invalidate L1 D$ line + cached load (L2 hit)", tb::kL2HitLoad},
        {"invalidate L2 + L1 D$ lines + cached load (TL1)", tb::kTl1Load},
        {"write trid sent query", tb::kWriteTridSentQuery},
        {"read trid flushed query", tb::kReadTridFlushedQuery},
        {"posted noc_fast_atomic_increment issue", tb::kAtomicIssue},
        {"64 B NoC write issue", tb::kWrite64Issue},
        {"16 KiB NoC write issue", tb::kWrite16KIssue, iters / 4},
        {"64 B NoC write, issue to sent", tb::kWrite64SentLatency},
        {"64 B NoC write, issue to acked", tb::kWrite64AckLatency},
        {"16 KiB NoC write, issue to acked", tb::kWrite16KAckLatency, iters / 4},
        {"64 B NoC read of own L1, issue to landed", tb::kRead64Latency},
        {"ping-pong round trip with another DM, cached words", tb::kPingPongCached},
        {"ping-pong round trip with another DM, uncached words", tb::kPingPongUncached},
    };
    log_info(
        tt::LogTest,
        "DE DM microbenchmarks ({} iterations; timing loop {:.1f} cycles/iter, rdcycle pair {})",
        pusher[tb::kPusherIters],
        loop,
        pusher[tb::kRdcycle]);
    for (const Named& t : timed) {
        log_info(tt::LogTest, "  {:<55} {:8.1f} cycles", t.name, per_op(t.index, t.iters));
    }
    const auto per_sample = [&](uint32_t index, double n) {
        return (pusher[index] - pusher[tb::kEmptySample] * n / iters) / n;
    };
    const Named sampled_ops[] = {
        {"8 KiB NoC write issue, command buffer idle", tb::kWrite8KIssueIdle, iters},
        {"flush tags + 8 KiB write issue + tags back, idle", tb::kTaggedWrite8KIssueIdle, iters},
        {"8 KiB write issue right after a 64 KiB write", tb::kWrite8KIssueAfter64K, iters / 4},
        {"flush-tagged 8 KiB write right after a 64 KiB write", tb::kTaggedWrite8KAfter64K, iters / 4},
        {"posted atomic issue right after a 64 KiB write", tb::kAtomicIssueAfter64K, iters / 4},
    };
    log_info(
        tt::LogTest,
        "  (sampled: clock reads around nothing {:.1f} cycles, subtracted)",
        pusher[tb::kEmptySample] / iters);
    for (const Named& t : sampled_ops) {
        log_info(tt::LogTest, "  {:<55} {:8.1f} cycles", t.name, per_sample(t.index, t.iters));
    }
    const Named more[] = {
        {"two independent uncached loads, both used", tb::kUncachedLoadPair},
        {"remuw by a run-time 1 (dependent)", tb::kRemuwChain},
        {"divuw by a run-time 8192 (dependent)", tb::kDivuwChain},
        {"noc_set_packet_tags to flush and back", tb::kPacketTagsPair},
        {"64 KiB NoC write, issue to sent", tb::kWrite64KSentLatency, iters / 4},
        {"tile counter occupancy, RoCC read (dependent)", tb::kTcReadChain},
        {"tile counter posted increment, RoCC", tb::kTcPost},
        {"tile counter RoCC increment + RoCC read", tb::kTcPostRead},
        {"tile counter occupancy, MMIO load (dependent)", tb::kTcMmioReadChain},
        {"tile counter posted increment, MMIO store", tb::kTcMmioPost},
        {"cluster_ctrl scratch register load (dependent)", tb::kScratchReadChain},
        {"cluster_ctrl scratch register store", tb::kScratchStore},
        {"ping-pong round trip with another DM, tile counters", tb::kPingPongTc},
        {"ping-pong round trip with another DM, scratch regs", tb::kPingPongScratch},
    };
    for (const Named& t : more) {
        log_info(tt::LogTest, "  {:<55} {:8.1f} cycles", t.name, per_op(t.index, t.iters));
    }
    log_info(
        tt::LogTest,
        "  ping-pong completed: cached {}, uncached {}, tile counters {}, scratch regs {}",
        pusher[tb::kPingPongCachedOk],
        pusher[tb::kPingPongUncachedOk],
        pusher[tb::kPingPongTcOk],
        pusher[tb::kPingPongScratchOk]);
    const double reader_iters = reader[tb::kReaderIters];
    log_info(
        tt::LogTest,
        "  cached load of a line another DM just stored to (cached): {:.1f} cycles incl. rdcycle, stale {}/{}",
        reader[tb::kCoherentLoad] / reader_iters,
        reader[tb::kCoherentLoadStale],
        reader[tb::kReaderIters]);
    log_info(
        tt::LogTest,
        "  uncached load of a line another DM just stored to (cached): {:.1f} cycles incl. rdcycle, stale {}/{}",
        reader[tb::kUncachedLoadOfPeer] / reader_iters,
        reader[tb::kUncachedLoadOfPeerStale],
        reader[tb::kReaderIters]);
    log_info(
        tt::LogTest,
        "  cached load after another DM's uncached store to a line this DM cached: stale {}/{}",
        reader[tb::kCachedLoadAfterPeerUncachedStoreStale],
        reader[tb::kReaderIters]);
    log_info(
        tt::LogTest,
        "  NoC write to a cached line: cached load stale {}; new after L1 D$ inv {}, after L2 inv {}, after both {}, "
        "after L1+L2 flush {}; cached poll saw it {}",
        reader[tb::kNocWriteCachedStale],
        reader[tb::kNocWriteAfterL1InvNew],
        reader[tb::kNocWriteAfterL2InvNew],
        reader[tb::kNocWriteAfterBothInvNew],
        reader[tb::kNocWriteAfterFlushNew],
        reader[tb::kCachedPollSeesNocWrite]);
    log_info(
        tt::LogTest,
        "  NoC read of a line dirty in L1 D$: new {}; after flush_l1_dcache {}; after flush_l2_cache_line {}",
        reader[tb::kNocReadOfDirtyNew],
        reader[tb::kNocReadAfterL1FlushNew],
        reader[tb::kNocReadAfterL2FlushNew]);
    log_info(
        tt::LogTest,
        "  line shared by a cached store and a NoC write: NoC word lost on flush {}",
        reader[tb::kSharedLineNocWordLost]);
}

// The values of TT_TP_SWEEP item `key` ("key=v1,v2,...", items separated by ';'), or `fallback` when it has none.
std::vector<uint32_t> sweep_values(const std::string& spec, const std::string& key, std::vector<uint32_t> fallback) {
    std::stringstream items(spec);
    std::string item;
    while (std::getline(items, item, ';')) {
        if (item.rfind(key + "=", 0) != 0) {
            continue;
        }
        std::vector<uint32_t> values;
        std::stringstream list(item.substr(key.size() + 1));
        std::string value;
        while (std::getline(list, value, ',')) {
            values.push_back(static_cast<uint32_t>(std::stoul(value)));
        }
        return values;
    }
    return fallback;
}

// Benchmarking: delivery against the bytes of stage ring the kernels lay out, block size and receiver count, in one
// device session. TT_TP_SWEEP picks the points: ring (KiB of stage ring), block (KiB per block), rx (receivers per
// bank), rxring (KiB of each receiver's ring), pop (a receiver frees 1/pop of its ring at a time), runs (stage runs per
// share), tblocks (blocks per receiver in each tensor), mode (tensor_prefetcher_bench::kMode* bits), pmc
// (kPmcSelections: the hardware counters to read). Several
// specs separated by '|' sweep one after another. Logs a line per point, with the kernels' profile when the bench's
// PROFILE is on. Runs only when TT_TP_SWEEP is set.
TEST_F(DispatchEngineTensorPrefetcherFixture, SweepsStageRingForDelivery) {
    namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
    const char* env = std::getenv("TT_TP_SWEEP");
    if (env == nullptr) {
        GTEST_SKIP() << "Set TT_TP_SWEEP";
    }
    const std::optional<BenchArea> bench = bench_area(device_);
    const uint32_t capacity = stage_ring_bytes(device_);
    const CoreCoord grid = device_->compute_with_storage_grid_size();
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, std::unique_ptr<ReceiverContiguousCase>>
        cases;
    std::vector<std::string> specs;
    for (std::string_view rest = env; !rest.empty();) {
        const size_t bar = rest.find('|');
        specs.emplace_back(rest.substr(0, bar));
        rest = bar == std::string_view::npos ? std::string_view{} : rest.substr(bar + 1);
    }
    for (const std::string& spec : specs) {
        const std::vector<uint32_t> rings = sweep_values(spec, "ring", {64, 128, 256, 512});
        const std::vector<uint32_t> blocks = sweep_values(spec, "block", {8, 32});
        const std::vector<uint32_t> rxs = sweep_values(spec, "rx", {2});
        const std::vector<uint32_t> rx_ring_kibs = sweep_values(spec, "rxring", {256});
        const std::vector<uint32_t> pops = sweep_values(spec, "pop", {2});
        const std::vector<uint32_t> runs_per_share = sweep_values(spec, "runs", {0});
        // Blocks per receiver in each tensor; 0 keeps delivery_case's (kDeliveryMinTensorBytes, at least
        // kDeliveryMinBlocks). A run ends at a tensor's end and at its share's end, so a tensor that is not a whole
        // number of shares splits runs at every tensor boundary.
        const std::vector<uint32_t> tensor_blocks = sweep_values(spec, "tblocks", {0});
        // tensor_prefetcher_bench::kMode* bits: 1 stops the profile counters, 2 reads DRAM in a FAKE_DRAM build, 4 has
        // the pusher load receiver coordinates at every write and credit (no cache_receiver_noc_bases), 8 has it read
        // the receiver's acked count at every space check.
        const std::vector<uint32_t> modes = sweep_values(spec, "mode", {0});
        // Index into kPmcSelections: which hardware event counters a PROFILE build reads.
        const std::vector<uint32_t> pmcs = sweep_values(spec, "pmc", {0});
        for (const uint32_t rx : rxs) {
            if (grid.x * grid.y < rx * device_->dram_grid_size().x) {
                log_info(tt::LogTest, "sweep: skipping {} receivers per bank: too few workers", rx);
                continue;
            }
            for (const uint32_t block_kib : blocks) {
                for (const uint32_t rx_ring_kib : rx_ring_kibs) {
                    for (const uint32_t pop : pops) {
                        for (const uint32_t tblocks : tensor_blocks) {
                            // bfloat16 tiles are 2 KiB: up to 8 across, the rest down K.
                            const uint32_t tiles = std::max(1u, block_kib / 2);
                            const uint32_t across = std::min(tiles, 8u);
                            DeliveryCase case_params =
                                delivery_case(tiles / across, across, rx_ring_kib * 1024 / (tiles * 2048), rx, pop);
                            if (tblocks != 0) {
                                case_params.shape.blocks_per_receiver = tblocks;
                            }
                            // Points with the same receivers, blocks, receiver rings and tensor size share one set
                            // of pipes, whatever spec they come from: the pop fraction is the receivers' business only.
                            std::unique_ptr<ReceiverContiguousCase>& cached = cases[{
                                rx,
                                case_params.shape.k_block_tiles,
                                case_params.shape.tiles_per_receiver,
                                case_params.ring_entries,
                                case_params.shape.blocks_per_receiver}];
                            if (!cached) {
                                cached = std::make_unique<ReceiverContiguousCase>(
                                    device_,
                                    rx,
                                    case_params.ring_entries,
                                    /*num_groups=*/1,
                                    WeightWrite::Finished,
                                    case_params.shape);
                            }
                            const ReceiverContiguousCase& prefetch = *cached;
                            const auto num_receivers = static_cast<uint32_t>(prefetch.receivers.size());
                            for (const uint32_t ring_kib : rings) {
                                const uint32_t ring_bytes = std::min(ring_kib * 1024, capacity);
                                const uint32_t share = fifo::stage_share_bytes(ring_bytes, num_receivers);
                                if (ring_bytes < fifo::kMinStageRingBytes ||
                                    fifo::stage_block_footprint(prefetch.block_bytes) >
                                        fifo::max_stage_block_bytes(share)) {
                                    log_info(
                                        tt::LogTest,
                                        "sweep: skipping {} KiB ring, {} B blocks, {} receivers: blocks do not fit "
                                        "half a "
                                        "share",
                                        ring_kib,
                                        prefetch.block_bytes,
                                        num_receivers);
                                    continue;
                                }
                                limit_stage_ring(device_, ring_bytes);
                                for (const uint32_t runs : runs_per_share) {
                                    for (const uint32_t mode : modes) {
                                        for (const uint32_t pmc : pmcs) {
                                            if (!bench && (mode != modes.front() || pmc != pmcs.front())) {
                                                continue;  // a build without the bench area has no modes or counters
                                            }
                                            TT_FATAL(
                                                pmc < kPmcSelections.size(), "sweep: pmc {} names no selection", pmc);
                                            set_stage_runs(device_, runs);
                                            if (bench) {
                                                namespace tb = tt::tt_metal::tensor_prefetcher_bench;
                                                bench->write(tb::kModeOffset, mode);
                                                for (uint32_t k = 0; k < tb::kNumPmc; ++k) {
                                                    bench->write(
                                                        tb::kPmcOffset + k * sizeof(uint32_t), kPmcSelections[pmc][k]);
                                                }
                                            }
                                            const DeliveryResult result =
                                                measure_delivery(device_, case_params, prefetch);
                                            log_info(
                                                tt::LogTest,
                                                "sweep: ring {} KiB ({} KiB/receiver), {} runs/share, mode {}, pmc {}, "
                                                "{} "
                                                "B blocks, {} "
                                                "receivers, {} KiB receiver rings, pop 1/{}, {} blocks/tensor: {:.1f} "
                                                "B/cycle, {:.0f} to "
                                                "{:.0f} cycles/block{}",
                                                ring_bytes / 1024,
                                                share / 1024,
                                                runs == 0 ? fifo::kDefaultStageRunsPerShare : runs,
                                                mode,
                                                pmc,
                                                result.block_bytes,
                                                num_receivers,
                                                rx_ring_kib,
                                                pop,
                                                case_params.shape.blocks_per_receiver,
                                                result.bytes_per_cycle,
                                                result.fewest_cycles_per_block,
                                                result.most_cycles_per_block,
                                                profile_summary(result));
                                            log_info(tt::LogTest, "sweep gaps: {}", result.gaps);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    limit_stage_ring(device_, 0);
    set_stage_runs(device_, 0);
    if (bench) {
        namespace tb = tt::tt_metal::tensor_prefetcher_bench;
        bench->write(tb::kModeOffset, 0);
        for (uint32_t k = 0; k < tb::kNumPmc; ++k) {
            bench->write(tb::kPmcOffset + k * sizeof(uint32_t), 0);
        }
    }
}

// What one worker moves over the NoC on its own, the bound for any one tile's sender, the dispatch engine's
// included. Worker (0, 0) writes 4 MiB to worker (1, 0), or reads 4 MiB from DRAM bank 0, with every transfer issued
// before any is waited on, from one or several of its data-movement cores. Logs one line per case.
TEST_F(DispatchEngineTensorPrefetcherFixture, MeasuresWorkerNocBandwidth) {
    using namespace tt::tt_metal;
    constexpr uint32_t kTotalBytes = 4u << 20;
    constexpr uint32_t kScratchBytes = 512u << 10;
    constexpr uint32_t kDramBytes = 256u << 10;
    const TensorSpec dram_spec(
        ttnn::Shape({1, kDramBytes / sizeof(uint32_t)}),
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
    const Tensor dram =
        Tensor::from_vector(std::vector<uint32_t>(kDramBytes / sizeof(uint32_t), 0), dram_spec).to_device(device_);
    tt::tt_metal::distributed::Finish(device_->mesh_command_queue(0));
    const uint32_t dram_addr = dram.mesh_buffer().address();
    const CoreCoord peer = device_->worker_core_from_logical_core(CoreCoord(1, 0));
    struct ProbeCase {
        uint32_t mode = 0;
        uint32_t tx_bytes = 0;
        uint32_t num_vc = 0;
        uint32_t threads = 0;
    };
    for (const auto& [mode, tx_bytes, num_vc, threads] :
         {ProbeCase{0, 8192, 1, 1},
          ProbeCase{0, 8192, 1, 4},
          ProbeCase{0, 8192, 4, 4},
          ProbeCase{1, 65536, 1, 1},
          ProbeCase{1, 65536, 1, 4}}) {
        const ScratchpadSpecName buf_name{"buf"};
        KernelSpec probe{
            .unique_id = KernelSpecName{"probe"},
            .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/noc_bandwidth_probe.cpp"},
            .num_threads = threads};
        probe.scratchpad_bindings = {{.scratchpad_spec_name = buf_name, .accessor_name = "buf"}};
        probe.compile_time_args = {
            {"total_bytes", kTotalBytes}, {"tx_bytes", tx_bytes}, {"mode", mode}, {"num_vc", num_vc}};
        probe.runtime_arg_schema.runtime_arg_names = {"role", "peer_x", "peer_y", "dram_addr", "dram_bytes"};
        probe.hw_config = riscv0_noc0_config();
        ProgramSpec spec{
            .name = "noc_bandwidth_probe",
            .kernels = {std::move(probe)},
            .scratchpads = {{.unique_id = buf_name, .size_per_node = kScratchBytes}},
            .work_units = {
                {.name = "probe_wu",
                 .kernels = {KernelSpecName{"probe"}},
                 .target_nodes = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)))}}};
        Program program(*device_, spec);
        ProgramRunArgs run_args;
        ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"probe"}};
        for (uint32_t x = 0; x < 2; ++x) {
            AddRuntimeArgsForNode(
                kernel_args.runtime_arg_values,
                CoreCoord(x, 0),
                {{"role", x},
                 {"peer_x", static_cast<uint32_t>(peer.x)},
                 {"peer_y", static_cast<uint32_t>(peer.y)},
                 {"dram_addr", dram_addr},
                 {"dram_bytes", kDramBytes}});
        }
        run_args.kernel_run_args.push_back(std::move(kernel_args));
        program.set_program_run_args(run_args);
        auto workload = single_program_workload(device_, std::move(program));
        tt::tt_metal::distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, /*blocking=*/true);
        const std::vector<uint32_t> counts = dram.cpu().to_vector<uint32_t>();
        // Each DM core reports in its own 64 B.
        constexpr uint32_t kReportWords = 64 / sizeof(uint32_t);
        uint32_t slowest = 0;
        for (uint32_t t = 0; t < threads; ++t) {
            slowest = std::max(slowest, counts[t * kReportWords + 1]);
        }
        log_info(
            tt::LogTest,
            "Worker {} {} B per transfer, {} VCs, {} DM cores: slowest core {} cycles = {:.1f} B/cycle in total "
            "(core 0: issue {}, {} {}, acked {})",
            mode == 0 ? "NoC write to a worker," : "DRAM read,",
            tx_bytes,
            num_vc,
            threads,
            slowest,
            static_cast<double>(kTotalBytes) / slowest,
            counts[0],
            mode == 0 ? "left the core" : "landed",
            counts[1],
            counts[2]);
    }
}

}  // namespace
}  // namespace ttnn::test::tensor_prefetcher_dispatch_engine
