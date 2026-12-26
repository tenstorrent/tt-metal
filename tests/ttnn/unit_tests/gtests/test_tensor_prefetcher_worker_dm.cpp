// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Delivery through DRAM-sender PrefetcherPipes by the Tensor prefetcher DM that Quasar worker firmware keeps when
// TT_METAL_TENSOR_PREFETCHER_WORKER_DM=1 (hostdev/tensor_prefetcher_worker.h). The pipes come from the usual API,
// and the validator workload checks every block as the receivers consume it. The tiles' DMs get their commands
// either from the test directly, for its own slab, or from the dispatch engine's coordinator kernel, for requests
// queued through the Tensor prefetcher API.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "hostdev/tensor_prefetcher_worker.h"
#include "impl/buffers/prefetcher_pipe_dram_sender_internal.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/tensor_prefetcher_worker_dm.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "ttnn/operations/experimental/test/prefetcher_consumer/dram_prefetcher_validator.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::test::tensor_prefetcher_worker_dm {
namespace {

namespace metal_exp = ::tt::tt_metal::experimental;
namespace tpw = ::tt::tt_metal::tensor_prefetcher_worker;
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
using ::tt::tt_metal::TensorLayout;
using ::tt::tt_metal::TensorSpec;

constexpr uint32_t kTilesPerReceiver = 2;
constexpr uint32_t kKBlockTiles = 2;
constexpr uint32_t kBfloat16TileBytes = TILE_HEIGHT * TILE_WIDTH * sizeof(uint16_t);
constexpr uint32_t kBlockBytes = kKBlockTiles * kTilesPerReceiver * kBfloat16TileBytes;
// A simulator runs the DM's poll loop orders of magnitude slower than silicon.
constexpr auto kServeTimeout = std::chrono::seconds(300);
// A simulator serves every host access in turn: pause between polls so the device gets to run.
constexpr auto kPollInterval = std::chrono::milliseconds(10);

// The command ring of the worker DM on one tile.
class WorkerRing {
public:
    WorkerRing(tt::tt_metal::distributed::MeshDevice& mesh_device, const CoreCoord& core) :
        mesh_device_(mesh_device),
        core_(core),
        base_(mesh_device.impl().metal_context().hal().get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSOR_PREFETCHER_WORKER)),
        written_(read(tpw::kCmdWrOffset)) {}

    uint32_t read(uint32_t offset) const {
        std::vector<uint32_t> words;
        tt::tt_metal::slow_dispatch::ReadFromL1(
            mesh_device_, core_, base_ + offset, sizeof(uint32_t), words, tt::CoreType::WORKER);
        return words.at(0);
    }

    // Queues `command`. The ring must have a free slot: a test sends fewer than kCmdSlots commands per tile
    // before waiting for them.
    void send(const tpw::Command& command) {
        ASSERT_LT(written_ - read(tpw::kCmdRdOffset), tpw::kCmdSlots);
        std::vector<uint32_t> words(sizeof(command) / sizeof(uint32_t));
        std::memcpy(words.data(), &command, sizeof(command));
        write(tpw::cmd_slot_offset(written_), std::move(words));
        ++written_;
        write(tpw::kCmdWrOffset, {written_});
    }

    // Whether the DM finishes every command sent within kServeTimeout.
    bool wait_for_all_done() const {
        const auto deadline = std::chrono::steady_clock::now() + kServeTimeout;
        while (read(tpw::kCmdRdOffset) != written_) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(kPollInterval);
        }
        return true;
    }

private:
    void write(uint32_t offset, std::vector<uint32_t> words) const {
        tt::tt_metal::slow_dispatch::WriteToL1(mesh_device_, core_, base_ + offset, words, tt::CoreType::WORKER);
        mesh_device_.impl().metal_env().get_cluster().l1_barrier(mesh_device_.get_device_ids()[0]);
    }

    tt::tt_metal::distributed::MeshDevice& mesh_device_;
    CoreCoord core_;
    uint32_t base_ = 0;
    uint32_t written_ = 0;
};

class WorkerDmTensorPrefetcherFixture : public TTNNFixtureWithDevice {
protected:
    void SetUp() override {
        if (!check_dispatch_mode()) {
            GTEST_SKIP() << "The worker DMs take their pipes from the dispatch engine, which runs with fast dispatch";
        }
        if (!tt::llrt::tensor_prefetcher_worker_dm_enabled()) {
            GTEST_SKIP() << "Requires TT_METAL_TENSOR_PREFETCHER_WORKER_DM=1";
        }
        TTNNFixtureWithDevice::SetUp();
        if (device_->arch() != tt::ARCH::QUASAR || !metal_exp::IsTensorPrefetcherSupported(*device_)) {
            GTEST_SKIP() << "Needs fast dispatch on a Quasar dispatch engine serving one command queue";
        }
    }
};

// A receiver-contiguous weight -- one (K, N / receivers) slab per receiver, round-robin over the DRAM banks --
// and the PrefetcherPipes that deliver it, one per bank, `ring_entries` blocks deep per receiver.
struct ReceiverContiguousCase {
    ReceiverContiguousCase(
        tt::tt_metal::distributed::MeshDevice* device, uint32_t receivers_per_bank, uint32_t ring_entries) {
        const uint32_t num_banks = device->dram_grid_size().x;
        const uint32_t num_receivers = receivers_per_bank * num_banks;
        const CoreCoord grid = device->compute_with_storage_grid_size();
        TT_FATAL(grid.x * grid.y >= num_receivers, "The test needs {} worker receivers", num_receivers);
        std::vector<CoreCoord> receivers;
        for (uint32_t i = 0; i < num_receivers; ++i) {
            receivers.emplace_back(i % grid.x, i / grid.x);
        }
        CoreRangeSet receiver_domain;
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            CoreRangeSet bank_receivers;
            for (uint32_t r = bank; r < num_receivers; r += num_banks) {
                bank_receivers = bank_receivers.merge(CoreRangeSet(CoreRange(receivers[r])));
            }
            bank_to_receivers.emplace_back(bank, bank_receivers);
            receiver_domain = receiver_domain.merge(bank_receivers);
        }

        block_count = num_receivers;
        const uint32_t k = block_count * kKBlockTiles * TILE_HEIGHT;
        const uint32_t n = num_receivers * kTilesPerReceiver * TILE_WIDTH;
        space = std::make_unique<metal_exp::PrefetcherPipeSpace>(metal_exp::CreatePrefetcherPipeSpace(
            device->mesh_command_queue(0),
            {.num_dram_senders = num_banks,
             .receiver_domain = receiver_domain,
             .ring_size = ring_entries * kBlockBytes,
             .max_receivers_per_pipe = num_receivers}));
        for (auto& pipe : metal_exp::CreatePrefetcherPipesForTensorPrefetcher(*space, bank_to_receivers)) {
            pipes.push_back(std::make_shared<metal_exp::PrefetcherPipe>(std::move(pipe)));
        }

        std::mt19937 rng(0xC0FFEE + num_receivers);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<::bfloat16> values(static_cast<size_t>(k) * n);
        for (auto& value : values) {
            value = ::bfloat16(dist(rng));
        }
        const MemoryConfig weight_memory_config(
            BufferType::DRAM,
            NdShardSpec{
                ttnn::Shape({k, n / num_receivers}),
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_banks - 1, 0))),
                ShardOrientation::ROW_MAJOR,
                ShardDistributionStrategy::ROUND_ROBIN_1D});
        const TensorSpec weight_spec(
            ttnn::Shape({1, 1, k, n}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), weight_memory_config));
        weight = Tensor::from_vector(std::move(values), weight_spec).to_device(device);
        tt::tt_metal::distributed::Finish(device->mesh_command_queue(0));
    }

    // Sends every receiver tile's DM the PREFETCH command for its slab, `num_layers` times over.
    void send_prefetch_commands(tt::tt_metal::distributed::MeshDevice& device, uint32_t num_layers) {
        const uint32_t tile_stride =
            static_cast<uint32_t>(weight.mesh_buffer().get_reference_buffer()->aligned_page_size());
        ASSERT_EQ(tile_stride, kBfloat16TileBytes) << "The test reads blocks of unpadded DRAM tiles";
        const uint32_t block_stride = kKBlockTiles * kTilesPerReceiver * tile_stride;
        const uint32_t slab_bytes = block_count * block_stride;
        const auto weight_address = static_cast<uint32_t>(weight.mesh_buffer().address());
        for (const auto& pipe : pipes) {
            const auto sender_page = static_cast<uint32_t>(metal_exp::receiver_tile_sender_page(*pipe));
            for (const auto& shard : metal_exp::GetTensorPrefetcherReceiverShards({std::cref(*pipe)})) {
                auto& ring = rings.try_emplace(shard.receiver, device, shard.receiver).first->second;
                for (uint32_t layer = 0; layer < num_layers; ++layer) {
                    tpw::Command command;
                    command.opcode = tpw::kOpPrefetch;
                    command.bank_id = shard.bank;
                    command.bank_offset = weight_address + shard.bank_local_shard * slab_bytes;
                    command.bytes = kBlockBytes;
                    command.sender_page = sender_page;
                    command.num_blocks = block_count;
                    command.block_stride = block_stride;
                    ring.send(command);
                }
            }
        }
    }

    uint32_t block_count = 0;
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    // Must outlive the pipes carved from it.
    std::unique_ptr<metal_exp::PrefetcherPipeSpace> space;
    std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>> pipes;
    std::unordered_map<CoreCoord, WorkerRing> rings;
    Tensor weight;
};

// Queues one request for the weight `num_layers` times over, on the device's command queue.
void queue_layers(
    tt::tt_metal::distributed::MeshDevice* device, const ReceiverContiguousCase& prefetch, uint32_t num_layers) {
    std::vector<std::reference_wrapper<const metal_exp::PrefetcherPipe>> pipes;
    for (const auto& pipe : prefetch.pipes) {
        pipes.emplace_back(*pipe);
    }
    const std::vector<metal_exp::TensorPrefetcherInput> inputs(
        num_layers, metal_exp::TensorPrefetcherInput{prefetch.weight.mesh_tensor(), prefetch.block_count});
    metal_exp::QueueTensorPrefetcherRequest(*device, pipes, std::nullopt, inputs, &device->mesh_command_queue(0));
}

void validate_layers(
    tt::tt_metal::distributed::MeshDevice* device, const ReceiverContiguousCase& prefetch, uint32_t num_layers) {
    ttnn::operations::experimental::test::test_tensor_prefetcher_pipe_validator(
        device, prefetch.weight, num_layers, /*print_stride=*/0, prefetch.pipes, prefetch.bank_to_receivers);
}

void deliver_and_validate(
    tt::tt_metal::distributed::MeshDevice* device, ReceiverContiguousCase& prefetch, uint32_t num_layers) {
    prefetch.send_prefetch_commands(*device, num_layers);
    validate_layers(device, prefetch, num_layers);
    for (const auto& [core, ring] : prefetch.rings) {
        EXPECT_TRUE(ring.wait_for_all_done()) << "The worker DM on " << core.str() << " did not finish its commands";
    }
}

// Every block of one tensor arrives, through two-entry rings.
TEST_F(WorkerDmTensorPrefetcherFixture, TensixWorkerDmDeliversReceiverContiguousWeight) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/2);
    deliver_and_validate(device_, prefetch, /*num_layers=*/1);
}

// One-entry rings, several layers and two rounds: every block after the first waits on the receiver's ack, and the
// cursors wrap and persist across commands and validator programs.
TEST_F(WorkerDmTensorPrefetcherFixture, TensixWorkerDmTradesCreditsAcrossLayers) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/1);
    for (uint32_t round = 0; round < 2; ++round) {
        deliver_and_validate(device_, prefetch, /*num_layers=*/3);
    }
}

// Requests queued through the Tensor prefetcher: the dispatch engine's coordinator sends every receiver tile's DM its
// share. One-entry rings and several layers, so the coordinator waits on full command rings as the DMs wait on acks.
TEST_F(WorkerDmTensorPrefetcherFixture, TensixWorkerDmServesQueuedRequests) {
    ReceiverContiguousCase prefetch(device_, /*receivers_per_bank=*/2, /*ring_entries=*/1);
    for (uint32_t run = 0; run < 2; ++run) {
        metal_exp::StartTensorPrefetcher(*device_, {});
        queue_layers(device_, prefetch, /*num_layers=*/3);
        validate_layers(device_, prefetch, /*num_layers=*/3);
        metal_exp::StopTensorPrefetcher(*device_);
    }
}

}  // namespace
}  // namespace ttnn::test::tensor_prefetcher_worker_dm
