// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensor prefetcher DM that Quasar worker firmware keeps when TT_METAL_TENSOR_PREFETCHER_WORKER_DM=1
// (hostdev/tensor_prefetcher_worker.h): it serves its tile's command ring from boot, alongside user programs that
// never get that DM.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>

#include "device_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "hostdev/tensor_prefetcher_worker.h"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/host_api/temp_quasar_api.hpp"
#include "llrt/hal.hpp"
#include "llrt/tensor_prefetcher_worker_dm.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

namespace {

namespace tpw = tensor_prefetcher_worker;

// A simulator runs the DM's poll loop orders of magnitude slower than silicon.
constexpr auto kServeTimeout = std::chrono::seconds(120);
// A simulator serves every host access in turn: pause between polls so the device gets to run.
constexpr auto kPollInterval = std::chrono::milliseconds(10);

// The command ring of the worker DM on one core of `mesh_device`'s one device.
class WorkerRing {
public:
    WorkerRing(distributed::MeshDevice& mesh_device, const CoreCoord& core) :
        mesh_device_(mesh_device),
        core_(core),
        base_(mesh_device.impl().metal_context().hal().get_dev_addr(
            HalProgrammableCoreType::TENSIX, HalL1MemAddrType::TENSOR_PREFETCHER_WORKER)) {}

    uint32_t read(uint32_t offset) const {
        std::vector<uint32_t> words;
        slow_dispatch::ReadFromL1(mesh_device_, core_, base_ + offset, sizeof(uint32_t), words, CoreType::WORKER);
        return words.at(0);
    }

    void write(uint32_t offset, std::vector<uint32_t> words) const {
        slow_dispatch::WriteToL1(mesh_device_, core_, base_ + offset, words, CoreType::WORKER);
        mesh_device_.impl().metal_env().get_cluster().l1_barrier(mesh_device_.get_device_ids()[0]);
    }

    // Writes `command` into the next slot once the DM has freed it, then publishes it.
    void send(const tpw::Command& command) {
        if (written_ >= tpw::kCmdSlots) {
            ASSERT_TRUE(wait_for_done(written_ - tpw::kCmdSlots + 1)) << "The worker DM stopped freeing ring slots";
        }
        std::vector<uint32_t> words(sizeof(command) / sizeof(uint32_t));
        std::memcpy(words.data(), &command, sizeof(command));
        write(tpw::cmd_slot_offset(written_), words);
        ++written_;
        write(tpw::kCmdWrOffset, {written_});
    }

    // Whether the DM finishes command `count` - 1 within kServeTimeout.
    bool wait_for_done(uint32_t count) const {
        const auto deadline = std::chrono::steady_clock::now() + kServeTimeout;
        while (static_cast<int32_t>(read(tpw::kCmdRdOffset) - count) < 0) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(kPollInterval);
        }
        return true;
    }

    // Starts counting from what the DM has finished, which the firmware set equal to the written count at boot.
    void sync() { written_ = read(tpw::kCmdWrOffset); }

    uint32_t written() const { return written_; }

private:
    distributed::MeshDevice& mesh_device_;
    CoreCoord core_;
    uint32_t base_ = 0;
    uint32_t written_ = 0;
};

class TensorPrefetcherWorkerDmFixture : public QuasarAnyDispatchMeshDeviceSingleCardFixture {
protected:
    void SetUp() override {
        if (!llrt::tensor_prefetcher_worker_dm_enabled()) {
            GTEST_SKIP() << "Requires TT_METAL_TENSOR_PREFETCHER_WORKER_DM=1";
        }
        QuasarAnyDispatchMeshDeviceSingleCardFixture::SetUp();
    }

    // The first and the last worker, so a test sees two tiles' DMs.
    std::vector<CoreCoord> cores() {
        const CoreCoord grid = this->device().compute_with_storage_grid_size();
        return {CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)};
    }

    void run_blank_program(const CoreCoord& core, uint32_t num_threads) {
        Program program;
        experimental::quasar::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            core,
            experimental::quasar::QuasarDataMovementConfig{.num_threads_per_cluster = num_threads});
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(this->device().shape()), std::move(program));
        distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);
    }
};

}  // namespace

// The DM reports itself running once the device is open, and frees ring slots as it serves them, past the ring's
// wrap.
TEST_F(TensorPrefetcherWorkerDmFixture, TensixWorkerDmServesItsRing) {
    for (const CoreCoord& core : cores()) {
        WorkerRing ring(this->device(), core);
        EXPECT_EQ(ring.read(tpw::kStateOffset), tpw::kServiceRunning) << core.str();
        ring.sync();
        const uint32_t first = ring.written();
        for (uint32_t i = 0; i < tpw::kCmdSlots + 4; ++i) {
            ring.send(tpw::Command{.opcode = tpw::kOpNop});
        }
        EXPECT_TRUE(ring.wait_for_done(ring.written()))
            << core.str() << " served " << ring.read(tpw::kCmdRdOffset) - first;
    }
}

// The DM reads DRAM into its own tile's L1.
TEST_F(TensorPrefetcherWorkerDmFixture, TensixWorkerDmReadsDramIntoLocalL1) {
    constexpr uint32_t kBytes = 16 * 1024;
    auto& mesh_device = this->device();
    // One page, so it all sits in bank 0 at the buffer's address.
    const distributed::DeviceLocalBufferConfig local_config{.page_size = kBytes, .buffer_type = BufferType::DRAM};
    const distributed::ReplicatedBufferConfig buffer_config{.size = kBytes};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, &mesh_device);
    std::vector<uint32_t> expected(kBytes / sizeof(uint32_t));
    std::iota(expected.begin(), expected.end(), 0x5EED0000u);
    distributed::EnqueueWriteMeshBuffer(mesh_device.mesh_command_queue(0), buffer, expected, /*blocking=*/true);

    const uint32_t dst = mesh_device.allocator()->get_base_allocator_addr(HalMemType::L1);
    for (const CoreCoord& core : cores()) {
        std::vector<uint32_t> poison(expected.size(), 0xDEADBEEFu);
        slow_dispatch::WriteToL1(mesh_device, core, dst, poison, CoreType::WORKER);
        WorkerRing ring(mesh_device, core);
        ring.sync();
        ring.send(tpw::Command{
            .opcode = tpw::kOpReadDram,
            .bank_id = 0,
            .bank_offset = static_cast<uint32_t>(buffer->address()),
            .bytes = kBytes,
            .dst_l1 = dst});
        ASSERT_TRUE(ring.wait_for_done(ring.written())) << core.str();
        std::vector<uint32_t> actual;
        slow_dispatch::ReadFromL1(mesh_device, core, dst, kBytes, actual, CoreType::WORKER);
        EXPECT_EQ(actual, expected) << core.str();
    }
}

// User programs get one DM fewer and run beside the DM, which keeps serving between them.
TEST_F(TensorPrefetcherWorkerDmFixture, TensixWorkerDmIsKeptFromUserPrograms) {
    const CoreCoord core = cores().front();
    EXPECT_EQ(experimental::quasar::quasar_num_user_dm_cores_per_cluster(), 5u);
    EXPECT_ANY_THROW(run_blank_program(core, 6));
    WorkerRing ring(this->device(), core);
    ring.sync();
    for (uint32_t i = 0; i < 3; ++i) {
        run_blank_program(core, 5);
        ring.send(tpw::Command{.opcode = tpw::kOpNop});
        EXPECT_TRUE(ring.wait_for_done(ring.written())) << "after program " << i;
    }
}

}  // namespace tt::tt_metal
