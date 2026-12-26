// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include "llrt/hal/tt-2xx/quasar/qa_emulator_models.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <array>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

// The 1x3, 2x3 and 2x3_DISPATCH emulator models back 64 MiB of DRAM per channel although their soc
// descriptor declares 1 GiB. With TT_METAL_SIMULATOR_DRAM_UNCAPPED=1 the clamp is off, the channel
// reports the descriptor's size, a buffer larger than the backing allocates, and a page above the
// backing round-trips through the command queue. New builds back the full 2 GiB their descriptor
// declares.
TEST_F(QuasarMeshDeviceSingleCardFixture, DramStaysInsideTheEmulatorBacking) {
    if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
        GTEST_SKIP() << "This test can only be run using a simulator. Set TT_METAL_SIMULATOR environment variable.";
    }
    const quasar_emu::ModelInfo* model =
        quasar_emu::find_model(MetalContext::instance().rtoptions().get_simulator_name());
    if (model == nullptr) {
        GTEST_SKIP() << "Not one of the emulator models with a known DRAM backing (1x3, 2x3, 2x3_DISPATCH).";
    }

    auto mesh_device = devices_[0];
    const DeviceAddr backing = model->dram_size_per_channel;
    constexpr uint32_t page_size = 4096;

    // Write the buffer through the command queue, read it back, and return what was written.
    auto round_trip = [&](std::shared_ptr<distributed::MeshBuffer>& buf) {
        std::vector<uint32_t> src(buf->size() / sizeof(uint32_t));
        std::iota(src.begin(), src.end(), 0x1000u);
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
        distributed::EnqueueWriteMeshBuffer(cq, buf, src);
        std::vector<uint32_t> dst;
        distributed::EnqueueReadMeshBuffer(cq, dst, buf, /*blocking=*/true);
        EXPECT_EQ(dst, src);
        return src;
    };
    // One page at the top of the DRAM bank.
    distributed::DeviceLocalBufferConfig top_page_cfg{
        .page_size = page_size,
        .buffer_type = BufferType::DRAM,
        .bottom_up = false,
    };
    distributed::ReplicatedBufferConfig page_global{.size = page_size};
    // One page larger than the backing.
    const DeviceAddr too_big = backing + page_size;
    distributed::DeviceLocalBufferConfig too_big_cfg{.page_size = too_big, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig too_big_global{.size = too_big};

    const uint64_t declared =
        MetalContext::instance().get_cluster().get_soc_desc(mesh_device->build_id()).get_dram_bank_size();
    if (quasar_emu::backs_declared_dram(declared)) {
        EXPECT_EQ(mesh_device->dram_size_per_channel(), declared);
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
        const uint32_t num_banks = mesh_device->allocator()->get_num_banks(BufferType::DRAM);
        // One page in every bank at each offset into a region allocated to hold them. On a model that
        // backs 1 GiB or less, the page at 1 GiB lands on the page at 0 and overwrites it.
        const std::array<DeviceAddr, 3> offsets = {0, backing, DeviceAddr{1} << 30};
        const DeviceAddr span = offsets.back() + page_size;
        distributed::DeviceLocalBufferConfig span_cfg{.page_size = span, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig span_global{.size = span * num_banks};
        auto region = distributed::MeshBuffer::create(span_global, span_cfg, mesh_device.get());
        distributed::DeviceLocalBufferConfig probe_cfg{.page_size = page_size, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig probe_global{.size = DeviceAddr{page_size} * num_banks};
        std::vector<std::shared_ptr<distributed::MeshBuffer>> probes;
        std::vector<std::vector<uint32_t>> patterns;
        for (size_t i = 0; i < offsets.size(); ++i) {
            probes.push_back(distributed::MeshBuffer::create(
                probe_global, probe_cfg, mesh_device.get(), region->address() + offsets[i]));
            patterns.emplace_back(probe_global.size / sizeof(uint32_t));
            std::iota(patterns[i].begin(), patterns[i].end(), static_cast<uint32_t>(i + 1) << 24);
            distributed::EnqueueWriteMeshBuffer(cq, probes[i], patterns[i]);
        }
        for (size_t i = 0; i < offsets.size(); ++i) {
            std::vector<uint32_t> dst;
            distributed::EnqueueReadMeshBuffer(cq, dst, probes[i], /*blocking=*/true);
            EXPECT_EQ(dst, patterns[i]) << "the pages at offset " << offsets[i] << " were overwritten";
        }
        // One page at the top of every DRAM bank.
        auto top = distributed::MeshBuffer::create(probe_global, top_page_cfg, mesh_device.get());
        EXPECT_GT(top->address(), offsets.back());
        const std::vector<uint32_t> top_data = round_trip(top);

        // A kernel reads the page at 1 GiB and the top page of every bank into L1 through the NoC. With ATT on, the
        // reads go through the map's DRAM window.
        const NodeCoord node{0, 0};
        const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
            HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
        const KernelSpecName reader{"dram_to_l1"};
        const ProgramSpec spec{
            .name = "dram_backing_probe",
            .kernels = {KernelSpec{
                .unique_id = reader,
                .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_to_l1.cpp",
                .num_threads = 1,
                .semaphore_bindings = {{.semaphore_spec_name = SemaphoreSpecName{"sem"}, .accessor_name = "sem"}},
                .runtime_arg_schema =
                    {.runtime_arg_names = {"dram_addr", "l1_addr", "dram_buffer_size", "dram_bank_id", "signal_value"}},
                .hw_config = DataMovementHardwareConfig{},
            }},
            .semaphores = {SemaphoreSpec{.unique_id = SemaphoreSpecName{"sem"}, .target_nodes = node}},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {reader}, .target_nodes = node}},
        };
        auto kernel_read = [&](uint32_t bank, DeviceAddr address) {
            std::vector<uint32_t> poison(page_size / sizeof(uint32_t), 0xDEADBEEF);
            slow_dispatch::WriteToL1(*mesh_device, node, l1_address, poison);
            Program program(*mesh_device, spec);
            ProgramRunArgs run_args;
            run_args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
                .kernel = reader,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"dram_addr", static_cast<uint32_t>(address)},
                     {"l1_addr", l1_address},
                     {"dram_buffer_size", page_size},
                     {"dram_bank_id", bank},
                     {"signal_value", 0u}})});
            program.set_program_run_args(run_args);
            LaunchProgram(*mesh_device, std::move(program));
            std::vector<uint32_t> read;
            slow_dispatch::ReadFromL1(*mesh_device, node, l1_address, page_size, read);
            return read;
        };
        constexpr uint32_t page_words = page_size / sizeof(uint32_t);
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            auto page_of = [&](const std::vector<uint32_t>& data) {
                return std::vector<uint32_t>(data.begin() + bank * page_words, data.begin() + (bank + 1) * page_words);
            };
            EXPECT_EQ(kernel_read(bank, probes.back()->address()), page_of(patterns.back()))
                << "bank " << bank << ", page at 1 GiB";
            EXPECT_EQ(kernel_read(bank, top->address()), page_of(top_data)) << "bank " << bank << ", top page";
        }
        return;
    }

    if (MetalContext::instance().rtoptions().get_simulator_dram_uncapped()) {
        EXPECT_GT(mesh_device->dram_size_per_channel(), backing);
        // An ATT map whose DRAM window is smaller than the descriptor (horizon_2x3) still caps the bank.
        if (mesh_device->allocator()->get_bank_size(BufferType::DRAM) <= backing) {
            return;
        }
        auto big = distributed::MeshBuffer::create(too_big_global, too_big_cfg, mesh_device.get());
        EXPECT_GT(big->address() + too_big, backing);
        // The top page lies above the backing. Its write wraps onto the low DRAM and the read follows it there.
        auto top = distributed::MeshBuffer::create(page_global, top_page_cfg, mesh_device.get());
        EXPECT_GE(top->address(), backing);
        round_trip(top);
        return;
    }

    EXPECT_EQ(mesh_device->dram_size_per_channel(), backing);
    auto top = distributed::MeshBuffer::create(page_global, top_page_cfg, mesh_device.get());
    EXPECT_LE(top->address() + page_size, backing);
    round_trip(top);
    // Above the backing storage: one page larger than the backing cannot fit in any DRAM bank.
    EXPECT_THROW(distributed::MeshBuffer::create(too_big_global, too_big_cfg, mesh_device.get()), std::runtime_error);
}
