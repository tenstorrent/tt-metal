// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

// Chains `word` DRAM -> L1 -> DRAM through six DM kernels on DRAM bank `bank_id` (`channel` on the host side) and
// returns the word that comes back.
static uint32_t RunDmLoopback(distributed::MeshDevice& device, uint32_t bank_id, uint32_t channel, uint32_t word) {
    const NodeCoord node{0, 0};

    uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    uint32_t dram_address = MetalContext::instance().hal().get_dev_addr(HalDramMemAddrType::UNRESERVED);
    std::vector<uint32_t> value = {word};

    // Metal 2.0 reserves DM0/DM1; max 6 user DM threads per node.
    // Reduced from 4+4=8 to 3+3=6 loopback stages to fit within the limit.
    constexpr uint32_t num_loopback_stages = 3;

    // Zero every stage's L1 word and later DRAM word, so a run that does nothing cannot pass on an earlier run's data.
    std::vector<uint32_t> zero = {0};
    for (uint32_t i = 0; i < num_loopback_stages; i++) {
        slow_dispatch::WriteToDRAMChannel(device, channel, dram_address + ((i + 1) * 1024), zero);
        slow_dispatch::WriteToL1(device, node, l1_address + (i * sizeof(uint32_t)), zero);
    }
    slow_dispatch::WriteToDRAMChannel(device, channel, dram_address, value);
    MetalContext::instance().get_cluster().dram_barrier(device.get_device_ids()[0]);

    const KernelSpecName DRAM_TO_L1_0{"dram_to_l1_0"};
    const KernelSpecName DRAM_TO_L1_1{"dram_to_l1_1"};
    const KernelSpecName DRAM_TO_L1_2{"dram_to_l1_2"};
    const KernelSpecName L1_TO_DRAM_0{"l1_to_dram_0"};
    const KernelSpecName L1_TO_DRAM_1{"l1_to_dram_1"};
    const KernelSpecName L1_TO_DRAM_2{"l1_to_dram_2"};

    auto make_dram_to_l1_spec = [](const KernelSpecName& id) {
        return KernelSpec{
            .unique_id = id,
            .source =

                OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_to_l1.cpp",
            .num_threads = 1,
            .semaphore_bindings = {{.semaphore_spec_name = SemaphoreSpecName{"sem"}, .accessor_name = "sem"}},
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"dram_addr", "l1_addr", "dram_buffer_size", "dram_bank_id", "signal_value"},
                },
            .hw_config = DataMovementHardwareConfig{},
        };
    };

    auto make_l1_to_dram_spec = [](const KernelSpecName& id) {
        return KernelSpec{
            .unique_id = id,
            .source =

                OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/dataflow/l1_to_dram.cpp",
            .num_threads = 1,
            .semaphore_bindings = {{.semaphore_spec_name = SemaphoreSpecName{"sem"}, .accessor_name = "sem"}},
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"dram_addr", "l1_addr", "dram_buffer_size", "dram_bank_id", "signal_value"},
                },
            .hw_config = DataMovementHardwareConfig{},
        };
    };

    SemaphoreSpec sem{
        .unique_id = SemaphoreSpecName{"sem"},
        .target_nodes = node,
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {DRAM_TO_L1_0, DRAM_TO_L1_1, DRAM_TO_L1_2, L1_TO_DRAM_0, L1_TO_DRAM_1, L1_TO_DRAM_2},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "dm_loopback",
        .kernels =
            {make_dram_to_l1_spec(DRAM_TO_L1_0),
             make_dram_to_l1_spec(DRAM_TO_L1_1),
             make_dram_to_l1_spec(DRAM_TO_L1_2),
             make_l1_to_dram_spec(L1_TO_DRAM_0),
             make_l1_to_dram_spec(L1_TO_DRAM_1),
             make_l1_to_dram_spec(L1_TO_DRAM_2)},
        .semaphores = {sem},
        .work_units = {main_wu},
    };
    Program program(device, spec);

    const KernelSpecName dram_to_l1_names[] = {DRAM_TO_L1_0, DRAM_TO_L1_1, DRAM_TO_L1_2};
    const KernelSpecName l1_to_dram_names[] = {L1_TO_DRAM_0, L1_TO_DRAM_1, L1_TO_DRAM_2};

    ProgramRunArgs params;
    uint32_t signal_value = 0;
    for (uint32_t i = 0; i < num_loopback_stages; i++) {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = dram_to_l1_names[i],
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dram_addr", dram_address},
                 {"l1_addr", l1_address},
                 {"dram_buffer_size", 4u},
                 {"dram_bank_id", bank_id},
                 {"signal_value", signal_value}})});
        dram_address += 1024;
        signal_value++;

        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = l1_to_dram_names[i],
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dram_addr", dram_address},
                 {"l1_addr", l1_address},
                 {"dram_buffer_size", 4u},
                 {"dram_bank_id", bank_id},
                 {"signal_value", signal_value}})});
        l1_address += sizeof(uint32_t);
        signal_value++;
    }
    program.set_program_run_args(params);

    LaunchProgram(device, std::move(program));

    std::vector<uint32_t> outputs{0};
    slow_dispatch::ReadFromDRAMChannel(device, channel, dram_address, sizeof(uint32_t), outputs);
    return outputs[0];
}

TEST_F(QuasarMeshDeviceSingleCardFixture, DmLoopback) {
    char* env_var = std::getenv("TT_METAL_DPRINT_CORES");
    if (env_var == nullptr) {
        std::cerr << "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of "
                     "the Data Movement kernels."
                  << std::endl;
        std::cerr << "WARNING: For example, export TT_METAL_DPRINT_CORES=0,0" << std::endl;
    }

    const uint32_t value = 0x12345678;
    const uint32_t output = RunDmLoopback(this->device(), 0, 0, value);

    ASSERT_EQ(output, value) << "Got the value " << std::hex << output << " instead of " << value;
}

// DmLoopback on each DRAM bank in turn; DmLoopback itself uses bank 0 only.
TEST_F(QuasarMeshDeviceSingleCardFixture, DmLoopbackEveryDramBank) {
    const uint32_t num_banks = this->device().allocator()->get_num_banks(BufferType::DRAM);
    for (uint32_t bank_id = 0; bank_id < num_banks; bank_id++) {
        const uint32_t channel = this->device().allocator_impl()->get_dram_channel_from_bank_id(bank_id);
        const uint32_t value = 0xD0A00000u | bank_id;
        const uint32_t output = RunDmLoopback(this->device(), bank_id, channel, value);
        EXPECT_EQ(output, value) << "bank " << bank_id << " (channel " << channel << ") got 0x" << std::hex << output
                                 << " expected 0x" << value << std::dec;
    }
}
