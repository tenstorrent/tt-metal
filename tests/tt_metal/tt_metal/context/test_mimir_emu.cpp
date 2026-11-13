// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

#include "impl/context/metal_context.hpp"
#include "impl/device/device_manager.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "impl/kernels/kernel.hpp"
#include "llrt/hal.hpp"
#include "dev_mem_map.h"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "mimir_contract.hpp"
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/core_coordinates.hpp>

namespace tt::tt_metal {
namespace {

using namespace mimir_contract;

// Same open as the Wormhole/Blackhole DRISC tests: one MeshDevice over chip 0. Host reads and writes
// use the physical device, because a MeshDevice id is a mesh id. Run with TT_METAL_SLOW_DISPATCH_MODE=1
// so the mesh command queue takes the slow-dispatch path.
std::shared_ptr<distributed::MeshDevice> open_unit_mesh() { return distributed::MeshDevice::create_unit_mesh(0); }

IDevice* physical_device(distributed::MeshDevice& mesh) { return &slow_dispatch::physical_device_from_unit_mesh(mesh); }

void LaunchProgram(distributed::MeshDevice& mesh, Program& program) {
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh.mesh_command_queue(0), workload, /*blocking=*/true);
}

// A Mimir CCE's uncached alias is the 4 MiB worker window (its SRAM is 4 MiB).
static_assert(MEM_L1_UNCACHED_BASE == 4 * 1024 * 1024);

class MimirCceSramRoundTripThroughUnitMesh : public ::testing::TestWithParam<uint32_t> {};

TEST_P(MimirCceSramRoundTripThroughUnitMesh, RoundTrip) {
    skip_unless_programmable_dram_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t mimir_cce_index = GetParam();
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    if (mimir_cce_index >= num_mimir_cces) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << ".";
    }

    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    const uint64_t address = mimir_cce_sram_noc_addr(kMimirCceSramTestOffset);
    const uint32_t written = 0xC0FFEE03 + mimir_cce_index;
    uint32_t read_back = 0;
    write_mimir_cce_sram(device, logical_dram_core, address, &written, sizeof(written));
    read_mimir_cce_sram(device, logical_dram_core, address, &read_back, sizeof(read_back));
    EXPECT_EQ(read_back, written);
}

TEST(MimirEmu, RuntimeFirmwareInitializesThroughPublicDeviceApi) {
    skip_unless_programmable_dram_package();

    std::shared_ptr<distributed::MeshDevice> mesh_device;
    ASSERT_NO_THROW(mesh_device = open_unit_mesh());
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
}

void expect_ethernet_kernel_writes_local_sram(
    distributed::MeshDevice& mesh_device, IDevice* device, CoreCoord logical_eth, uint32_t magic) {
    const auto& hal = MetalContext::instance().hal();
    // The kernel reaches this through its own uncached alias, so the host passes the core-local address.
    const uint32_t result_dev_addr =
        hal.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    const uint64_t result_noc_addr =
        hal.get_dev_noc_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);

    Program program = CreateProgram();
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/keraunos/keraunos_cce_write_one_uint32.cpp",
        logical_eth,
        EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .compile_args = {result_dev_addr, magic}});

    LaunchProgram(mesh_device, program);

    uint32_t result = 0;
    read_eth_sram(device, logical_eth, result_noc_addr, &result, sizeof(result));
    EXPECT_EQ(result, magic) << "ethernet " << logical_eth.x << "-" << logical_eth.y;
}

// Descriptor NOC0 (4, y) is HSIO y CCE 0. Metal's logical ethernet coordinate is (0, channel).
CoreCoord logical_ethernet_core(const IDevice* device, size_t noc0_x, size_t noc0_y) {
    return soc_desc_of(device).get_logical_ethernet_core_from_physical({noc0_x, noc0_y});
}

// Step 5 of grendel_keraunos.md. HSIO 0 CCE 0 is descriptor core (4, 0). The kernel writes its own SRAM.
TEST(KeraunosEmu, HartZeroRunsEthernetKernelWritesLocalSram) {
    skip_unless_ethernet_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const CoreCoord logical_eth = logical_ethernet_core(device, 4, 0);
    if (!device->ethernet_cores().contains(logical_eth)) {
        GTEST_SKIP() << "Configured descriptor does not list ethernet core (4, 0).";
    }

    expect_ethernet_kernel_writes_local_sram(*mesh_device, device, logical_eth, 0xCE0A0001);
}

// The DMRISC remapper is per CCE, so harts 1-7 store through the same local window as hart 0.
// Each hart writes its own word in one program. The host reads the eight words back in one transfer.
TEST(KeraunosEmu, AllHartsRunEthernetKernelWritesLocalSram) {
    skip_unless_ethernet_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const CoreCoord logical_eth = logical_ethernet_core(device, 4, 0);
    if (!device->ethernet_cores().contains(logical_eth)) {
        GTEST_SKIP() << "Configured descriptor does not list ethernet core (4, 0).";
    }

    const auto& hal = MetalContext::instance().hal();
    // Sixteen harts, CCE0 and CCE1 interleaved. EthernetConfig names processors 0-7: harts 0-3 of each CCE.
    ASSERT_EQ(hal.get_num_risc_processors(HalProgrammableCoreType::IDLE_ETH), 16u);
    constexpr uint32_t num_harts = 8;

    const uint32_t result_dev_base =
        hal.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    const uint64_t result_noc_base =
        hal.get_dev_noc_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);

    Program program = CreateProgram();
    std::vector<uint32_t> expected(num_harts);
    for (uint32_t hart = 0; hart < num_harts; hart++) {
        expected[hart] = 0xCE0B0000u + hart;
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/keraunos/keraunos_cce_write_one_uint32.cpp",
            logical_eth,
            EthernetConfig{
                .eth_mode = Eth::IDLE,
                .noc = NOC::NOC_0,
                .processor = static_cast<DataMovementProcessor>(hart),
                .compile_args = {result_dev_base + hart * static_cast<uint32_t>(sizeof(uint32_t)), expected[hart]}});
    }

    LaunchProgram(*mesh_device, program);

    std::vector<uint32_t> result(num_harts, 0);
    read_eth_sram(device, logical_eth, result_noc_base, result.data(), result.size() * sizeof(uint32_t));
    EXPECT_EQ(result, expected);
}

// Step 6. The same local write on every ethernet core the descriptor lists.
TEST(KeraunosEmu, EveryEthernetCoreWritesLocalSram) {
    skip_unless_ethernet_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const auto& ethernet_cores = device->ethernet_cores();
    ASSERT_FALSE(ethernet_cores.empty());
    for (const CoreCoord& logical_eth : ethernet_cores) {
        const uint32_t magic = 0xCE0A0000u | ((logical_eth.x & 0xFu) << 4) | (logical_eth.y & 0xFu);
        expect_ethernet_kernel_writes_local_sram(*mesh_device, device, logical_eth, magic);
    }
}

// Step 6. One core stores into every other core's SRAM through a host-written table.
// Each table entry is the global HSIO SRAM address, 0x1206800000 + hsio * tile_stride + eth_cce * eth_l1_size.
// The host still reads the chiplet-local window. Remap entries 6-9 deliver the global store there.
TEST(KeraunosEmu, EthernetKernelWritesOtherTileSram) {
    skip_unless_ethernet_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const auto& arch = soc_desc_of(device).get_arch_descriptor();
    const auto& chiplet = arch.get_keraunos();
    if (chiplet.cores.size() < 2 || !chiplet.local_window.has_value() || !chiplet.tile_stride.has_value()) {
        GTEST_SKIP() << "Configured descriptor does not list two ethernet cores with a chiplet-local SRAM window.";
    }

    const auto& hal = MetalContext::instance().hal();
    const uint32_t sram_offset = hal.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    const uint64_t sram_noc_addr =
        hal.get_dev_noc_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    const uint64_t region_size = arch.get_eth_l1_size();
    // 0x1204000000 is HSIO 0's global window; CCE SRAM begins 0x02800000 above that.
    constexpr uint64_t kHsioGlobalSramBase = 0x1206800000ULL;
    constexpr uint32_t source_index = 0;
    constexpr uint32_t magic = 0xCE0C0000;

    const auto& source = chiplet.cores[source_index];
    const CoreCoord logical_src = logical_ethernet_core(device, source.coord.x, source.coord.y);
    ASSERT_TRUE(device->ethernet_cores().contains(logical_src));

    std::vector<uint32_t> args{source_index, static_cast<uint32_t>(chiplet.cores.size()), sram_offset, magic};
    for (const auto& core : chiplet.cores) {
        const uint64_t base = kHsioGlobalSramBase + static_cast<uint64_t>(core.hsio) * *chiplet.tile_stride +
                              static_cast<uint64_t>(core.eth_cce) * region_size;
        args.push_back(static_cast<uint32_t>(base));
        args.push_back(static_cast<uint32_t>(base >> 32));
    }

    const uint32_t zero = 0;
    for (uint32_t core_index = 0; core_index < chiplet.cores.size(); ++core_index) {
        if (core_index == source_index) {
            continue;
        }
        const auto& core = chiplet.cores[core_index];
        const CoreCoord logical_dest = logical_ethernet_core(device, core.coord.x, core.coord.y);
        write_eth_sram(device, logical_dest, sram_noc_addr, &zero, sizeof(zero));
    }

    Program program = CreateProgram();
    const KernelHandle kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/eth_write_tile_sram.cpp",
        logical_src,
        EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0});
    SetRuntimeArgs(program, kernel, logical_src, args);
    LaunchProgram(*mesh_device, program);

    for (uint32_t core_index = 0; core_index < chiplet.cores.size(); ++core_index) {
        if (core_index == source_index) {
            continue;
        }
        const auto& core = chiplet.cores[core_index];
        const CoreCoord logical_dest = logical_ethernet_core(device, core.coord.x, core.coord.y);
        uint32_t result = 0;
        read_eth_sram(device, logical_dest, sram_noc_addr, &result, sizeof(result));
        EXPECT_EQ(result, magic | core_index) << "ethernet " << core.coord.x << "-" << core.coord.y;
    }
}

class HartZeroRunsDramKernel : public ::testing::TestWithParam<uint32_t> {};

TEST_P(HartZeroRunsDramKernel, WritesMagic) {
    skip_unless_programmable_dram_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t mimir_cce_index = GetParam();
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    if (mimir_cce_index >= num_mimir_cces) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << ".";
    }

    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    const uint32_t magic = 0xC0FFEE04 + mimir_cce_index;
    const auto& hal = MetalContext::instance().hal();
    const uint32_t result_dev_addr =
        MEM_L1_UNCACHED_BASE + hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint64_t result_noc_addr = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    Program program = CreateProgram();
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/dram_write_one_uint32.cpp",
        logical_dram_core,
        DramConfig{.noc = NOC::NOC_0, .compile_args = {result_dev_addr, magic}});

    LaunchProgram(*mesh_device, program);

    uint32_t result = 0;
    read_mimir_cce_sram(device, logical_dram_core, result_noc_addr, &result, sizeof(result));
    EXPECT_EQ(result, magic);
}

class AllHartsRunDramKernel : public ::testing::TestWithParam<uint32_t> {};

TEST_P(AllHartsRunDramKernel, WritesMagic) {
    skip_unless_programmable_dram_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t mimir_cce_index = GetParam();
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    if (mimir_cce_index >= num_mimir_cces) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << ".";
    }

    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    const auto& hal = MetalContext::instance().hal();
    const uint32_t num_harts = hal.get_num_risc_processors(HalProgrammableCoreType::DRAM);
    ASSERT_EQ(num_harts, 8u);

    const uint32_t result_dev_base =
        MEM_L1_UNCACHED_BASE + hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint64_t result_noc_base = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    Program program = CreateProgram();
    std::vector<uint32_t> expected(num_harts);
    for (uint32_t hart = 0; hart < num_harts; hart++) {
        expected[hart] = 0xC0FFEE10 + (mimir_cce_index << 8) + hart;
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/dram_write_one_uint32.cpp",
            logical_dram_core,
            DramConfig{
                .processor = static_cast<DataMovementProcessor>(hart),
                .noc = NOC::NOC_0,
                .compile_args = {result_dev_base + hart * static_cast<uint32_t>(sizeof(uint32_t)), expected[hart]}});
    }

    LaunchProgram(*mesh_device, program);

    std::vector<uint32_t> result(num_harts, 0);
    read_mimir_cce_sram(device, logical_dram_core, result_noc_base, result.data(), result.size() * sizeof(uint32_t));
    EXPECT_EQ(result, expected);
}

class CopiesGddrWithCompileTimeArgs : public ::testing::TestWithParam<MimirCcePartition> {};

TEST_P(CopiesGddrWithCompileTimeArgs, RoundTrip) {
    skip_unless_programmable_dram_package();
    const MimirCcePartition param = GetParam();
    const uint32_t mimir_cce_index = param.mimir_cce_index;
    const bool cross = is_cross_mimir_case();
    if (!mimir_cce_partition_case_applies(param, cross)) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << " partition " << param.partition
                     << (cross ? " as a remote partition." : " as a local partition.");
    }
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    const GddrSweep sweep = gddr_sweep_from_soc(device);
    ASSERT_NE(sweep.num_slots, 0u) << "dram_view_size must hold at least one GDDR slot";
    const std::vector<GddrTarget> targets = {gddr_target_for_view(soc_desc, param.partition, sweep)};
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t transfer_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t src_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t dst_dram_offset = src_dram_offset + transfer_size;
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint64_t staging_noc_addr = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    std::vector<uint32_t> cleared(transfer_size / sizeof(uint32_t), 0);

    for (const GddrTarget& target : targets) {
        std::vector<std::vector<uint32_t>> inputs(
            target.num_slots, std::vector<uint32_t>(transfer_size / sizeof(uint32_t)));
        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            for (std::size_t i = 0; i < inputs[slot].size(); ++i) {
                inputs[slot][i] = 0xC0FF0000u | (mimir_cce_index << 12) | (target.mimir_index << 8) | (target.location << 4) |
                                  static_cast<uint32_t>(i);
            }
            const uint64_t slot_offset = host_slot_offset(target, slot);
            write_gddr_view(*mesh_device, device, target.host_view, src_dram_offset + slot_offset, inputs[slot]);
            write_gddr_view(*mesh_device, device, target.host_view, dst_dram_offset + slot_offset, cleared);
        }

        Program program = CreateProgram();
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/dram_gddr_round_trip.cpp",
            logical_dram_core,
            DramConfig{
                .noc = NOC::NOC_0,
                .compile_args = {
                    src_dram_offset,
                    dst_dram_offset,
                    target.mimir_index,
                    staging_dev_addr,
                    static_cast<uint32_t>(cleared.size()),
                    target.num_slots,
                    target.slot_stride,
                    target.slot_base}});

        LaunchProgram(*mesh_device, program);

        std::vector<uint32_t> staged(cleared.size(), 0);
        read_mimir_cce_sram(device, logical_dram_core, staging_noc_addr, staged.data(), transfer_size);
        EXPECT_EQ(staged, inputs.back()) << "mimir " << target.mimir_index << " location " << target.location;

        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            std::vector<uint32_t> output;
            read_gddr_view(
                *mesh_device,
                device,
                target.host_view,
                dst_dram_offset + host_slot_offset(target, slot),
                transfer_size,
                output);
            EXPECT_EQ(output, inputs[slot])
                << "mimir " << target.mimir_index << " location " << target.location << " slot " << slot;
        }
    }
}

class CopiesGddrWithRuntimeArgs : public ::testing::TestWithParam<MimirCcePartition> {};

TEST_P(CopiesGddrWithRuntimeArgs, RoundTrip) {
    skip_unless_programmable_dram_package();
    const MimirCcePartition param = GetParam();
    const uint32_t mimir_cce_index = param.mimir_cce_index;
    const bool cross = is_cross_mimir_case();
    if (!mimir_cce_partition_case_applies(param, cross)) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << " partition " << param.partition
                     << (cross ? " as a remote partition." : " as a local partition.");
    }
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    const GddrSweep sweep = gddr_sweep_from_soc(device);
    ASSERT_NE(sweep.num_slots, 0u) << "dram_view_size must hold at least one GDDR slot";
    const std::vector<GddrTarget> targets = {gddr_target_for_view(soc_desc, param.partition, sweep)};
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t transfer_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t src_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t dst_dram_offset = src_dram_offset + transfer_size;
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    std::vector<uint32_t> cleared(transfer_size / sizeof(uint32_t), 0);

    for (const GddrTarget& target : targets) {
        std::vector<std::vector<uint32_t>> inputs(
            target.num_slots, std::vector<uint32_t>(transfer_size / sizeof(uint32_t)));
        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            for (std::size_t i = 0; i < inputs[slot].size(); ++i) {
                inputs[slot][i] = 0xD15C0000u | (mimir_cce_index << 12) | (target.mimir_index << 8) | (target.location << 4) |
                                  static_cast<uint32_t>(i);
            }
            const uint64_t slot_offset = host_slot_offset(target, slot);
            write_gddr_view(*mesh_device, device, target.host_view, src_dram_offset + slot_offset, inputs[slot]);
            write_gddr_view(*mesh_device, device, target.host_view, dst_dram_offset + slot_offset, cleared);
        }

        Program program = CreateProgram();
        const KernelHandle kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_dram_buffer_round_trip.cpp",
            logical_dram_core,
            DramConfig{.noc = NOC::NOC_0});
        SetRuntimeArgs(
            program,
            kernel,
            logical_dram_core,
            {src_dram_offset,
             dst_dram_offset,
             target.mimir_index,
             staging_dev_addr,
             static_cast<uint32_t>(cleared.size()),
             target.num_slots,
             target.slot_stride,
             target.slot_base});

        LaunchProgram(*mesh_device, program);

        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            std::vector<uint32_t> output;
            read_gddr_view(
                *mesh_device,
                device,
                target.host_view,
                dst_dram_offset + host_slot_offset(target, slot),
                transfer_size,
                output);
            EXPECT_EQ(output, inputs[slot])
                << "mimir " << target.mimir_index << " location " << target.location << " slot " << slot;
        }
    }
}

class AllocatedDramBufferHostLoopback : public ::testing::TestWithParam<uint32_t> {};

TEST_P(AllocatedDramBufferHostLoopback, RoundTrip) {
    skip_unless_programmable_dram_package();
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t dram_partition = GetParam();
    if (dram_partition >= device->num_dram_channels()) {
        GTEST_SKIP() << "Configured descriptor does not expose partition " << dram_partition << ".";
    }
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t page_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t buffer_size = page_size * device->num_dram_channels();
    auto buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buffer_size},
        {.page_size = page_size, .buffer_type = BufferType::DRAM},
        mesh_device.get());
    ASSERT_NE(buffer, nullptr);
    for (uint32_t partition = 0; partition < device->num_dram_channels(); ++partition) {
        gddr_backing.tracker.note(partition, buffer->address(), page_size);
    }

    const std::size_t words_per_page = page_size / sizeof(uint32_t);
    std::vector<uint32_t> input(buffer_size / sizeof(uint32_t));
    for (uint32_t partition = 0; partition < device->num_dram_channels(); ++partition) {
        for (std::size_t i = 0; i < words_per_page; ++i) {
            input[partition * words_per_page + i] = 0xA1100000u | (partition << 8) | static_cast<uint32_t>(i);
        }
    }
    slow_dispatch::WriteToBuffer(*buffer, input);

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(*buffer, output);
    EXPECT_EQ(output, input);

    const auto expected_begin = input.begin() + dram_partition * words_per_page;
    const std::vector<uint32_t> expected(expected_begin, expected_begin + words_per_page);
    std::vector<uint32_t> channel_page;
    ASSERT_TRUE(
        slow_dispatch::ReadFromDRAMChannel(*mesh_device, dram_partition, buffer->address(), page_size, channel_page));
    EXPECT_EQ(channel_page, expected);

    buffer.reset();
}

class CopiesEveryMimirBlock : public ::testing::TestWithParam<uint32_t> {};

TEST_P(CopiesEveryMimirBlock, RoundTrip) {
    skip_unless_programmable_dram_package();
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t mimir_cce_index = GetParam();
    const uint32_t num_mimirs = num_mimirs_on(device);
    if (mimir_cce_index >= num_mimir_cces_on(device) || num_mimirs == 0) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << ".";
    }
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t transfer_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t src_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t dst_dram_offset = src_dram_offset + transfer_size;
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    std::vector<std::vector<uint32_t>> inputs(num_mimirs, std::vector<uint32_t>(transfer_size / sizeof(uint32_t)));
    std::vector<uint32_t> cleared(transfer_size / sizeof(uint32_t), 0);
    for (uint32_t mimir_index = 0; mimir_index < num_mimirs; ++mimir_index) {
        for (std::size_t i = 0; i < inputs[mimir_index].size(); ++i) {
            inputs[mimir_index][i] = 0xE1E10000u | (mimir_cce_index << 12) | (mimir_index << 8) | static_cast<uint32_t>(i);
        }
        write_mimir_gddr(*mesh_device, device, mimir_index, src_dram_offset, inputs[mimir_index]);
        write_mimir_gddr(*mesh_device, device, mimir_index, dst_dram_offset, cleared);
    }

    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    Program program = CreateProgram();
    const KernelHandle kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_dram_copy_all_partitions.cpp",
        logical_dram_core,
        DramConfig{.noc = NOC::NOC_0});
    SetRuntimeArgs(
        program,
        kernel,
        logical_dram_core,
        {src_dram_offset, dst_dram_offset, num_mimirs, staging_dev_addr, static_cast<uint32_t>(cleared.size())});

    LaunchProgram(*mesh_device, program);

    for (uint32_t mimir_index = 0; mimir_index < num_mimirs; ++mimir_index) {
        std::vector<uint32_t> output;
        read_mimir_gddr(*mesh_device, device, mimir_index, dst_dram_offset, transfer_size, output);
        EXPECT_EQ(output, inputs[mimir_index]) << "mimir " << mimir_index;
    }
}

class CopiesGddrLargerThanAlignment : public ::testing::TestWithParam<MimirCcePartition> {};

TEST_P(CopiesGddrLargerThanAlignment, RoundTrip) {
    skip_unless_programmable_dram_package();
    const MimirCcePartition param = GetParam();
    const uint32_t mimir_cce_index = param.mimir_cce_index;
    const bool cross = is_cross_mimir_case();
    if (!mimir_cce_partition_case_applies(param, cross)) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << " partition " << param.partition
                     << (cross ? " as a remote partition." : " as a local partition.");
    }
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    const GddrSweep sweep = gddr_sweep_from_soc(device);
    ASSERT_NE(sweep.num_slots, 0u) << "dram_view_size must hold at least one GDDR slot";
    const std::vector<GddrTarget> targets = {gddr_target_for_view(soc_desc, param.partition, sweep)};
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t alignment = hal.get_alignment(HalMemType::DRAM);
    constexpr uint32_t kPagesPerBank = 16;
    const uint32_t transfer_size = std::min(alignment * kPagesPerBank, static_cast<uint32_t>(kEmuGddrBackingPage));
    const uint32_t src_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t dst_dram_offset = src_dram_offset + transfer_size;
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    std::vector<uint32_t> cleared(transfer_size / sizeof(uint32_t), 0);

    for (const GddrTarget& target : targets) {
        std::vector<std::vector<uint32_t>> inputs(
            target.num_slots, std::vector<uint32_t>(transfer_size / sizeof(uint32_t)));
        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            for (std::size_t i = 0; i < inputs[slot].size(); ++i) {
                inputs[slot][i] = 0x1A6E0000u | (mimir_cce_index << 12) | (target.mimir_index << 8) | (target.location << 4) |
                                  static_cast<uint32_t>(i);
            }
            const uint64_t slot_offset = host_slot_offset(target, slot);
            write_gddr_view(*mesh_device, device, target.host_view, src_dram_offset + slot_offset, inputs[slot]);
            write_gddr_view(*mesh_device, device, target.host_view, dst_dram_offset + slot_offset, cleared);
        }

        Program program = CreateProgram();
        const KernelHandle kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_dram_buffer_round_trip.cpp",
            logical_dram_core,
            DramConfig{.noc = NOC::NOC_0});
        SetRuntimeArgs(
            program,
            kernel,
            logical_dram_core,
            {src_dram_offset,
             dst_dram_offset,
             target.mimir_index,
             staging_dev_addr,
             static_cast<uint32_t>(cleared.size()),
             target.num_slots,
             target.slot_stride,
             target.slot_base});

        LaunchProgram(*mesh_device, program);

        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            std::vector<uint32_t> output;
            read_gddr_view(
                *mesh_device,
                device,
                target.host_view,
                dst_dram_offset + host_slot_offset(target, slot),
                transfer_size,
                output);
            EXPECT_EQ(output, inputs[slot])
                << "mimir " << target.mimir_index << " location " << target.location << " slot " << slot;
        }
    }
}

TEST(MimirEmu, AllCcesCopyLocalMimirBlock) {
    skip_unless_programmable_dram_package();
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    ASSERT_GE(num_mimir_cces, 1u);
    const uint32_t num_mimirs = num_mimirs_on(device);
    ASSERT_GE(num_mimirs, 1u);
    const GddrSweep sweep = gddr_sweep_from_soc(device);
    ASSERT_NE(sweep.num_slots, 0u) << "dram_view_size must hold at least one GDDR slot";
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t transfer_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t src_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    std::vector<std::vector<uint32_t>> inputs(num_mimir_cces, std::vector<uint32_t>(transfer_size / sizeof(uint32_t)));
    std::vector<uint32_t> cleared(transfer_size / sizeof(uint32_t), 0);
    Program program = CreateProgram();
    for (uint32_t mimir_cce_index = 0; mimir_cce_index < num_mimir_cces; ++mimir_cce_index) {
        const GddrTarget local = gddr_target_for_view(soc_desc, local_dram_view_for_mimir_cce(soc_desc, mimir_cce_index), sweep);
        for (std::size_t i = 0; i < inputs[mimir_cce_index].size(); ++i) {
            inputs[mimir_cce_index][i] = 0xB07C0000u | (mimir_cce_index << 8) | static_cast<uint32_t>(i);
        }
        const uint32_t mimir_cce_src = src_dram_offset + mimir_cce_index * 2 * transfer_size;
        const uint32_t mimir_cce_dst = mimir_cce_src + transfer_size;
        write_gddr_view(*mesh_device, device, local.host_view, mimir_cce_src, inputs[mimir_cce_index]);
        write_gddr_view(*mesh_device, device, local.host_view, mimir_cce_dst, cleared);

        const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
        const KernelHandle kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_dram_buffer_round_trip.cpp",
            logical_dram_core,
            DramConfig{.noc = NOC::NOC_0});
        SetRuntimeArgs(
            program,
            kernel,
            logical_dram_core,
            {mimir_cce_src,
             mimir_cce_dst,
             local.mimir_index,
             staging_dev_addr,
             static_cast<uint32_t>(cleared.size()),
             1u,
             sweep.slot_stride,
             local.slot_base});
    }

    LaunchProgram(*mesh_device, program);

    for (uint32_t mimir_cce_index = 0; mimir_cce_index < num_mimir_cces; ++mimir_cce_index) {
        std::vector<uint32_t> output;
        const uint32_t mimir_cce_dst = src_dram_offset + mimir_cce_index * 2 * transfer_size + transfer_size;
        read_gddr_view(
            *mesh_device, device, local_dram_view_for_mimir_cce(soc_desc, mimir_cce_index), mimir_cce_dst, transfer_size, output);
        EXPECT_EQ(output, inputs[mimir_cce_index]) << "cce " << mimir_cce_index;
    }
}

class WritesCrossMimirCceSram : public ::testing::TestWithParam<uint32_t> {};

TEST_P(WritesCrossMimirCceSram, WritesMagic) {
    skip_unless_programmable_dram_package();

    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t src_mimir_cce = GetParam();
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    if (src_mimir_cce >= num_mimir_cces || num_mimirs_on(device) < 2) {
        GTEST_SKIP() << "Configured descriptor does not expose a remote Mimir CCE.";
    }

    const uint32_t local_mimir = mimir_index_for_cce(src_mimir_cce);
    std::vector<uint32_t> dest_mimir_cces;
    for (uint32_t mimir_cce_index = 0; mimir_cce_index < num_mimir_cces; ++mimir_cce_index) {
        if (mimir_index_for_cce(mimir_cce_index) != local_mimir) {
            dest_mimir_cces.push_back(mimir_cce_index);
        }
    }
    if (dest_mimir_cces.size() < 2) {
        GTEST_SKIP() << "Remote Mimir does not expose two CCEs.";
    }

    const auto& hal = MetalContext::instance().hal();
    const uint32_t sram_offset = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint64_t noc_addr = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint32_t magic_base = 0xC0CE0000u | (src_mimir_cce << 8);
    const uint32_t zero = 0;

    for (uint32_t dest_mimir_cce : dest_mimir_cces) {
        const CoreCoord dest_core = logical_mimir_cce_core(soc_desc_of(device), dest_mimir_cce);
        write_mimir_cce_sram(device, dest_core, noc_addr, &zero, sizeof(zero));
    }

    const CoreCoord logical_src = logical_mimir_cce_core(soc_desc_of(device), src_mimir_cce);
    Program program = CreateProgram();
    const KernelHandle kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_write_cross_mimir_sram.cpp",
        logical_src,
        DramConfig{.noc = NOC::NOC_0});
    SetRuntimeArgs(program, kernel, logical_src, {dest_mimir_cces[0], dest_mimir_cces[1], sram_offset, magic_base});

    LaunchProgram(*mesh_device, program);

    for (uint32_t dest_mimir_cce : dest_mimir_cces) {
        uint32_t result = 0;
        const CoreCoord dest_core = logical_mimir_cce_core(soc_desc_of(device), dest_mimir_cce);
        read_mimir_cce_sram(device, dest_core, noc_addr, &result, sizeof(result));
        EXPECT_EQ(result, magic_base | dest_mimir_cce) << "src cce " << src_mimir_cce << " dest cce " << dest_mimir_cce;
    }
}

class PrefetchesLocalGddrToRemoteMimirCceSram : public ::testing::TestWithParam<uint32_t> {};

TEST_P(PrefetchesLocalGddrToRemoteMimirCceSram, RoundTrip) {
    skip_unless_programmable_dram_package();
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);

    const uint32_t src_mimir_cce = GetParam();
    const uint32_t num_mimir_cces = num_mimir_cces_on(device);
    const uint32_t local_mimir = mimir_index_for_cce(src_mimir_cce);
    if (src_mimir_cce >= num_mimir_cces || num_mimirs_on(device) < 2) {
        GTEST_SKIP() << "Configured descriptor does not expose a remote Mimir CCE.";
    }

    std::vector<uint32_t> dest_mimir_cces;
    for (uint32_t mimir_cce_index = 0; mimir_cce_index < num_mimir_cces; ++mimir_cce_index) {
        if (mimir_index_for_cce(mimir_cce_index) != local_mimir) {
            dest_mimir_cces.push_back(mimir_cce_index);
        }
    }
    if (dest_mimir_cces.size() < 2) {
        GTEST_SKIP() << "Remote Mimir does not expose two CCEs.";
    }

    GddrBackingScope gddr_backing;
    const auto& hal = MetalContext::instance().hal();
    const uint32_t transfer_size = hal.get_alignment(HalMemType::DRAM);
    const uint32_t src_gddr_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t staging_dev_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint32_t sram_offset = staging_dev_addr;
    const uint64_t noc_addr = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const uint32_t num_words = transfer_size / sizeof(uint32_t);

    std::vector<uint32_t> input(num_words);
    std::vector<uint32_t> cleared(num_words, 0);
    for (uint32_t i = 0; i < num_words; ++i) {
        input[i] = 0xD2D10000u | (src_mimir_cce << 8) | i;
    }
    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    const uint32_t local_view = local_dram_view_for_mimir_cce(soc_desc, src_mimir_cce);
    const uint64_t local_address_offset = soc_desc.get_address_offset(static_cast<int>(local_view));
    ASSERT_EQ(local_address_offset % kGddrSlotStride, 0ull);
    const uint32_t local_base_slots = static_cast<uint32_t>(local_address_offset / kGddrSlotStride);
    write_gddr_view(*mesh_device, device, local_view, src_gddr_offset, input);

    for (uint32_t dest_mimir_cce : dest_mimir_cces) {
        const CoreCoord dest_core = logical_mimir_cce_core(soc_desc_of(device), dest_mimir_cce);
        write_mimir_cce_sram(device, dest_core, noc_addr, cleared.data(), transfer_size);
    }

    const CoreCoord logical_src = logical_mimir_cce_core(soc_desc_of(device), src_mimir_cce);
    Program program = CreateProgram();
    const KernelHandle kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/mimir_cce_prefetch_local_gddr_to_remote_sram.cpp",
        logical_src,
        DramConfig{.noc = NOC::NOC_0});
    SetRuntimeArgs(
        program,
        kernel,
        logical_src,
        {src_gddr_offset,
         local_mimir,
         staging_dev_addr,
         num_words,
         dest_mimir_cces[0],
         dest_mimir_cces[1],
         sram_offset,
         local_base_slots,
         static_cast<uint32_t>(kGddrSlotStride)});

    LaunchProgram(*mesh_device, program);

    for (uint32_t dest_mimir_cce : dest_mimir_cces) {
        std::vector<uint32_t> output(num_words, 0);
        const CoreCoord dest_core = logical_mimir_cce_core(soc_desc_of(device), dest_mimir_cce);
        read_mimir_cce_sram(device, dest_core, noc_addr, output.data(), transfer_size);
        EXPECT_EQ(output, input) << "src cce " << src_mimir_cce << " dest cce " << dest_mimir_cce;
    }
}

class AllHartsWriteGddr : public ::testing::TestWithParam<MimirCcePartition> {};

TEST_P(AllHartsWriteGddr, WritesMagic) {
    skip_unless_programmable_dram_package();
    const MimirCcePartition param = GetParam();
    const uint32_t mimir_cce_index = param.mimir_cce_index;
    const bool cross = is_cross_mimir_case();
    if (!mimir_cce_partition_case_applies(param, cross)) {
        GTEST_SKIP() << "Configured descriptor does not expose CCE " << mimir_cce_index << " partition " << param.partition
                     << (cross ? " as a remote partition." : " as a local partition.");
    }
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);
    ASSERT_EQ(device->arch(), tt::ARCH::QUASAR);
    const metal_SocDescriptor& soc_desc = soc_desc_of(device);
    const GddrSweep sweep = gddr_sweep_from_soc(device);
    ASSERT_NE(sweep.num_slots, 0u) << "dram_view_size must hold at least one GDDR slot";
    const std::vector<GddrTarget> targets = {gddr_target_for_view(soc_desc, param.partition, sweep)};
    GddrBackingScope gddr_backing;

    const auto& hal = MetalContext::instance().hal();
    const uint32_t num_harts = hal.get_num_risc_processors(HalProgrammableCoreType::DRAM);
    ASSERT_EQ(num_harts, 8u);

    const uint32_t dst_dram_offset = hal.get_dev_addr(HalDramMemAddrType::UNRESERVED);
    const uint32_t staging_dev_base = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    const CoreCoord logical_dram_core = logical_mimir_cce_core(soc_desc_of(device), mimir_cce_index);
    std::vector<uint32_t> cleared(num_harts, 0);

    for (const GddrTarget& target : targets) {
        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            write_gddr_view(
                *mesh_device, device, target.host_view, dst_dram_offset + host_slot_offset(target, slot), cleared);
        }

        Program program = CreateProgram();
        std::vector<uint32_t> expected(num_harts, 0);
        for (uint32_t hart = 0; hart < num_harts; hart++) {
            expected[hart] =
                0xA11B0000u | (mimir_cce_index << 12) | (target.mimir_index << 8) | (target.location << 4) | hart;
            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/misc/gddr_cce_write_one_uint32.cpp",
                logical_dram_core,
                DramConfig{
                    .processor = static_cast<DataMovementProcessor>(hart),
                    .noc = NOC::NOC_0,
                    .compile_args = {
                        dst_dram_offset + hart * static_cast<uint32_t>(sizeof(uint32_t)),
                        target.mimir_index,
                        expected[hart],
                        staging_dev_base + hart * static_cast<uint32_t>(sizeof(uint32_t)),
                        target.num_slots,
                        target.slot_stride,
                        target.slot_base}});
        }

        LaunchProgram(*mesh_device, program);

        for (uint32_t slot = 0; slot < target.num_slots; ++slot) {
            std::vector<uint32_t> output;
            read_gddr_view(
                *mesh_device,
                device,
                target.host_view,
                dst_dram_offset + host_slot_offset(target, slot),
                static_cast<uint32_t>(num_harts * sizeof(uint32_t)),
                output);
            EXPECT_EQ(output, expected) << "mimir " << target.mimir_index << " location " << target.location << " slot "
                                        << slot;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(MimirEmu, MimirCceSramRoundTripThroughUnitMesh, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(MimirEmu, HartZeroRunsDramKernel, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(MimirEmu, AllHartsRunDramKernel, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(MimirEmu, WritesCrossMimirCceSram, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmu, PrefetchesLocalGddrToRemoteMimirCceSram, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuSameMimirDirect,
    CopiesGddrWithCompileTimeArgs,
    ::testing::ValuesIn(mimir_cce_partition_params()),
    mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuCrossMimirNoc,
    CopiesGddrWithCompileTimeArgs,
    ::testing::ValuesIn(mimir_cce_partition_params()),
    mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmu,
    AllocatedDramBufferHostLoopback,
    ::testing::ValuesIn(dram_view_indices()),
    [](const ::testing::TestParamInfo<uint32_t>& info) { return fmt::format("Partition{}", info.param); });

INSTANTIATE_TEST_SUITE_P(
    MimirEmuSameMimirDirect,
    CopiesGddrWithRuntimeArgs,
    ::testing::ValuesIn(mimir_cce_partition_params()),
    mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuCrossMimirNoc, CopiesGddrWithRuntimeArgs, ::testing::ValuesIn(mimir_cce_partition_params()), mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(MimirEmu, CopiesEveryMimirBlock, ::testing::ValuesIn(mimir_cce_indices()), mimir_cce_param_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuSameMimirDirect,
    CopiesGddrLargerThanAlignment,
    ::testing::ValuesIn(mimir_cce_partition_params()),
    mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuCrossMimirNoc,
    CopiesGddrLargerThanAlignment,
    ::testing::ValuesIn(mimir_cce_partition_params()),
    mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuSameMimirDirect, AllHartsWriteGddr, ::testing::ValuesIn(mimir_cce_partition_params()), mimir_cce_partition_name);

INSTANTIATE_TEST_SUITE_P(
    MimirEmuCrossMimirNoc, AllHartsWriteGddr, ::testing::ValuesIn(mimir_cce_partition_params()), mimir_cce_partition_name);

class DramChannelsDoNotAliasThroughPublicDeviceApi : public ::testing::TestWithParam<uint32_t> {};

TEST_P(DramChannelsDoNotAliasThroughPublicDeviceApi, RoundTrip) {
    skip_unless_programmable_dram_package();
    auto mesh_device = open_unit_mesh();
    IDevice* device = physical_device(*mesh_device);
    ASSERT_NE(device, nullptr);

    const uint32_t dram_partition = GetParam();
    const uint32_t num_partitions = device->num_dram_channels();
    if (num_partitions < 2) {
        GTEST_SKIP() << "Alias check needs at least two DRAM channels; descriptor exposes " << num_partitions << ".";
    }
    if (dram_partition >= num_partitions) {
        GTEST_SKIP() << "Configured descriptor does not expose partition " << dram_partition << ".";
    }
    GddrBackingScope gddr_backing;
    const uint32_t other_partition = (dram_partition + num_partitions / 2) % num_partitions;
    // WriteToDRAMChannel rejects the firmware-reserved region below the allocator base.
    const uint32_t dram_offset =
        static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::DRAM)) + kDramOffset;
    gddr_backing.tracker.note(dram_partition, dram_offset, sizeof(uint32_t));
    gddr_backing.tracker.note(other_partition, dram_offset, sizeof(uint32_t));
    std::vector<uint32_t> written{0xAAAA1111 + dram_partition};
    std::vector<uint32_t> other_written{0xBBBB2222 + other_partition};
    ASSERT_TRUE(slow_dispatch::WriteToDRAMChannel(*mesh_device, other_partition, dram_offset, other_written));
    ASSERT_TRUE(slow_dispatch::WriteToDRAMChannel(*mesh_device, dram_partition, dram_offset, written));

    std::vector<uint32_t> read_back;
    std::vector<uint32_t> other_read_back;
    ASSERT_TRUE(
        slow_dispatch::ReadFromDRAMChannel(*mesh_device, dram_partition, dram_offset, sizeof(uint32_t), read_back));
    ASSERT_TRUE(slow_dispatch::ReadFromDRAMChannel(
        *mesh_device, other_partition, dram_offset, sizeof(uint32_t), other_read_back));

    EXPECT_EQ(read_back, written);
    EXPECT_EQ(other_read_back, other_written);
}

INSTANTIATE_TEST_SUITE_P(
    MimirEmu,
    DramChannelsDoNotAliasThroughPublicDeviceApi,
    ::testing::ValuesIn(dram_view_indices()),
    [](const ::testing::TestParamInfo<uint32_t>& info) { return fmt::format("Partition{}", info.param); });

}  // namespace
}  // namespace tt::tt_metal
