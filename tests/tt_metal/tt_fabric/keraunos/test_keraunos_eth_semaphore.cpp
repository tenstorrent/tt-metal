// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Semaphores and tile counters on Keraunos Ethernet cores (CCE), on the two chips of
// vcluster/manifests/pair2_eth.yaml.
// Run with TT_METAL_SLOW_DISPATCH_MODE=1. On Mock these tests check what the host computes and skip
// before launch: UMD MockChip reads and writes are no-ops.

#include <gtest/gtest.h>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/slow_dispatch.hpp"
#include "llrt/hal.hpp"
#include "fabric_fixture.hpp"
#include "tt_metal/hw/inc/hostdev/keraunos_tile_counter.h"

namespace tt::tt_metal {
namespace {

using tt::tt_fabric::fabric_router_tests::BaseFabricFixture;

// HSIO 0's global window is 0x1204000000 and CCE SRAM begins 0x02800000 above it.
// Same constant as test_mimir_emu.cpp.
constexpr uint64_t kHsioGlobalSramBase = KERAUNOS_HSIO0_SYSTEM_BASE + 0x02800000ULL;

constexpr uint32_t kCounterSem = 0;
constexpr uint32_t kStageSem = 1;
constexpr uint32_t kProbeSem = 2;
constexpr uint32_t kObservedSem = 3;
constexpr uint32_t kWrittenSem = 4;
constexpr uint32_t kStageDone = 0x5E00000F;

// One Keraunos Ethernet core of a chip: its logical coordinate, HAL slot, and HSIO tile and CCE.
struct EthCore {
    CoreCoord logical;
    HalProgrammableCoreType type;
    uint32_t hsio;
    uint32_t cce;
};

CoreType core_type_of(HalProgrammableCoreType type) {
    return type == HalProgrammableCoreType::ACTIVE_ETH ? CoreType::ACTIVE_ETH : CoreType::IDLE_ETH;
}

Eth eth_mode_of(HalProgrammableCoreType type) {
    return type == HalProgrammableCoreType::ACTIVE_ETH ? Eth::SENDER : Eth::IDLE;
}

// Every CCE0 the chip's descriptor lists, in eth-list order. Linked cores are ACTIVE_ETH. A CCE1, listed where a
// fabric test worker runs, is left out: these tests cross tiles.
std::vector<EthCore> keraunos_eth_cores(IDevice* device) {
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device->id());
    const auto& chiplet = soc_desc.get_arch_descriptor().get_keraunos();
    const auto active = device->get_active_ethernet_cores();
    std::vector<EthCore> cores;
    for (const auto& core : chiplet.cores) {
        if (core.eth_cce != 0) {
            continue;
        }
        const CoreCoord logical = soc_desc.get_logical_ethernet_core_from_physical({core.coord.x, core.coord.y});
        const auto type =
            active.contains(logical) ? HalProgrammableCoreType::ACTIVE_ETH : HalProgrammableCoreType::IDLE_ETH;
        cores.push_back({logical, type, core.hsio, core.eth_cce});
    }
    return cores;
}

uint32_t semaphore_address(IDevice* device, Program& program, const EthCore& core, uint32_t id) {
    const uint32_t align = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    return program.impl().get_sem_base_addr(device, core.logical, core_type_of(core.type)) + id * align;
}

void expect_in_kernel_config(const EthCore& core, uint32_t address) {
    const auto& hal = MetalContext::instance().hal();
    const uint64_t base = hal.get_dev_addr(core.type, HalL1MemAddrType::KERNEL_CONFIG);
    const uint64_t size = hal.get_dev_size(core.type, HalL1MemAddrType::KERNEL_CONFIG);
    EXPECT_GE(address, base) << fmt::format("core {} {}", core.logical.str(), enchantum::to_string(core.type));
    EXPECT_LE(address + sizeof(uint32_t), base + size)
        << fmt::format("core {} {}", core.logical.str(), enchantum::to_string(core.type));
    log_info(
        tt::LogTest,
        "Keraunos semaphore: core {} {} hsio {} address {:#x} in KERNEL_CONFIG [{:#x}, {:#x})",
        core.logical.str(),
        enchantum::to_string(core.type),
        core.hsio,
        address,
        base,
        base + size);
}

uint32_t read_word(distributed::MeshDevice& mesh, const EthCore& core, uint32_t address) {
    std::vector<uint32_t> value;
    slow_dispatch::ReadFromL1(mesh, core.logical, address, sizeof(uint32_t), value, CoreType::ETH);
    TT_FATAL(value.size() == 1, "Read of {:#x} on {} returned {} words", address, core.logical.str(), value.size());
    return value[0];
}

// Each chip claims its own Metal DRAM cores, none shared, and opens with DRAM banks.
TEST(KeraunosSocDesc, MetalDramCoresPerChip) {
    auto& cluster = MetalContext::instance().get_cluster();
    if (cluster.arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Keraunos chips only";
    }
    std::vector<std::set<CoreCoord>> per_chip;
    for (ChipId chip : cluster.all_chip_ids()) {
        const auto cores = cluster.get_soc_desc(chip).get_metal_dram_cores(tt::CoordSystem::NOC0);
        per_chip.emplace_back(cores.begin(), cores.end());
        std::vector<std::string> names;
        for (const auto& c : per_chip.back()) {
            names.push_back(c.str());
        }
        log_info(tt::LogTest, "Chip {} Metal DRAM cores (NOC0): [{}]", chip, fmt::join(names, ", "));
        EXPECT_FALSE(per_chip.back().empty()) << "chip " << chip;
    }
    for (size_t a = 0; a < per_chip.size(); a++) {
        for (size_t b = a + 1; b < per_chip.size(); b++) {
            std::vector<CoreCoord> shared;
            std::set_intersection(
                per_chip[a].begin(), per_chip[a].end(), per_chip[b].begin(), per_chip[b].end(),
                std::back_inserter(shared));
            EXPECT_TRUE(shared.empty()) << "chips " << a << " and " << b << " share " << shared.size()
                                        << " Metal DRAM cores";
        }
    }
    for (ChipId chip : cluster.all_chip_ids()) {
        auto mesh = distributed::MeshDevice::create_unit_mesh(chip);
        EXPECT_GT(mesh->allocator()->get_num_banks(BufferType::DRAM), 0u) << "chip " << chip;
    }
}

// CreateSemaphore on every Keraunos core of chip 0, one kernel per core so each HAL slot
// (ACTIVE_ETH, IDLE_ETH) gets a program config. The address must lie in that slot's KERNEL_CONFIG.
TEST(KeraunosEthSemaphore, CreateSemaphoreOnIdleAndActiveEth) {
    if (MetalContext::instance().get_cluster().arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Keraunos chips only";
    }
    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    IDevice* device = &slow_dispatch::physical_device_from_unit_mesh(*mesh);
    const auto cores = keraunos_eth_cores(device);
    ASSERT_FALSE(cores.empty()) << "Chip 0's descriptor lists no Keraunos cores.";

    Program program = CreateProgram();
    std::vector<CoreCoord> logical;
    for (const auto& core : cores) {
        logical.push_back(core.logical);
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            core.logical,
            EthernetConfig{.eth_mode = eth_mode_of(core.type), .noc = NOC::NOC_0});
    }
    const CoreRangeSet all(logical);
    constexpr uint32_t kInitial = 0xC0DE0005;
    ASSERT_EQ(CreateSemaphore(program, all, kInitial, CoreType::ETH), kCounterSem);

    program.impl().compile(device);
    program.impl().finalize_offsets(device);
    for (const auto& core : cores) {
        expect_in_kernel_config(core, semaphore_address(device, program, core, kCounterSem));
    }
    if (BaseFabricFixture::is_mock()) {
        GTEST_SKIP() << "Mock: addresses checked. MockChip reads and writes are no-ops, so nothing launches.";
    }

    slow_dispatch::LaunchProgramAsync(*device, program, /*force_slow_dispatch=*/false);
    slow_dispatch::WaitProgramDone(*device, program);

    for (const auto& core : cores) {
        const uint32_t address = semaphore_address(device, program, core, kCounterSem);
        EXPECT_EQ(read_word(*mesh, core, address), kInitial) << core.logical.str();
        std::vector<uint32_t> value{0xA5A50000u | core.hsio};
        slow_dispatch::WriteToL1(*mesh, core.logical, address, value, CoreType::ETH);
        EXPECT_EQ(read_word(*mesh, core, address), value[0]) << core.logical.str();
    }
}

// Each Keraunos core of chip 0 increments the counter semaphore of the next core in eth-list order
// (tile 0 -> tile 2 and tile 2 -> tile 0 on chip A). One writer per counter.
class KeraunosCrossTileSemaphore : public ::testing::TestWithParam<uint32_t> {};

TEST_P(KeraunosCrossTileSemaphore, IncrementPeerCounter) {
    const uint32_t mode = GetParam();
    constexpr uint32_t kIncrements = 4;
    constexpr uint32_t kCounterInitial = 100;
    constexpr uint32_t kProbeBase = 0x5EED0000;
    constexpr auto kTimeout = std::chrono::minutes(10);
    if (MetalContext::instance().get_cluster().arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Keraunos chips only";
    }

    auto mesh = distributed::MeshDevice::create_unit_mesh(0);
    IDevice* device = &slow_dispatch::physical_device_from_unit_mesh(*mesh);
    const auto cores = keraunos_eth_cores(device);
    ASSERT_GE(cores.size(), 2u) << "Chip 0's descriptor lists fewer than two Keraunos cores.";
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device->id());
    const auto& chiplet = soc_desc.get_arch_descriptor().get_keraunos();
    ASSERT_TRUE(chiplet.tile_stride.has_value()) << "Descriptor has no keraunos.tile_stride.";
    const uint64_t eth_l1_size = soc_desc.get_arch_descriptor().get_eth_l1_size();

    Program program = CreateProgram();
    std::vector<KernelHandle> kernels;
    std::vector<CoreCoord> logical;
    for (const auto& core : cores) {
        logical.push_back(core.logical);
        kernels.push_back(CreateKernel(
            program,
            "tests/tt_metal/tt_fabric/keraunos/kernels/cross_tile_semaphore_increment.cpp",
            core.logical,
            EthernetConfig{
                .eth_mode = eth_mode_of(core.type), .noc = NOC::NOC_0, .defines = {{"KERAUNOS_CCE_NOC", "1"}}}));
        // Final argument count before finalize_offsets sizes the runtime-arg region.
        SetRuntimeArgs(program, kernels.back(), core.logical, std::vector<uint32_t>(10, 0));
    }
    const CoreRangeSet all(logical);
    ASSERT_EQ(CreateSemaphore(program, all, kCounterInitial, CoreType::ETH), kCounterSem);
    ASSERT_EQ(CreateSemaphore(program, all, 0, CoreType::ETH), kStageSem);
    // Probe values differ per core, so one semaphore per core.
    for (const auto& core : cores) {
        ASSERT_EQ(CreateSemaphore(program, core.logical, kProbeBase | core.hsio, CoreType::ETH), kProbeSem);
    }
    ASSERT_EQ(CreateSemaphore(program, all, 0, CoreType::ETH), kObservedSem);
    ASSERT_EQ(CreateSemaphore(program, all, 0, CoreType::ETH), kWrittenSem);

    program.impl().compile(device);
    program.impl().finalize_offsets(device);

    for (size_t i = 0; i < cores.size(); i++) {
        const EthCore& self = cores[i];
        const EthCore& peer = cores[(i + 1) % cores.size()];
        const uint32_t peer_counter = semaphore_address(device, program, peer, kCounterSem);
        const uint64_t peer_global = kHsioGlobalSramBase + static_cast<uint64_t>(peer.hsio) * *chiplet.tile_stride +
                                     static_cast<uint64_t>(peer.cce) * eth_l1_size + peer_counter;
        const CoreCoord peer_noc = device->virtual_core_from_logical_core(peer.logical, CoreType::ETH);
        const uint32_t stage = semaphore_address(device, program, self, kStageSem);
        expect_in_kernel_config(self, stage);
        expect_in_kernel_config(peer, peer_counter);
        log_info(
            tt::LogTest,
            "Mode {}: hsio {} ({}) -> hsio {} counter {:#x}, global {:#x}, NOC ({}, {})",
            mode,
            self.hsio,
            self.logical.str(),
            peer.hsio,
            peer_counter,
            peer_global,
            peer_noc.x,
            peer_noc.y);
        SetRuntimeArgs(
            program,
            kernels[i],
            self.logical,
            {mode,
             kIncrements,
             static_cast<uint32_t>(peer_global),
             static_cast<uint32_t>(peer_global >> 32),
             static_cast<uint32_t>(peer_noc.x),
             static_cast<uint32_t>(peer_noc.y),
             peer_counter,
             stage,
             semaphore_address(device, program, peer, kProbeSem),
             semaphore_address(device, program, peer, kWrittenSem)});
    }

    if (BaseFabricFixture::is_mock()) {
        GTEST_SKIP() << "Mock: addresses and arguments checked. MockChip reads and writes are no-ops, so nothing "
                        "launches.";
    }
    slow_dispatch::LaunchProgramAsync(*device, program, /*force_slow_dispatch=*/false);

    // Poll the stage words rather than block in WaitProgramDone, so a hang reports where it stopped.
    std::vector<uint32_t> stage_addresses;
    for (const auto& core : cores) {
        stage_addresses.push_back(semaphore_address(device, program, core, kStageSem));
    }
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    std::vector<uint32_t> stages(cores.size(), 0);
    while (std::ranges::any_of(stages, [](uint32_t s) { return s != kStageDone; })) {
        if (std::chrono::steady_clock::now() > deadline) {
            for (size_t i = 0; i < cores.size(); i++) {
                ADD_FAILURE() << fmt::format("hsio {} stuck at stage {:#x}", cores[i].hsio, stages[i]);
            }
            return;
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
        for (size_t i = 0; i < cores.size(); i++) {
            if (stages[i] != kStageDone) {
                stages[i] = read_word(*mesh, cores[i], stage_addresses[i]);
            }
        }
    }
    slow_dispatch::WaitProgramDone(*device, program);

    for (size_t i = 0; i < cores.size(); i++) {
        const EthCore& core = cores[i];
        const EthCore& peer = cores[(i + 1) % cores.size()];
        const EthCore& targeted_by = cores[(i + cores.size() - 1) % cores.size()];
        EXPECT_EQ(
            read_word(*mesh, core, semaphore_address(device, program, core, kCounterSem)),
            kCounterInitial + kIncrements)
            << "counter on hsio " << core.hsio;
        EXPECT_EQ(
            read_word(*mesh, core, semaphore_address(device, program, core, kObservedSem)),
            kProbeBase | (mode == 0 ? core.hsio : peer.hsio))
            << "probe read on hsio " << core.hsio;
        if (mode == 1) {
            EXPECT_EQ(
                read_word(*mesh, core, semaphore_address(device, program, core, kWrittenSem)),
                kProbeBase | targeted_by.hsio)
                << "probe written to hsio " << core.hsio;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Modes,
    KeraunosCrossTileSemaphore,
    ::testing::Values(0u, 1u),
    [](const ::testing::TestParamInfo<uint32_t>& info) {
        return std::string(info.param == 0 ? "LoadAddStore" : "NocSemaphoreInc");
    });

// One LLK tile counter of chip 1's first Keraunos core (the owner, hart 0) takes adds from every other Keraunos core of
// both chips, by system address, and from hart 1 of the owner's CCE, by its local register address; all start together. The
// owner's occupancy must equal the sum, with the error flag clear at a capacity of exactly that sum; one more add sets
// it. RESET then clears the occupancy and the flag. Chip 0 and chip 1 are one Keraunos, so every core is on its own
// HSIO tile and system addresses reach across the chips.
TEST(KeraunosTileCounter, CrossTileAdds) {
    constexpr uint32_t kCounter = 15;  // not the fabric's local-handshake counter (0)
    constexpr uint32_t kAddsPerAdder = 2000;
    constexpr uint32_t kOwnerStageSem = 0, kAdderStageSem = 1, kGoSem = 2, kFinishSem = 3, kFirstReadingSem = 4;
    constexpr uint32_t kNumReadings = 10;
    constexpr uint32_t kStageArmed = 0x7C000001;
    constexpr uint32_t kStageDone = 0x7C00000F;
    constexpr auto kTimeout = std::chrono::minutes(20);
    if (MetalContext::instance().get_cluster().arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Keraunos chips only";
    }

    auto meshes = distributed::MeshDevice::create_unit_meshes({0, 1});
    ASSERT_EQ(meshes.size(), 2u);
    std::vector<IDevice*> devices;
    for (auto& [id, mesh] : meshes) {
        devices.push_back(&slow_dispatch::physical_device_from_unit_mesh(*mesh));
    }
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto& chiplet = cluster.get_soc_desc(devices[1]->id()).get_arch_descriptor().get_keraunos();
    ASSERT_TRUE(chiplet.tile_stride.has_value()) << "Descriptor has no keraunos.tile_stride.";

    enum class Role : uint32_t { Own = 0, AddBySystemAddress = 1, AddToOwnCce = 2 };  // tile_counter_add.cpp arg 0
    struct Hart {
        size_t chip;
        EthCore core;
        DataMovementProcessor processor;
        Role role;
    };
    std::vector<std::vector<EthCore>> cores = {keraunos_eth_cores(devices[0]), keraunos_eth_cores(devices[1])};
    ASSERT_FALSE(cores[1].empty()) << "Chip 1's descriptor lists no Keraunos cores.";
    const EthCore owner = cores[1][0];
    std::vector<Hart> harts = {
        {1, owner, DataMovementProcessor::RISCV_0, Role::Own},
        {1, owner, DataMovementProcessor::RISCV_1, Role::AddToOwnCce}};
    for (size_t chip = 0; chip < 2; chip++) {
        for (const auto& core : cores[chip]) {
            if (core.hsio != owner.hsio) {
                harts.push_back({chip, core, DataMovementProcessor::RISCV_0, Role::AddBySystemAddress});
            }
        }
    }
    const uint32_t num_adders = harts.size() - 1;
    ASSERT_GE(num_adders, 3u) << "Needs adders on at least two tiles other than the owner's.";
    const uint32_t expected = num_adders * kAddsPerAdder;
    ASSERT_LT(expected, 1u << 16) << "The occupancy is 16 bits.";
    const uint64_t posted = cce_tile_counter_posted_system_addr(owner.hsio, *chiplet.tile_stride, owner.cce, kCounter);

    std::array<Program, 2> programs = {CreateProgram(), CreateProgram()};
    for (const auto& hart : harts) {
        const auto kernel = CreateKernel(
            programs[hart.chip],
            "tests/tt_metal/tt_fabric/keraunos/kernels/tile_counter_add.cpp",
            hart.core.logical,
            EthernetConfig{
                .eth_mode = eth_mode_of(hart.core.type),
                .noc = hart.processor == DataMovementProcessor::RISCV_1 ? NOC::NOC_1 : NOC::NOC_0,
                .processor = hart.processor,
                .defines = {{"KERAUNOS_CCE_NOC", "1"}}});
        const std::vector<uint32_t> args = {
            static_cast<uint32_t>(hart.role),
            hart.role == Role::AddBySystemAddress ? static_cast<uint32_t>(posted) : kCounter,
            hart.role == Role::AddBySystemAddress ? static_cast<uint32_t>(posted >> 32) : 0,
            hart.role == Role::Own ? expected : kAddsPerAdder};
        SetRuntimeArgs(programs[hart.chip], kernel, hart.core.logical, args);
        log_info(
            tt::LogTest,
            "Tile counter {}: chip {} hsio {} DM{} role {} args {:#x}",
            kCounter,
            hart.chip,
            hart.core.hsio,
            hart.processor == DataMovementProcessor::RISCV_0 ? 0 : 1,
            static_cast<uint32_t>(hart.role),
            fmt::join(args, " "));
    }
    for (size_t chip = 0; chip < 2; chip++) {
        std::vector<CoreCoord> logical;
        for (const auto& core : cores[chip]) {
            logical.push_back(core.logical);
        }
        const CoreRangeSet all(logical);
        for (uint32_t id = 0; id < kFirstReadingSem + kNumReadings; id++) {
            ASSERT_EQ(CreateSemaphore(programs[chip], all, 0, CoreType::ETH), id);
        }
        programs[chip].impl().compile(devices[chip]);
        programs[chip].impl().finalize_offsets(devices[chip]);
    }
    const auto sem = [&](const Hart& hart, uint32_t id) {
        return semaphore_address(devices[hart.chip], programs[hart.chip], hart.core, id);
    };
    const auto mesh_of = [&](const Hart& hart) -> distributed::MeshDevice& {
        return *meshes.at(static_cast<int>(devices[hart.chip]->id()));
    };
    if (BaseFabricFixture::is_mock()) {
        GTEST_SKIP() << "Mock: kernels and arguments built. MockChip reads and writes are no-ops, so nothing launches.";
    }
    for (size_t chip = 0; chip < 2; chip++) {
        slow_dispatch::LaunchProgramAsync(*devices[chip], programs[chip], /*force_slow_dispatch=*/false);
    }

    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    // Polls semaphore `stage_sem` of each hart in `which` each second until it reads `want`, logging the values read;
    // a hart that has reached `want` is not read again. False on the deadline.
    const auto wait_stages = [&](std::vector<Hart> which, uint32_t stage_sem, uint32_t want) {
        while (true) {
            std::vector<uint32_t> stages;
            std::erase_if(which, [&](const Hart& hart) {
                stages.push_back(read_word(mesh_of(hart), hart.core, sem(hart, stage_sem)));
                return stages.back() == want;
            });
            log_info(tt::LogTest, "Stages: {:#x}", fmt::join(stages, " "));
            if (which.empty()) {
                return true;
            }
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    };
    const Hart& owner_hart = harts[0];
    const std::vector<Hart> adders(harts.begin() + 1, harts.end());
    ASSERT_TRUE(wait_stages({owner_hart}, kOwnerStageSem, kStageArmed)) << "The owner never reset its counter.";
    std::vector<uint32_t> one{1};
    for (const auto& hart : adders) {
        slow_dispatch::WriteToL1(mesh_of(hart), hart.core.logical, sem(hart, kGoSem), one, CoreType::ETH);
    }
    ASSERT_TRUE(wait_stages(adders, kAdderStageSem, kStageDone)) << "An adder did not finish.";
    slow_dispatch::WriteToL1(mesh_of(owner_hart), owner.logical, sem(owner_hart, kFinishSem), one, CoreType::ETH);
    ASSERT_TRUE(wait_stages({owner_hart}, kOwnerStageSem, kStageDone)) << "The owner did not finish.";
    for (size_t chip = 0; chip < 2; chip++) {
        slow_dispatch::WaitProgramDone(*devices[chip], programs[chip]);
    }

    // The readings are consecutive semaphores, one L1 alignment apart: one read.
    const uint32_t stride_words = MetalContext::instance().hal().get_alignment(HalMemType::L1) / sizeof(uint32_t);
    std::vector<uint32_t> block;
    slow_dispatch::ReadFromL1(
        mesh_of(owner_hart),
        owner.logical,
        sem(owner_hart, kFirstReadingSem),
        kNumReadings * stride_words * sizeof(uint32_t),
        block,
        CoreType::ETH);
    ASSERT_EQ(block.size(), kNumReadings * stride_words);
    std::vector<uint32_t> r;
    for (uint32_t i = 0; i < kNumReadings; i++) {
        r.push_back(block[i * stride_words]);
    }
    log_info(
        tt::LogTest,
        "Owner chip 1 hsio {}: occupancy {} (expected {}, {} polls), READ_POSTED {}, error {}, capacity {}; after one "
        "more add occupancy {} error {}; after RESET occupancy {} error {} capacity {}",
        owner.hsio, r[0], expected, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]);
    EXPECT_EQ(r[0], expected) << "occupancy";
    EXPECT_EQ(r[2], expected) << "READ_POSTED";
    EXPECT_EQ(r[3], 0u) << "error flag at capacity";
    EXPECT_EQ(r[4], expected) << "capacity";
    EXPECT_EQ(r[5], expected + 1) << "occupancy after one more add";
    EXPECT_NE(r[6], 0u) << "error flag past capacity";
    EXPECT_EQ(r[7], 0u) << "occupancy after RESET";
    EXPECT_EQ(r[8], 0u) << "error flag after RESET";
    EXPECT_EQ(r[9], expected) << "capacity after RESET";
}

// Opens both chips with FABRIC_1D, checks each master router reached READY_FOR_TRAFFIC, closes them
// (the teardown writes IMMEDIATELY_TERMINATE) and waits for TERMINATED; twice, so the second open
// relaunches routers that terminated.
TEST(KeraunosFabric, RouterTerminatesOnCloseAndReopens) {
    constexpr auto kTerminateTimeout = std::chrono::minutes(10);
    if (MetalContext::instance().get_cluster().arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Keraunos chips only";
    }
    for (int open = 0; open < 2; open++) {
        BaseFabricFixture::DoSetUpTestSuite(tt::tt_fabric::FabricConfig::FABRIC_1D);
        ASSERT_EQ(BaseFabricFixture::devices_.size(), 2u) << "open " << open;
        const auto routers = BaseFabricFixture::get_routers(/*masters_only=*/true);
        if (BaseFabricFixture::is_mock()) {
            BaseFabricFixture::DoTearDownTestSuite();
            continue;
        }
        for (const auto& router : routers) {
            EXPECT_EQ(
                BaseFabricFixture::read_edm_status(router),
                static_cast<uint32_t>(tt::tt_fabric::EDMStatus::READY_FOR_TRAFFIC))
                << fmt::format("open {} chip {} router {}", open, router.chip, router.logical.str());
        }
        BaseFabricFixture::DoTearDownTestSuite();
        for (const auto& router : routers) {
            ASSERT_EQ(
                BaseFabricFixture::wait_for_router_terminated(router, kTerminateTimeout),
                static_cast<uint32_t>(tt::tt_fabric::EDMStatus::TERMINATED))
                << fmt::format("open {} chip {} router {}", open, router.chip, router.logical.str());
        }
    }
    if (BaseFabricFixture::is_mock()) {
        GTEST_SKIP() << "Mock: opened and closed twice. MockChip reads are no-ops, so router status is not checked.";
    }
}

}  // namespace
}  // namespace tt::tt_metal
