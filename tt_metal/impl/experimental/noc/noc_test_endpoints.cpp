// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/noc_test_endpoints.hpp>

#include <mutex>
#include <set>
#include <string>
#include <tuple>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-umd/types/noc_id.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include <llrt/tt_cluster.hpp>

namespace tt::tt_metal::experimental::noc_test {

namespace {

// NIU_CFG_0 of each NOC (noc_parameters.h). Bit 15 clear is stream mode: traffic ends in DRISC L1, not GDDR.
constexpr std::array<uint64_t, 2> NIU_CFG_0 = {0xFFB20100, 0xFFB30100};
constexpr uint32_t NIU_CFG_0_AXI_SUBORDINATE_ENABLE = 15;
// ARC scratch RAM 13 (UMD SCRATCH_RAM_13) holds the telemetry table's address. The table (version, entry count, one tag
// word per entry) does not change while the firmware runs.
constexpr uint64_t ARC_TELEMETRY_TABLE_PTR = 0x80030434;
// ARC reset unit: bit 4 + N set means L2CPU N is out of reset (fabric/experimental/x280 x280_hw_addrs.hpp).
constexpr uint64_t ARC_L2CPU_RESET = 0x80030014;
// L2CPU: L3 WayEnable N leaves (15 - N) x 128 KiB of LIM from 0x08000000; the X280 runtime keeps LIM below 0x08131B00.
constexpr uint64_t L2CPU_L3_WAY_ENABLE = 0x02010008;
constexpr uint32_t L2CPU_LIM_BASE = 0x08000000;
constexpr uint32_t L2CPU_LIM_FREE = 0x08131B00;
constexpr uint32_t PCIE_OFFSET = 256u << 20;  // the test's window in host channel 0
constexpr uint32_t READ_ONLY_BYTES = 64;      // NOC_READ_ONLY_WORDS x 4

tt_cxy_pair host_target(const metal_SocDescriptor& soc, ChipId chip, const tt::umd::CoreCoord& core) {
    const auto t = soc.translate_coord_to(core, CoordSystem::TRANSLATED);
    return tt_cxy_pair(chip, t.x, t.y);
}

uint32_t read_reg(const Cluster& cluster, ChipId chip, const tt::umd::CoreCoord& core, uint64_t addr) {
    const tt::umd::NocIdSwitcher noc0(tt::umd::NocId::NOC0);
    uint32_t value = 0;
    cluster.read_reg(&value, host_target(cluster.get_soc_desc(chip), chip, core), addr);
    return value;
}

std::vector<uint32_t> read_words(
    const Cluster& cluster, ChipId chip, const tt::umd::CoreCoord& core, uint64_t addr, uint32_t bytes) {
    const tt::umd::NocIdSwitcher noc0(tt::umd::NocId::NOC0);
    std::vector<uint32_t> words;
    cluster.read_core(words, bytes, host_target(cluster.get_soc_desc(chip), chip, core), addr);
    return words;
}

NocEndpoint endpoint(EndpointKind kind, const metal_SocDescriptor& soc, const tt::umd::CoreCoord& core) {
    const auto t = soc.translate_coord_to(core, CoordSystem::TRANSLATED);
    return {.kind = kind, .noc0 = CoreCoord(core.x, core.y), .xy = CoreCoord(t.x, t.y), .nocs = {true, true}};
}

// A kind requested with Use::ON fails with the reason; with Use::IF_SAFE it is left out and each reason logged once.
void refuse(Use use, const std::string& reason) {
    TT_FATAL(use != Use::ON, "{}", reason);
    static std::mutex mutex;
    static std::set<std::string> logged;
    const std::lock_guard<std::mutex> lock(mutex);
    if (logged.insert(reason).second) {
        log_warning(tt::LogMetal, "NOC integrity test skips these destinations: {}", reason);
    }
}

}  // namespace

std::vector<NocEndpoint> get_endpoints(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    const EndpointOptions& o) {
    TT_FATAL(mesh_device.impl().is_local(device_coord), "device {} is not local", device_coord);
    const ChipId chip = mesh_device.impl().get_device(device_coord)->id();
    // The MetalContext that owns mesh_device (not the default context, which may be another cluster).
    auto& context = mesh_device.impl().metal_context();
    const auto& cluster = context.get_cluster();
    const auto& soc = cluster.get_soc_desc(chip);
    std::vector<NocEndpoint> out;
    if (soc.arch != tt::ARCH::BLACKHOLE) {
        return out;
    }

    if (o.dram) {
        TT_FATAL(
            !context.hal().has_programmable_core_type(HalProgrammableCoreType::DRAM),
            "Other GDDR NIUs are in stream mode while DRISC firmware runs: reset the chip and set "
            "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0");
        for (const auto& core : soc.get_cores(CoreType::DRAM, CoordSystem::NOC0)) {
            NocEndpoint e = endpoint(EndpointKind::DRAM, soc, core);
            std::tie(e.index, e.subchannel) = soc.get_dram_channel_for_core(core, CoordSystem::NOC0);
            // Skip the NOC where this is the channel's preferred NIU (the test covers that already), and NOC1 at
            // the channel's NOC0 endpoint: CMFW reads DRAM telemetry there over NOC0, and both NOCs at one
            // endpoint can hang the chip (SYS-1419).
            const uint8_t preferred = soc.get_dram_endpoint_noc_mask(e.xy);
            e.nocs = {!(preferred & 1), !(preferred & 3)};
            for (uint32_t noc = 0; noc < 2; noc++) {
                if (e.nocs[noc]) {
                    const uint32_t cfg = read_reg(cluster, chip, core, NIU_CFG_0[noc]);
                    TT_FATAL(
                        (cfg >> NIU_CFG_0_AXI_SUBORDINATE_ENABLE) & 1,
                        "GDDR NIU at {} is still in stream mode from an earlier DRISC run: reset the chip",
                        e.noc0);
                }
            }
            if (e.nocs[0] || e.nocs[1]) {
                out.push_back(std::move(e));
            }
        }
    }

    // The host cannot reach a remote chip's PCIe, ARC or L2CPU registers directly, and its PCIe tile has no host link.
    if (cluster.get_associated_mmio_device(chip) != chip) {
        return out;
    }

    if (o.pcie != Use::OFF) {
        constexpr auto slow_dispatch_reason =
            "PCIe destinations need TT_METAL_SLOW_DISPATCH_MODE=1: fast dispatch keeps its queues in host channel 0";
        if (context.rtoptions().get_fast_dispatch()) {
            refuse(o.pcie, slow_dispatch_reason);
        } else if (o.packet_bytes > 16384) {  // a batched PCIe write must not split into several bursts
            refuse(o.pcie, "PCIe destinations need NOC_TEST_PACKET_SIZE of at most 16384");
        } else if (
            cluster.get_num_host_channels(chip) == 0 ||
            uint64_t(PCIE_OFFSET) + o.region_bytes > cluster.get_host_channel_size(chip, 0)) {
            refuse(o.pcie, fmt::format("host channel 0 of chip {} is too small for the PCIe destination", chip));
        } else if (const auto cores = soc.get_cores(CoreType::PCIE, CoordSystem::NOC0); !cores.empty()) {
            // get_cores leaves out the PCIe tile that is not in endpoint mode.
            NocEndpoint e = endpoint(EndpointKind::PCIE, soc, cores.front());
            e.address = PCIE_OFFSET;
            out.push_back(std::move(e));
        }
    }

    const bool watcher = context.rtoptions().get_watcher_enabled();
    constexpr auto watcher_reason =
        "ARC and X280 destinations need the watcher off: its NOC sanitizer rejects those tiles";
    const auto arcs = soc.get_cores(CoreType::ARC, CoordSystem::NOC0);
    if (o.arc != Use::OFF && !arcs.empty()) {
        if (watcher) {
            refuse(o.arc, watcher_reason);
        } else {
            // Read 64 B-aligned words from inside the telemetry table's tag list.
            const uint32_t table = read_reg(cluster, chip, arcs.front(), ARC_TELEMETRY_TABLE_PTR);
            const uint32_t entries = table ? read_words(cluster, chip, arcs.front(), uint64_t(table) + 4, 4).at(0) : 0;
            NocEndpoint e = endpoint(EndpointKind::ARC, soc, arcs.front());
            e.address = (table + READ_ONLY_BYTES - 1) / READ_ONLY_BYTES * READ_ONLY_BYTES;
            if (table && entries <= 4096 &&
                uint64_t(e.address) + READ_ONLY_BYTES <= uint64_t(table) + 8 + 4ull * entries) {
                e.expected = read_words(cluster, chip, arcs.front(), e.address, READ_ONLY_BYTES);
                out.push_back(std::move(e));
            } else {
                refuse(
                    o.arc,
                    fmt::format(
                        "chip {} has no ARC telemetry table to read (table {:#x}, {} entries)", chip, table, entries));
            }
        }
    }

    const auto l2cpus = soc.get_cores(CoreType::L2CPU, CoordSystem::NOC0);
    if (o.l2cpu != Use::OFF && !l2cpus.empty()) {
        if (watcher) {
            refuse(o.l2cpu, watcher_reason);
        } else if (o.packet_bytes % 64 != 0 || o.packet_bytes > 4096) {
            // Whole 64 B lines (LIM ECC), and no 16 KB writes, which can hang an L2CPU tile.
            refuse(o.l2cpu, "X280 destinations need NOC_TEST_PACKET_SIZE of at most 4096, in multiples of 64");
        } else if (const uint32_t reset = arcs.empty() ? 0xFF : read_reg(cluster, chip, arcs.front(), ARC_L2CPU_RESET);
                   (reset & 0xF0) != 0) {
            refuse(
                o.l2cpu,
                fmt::format(
                    "X280 cores of chip {} are running (L2CPU reset {:#x}); their LIM is only free while every tile is "
                    "held in reset",
                    chip,
                    reset));
        } else {
            for (size_t i = 0; i < l2cpus.size(); i++) {
                const uint32_t ways = read_reg(cluster, chip, l2cpus[i], L2CPU_L3_WAY_ENABLE) & 0xF;
                const uint32_t lim_end = L2CPU_LIM_BASE + (15 - ways) * 128 * 1024;
                NocEndpoint e = endpoint(EndpointKind::L2CPU, soc, l2cpus[i]);
                e.index = static_cast<int>(i);
                e.address = L2CPU_LIM_FREE;
                if (uint64_t(e.address) + o.region_bytes > lim_end) {
                    refuse(
                        o.l2cpu,
                        fmt::format("X280 tile {} of chip {} has LIM only up to {:#x}", e.noc0, chip, lim_end));
                    continue;
                }
                out.push_back(std::move(e));
            }
        }
    }
    return out;
}

void host_multicast_write(
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& device_coord,
    CoreCoord logical_start,
    CoreCoord logical_end,
    uint64_t address,
    const std::vector<uint32_t>& words,
    uint8_t noc) {
    TT_FATAL(mesh_device.impl().is_local(device_coord), "device {} is not local", device_coord);
    auto* device = mesh_device.impl().get_device(device_coord);
    const ChipId chip = device->id();
    // The MetalContext that owns mesh_device (not the default context, which may be another cluster).
    const auto& cluster = mesh_device.impl().metal_context().get_cluster();
    TT_FATAL(cluster.get_associated_mmio_device(chip) == chip, "chip {} has no PCIe link of its own", chip);
    TT_FATAL(
        !words.empty() && address % sizeof(uint32_t) == 0, "a host multicast needs words at a 4-byte aligned address");
    TT_FATAL(noc < 2, "NOC {} does not exist", noc);
    const CoreCoord grid = device->compute_with_storage_grid_size();
    TT_FATAL(
        logical_start.x <= logical_end.x && logical_start.y <= logical_end.y && logical_end.x < grid.x &&
            logical_end.y < grid.y,
        "host multicast rectangle {} to {} is outside the {} worker grid or wraps around",
        logical_start,
        logical_end,
        grid);
    std::set<CoreCoord> cores;
    for (uint32_t y = logical_start.y; y <= logical_end.y; y++) {
        for (uint32_t x = logical_start.x; x <= logical_end.x; x++) {
            cores.insert(device->virtual_core_from_logical_core(CoreCoord(x, y), CoreType::WORKER));
        }
    }
    CoreCoord start = device->virtual_core_from_logical_core(logical_start, CoreType::WORKER);
    CoreCoord end = device->virtual_core_from_logical_core(logical_end, CoreType::WORKER);
    if (noc == 1) {  // NOC1 runs from the high corner, as kernels' NOC1 multicasts swap it (dataflow_api.h)
        std::swap(start, end);
    }
    const tt::umd::NocIdSwitcher selected(noc == 0 ? tt::umd::NocId::NOC0 : tt::umd::NocId::NOC1);
    cluster.noc_multicast_write(words.data(), words.size() * sizeof(uint32_t), chip, start, end, address);
    cluster.l1_barrier(chip, cores);
}

}  // namespace tt::tt_metal::experimental::noc_test
