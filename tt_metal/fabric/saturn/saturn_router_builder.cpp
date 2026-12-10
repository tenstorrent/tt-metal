// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/saturn/saturn_router_builder.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <span>
#include <string>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "tt_metal/fabric/hw/inc/saturn/descriptor_pool.hpp"
#include "tt_metal/fabric/hw/inc/saturn/router_core.hpp"

namespace tt::tt_fabric::saturn {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

constexpr uint32_t kAlign = 64;
constexpr uint32_t kMaxSlotsPerWorker = 8;
// Router storage budget for inbound slots plus their staging entries (see the sizing note in the header).
constexpr uint32_t kInboundBudget = 24 * 1024;
constexpr uint32_t kRouterVarargs = 10;
// RouterCore object (staging, tracker, pool bookkeeping); the kernel checks sizeof(Core) against it.
constexpr uint32_t kRouterCoreStorageBytes = 64 * 1024;
constexpr uint32_t kSoftDmaVarargs = 4;
constexpr const char* kRouterKernel = "tt_metal/fabric/impl/kernels/saturn/saturn_fabric_router.cpp";
constexpr const char* kSoftDmaKernel = "tt_metal/fabric/impl/kernels/saturn/saturn_soft_dma.cpp";

// First worker L1 offset (from the unreserved base) the caller may use on cores that run no program buffers.
constexpr uint32_t kWorkerUserOffset = 4096;

uint32_t tensix_l1_addr(tt::tt_metal::HalL1MemAddrType type) {
    return tt::tt_metal::MetalContext::instance().hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, type);
}

uint32_t tensix_l1_size(tt::tt_metal::HalL1MemAddrType type) {
    return tt::tt_metal::MetalContext::instance().hal().get_dev_size(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, type);
}

uint32_t unreserved_base() {
    return tt::tt_metal::MetalContext::instance().hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);
}

template <typename T>
void write_l1(tt::tt_metal::IDevice* device, const CoreCoord& core, uint32_t addr, const T& value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    TT_FATAL(
        tt::tt_metal::detail::WriteToDeviceL1(device, core, addr, std::span<const uint8_t>(bytes, sizeof(T))),
        "Saturn builder: L1 write failed");
}

void zero_l1(tt::tt_metal::IDevice* device, const CoreCoord& core, uint32_t addr, uint32_t size) {
    std::vector<uint8_t> zeros(size, 0);
    TT_FATAL(
        tt::tt_metal::detail::WriteToDeviceL1(device, core, addr, std::span<const uint8_t>(zeros)),
        "Saturn builder: L1 write failed");
}

// DE L1 layout, identical on every DE.
struct DeLayout {
    uint32_t teardown, status, config, workers, published, table, shared, pool, bounce, inbound, core, end;
};

DeLayout make_de_layout(uint32_t base, uint32_t num_workers, uint32_t slots_per_worker) {
    DeLayout l{};
    uint32_t p = tt::round_up(base, kAlign);
    auto take = [&](uint32_t bytes) {
        const uint32_t at = p;
        p = tt::round_up(p + bytes, kAlign);
        return at;
    };
    l.teardown = take(sizeof(uint32_t));
    l.status = take(sizeof(ErrorStatusBlock));
    l.config = take(sizeof(RouterConfig));
    l.workers = take(sizeof(WorkerRecord) * num_workers);
    l.published = take(kPublishCounterStride * num_workers);
    l.table = take(sizeof(AddressTable));
    l.shared = take(sizeof(SoftDmaShared));
    l.pool = take(sizeof(DescriptorPoolStorage));
    l.bounce = take(kMaxChunkBytes);
    l.inbound = take(kInboundSlotBytes * num_workers * slots_per_worker);
    l.core = take(kRouterCoreStorageBytes);
    l.end = p;
    return l;
}

uint8_t single_cluster(uint8_t, uint8_t) { return 0; }

// Logical core of module m, position i along it (i = 0 is the pretend DE).
CoreCoord module_core(MockModuleAxis axis, uint32_t module, uint32_t i) {
    return axis == MockModuleAxis::Column ? CoreCoord{module, i} : CoreCoord{i, module};
}

uint32_t cores_per_module(tt::tt_metal::IDevice* device, MockModuleAxis axis) {
    const CoreCoord grid = device->compute_with_storage_grid_size();
    return axis == MockModuleAxis::Column ? grid.y : grid.x;
}

}  // namespace

uint32_t max_mock_modules(tt::tt_metal::IDevice* device, MockModuleAxis axis) {
    const CoreCoord grid = device->compute_with_storage_grid_size();
    return std::min<uint32_t>(kMaxModules, axis == MockModuleAxis::Column ? grid.x : grid.y);
}

AddressTable make_mock_address_table(uint32_t num_modules) {
    TT_FATAL(num_modules > 0 && num_modules <= kMaxModules, "Saturn mock: bad module count {}", num_modules);
    AddressTable table{};
    for (uint32_t m = 0; m < kMaxModules; m++) {
        for (uint32_t c = 0; c < kMaxClustersPerModule; c++) {
            table.base[m][c] = uint64_t(m * kMaxClustersPerModule + c) * kMockCoreWindowSpan;
        }
    }
    // Past every normal window, so mock_decode_bar's normal-window pass can never claim an atomic address.
    table.atomics_offset = uint64_t(kMaxModules * kMaxClustersPerModule) * kMockCoreWindowSpan;
    table.valid_module_mask = static_cast<uint8_t>((1u << num_modules) - 1u);
    return table;
}

ClusterOfNoc mock_cluster_of_noc(MockModuleAxis) { return single_cluster; }

std::map<std::string, std::string> saturn_worker_defines() {
    return {{"SATURN_FABRIC_WORKER", "1"}, {"FABRIC_ALL_TO_ALL", "1"}};
}

SaturnRouterBuildResult build_saturn_router(
    tt::tt_metal::IDevice* device,
    MockModuleAxis axis,
    uint32_t num_modules,
    bool common_queue_enabled,
    LogicalTopology topology) {
    TT_FATAL(
        num_modules >= 2 && num_modules <= max_mock_modules(device, axis),
        "Saturn mock: {} modules does not fit the grid",
        num_modules);
    if (topology.num_nodes == 0) {
        topology = line_topology(num_modules, /*ring=*/false);
    }
    TT_FATAL(
        is_valid_topology(topology) && topology.num_nodes == num_modules,
        "Saturn mock: logical shape {} x {} (wrap {:#x}) does not describe {} modules",
        topology.ns_dim,
        topology.ew_dim,
        topology.wrap,
        num_modules);
    const uint32_t per_module = cores_per_module(device, axis);
    TT_FATAL(per_module >= 2, "Saturn mock: a module needs a DE and at least one worker");
    // R14: every sender DM gets a dedicated router queue. The Metal 2.0 DM solver does not tell the host which DM a
    // worker kernel lands on, so each worker core gets one queue per DM (indexed by RISC id, like the per-RISC
    // transaction counter banks).
    const uint32_t conn_region = tensix_l1_addr(tt::tt_metal::HalL1MemAddrType::T6_NEO_WORKER_CONNECTIONS);
    const uint32_t txn_region = tensix_l1_addr(tt::tt_metal::HalL1MemAddrType::T6_NEO_WORKER_TXN_COUNTERS);
    const uint32_t dms_per_core =
        tensix_l1_size(tt::tt_metal::HalL1MemAddrType::T6_NEO_WORKER_CONNECTIONS) / sizeof(SaturnWorkerConnectionL1);
    TT_FATAL(conn_region != 0 && txn_region != 0 && dms_per_core > 0, "Saturn: arch has no worker connection region");
    // Per-RISC counter bank size, derived from the HAL (MEM_FABRIC_TXN_COUNTERS_STRIDE): ids x 16 B each.
    const uint32_t txn_counters_stride =
        tensix_l1_size(tt::tt_metal::HalL1MemAddrType::T6_NEO_WORKER_TXN_COUNTERS) / dms_per_core;
    TT_FATAL(txn_counters_stride % kTxnCounterBytes == 0, "Saturn: txn counter bank is not a multiple of 16 B");
    const uint32_t num_worker_cores = per_module - 1;
    const uint32_t num_workers = num_worker_cores * dms_per_core;
    TT_FATAL(
        num_workers <= kMaxRouterWorkers,
        "Saturn mock: {} senders exceed the router's limit of {}",
        num_workers,
        kMaxRouterWorkers);

    const uint32_t base = unreserved_base();
    // Size slots first from a fixed budget, then lay out with that count. Each slot costs its inbound header slot
    // plus its staging entry in the RouterCore.
    const uint32_t slots = std::min(
        {kMaxSlotsPerWorker,
         pick_slots_per_worker(kInboundBudget, num_workers, kInboundSlotBytes, sizeof(RouterStagedEntry)),
         kDeRouterMaxInboundSlots / num_workers});
    TT_FATAL(slots > 0, "Saturn mock: no inbound slots fit");
    const DeLayout l = make_de_layout(base, num_workers, slots);
    TT_FATAL(l.end <= device->l1_size_per_core(), "Saturn mock: DE layout ends at {:#x}, past L1", l.end);

    SaturnRouterBuildResult result{};
    result.axis = axis;
    result.status_addr = l.status;
    result.teardown_addr = l.teardown;
    result.shared_addr = l.shared;
    result.worker_user_base = base + kWorkerUserOffset;
    result.worker_txn_counters_addr = txn_region;
    result.worker_txn_counters_bytes = tensix_l1_size(tt::tt_metal::HalL1MemAddrType::T6_NEO_WORKER_TXN_COUNTERS);

    const AddressTable table = make_mock_address_table(num_modules);

    // Node id = module index; node n uses queue n (distinct per node).
    NodeRouteTable routes{};
    routes.valid_node_mask = (1u << num_modules) - 1u;
    for (uint32_t n = 0; n < num_modules; n++) {
        routes.queue_of_node[n] = static_cast<uint8_t>(n);
        routes.module_of_node[n] = static_cast<uint8_t>(n);
    }

    SoftDmaShared shared_init{};
    shared_init.module_axis = axis;
    for (uint32_t m = 0; m < num_modules; m++) {
        const CoreCoord noc = device->worker_core_from_logical_core(module_core(axis, m, 0));
        shared_init.module_index[m] = static_cast<uint8_t>(axis == MockModuleAxis::Column ? noc.x : noc.y);
    }

    tt::tt_metal::KernelSpec router_spec{
        .unique_id = tt::tt_metal::KernelSpecName{"saturn_router"},
        .source = std::filesystem::path(kRouterKernel),
        .num_threads = 1,
        .hw_config = tt::tt_metal::DataMovementHardwareConfig{},
    };
    router_spec.advanced_options.num_runtime_varargs = kRouterVarargs;
    tt::tt_metal::KernelSpec dma_spec{
        .unique_id = tt::tt_metal::KernelSpecName{"saturn_soft_dma"},
        .source = std::filesystem::path(kSoftDmaKernel),
        .num_threads = 1,
        .hw_config = tt::tt_metal::DataMovementHardwareConfig{},
    };
    dma_spec.advanced_options.num_runtime_varargs = kSoftDmaVarargs;
    if (tt::tt_metal::MetalContext::instance().rtoptions().get_simulator_enabled()) {
        // TODO(saturn-ttsim-inline-write): sim-only replacement of NoC inline writes; never set for hardware.
        dma_spec.compiler_options.defines["SATURN_TTSIM_INLINE_WRITE_WORKAROUND"] = "1";
    }

    tt::tt_metal::KernelRunArgs router_args{.kernel = router_spec.unique_id};
    tt::tt_metal::KernelRunArgs dma_args{.kernel = dma_spec.unique_id};
    std::set<CoreRange> de_ranges;

    for (uint32_t m = 0; m < num_modules; m++) {
        SaturnModuleDe de{};
        de.logical = module_core(axis, m, 0);
        de.noc = device->worker_core_from_logical_core(de.logical);

        std::vector<WorkerRecord> records(num_workers);
        for (uint32_t c = 0; c < num_worker_cores; c++) {
            SaturnWorkerConnection conn{};
            conn.logical = module_core(axis, m, c + 1);
            conn.noc = device->worker_core_from_logical_core(conn.logical);
            conn.router_noc = de.noc;
            std::vector<SaturnWorkerConnectionL1> conn_records(dms_per_core);
            for (uint32_t risc = 0; risc < dms_per_core; risc++) {
                const uint32_t w = c * dms_per_core + risc;
                conn_records[risc] = SaturnWorkerConnectionL1{
                    .valid = kSaturnWorkerConnectionValid,
                    .router_noc_x = static_cast<uint16_t>(de.noc.x),
                    .router_noc_y = static_cast<uint16_t>(de.noc.y),
                    .slot_base = l.inbound + w * slots * kInboundSlotBytes,
                    .num_slots = slots,
                    .free_slots = 0,
                    .slot_size = kInboundSlotBytes,
                    .publish_counter = static_cast<uint32_t>(l.published + w * kPublishCounterStride),
                    .published = 0,
                    .local_node = m,
                    .num_nodes = topology.num_nodes,
                    .mesh_ew_dim = topology.ew_dim,
                    .mesh_ns_dim = topology.ns_dim,
                    .mesh_wrap = topology.wrap,
                    .reserved = {},
                    .header_staging = {},
                };
                records[w] = WorkerRecord{
                    .noc_x = static_cast<uint8_t>(conn.noc.x),
                    .noc_y = static_cast<uint8_t>(conn.noc.y),
                    .txn_counter_base = txn_region + risc * txn_counters_stride,
                    .first_slot = static_cast<uint16_t>(w * slots),
                    .num_slots = static_cast<uint8_t>(slots),
                    .free_slots_addr = static_cast<uint32_t>(
                        conn_region + risc * sizeof(SaturnWorkerConnectionL1) +
                        offsetof(SaturnWorkerConnectionL1, free_slots)),
                };
            }
            TT_FATAL(
                tt::tt_metal::detail::WriteToDeviceL1(
                    device,
                    conn.logical,
                    conn_region,
                    std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t*>(conn_records.data()),
                        conn_records.size() * sizeof(SaturnWorkerConnectionL1))),
                "Saturn builder: L1 write failed");
            de.workers.push_back(conn);
        }
        RouterConfig config{};
        config.routes = routes;
        config.routes.local_node = static_cast<uint8_t>(m);
        config.num_workers = static_cast<uint8_t>(num_workers);
        config.slots_per_worker = static_cast<uint8_t>(slots);
        config.inbound_base = l.inbound;
        config.staging_base = 0;  // staging lives in the router kernel's own memory
        config.address_table_base = l.table;
        config.status_base = l.status;
        config.common_queue_enabled = common_queue_enabled;
        config.max_chunk_bytes = kMaxChunkBytes;

        zero_l1(device, de.logical, l.teardown, l.core - l.teardown);
        write_l1(device, de.logical, l.config, config);
        TT_FATAL(
            tt::tt_metal::detail::WriteToDeviceL1(
                device,
                de.logical,
                l.workers,
                std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(records.data()), records.size() * sizeof(WorkerRecord))),
            "Saturn builder: L1 write failed");
        write_l1(device, de.logical, l.table, table);
        write_l1(device, de.logical, l.shared, shared_init);

        router_args.advanced_options.runtime_varargs[de.logical] = {
            l.config,
            l.workers,
            l.table,
            l.shared,
            l.status,
            l.teardown,
            l.published,
            l.pool,
            l.core,
            kRouterCoreStorageBytes};
        dma_args.advanced_options.runtime_varargs[de.logical] = {l.shared, l.bounce, l.table, l.teardown};
        de_ranges.insert(CoreRange(de.logical, de.logical));
        result.modules.push_back(std::move(de));
    }

    // Two DM kernels in one work unit occupy two distinct DM cores of each pretend DE.
    result.work_units.push_back(tt::tt_metal::WorkUnitSpec{
        .name = "saturn_de",
        .kernels = {router_spec.unique_id, dma_spec.unique_id},
        .target_nodes = CoreRangeSet(de_ranges),
    });
    result.kernels.push_back(std::move(router_spec));
    result.kernels.push_back(std::move(dma_spec));
    result.run_args.push_back(std::move(router_args));
    result.run_args.push_back(std::move(dma_args));
    return result;
}

RouterStatus read_saturn_router_status(
    tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build, uint32_t module) {
    ErrorStatusBlock block{};
    std::vector<uint8_t> bytes(sizeof(block));
    TT_FATAL(
        tt::tt_metal::detail::ReadFromDeviceL1(
            device, build.modules.at(module).logical, build.status_addr, std::span<uint8_t>(bytes)),
        "Saturn builder: L1 read failed");
    std::memcpy(&block, bytes.data(), sizeof(block));
    return block.halted != 0 ? block.status : RouterStatus::Ok;
}

void raise_saturn_router_teardown(tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build) {
    for (const SaturnModuleDe& de : build.modules) {
        write_l1(device, de.logical, build.teardown_addr, uint32_t{1});
    }
}

uint32_t read_saturn_mock_fault(tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build, uint32_t module) {
    std::vector<uint8_t> bytes(sizeof(uint32_t));
    TT_FATAL(
        tt::tt_metal::detail::ReadFromDeviceL1(
            device,
            build.modules.at(module).logical,
            build.shared_addr + offsetof(SoftDmaShared, mock_fault),
            std::span<uint8_t>(bytes)),
        "Saturn builder: L1 read failed");
    uint32_t v = 0;
    std::memcpy(&v, bytes.data(), sizeof(v));
    return v;
}

void set_saturn_mock_options(
    tt::tt_metal::IDevice* device,
    const SaturnRouterBuildResult& build,
    uint32_t module,
    const SaturnMockOptions& options) {
    const CoreCoord de = build.modules.at(module).logical;
    write_l1(device, de, build.shared_addr + offsetof(SoftDmaShared, inject_error_on_seq), options.inject_error_on_seq);
    write_l1(
        device,
        de,
        build.shared_addr + offsetof(SoftDmaShared, module_relative_cores),
        static_cast<uint32_t>(options.module_relative_cores ? 1 : 0));
    write_l1(device, de, build.shared_addr + offsetof(SoftDmaShared, delay_max_steps), options.delay_max_steps);
    write_l1(device, de, build.shared_addr + offsetof(SoftDmaShared, delay_seed), options.delay_seed);
}

}  // namespace tt::tt_fabric::saturn
