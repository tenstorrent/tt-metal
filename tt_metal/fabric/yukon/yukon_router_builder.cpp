// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/yukon/yukon_router_builder.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <string>

#include <tt-metalium/device.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "tt_metal/fabric/hw/inc/yukon/descriptor_pool.hpp"

namespace tt::tt_fabric::yukon {

namespace {

using tt::tt_metal::CoreCoord;
namespace exp = tt::tt_metal::experimental;

constexpr uint32_t kAlign = 64;
constexpr uint32_t kHeaderSlotBytes = 64;
constexpr uint32_t kMaxSlotsPerWorker = 8;
constexpr uint32_t kRouterVarargs = 11;
// RouterCore object (staging, tracker, pool bookkeeping); the kernel checks sizeof(Core) against it.
constexpr uint32_t kRouterCoreStorageBytes = 64 * 1024;
constexpr uint32_t kSoftDmaVarargs = 4;
constexpr const char* kRouterKernel = "tt_metal/fabric/impl/kernels/yukon/yukon_fabric_router.cpp";
constexpr const char* kSoftDmaKernel = "tt_metal/fabric/impl/kernels/yukon/yukon_soft_dma.cpp";

// Worker L1 layout, relative to the unreserved base.
constexpr uint32_t kWorkerSlotFreeOffset = 0;
constexpr uint32_t kWorkerTxnCountersOffset = kAlign;
constexpr uint32_t kWorkerScratchOffset = kWorkerTxnCountersOffset + 16 * 4;
constexpr uint32_t kWorkerUserOffset = 4096;

uint32_t align_up(uint32_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

uint32_t unreserved_base() {
    return tt::tt_metal::MetalContext::instance().hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);
}

template <typename T>
void write_l1(tt::tt_metal::IDevice* device, const CoreCoord& core, uint32_t addr, const T& value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    TT_FATAL(
        tt::tt_metal::detail::WriteToDeviceL1(device, core, addr, std::span<const uint8_t>(bytes, sizeof(T))),
        "Yukon builder: L1 write failed");
}

void zero_l1(tt::tt_metal::IDevice* device, const CoreCoord& core, uint32_t addr, uint32_t size) {
    std::vector<uint8_t> zeros(size, 0);
    TT_FATAL(
        tt::tt_metal::detail::WriteToDeviceL1(device, core, addr, std::span<const uint8_t>(zeros)),
        "Yukon builder: L1 write failed");
}

// DE L1 layout, identical on every DE.
struct DeLayout {
    uint32_t teardown, status, config, workers, published, table, shared, pool, bounce, inbound, core, end;
};

DeLayout make_de_layout(uint32_t base, uint32_t num_workers, uint32_t slots_per_worker) {
    DeLayout l{};
    uint32_t p = align_up(base);
    auto take = [&](uint32_t bytes) {
        const uint32_t at = p;
        p = align_up(p + bytes);
        return at;
    };
    l.teardown = take(sizeof(uint32_t));
    l.status = take(sizeof(ErrorStatusBlock));
    l.config = take(sizeof(RouterConfig));
    l.workers = take(sizeof(WorkerRecord) * num_workers);
    l.published = take(sizeof(uint32_t) * num_workers);
    l.table = take(sizeof(AddressTable));
    l.shared = take(sizeof(SoftDmaShared));
    l.pool = take(sizeof(DescriptorPoolStorage));
    l.bounce = take(kMaxChunkBytes);
    l.inbound = take(kHeaderSlotBytes * num_workers * slots_per_worker);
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
    TT_FATAL(num_modules > 0 && num_modules <= kMaxModules, "Yukon mock: bad module count {}", num_modules);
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

YukonRouterBuildResult build_yukon_router(
    tt::tt_metal::IDevice* device, MockModuleAxis axis, uint32_t num_modules, bool common_queue_enabled) {
    TT_FATAL(
        num_modules >= 2 && num_modules <= max_mock_modules(device, axis),
        "Yukon mock: {} modules does not fit the grid",
        num_modules);
    const uint32_t per_module = cores_per_module(device, axis);
    TT_FATAL(per_module >= 2, "Yukon mock: a module needs a DE and at least one worker");
    const uint32_t num_workers = per_module - 1;

    const uint32_t base = unreserved_base();
    // Size slots first from a fixed budget, then lay out with that count.
    constexpr uint32_t kInboundBudget = 16 * 1024;
    const uint32_t slots =
        std::min(kMaxSlotsPerWorker, pick_slots_per_worker(kInboundBudget, num_workers, kHeaderSlotBytes));
    TT_FATAL(slots > 0, "Yukon mock: no inbound slots fit");
    const DeLayout l = make_de_layout(base, num_workers, slots);
    TT_FATAL(
        l.end <= device->l1_size_per_core(), "Yukon mock: DE layout ends at {:#x}, past L1", l.end);

    YukonRouterBuildResult result{};
    result.axis = axis;
    result.status_addr = l.status;
    result.teardown_addr = l.teardown;
    result.shared_addr = l.shared;
    result.worker_user_base = base + kWorkerUserOffset;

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

    exp::KernelSpec router_spec{
        .unique_id = exp::KernelSpecName{"yukon_router"},
        .source = std::filesystem::path(kRouterKernel),
        .num_threads = 1,
        .hw_config = exp::DataMovementGen2Config{},
    };
    router_spec.advanced_options.num_runtime_varargs = kRouterVarargs;
    exp::KernelSpec dma_spec{
        .unique_id = exp::KernelSpecName{"yukon_soft_dma"},
        .source = std::filesystem::path(kSoftDmaKernel),
        .num_threads = 1,
        .hw_config = exp::DataMovementGen2Config{},
    };
    dma_spec.advanced_options.num_runtime_varargs = kSoftDmaVarargs;
    if (tt::tt_metal::MetalContext::instance().rtoptions().get_simulator_enabled()) {
        // TODO(yukon-ttsim-inline-write): sim-only replacement of NoC inline writes; never set for hardware.
        dma_spec.compiler_options.defines["YUKON_TTSIM_INLINE_WRITE_WORKAROUND"] = "1";
    }

    exp::KernelRunArgs router_args{.kernel = router_spec.unique_id};
    exp::KernelRunArgs dma_args{.kernel = dma_spec.unique_id};
    std::set<CoreRange> de_ranges;

    for (uint32_t m = 0; m < num_modules; m++) {
        YukonModuleDe de{};
        de.logical = module_core(axis, m, 0);
        de.noc = device->worker_core_from_logical_core(de.logical);

        std::vector<WorkerRecord> records(num_workers);
        for (uint32_t w = 0; w < num_workers; w++) {
            YukonWorkerConnection conn{};
            conn.logical = module_core(axis, m, w + 1);
            conn.noc = device->worker_core_from_logical_core(conn.logical);
            conn.router_noc = de.noc;
            conn.slots_per_worker = slots;
            conn.first_slot_addr = l.inbound + w * slots * kHeaderSlotBytes;
            conn.published_addr = l.published + w * sizeof(uint32_t);
            conn.slot_free_addr = base + kWorkerSlotFreeOffset;
            conn.txn_counter_base = base + kWorkerTxnCountersOffset;
            conn.scratch_addr = base + kWorkerScratchOffset;
            zero_l1(device, conn.logical, base, kWorkerUserOffset);
            records[w] = WorkerRecord{
                .noc_x = static_cast<uint8_t>(conn.noc.x),
                .noc_y = static_cast<uint8_t>(conn.noc.y),
                .txn_counter_base = conn.txn_counter_base,
                .first_slot = static_cast<uint16_t>(w * slots),
                .num_slots = static_cast<uint8_t>(slots),
            };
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
            "Yukon builder: L1 write failed");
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
            base + kWorkerSlotFreeOffset,
            l.core,
            kRouterCoreStorageBytes};
        dma_args.advanced_options.runtime_varargs[de.logical] = {l.shared, l.bounce, l.table, l.teardown};
        de_ranges.insert(CoreRange(de.logical, de.logical));
        result.modules.push_back(std::move(de));
    }

    // Two DM kernels in one work unit occupy two distinct DM cores of each pretend DE.
    result.work_units.push_back(exp::WorkUnitSpec{
        .name = "yukon_de",
        .kernels = {router_spec.unique_id, dma_spec.unique_id},
        .target_nodes = CoreRangeSet(de_ranges),
    });
    result.kernels.push_back(std::move(router_spec));
    result.kernels.push_back(std::move(dma_spec));
    result.run_args.push_back(std::move(router_args));
    result.run_args.push_back(std::move(dma_args));
    return result;
}

RouterStatus read_yukon_router_status(
    tt::tt_metal::IDevice* device, const YukonRouterBuildResult& build, uint32_t module) {
    ErrorStatusBlock block{};
    std::vector<uint8_t> bytes(sizeof(block));
    TT_FATAL(
        tt::tt_metal::detail::ReadFromDeviceL1(
            device, build.modules.at(module).logical, build.status_addr, std::span<uint8_t>(bytes)),
        "Yukon builder: L1 read failed");
    std::memcpy(&block, bytes.data(), sizeof(block));
    return block.halted != 0 ? block.status : RouterStatus::Ok;
}

uint32_t read_yukon_mock_fault(tt::tt_metal::IDevice* device, const YukonRouterBuildResult& build, uint32_t module) {
    std::vector<uint8_t> bytes(sizeof(uint32_t));
    TT_FATAL(
        tt::tt_metal::detail::ReadFromDeviceL1(
            device,
            build.modules.at(module).logical,
            build.shared_addr + offsetof(SoftDmaShared, mock_fault),
            std::span<uint8_t>(bytes)),
        "Yukon builder: L1 read failed");
    uint32_t v = 0;
    std::memcpy(&v, bytes.data(), sizeof(v));
    return v;
}

}  // namespace tt::tt_fabric::yukon
