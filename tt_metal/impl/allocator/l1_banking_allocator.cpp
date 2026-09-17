// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "l1_banking_allocator.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <memory>
#include <optional>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bank_manager.hpp"
#include "impl/allocator/bank_layout.hpp"
#include "impl/allocator/banked_region.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/allocator/allocator_types.hpp"
#include <tt-metalium/utils/math.hpp>
#include <impl/dispatch/dispatch_core_manager.hpp>
#include "impl/dispatch/dispatch_core_common.hpp"
#include <llrt/tt_cluster.hpp>
#include "llrt/core_descriptor.hpp"
#include "llrt/hal/tt-2xx/quasar/qa_att_windows.hpp"

namespace tt::tt_metal {

void AllocatorImpl::init_compute_and_storage_l1_bank_manager() {
    TT_FATAL(config_->worker_grid.contains(config_->compute_grid), "Compute grid must be a subset of worker grid");

    // A package with no Tensix cores (e.g. a standalone Mimir) has no worker L1 to partition. The
    // managers still have to exist because every L1 query goes through them, so build them with no
    // banks. Interleaved placement is disabled because zero banks has no modulo implementation.
    if (config_->worker_grid.empty()) {
        set_region(
            BufferType::L1,
            BankedRegion{
                .manager = std::make_unique<BankManager>(
                    BufferType::L1,
                    std::unordered_map<uint32_t, int64_t>{},
                    /*size_bytes=*/0,
                    /*interleaved_address_limit=*/0,
                    config_->l1_alignment,
                    config_->dram_alignment,
                    /*alloc_offset=*/0,
                    /*disable_interleaved=*/true),
                .layout = BankLayout{},
            });
        set_region(
            BufferType::L1_SMALL,
            BankedRegion{
                .manager = std::make_unique<BankManager>(
                    BufferType::L1_SMALL,
                    std::unordered_map<uint32_t, int64_t>{},
                    /*size_bytes=*/0,
                    /*interleaved_address_limit=*/0,
                    config_->l1_alignment,
                    config_->dram_alignment,
                    /*alloc_offset=*/0,
                    /*disable_interleaved=*/true),
                .layout = BankLayout{},
            });
        return;
    }

    uint32_t num_l1_banks = 0;
    for (const auto& core_allocation_type : config_->core_type_from_noc_coord_table) {
        if (core_allocation_type.second == AllocCoreType::ComputeAndStore) {
            num_l1_banks++;
        }
    }

    uint32_t num_l1_small_banks = (config_->l1_small_size > 0) ? num_l1_banks : 0;

    auto logical_to_noc_coord = [this](CoreCoord logical_core) {
        TT_ASSERT(
            config_->worker_log_to_virtual_routing_x.contains(logical_core.x) and
                config_->worker_log_to_virtual_routing_y.contains(logical_core.y),
            "Cannot find log_coord=[.y={}, .x={}] in logical to routing coord lookup tables... invalid AllocatorConfig "
            "setup",
            logical_core.y,
            logical_core.x);
        CoreCoord noc_core({
            static_cast<std::size_t>(config_->worker_log_to_virtual_routing_x.at(logical_core.x)),
            static_cast<std::size_t>(config_->worker_log_to_virtual_routing_y.at(logical_core.y)),
        });
        TT_ASSERT(
            config_->core_type_from_noc_coord_table.contains(noc_core),
            "Cannot find noc-coord=[.y={}, .x={}] in core_type_from_noc_coord_table... invalid AllocatorConfig setup",
            noc_core.y,
            noc_core.x);
        return noc_core;
    };

    // Define the bank assignment here.
    std::vector<uint32_t> shuffled_bank_id = {};
    shuffled_bank_id.reserve(num_l1_banks);
    if (not config_->l1_bank_remap.empty()) {
        TT_ASSERT(
            num_l1_banks == config_->l1_bank_remap.size(),
            "override l1_bank_remap.size()={} which is not equal to the expected expected_num_l1_banks={} from "
            "soc-desc",
            config_->l1_bank_remap.size(),
            num_l1_banks);
        std::copy(config_->l1_bank_remap.begin(), config_->l1_bank_remap.end(), std::back_inserter(shuffled_bank_id));
    } else {
        // randomize remap
        for (uint32_t id = 0; id < num_l1_banks; id++) {
            shuffled_bank_id.push_back(id);
        }
        auto rng = std::default_random_engine(0);
        std::shuffle(std::begin(shuffled_bank_id), std::end(shuffled_bank_id), rng);
    }

    std::unordered_map<uint32_t, int64_t> bank_id_to_bank_offset;
    std::unordered_map<uint32_t, int64_t> small_bank_id_to_bank_offset;
    if (config_->l1_small_size > 0) {
        TT_ASSERT(num_l1_small_banks > 0);
    }

    // If l1_small_size exists, then it gets the top of L1 (offset 0)
    // and the regular L1 region is offset just below it
    BankLayout l1_layout;
    BankLayout l1_small_layout;
    uint32_t bank_id = 0;
    const auto& cores = corerange_to_cores(config_->worker_grid, std::nullopt, true);
    for (const auto& logical_core : cores) {
        CoreCoord noc_core = logical_to_noc_coord(logical_core);

        if (config_->core_type_from_noc_coord_table.at(noc_core) == AllocCoreType::ComputeAndStore) {
            uint32_t remapped_bank_id = shuffled_bank_id[bank_id];
            l1_layout.add_bank(remapped_bank_id, logical_core);
            bank_id_to_bank_offset.insert({remapped_bank_id, 0});
            if (config_->l1_small_size > 0) {
                // Now map the L1-small bank id
                l1_small_layout.add_bank(remapped_bank_id, logical_core);
                small_bank_id_to_bank_offset.insert({remapped_bank_id, 0});
            }
            bank_id++;
        }
    }
    TT_ASSERT(bank_id == shuffled_bank_id.size());
    TT_ASSERT(bank_id_to_bank_offset.size() == num_l1_banks);
    TT_ASSERT(small_bank_id_to_bank_offset.size() == num_l1_small_banks);

    // There is only l1_bank_size bytes available for L1 buffers to be allocated in
    uint64_t l1_bank_size = config_->worker_l1_size - config_->l1_unreserved_base;
    uint64_t interleaved_address_limit = static_cast<uint64_t>(config_->worker_l1_size - l1_bank_size);
    uint64_t allocatable_l1_size =
        static_cast<uint64_t>(config_->worker_l1_size) - config_->l1_unreserved_base - config_->l1_small_size;
    // Assuming top down allocation for L1 buffers so the allocatable memory space is the top l1_bank_size bytes of L1
    BankManager::AllocatorDependencies l1_deps;
    if (config_->allocator_mode == AllocatorMode::HYBRID) {
        // Build per-core dependency graph (N+1 allocators: lockstep + per-bank)
        using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
        std::unordered_map<AllocatorID, ttsl::SmallVector<AllocatorID>> deps_map;
        ttsl::SmallVector<AllocatorID> lockstep_deps;
        for (uint32_t i = 1; i <= num_l1_banks; i++) {
            lockstep_deps.push_back(AllocatorID{i});
            deps_map[AllocatorID{i}] = {AllocatorID{0}};
        }
        deps_map[AllocatorID{0}] = lockstep_deps;
        l1_deps = BankManager::AllocatorDependencies{deps_map};
    }
    set_region(
        BufferType::L1,
        BankedRegion{
            .manager = std::make_unique<BankManager>(
                BufferType::L1,
                bank_id_to_bank_offset,
                allocatable_l1_size,
                interleaved_address_limit,
                config_->l1_alignment,
                config_->dram_alignment,
                config_->l1_unreserved_base,
                config_->disable_interleaved,
                l1_deps),
            .layout = std::move(l1_layout),
        });
    log_debug(
        tt::LogMetal,
        "Configured partition params: worker_l1_size:0x{:X}, "
        "l1_unreserved_base:0x{:X}, l1_small_size:0x{:X}, disable_interleaved:{}, l1_alignment:{}, dram_alignment:{}",
        config_->worker_l1_size,
        config_->l1_unreserved_base,
        config_->l1_small_size,
        config_->disable_interleaved,
        config_->l1_alignment,
        config_->dram_alignment);

    uint64_t small_interleaved_address_limit = config_->worker_l1_size - config_->l1_small_size;
    uint64_t small_alloc_offset = config_->l1_unreserved_base + allocatable_l1_size;
    log_debug(
        tt::LogMetal,
        "Derived partition params: l1_bank_size:0x{:X}, "
        "interleaved_address_limit:0x{:X}, "
        "allocatable_l1_size:0x{:X}, small_interleaved_address_limit:0x{:X}, small_alloc_offset:0x{:X}",
        l1_bank_size,
        interleaved_address_limit,
        allocatable_l1_size,
        small_interleaved_address_limit,
        small_alloc_offset);
    TT_ASSERT(
        (config_->l1_unreserved_base + config_->l1_small_size) <= config_->worker_l1_size,
        "L1 small region extends past L1 size");
    // Present even with l1_small_size == 0, as a region without banks.
    set_region(
        BufferType::L1_SMALL,
        BankedRegion{
            .manager = std::make_unique<BankManager>(
                BufferType::L1_SMALL,
                small_bank_id_to_bank_offset,
                config_->l1_small_size,
                small_interleaved_address_limit,
                config_->l1_alignment,
                config_->dram_alignment,
                small_alloc_offset,
                config_->disable_interleaved),
            .layout = std::move(l1_small_layout),
        });
}

L1BankingAllocator::L1BankingAllocator(const AllocatorConfig& alloc_config) : AllocatorImpl(alloc_config) {
    this->init_one_bank_per_channel();
    this->init_compute_and_storage_l1_bank_manager();
    this->validate_bank_assignments();
}

AllocatorConfig L1BankingAllocator::generate_config(
    dispatch_core_manager& dispatch_core_manager,
    MetalEnvImpl& env,
    ChipId device_id,
    uint8_t num_hw_cqs,
    size_t l1_small_size,
    size_t trace_region_size,
    size_t worker_l1_unreserved_start,
    BankMapping l1_bank_remap) {
    const auto& cluster = env.get_cluster();
    const auto& hal = env.get_hal();
    const metal_SocDescriptor& soc_desc = cluster.get_soc_desc(device_id);
    const auto& dispatch_core_config = dispatch_core_manager.get_dispatch_core_config();
    CoreType dispatch_core_type = resolve_dispatch_core_type(env, device_id, dispatch_core_config);
    // Construct allocator config from soc_desc
    // Take max alignment to satisfy NoC rd/wr constraints
    // Tensix/Eth -> PCIe/DRAM src and dst addrs must be L1_ALIGNMENT aligned
    // PCIe/DRAM -> Tensix/Eth src and dst addrs must be DRAM_ALIGNMENT aligned
    // Tensix/Eth <-> Tensix/Eth src and dst addrs must be L1_ALIGNMENT aligned
    const auto& logical_size = soc_desc.get_grid_size(CoreType::TENSIX);
    // A package with no Tensix cores (e.g. a standalone Mimir) has no worker L1: leave the worker and
    // compute grids empty and the L1 partition zero-sized so only the DRAM banks get set up. The
    // compute grid comes from the arch-wide core descriptor YAML, which describes Tensix cores this
    // package does not have, so it must not be consulted either.
    const bool has_worker_cores = logical_size.x > 0 && logical_size.y > 0;
    CoreRangeSet worker_grid;
    CoreRangeSet compute_grid;
    uint32_t l1_unreserved_base = 0;
    size_t worker_l1_size = 0;
    size_t aligned_l1_small_size = 0;
    if (has_worker_cores) {
        const auto& compute_size = tt::get_compute_grid_size(env, device_id, num_hw_cqs, dispatch_core_config);
        worker_grid = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(logical_size.x - 1, logical_size.y - 1)));
        compute_grid = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(compute_size.x - 1, compute_size.y - 1)));
        l1_unreserved_base =
            static_cast<uint32_t>(align(worker_l1_unreserved_start, hal.get_alignment(HalMemType::DRAM)));
        worker_l1_size = static_cast<size_t>(soc_desc.worker_l1_size);
        aligned_l1_small_size = align(l1_small_size, hal.get_alignment(HalMemType::DRAM));
    }
    // Under Quasar ATT a DRAM bank cannot be larger than the map's DRAM window, so take the
    // smaller of the descriptor's size and the window (qa_att_windows.hpp).
    uint64_t dram_bank_size = soc_desc.dram_view_size;
    if (hal.get_arch() == tt::ARCH::QUASAR) {
        if (const auto att_map = env.get_rtoptions().get_noc_att_map(); att_map.has_value()) {
            const quasar_att::MapInfo* map_info = quasar_att::find_map(*att_map);
            TT_ASSERT(map_info != nullptr, "Unknown TT_METAL_NOC_ATT map '{}'", *att_map);
            const uint64_t window_limit = quasar_att::dram_window_local_address_limit(*map_info);
            if (env.get_rtoptions().get_simulator_dram_uncapped() && window_limit < dram_bank_size) {
                log_warning(
                    tt::LogMetal,
                    "TT_METAL_NOC_ATT map '{}': its DRAM window caps each DRAM bank at {} MiB although "
                    "TT_METAL_SIMULATOR_DRAM_UNCAPPED is set",
                    *att_map,
                    window_limit >> 20);
            }
            dram_bank_size = std::min<uint64_t>(dram_bank_size, window_limit);
        }
    }
    AllocatorConfig config(
        {.num_dram_channels = static_cast<size_t>(soc_desc.get_num_dram_views()),
         .dram_bank_size = dram_bank_size,
         .dram_bank_offsets = {},
         .dram_unreserved_base = static_cast<uint32_t>(hal.get_dev_addr(HalDramMemAddrType::UNRESERVED)),
         .dram_alignment = hal.get_alignment(HalMemType::DRAM),
         .l1_unreserved_base = l1_unreserved_base,
         .worker_grid = worker_grid,
         .worker_l1_size = worker_l1_size,
         .l1_small_size = aligned_l1_small_size,
         .trace_region_size = align(trace_region_size, hal.get_alignment(HalMemType::DRAM)),
         .core_type_from_noc_coord_table = {},  // Populated later
         .worker_log_to_virtual_routing_x = cluster.get_worker_logical_to_virtual_x(device_id),
         .worker_log_to_virtual_routing_y = cluster.get_worker_logical_to_virtual_y(device_id),
         .l1_bank_remap = std::move(l1_bank_remap),
         .compute_grid = compute_grid,
         .l1_alignment = hal.get_alignment(HalMemType::L1),
         .disable_interleaved = false});
    if (has_worker_cores) {
        TT_FATAL(
            config.l1_small_size < config.worker_l1_size - config.l1_unreserved_base,
            "Reserved size must be less than bank size");
    }
    TT_FATAL(
        config.l1_small_size % config.l1_alignment == 0,
        "Reserved size must be aligned to L1 allocator alignment {}",
        config.l1_alignment);
    // Initialize dram_offsets from soc_descriptor
    for (auto channel = 0; channel < soc_desc.get_num_dram_views(); channel++) {
        config.dram_bank_offsets.push_back(soc_desc.get_address_offset(channel));
    }
    // Initialize core_type_from_noc_coord_table table
    for (const CoreCoord& core : soc_desc.get_all_cores(CoordSystem::NOC0)) {
        config.core_type_from_noc_coord_table.insert(
            {cluster.get_virtual_coordinate_from_physical_coordinates(device_id, {core.x, core.y}),
             AllocCoreType::Invalid});
    }
    for (const CoreCoord& core : soc_desc.get_all_harvested_cores(CoordSystem::NOC0)) {
        config.core_type_from_noc_coord_table.insert(
            {cluster.get_virtual_coordinate_from_physical_coordinates(device_id, {core.x, core.y}),
             AllocCoreType::Invalid});
    }

    if (has_worker_cores) {
        for (const CoreCoord& core : tt::get_logical_compute_cores(env, device_id, num_hw_cqs, dispatch_core_config)) {
            const auto noc_coord =
                cluster.get_virtual_coordinate_from_logical_coordinates(device_id, core, CoreType::WORKER);
            config.core_type_from_noc_coord_table[noc_coord] = AllocCoreType::ComputeAndStore;
        }
    }
    for (const CoreCoord& core : tt::get_logical_dispatch_cores(env, device_id, num_hw_cqs, dispatch_core_config)) {
        const auto noc_coord =
            cluster.get_virtual_coordinate_from_logical_coordinates(device_id, core, dispatch_core_type);
        config.core_type_from_noc_coord_table[noc_coord] = AllocCoreType::Dispatch;
    }
    // With NoC address translation tables a worker is reached by an endpoint selector, and the tables list the workers
    // in logical row-major order; hardware that walks banks (the Quasar address generator's banking loop) needs bank i
    // to be the i-th endpoint.
    if (hal.get_arch() == tt::ARCH::QUASAR && env.get_rtoptions().get_noc_att_map().has_value()) {
        const size_t num_l1_banks = std::count_if(
            config.core_type_from_noc_coord_table.begin(),
            config.core_type_from_noc_coord_table.end(),
            [](const auto& entry) { return entry.second == AllocCoreType::ComputeAndStore; });
        BankMapping identity(num_l1_banks);
        std::iota(identity.begin(), identity.end(), 0u);
        TT_FATAL(
            config.l1_bank_remap.empty() || config.l1_bank_remap == identity,
            "l1_bank_remap must be empty (or the identity) when the NoC address translation tables are enabled: they "
            "require L1 bank i to be the i-th worker in row-major core order.");
        config.l1_bank_remap = std::move(identity);
    }
    return config;
}

}  // namespace tt::tt_metal
