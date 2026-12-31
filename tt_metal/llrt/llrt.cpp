// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/assert.hpp>
#include <fmt/base.h>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <elf.h>
#include <unistd.h>
#include <array>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "llrt/hal.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/context/metal_env_impl.hpp"
#include <impl/debug/watcher_server.hpp>
#include <internal/l1_ecc_halt.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "llrt/hal_types.hpp"
#include "internal/tt-1xx/blackhole/eth_fw_api.h"
#include "llrt.hpp"
#include "binary_metadata.hpp"
#include "tt_elffile.hpp"
#include "observability_event_meta.hpp"
#include <tt-umd/driver_atomics.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <llrt/tt_cluster.hpp>

// llrt = lower-level runtime
namespace tt::llrt {

using std::uint16_t;
using std::uint32_t;
using std::uint64_t;

namespace {

// The binary cache's value: the packed device image PLUS host-side metadata, both harvested from a
// single ELF open (see get_cached_binary). Kept together so a consumer that only wants metadata (e.g. the
// op-to-op R/W query) reads it straight from the cache without re-opening the ELF.
struct CachedBinary {
    ll_api::memory image;
    ll_api::BinaryMetadata metadata;
};

struct BinaryCache {
    std::unordered_map<std::string, std::unique_ptr<const CachedBinary>> map;
    std::mutex mutex;
    std::condition_variable cvar;
};

BinaryCache& binary_cache() {
    static BinaryCache cache;
    return cache;
}

// Common lookup-or-load: return the cached binary for PATH, reading + parsing + caching it on first use.
// Both get_risc_binary and get_binary_metadata build on this and just return their own slice, so the two
// share one cache and one read path. `loading` / `update_callback` are consulted only on first load.
const CachedBinary& get_cached_binary(
    const std::string& path,
    ll_api::memory::Loading loading,
    const std::function<void(ll_api::memory&)>& update_callback) {
    BinaryCache& cache = binary_cache();

    std::unique_lock lock(cache.mutex);
    auto [slot, inserted] = cache.map.try_emplace(path);
    const CachedBinary* ptr = nullptr;
    if (inserted) {
        // We're the first with PATH. Create and insert.
        lock.unlock();
        ll_api::ElfFile elf;
#ifdef TT_METAL_USE_EMULE
        // An emulated kernel's binary is the host shared object the emulator runs: only its metadata is read. The
        // binary says which it is, so a mock or silicon context next to an emulated one keeps its device images.
        if (ll_api::ElfFile::IsHostSharedObject(path)) {
            elf.ReadSections(path);
            auto* mutable_ptr = new CachedBinary{.image = {}, .metadata = ll_api::parse_binary_metadata(elf)};
            lock.lock();
            slot->second = decltype(slot->second)(mutable_ptr);
            cache.cvar.notify_all();
            return *mutable_ptr;
        }
#endif
        // Single ELF open: harvest metadata from the pristine ELF first (from_elf may transform it in
        // place for XIP), then pack the device image.
        elf.ReadImage(path);
        ll_api::BinaryMetadata metadata = ll_api::parse_binary_metadata(elf);
        // Every device-executed image, kernel or firmware, passes through here before it can run, so
        // harvesting .tt_event_descriptor_meta registers an event's name strictly before that event can reach the
        // host. Not gated on the streaming profiler: only ELFs built with PROFILE_STREAMING (part of the JIT build key)
        // carry .tt_event_descriptor_meta, and ingest_elf returns immediately for the rest. Must run before
        // from_elf, which may XIP-transform the ELF in place.
        ObservabilityEventMetaRegistry::instance().ingest_elf(elf, path);
        ll_api::memory image = ll_api::memory::from_elf(elf, path, loading);
        if (update_callback) {
            update_callback(image);
        }
        auto* mutable_ptr = new CachedBinary{.image = std::move(image), .metadata = std::move(metadata)};

        lock.lock();
        // maps have iterator stability, so SLOT is still valid.
        slot->second = decltype(slot->second)(mutable_ptr);
        ptr = mutable_ptr;
        // We can't wake just those waiting on this slot, so wake them
        // all. Should be a rare event anyway.
        cache.cvar.notify_all();
    } else {
        if (!slot->second) {
            // Someone else is creating the initial entry, wait for them.
            cache.cvar.wait(lock, [=] { return bool(slot->second); });
        }
        ptr = slot->second.get();
        // A metadata-only entry (an emulated kernel's host binary) has no device image, so no loading mode.
        TT_ASSERT(ptr->image.num_spans() == 0 || ptr->image.get_loading() == loading);
    }

    return *ptr;
}

}  // namespace

const ll_api::memory& get_risc_binary(
    const std::string& path,
    ll_api::memory::Loading loading,
    const std::function<void(ll_api::memory&)>& update_callback) {
    return get_cached_binary(path, loading, update_callback).image;
}

const ll_api::BinaryMetadata& get_binary_metadata(
    const std::string& path,
    ll_api::memory::Loading loading,
    const std::function<void(ll_api::memory&)>& update_callback) {
    // The common case is a cache hit: the binary was already loaded via get_risc_binary (an op-to-op
    // query runs after the program has). If not, the shared child loads it once with LOADING, exactly as
    // get_risc_binary would. Cache entries are stable, so the returned reference outlives this call.
    return get_cached_binary(path, loading, update_callback).metadata;
}

// CoreCoord core --> NOC coordinates ("functional workers" from the SOC descriptor)
// NOC coord is also synonymous to routing / physical coord
// dram_channel id (0..7) for GS is also mapped to NOC coords in the SOC descriptor
tt::tt_metal::CoreCoord logical_core_from_ethernet_core(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId chip_id, const tt::tt_metal::CoreCoord& ethernet_core) {
    return env.get_cluster().get_logical_ethernet_core_from_virtual(chip_id, ethernet_core);
}

tt_metal::HalProgrammableCoreType get_core_type(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId chip_id, const tt::tt_metal::CoreCoord& virtual_core) {
    auto& cluster = env.get_cluster();
    bool is_eth_core = cluster.is_ethernet_core(virtual_core, chip_id);
    bool is_active_eth_core = false;
    bool is_inactive_eth_core = false;

    // Determine whether an ethernet core is active or idle. Their host handshake interfaces are different.
    if (is_eth_core) {
        auto active_eth_cores = env.get_control_plane().get_active_ethernet_cores(chip_id);
        auto inactive_eth_cores = env.get_control_plane().get_inactive_ethernet_cores(chip_id);
        is_active_eth_core = active_eth_cores.contains(logical_core_from_ethernet_core(env, chip_id, virtual_core));
        is_inactive_eth_core = inactive_eth_cores.contains(logical_core_from_ethernet_core(env, chip_id, virtual_core));
        // we should not be operating on any reserved cores here.
        TT_ASSERT(is_active_eth_core or is_inactive_eth_core);
    }

    if (is_active_eth_core) {
        return tt_metal::HalProgrammableCoreType::ACTIVE_ETH;
    }
    if (is_inactive_eth_core) {
        return tt_metal::HalProgrammableCoreType::IDLE_ETH;
    }
    if (cluster.is_dispatch_core(virtual_core, chip_id)) {
        return tt_metal::HalProgrammableCoreType::DISPATCH;
    }
    if (cluster.is_dram_core(virtual_core, chip_id)) {
        return tt_metal::HalProgrammableCoreType::DRAM;
    }
    return tt_metal::HalProgrammableCoreType::TENSIX;
}

void send_reset_go_signal(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId chip, const tt::tt_metal::CoreCoord& virtual_core) {
    tt_metal::HalProgrammableCoreType dispatch_core_type = get_core_type(env, chip, virtual_core);
    const auto& hal = env.get_hal();
    const auto& cluster = env.get_cluster();
    uint64_t go_signal_addr = hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::GO_MSG);
    auto reset_msg = hal.get_dev_msgs_factory(dispatch_core_type).create<tt_metal::dev_msgs::go_msg_t>();

    reset_msg.view().signal() = tt_metal::dev_msgs::RUN_MSG_RESET_READ_PTR_FROM_HOST;
    cluster.write_core_immediate(
        reset_msg.data(), reset_msg.size(), {static_cast<size_t>(chip), virtual_core}, go_signal_addr);
    cluster.l1_barrier(chip);
    // The reset is in slot 0 of row 0. Point the core there: it may be waiting on another launch message slot or row
    // after fast dispatch.
    uint32_t zero = 0;
    uint64_t launch_msg_rd_ptr_addr =
        hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::LAUNCH_MSG_BUFFER_RD_PTR);
    cluster.write_core_immediate(
        &zero, sizeof(uint32_t), {static_cast<size_t>(chip), virtual_core}, launch_msg_rd_ptr_addr);
    uint64_t go_message_index_addr = hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::GO_MSG_INDEX);
    cluster.write_core_immediate(
        &zero, sizeof(uint32_t), {static_cast<size_t>(chip), virtual_core}, go_message_index_addr);
}

void write_launch_msg_to_core(
    tt::tt_metal::MetalEnvImpl& env,
    tt::ChipId chip,
    tt::tt_metal::CoreCoord core,
    tt_metal::dev_msgs::launch_msg_t::View msg,
    tt_metal::dev_msgs::go_msg_t::ConstView go_msg,
    bool send_go) {
    tt_metal::HalProgrammableCoreType dispatch_core_type = get_core_type(env, chip, core);
    const auto& hal = env.get_hal();
    const auto& cluster = env.get_cluster();

    msg.kernel_config().mode() = tt_metal::dev_msgs::DISPATCH_MODE_HOST;

    uint64_t launch_addr = hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::LAUNCH);
    uint64_t go_addr = hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::GO_MSG);

    cluster.write_core_immediate(msg.data(), msg.size(), {static_cast<size_t>(chip), core}, launch_addr);
    tt_driver_atomics::sfence();
    if (send_go) {
        cluster.write_core_immediate(go_msg.data(), go_msg.size(), {static_cast<size_t>(chip), core}, go_addr);
    }
}

ll_api::memory read_mem_from_core(
    tt::tt_metal::MetalEnvImpl& env,
    tt::ChipId chip,
    const tt::tt_metal::CoreCoord& core,
    const ll_api::memory& mem,
    uint64_t local_init_addr) {
    ll_api::memory read_mem;
    read_mem.fill_from_mem_template(mem, [&](std::vector<uint32_t>::iterator mem_ptr, uint64_t addr, uint32_t len) {
        uint64_t relo_addr = env.get_hal().relocate_dev_addr(addr, local_init_addr);
        env.get_cluster().read_core(&*mem_ptr, len * sizeof(uint32_t), tt_cxy_pair(chip, core), relo_addr);
    });
    return read_mem;
}

bool test_load_write_read_risc_binary(
    tt::tt_metal::MetalEnvImpl& env,
    const ll_api::memory& mem,
    tt::ChipId chip_id,
    const tt::tt_metal::CoreCoord& core,
    uint32_t core_type_idx,
    uint32_t processor_class_idx,
    uint32_t processor_type_idx) {
    auto& cluster = env.get_cluster();
    const auto& hal = env.get_hal();
    TT_ASSERT(
        cluster.is_worker_core(core, chip_id) or cluster.is_ethernet_core(core, chip_id) or
        cluster.is_dispatch_core(core, chip_id) or
        static_cast<tt_metal::HalProgrammableCoreType>(core_type_idx) == tt_metal::HalProgrammableCoreType::DRAM);

    const auto& jit_build_config = hal.get_jit_build_config(core_type_idx, processor_class_idx, processor_type_idx);
    uint64_t local_init_addr = jit_build_config.local_init_addr;
    uint64_t l1_noc_offset = jit_build_config.l1_noc_offset;

    auto core_type = get_core_type(env, chip_id, core);
    // Depending on the arch, active ethernet may be shared local memory with the base firmware
    // Primary risc is shared
    // TODO: Move this query into the HAL
    bool local_mem_offset = processor_type_idx == 0 && core_type == tt_metal::HalProgrammableCoreType::ACTIVE_ETH;
    log_debug(tt::LogLLRuntime, "hex_vec size = {}, size_in_bytes = {}", mem.size(), mem.size() * sizeof(uint32_t));
    mem.process_spans([&](std::vector<uint32_t>::const_iterator mem_ptr, uint64_t addr, uint32_t len_words) {
        uint64_t relo_addr = hal.relocate_dev_addr(addr, local_init_addr, local_mem_offset);
        relo_addr += l1_noc_offset;

        cluster.write_core(&*mem_ptr, len_words * sizeof(uint32_t), tt_cxy_pair(chip_id, core), relo_addr);
    });

    log_debug(tt::LogLLRuntime, "wrote hex to core {}", core.str().c_str());

    if (std::getenv("TT_METAL_KERNEL_READBACK_ENABLE") != nullptr) {
        cluster.l1_barrier(chip_id);
        ll_api::memory read_mem = read_mem_from_core(env, chip_id, core, mem, local_init_addr);
        log_debug(tt::LogLLRuntime, "read hex back from the core");
        return mem == read_mem;
    }

    return true;
}

bool test_load_multicast_write_risc_binary(
    tt::tt_metal::MetalEnvImpl& env,
    const ll_api::memory& mem,
    tt::ChipId chip_id,
    const tt::tt_metal::CoreCoord& start_core,
    const tt::tt_metal::CoreCoord& end_core,
    uint32_t core_type_idx,
    uint32_t processor_class_idx,
    uint32_t processor_type_idx) {
    auto& cluster = env.get_cluster();
    const auto& hal = env.get_hal();
    TT_ASSERT(cluster.is_worker_core(start_core, chip_id) and cluster.is_worker_core(end_core, chip_id));

    uint64_t local_init_addr =
        hal.get_jit_build_config(core_type_idx, processor_class_idx, processor_type_idx).local_init_addr;

    log_debug(tt::LogLLRuntime, "hex_vec size = {}, size_in_bytes = {}", mem.size(), mem.size() * sizeof(uint32_t));
    mem.process_spans([&](std::vector<uint32_t>::const_iterator mem_ptr, uint64_t addr, uint32_t len_words) {
        uint64_t relo_addr = hal.relocate_dev_addr(addr, local_init_addr, false);

        cluster.noc_multicast_write(&*mem_ptr, len_words * sizeof(uint32_t), chip_id, start_core, end_core, relo_addr);
    });

    log_debug(tt::LogLLRuntime, "multicast hex to cores {} - {}", start_core.str().c_str(), end_core.str().c_str());

    if (std::getenv("TT_METAL_KERNEL_READBACK_ENABLE")) {
        log_info(tt::LogLLRuntime, "WARNING: Readback after multicast write is not yet supported");
    }

    return true;
}

void write_binary_to_address(
    tt::tt_metal::MetalEnvImpl& env,
    const ll_api::memory& mem,
    tt::ChipId chip_id,
    const tt::tt_metal::CoreCoord& core,
    uint32_t address) {
    auto& cluster = env.get_cluster();
    log_debug(tt::LogLLRuntime, "vec size = {}, size_in_bytes = {}", mem.size(), mem.size() * sizeof(uint32_t));
    mem.process_spans([&](std::vector<uint32_t>::const_iterator mem_ptr, uint64_t /*addr*/, uint32_t len_words) {
        cluster.write_core(&*mem_ptr, len_words * sizeof(uint32_t), tt_cxy_pair(chip_id, core), address);
    });
}

std::string eth_fw_stage_to_string(uint32_t stage) {
    switch (stage) {
        case ETH_FW_STAGE_UNKNOWN: return "UNKNOWN";
        case ETH_FW_STAGE_BASE_FW: return "BASE_FW";
        case ETH_FW_STAGE_FW_INIT: return "APP_FW_INIT";
        case ETH_FW_STAGE_FW_LOOP: return "APP_FW";
        case ETH_FW_STAGE_KERNEL: return "KERNEL";
        case ETH_FW_STAGE_BASE_INIT: return "BASE_INIT";
        case ETH_FW_STAGE_BASE_MSG: return "BASE_MSG";
        case ETH_FW_STAGE_API_REQUEST: return "API_REQUEST";
        default: break;
    }
    // Unrecognized value: render the packed ASCII bytes (if printable) alongside the raw hex.
    std::string ascii;
    for (int i = 0; i < 4; i++) {
        char c = static_cast<char>((stage >> (8 * i)) & 0xff);
        ascii += (std::isprint(static_cast<unsigned char>(c)) ? c : '.');
    }
    return fmt::format("0x{:08x} ('{}')", stage, ascii);
}

uint32_t eth_fw_stage_slot(const tt_metal::Hal& hal, tt_metal::HalProgrammableCoreType core_type, uint32_t processor) {
    // On active eth a logical processor need not run on the erisc of the same index: in single-erisc mode it
    // runs on erisc1, and slot 0 belongs to base FW on erisc0.
    return core_type == tt_metal::HalProgrammableCoreType::ACTIVE_ETH ? hal.get_active_eth_physical_erisc(processor)
                                                                      : processor;
}

std::vector<uint32_t> read_eth_fw_stage_slots(
    const tt_metal::Hal& hal,
    const tt::Cluster& cluster,
    ChipId device_id,
    const tt::tt_metal::CoreCoord& virtual_core,
    tt_metal::HalProgrammableCoreType core_type) {
    const uint32_t num_slots = hal.get_dev_size(core_type, tt_metal::HalL1MemAddrType::FW_STAGE) / sizeof(uint32_t);
    std::vector<uint32_t> slots(num_slots, 0);
    if (num_slots != 0) {
        cluster.read_core(
            slots.data(),
            num_slots * sizeof(uint32_t),
            tt_cxy_pair(device_id, virtual_core),
            hal.get_dev_noc_addr(core_type, tt_metal::HalL1MemAddrType::FW_STAGE));
    }
    return slots;
}

std::vector<uint32_t> read_eth_fw_stages(
    const tt_metal::Hal& hal,
    const tt::Cluster& cluster,
    ChipId device_id,
    const tt::tt_metal::CoreCoord& virtual_core,
    tt_metal::HalProgrammableCoreType core_type) {
    const std::vector<uint32_t> slots = read_eth_fw_stage_slots(hal, cluster, device_id, virtual_core, core_type);
    std::vector<uint32_t> stages;
    for (uint32_t processor = 0; processor < hal.get_num_risc_processors(core_type); processor++) {
        const uint32_t slot = eth_fw_stage_slot(hal, core_type, processor);
        if (slot < slots.size()) {
            stages.push_back(slots[slot]);
        }
    }
    return stages;
}

std::string format_eth_fw_stage_slots(
    const tt_metal::Hal& hal,
    tt_metal::HalProgrammableCoreType core_type,
    const std::vector<uint32_t>& slots,
    std::string_view separator) {
    if (slots.empty()) {
        return "n/a";
    }
    std::vector<bool> metal_slot(slots.size(), false);
    for (uint32_t processor = 0; processor < hal.get_num_risc_processors(core_type); processor++) {
        if (const uint32_t slot = eth_fw_stage_slot(hal, core_type, processor); slot < slots.size()) {
            metal_slot[slot] = true;
        }
    }
    std::vector<std::string> entries;
    entries.reserve(slots.size());
    for (uint32_t slot = 0; slot < slots.size(); slot++) {
        entries.push_back(
            fmt::format("erisc{}{}={}", slot, metal_slot[slot] ? "" : "(base)", eth_fw_stage_to_string(slots[slot])));
    }
    return fmt::format("{}", fmt::join(entries, separator));
}

namespace internal_ {

namespace {

bool check_if_riscs_on_specified_core_done(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId chip_id, const tt::tt_metal::CoreCoord& core, int run_state) {
    tt_metal::HalProgrammableCoreType dispatch_core_type = get_core_type(env, chip_id, core);
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    auto dev_msgs_factory = hal.get_dev_msgs_factory(dispatch_core_type);

    uint64_t go_msg_addr = hal.get_dev_noc_addr(dispatch_core_type, tt_metal::HalL1MemAddrType::GO_MSG);

    auto get_mailbox_is_done = [&](uint64_t go_msg_addr) {
        auto core_status = dev_msgs_factory.create<tt_metal::dev_msgs::go_msg_t>();
        cluster.read_core(
            core_status.data(), core_status.size(), {static_cast<size_t>(chip_id), core}, go_msg_addr & ~0x3);
        uint8_t run = core_status.view().signal();
        if (run != run_state && run != tt_metal::dev_msgs::RUN_MSG_DONE) {
            fprintf(
                stderr,
                "Read unexpected run_mailbox value: 0x%x (expected 0x%x or 0x%x)\n",
                run,
                run_state,
                tt_metal::dev_msgs::RUN_MSG_DONE);
            TT_FATAL(
                run == run_state || run == tt_metal::dev_msgs::RUN_MSG_DONE,
                "Read unexpected run_mailbox value from core {}",
                core.str());
        }

        return run == tt_metal::dev_msgs::RUN_MSG_DONE;
    };
    return get_mailbox_is_done(go_msg_addr);
}

void print_aerisc_training_status(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId device_id, const tt::tt_metal::CoreCoord& virtual_core) {
    const auto& hal = env.get_hal();
    if (!hal.get_dispatch_feature_enabled(tt::tt_metal::DispatchFeature::ETH_MAILBOX_API)) {
        return;
    }
    if (!hal.get_supports_eth_debug_regs() ||
        get_core_type(env, device_id, virtual_core) != tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH) {
        return;
    }
    auto& cluster = env.get_cluster();
    const tt_cxy_pair target(device_id, virtual_core);
    auto read_u32 = [&](uint32_t addr) {
        uint32_t v = 0;
        cluster.read_reg(&v, target, addr);
        return v;
    };

    // Bracket all reads with heartbeat samples to detect whether base FW is alive during the dump
    const auto heartbeat_addr = hal.get_eth_fw_mailbox_val(tt::tt_metal::FWMailboxMsg::HEARTBEAT);
    const uint32_t heartbeat_start = read_u32(heartbeat_addr);

    const uint32_t port_status = read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::PORT_STATUS));
    const uint32_t retrain_count = read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::RETRAIN_COUNT));
    const uint32_t rx_link_up = read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::RX_LINK_UP));
    const uint32_t train_status = read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::TRAIN_STATUS));
    const uint32_t serdes_reset_status =
        read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::SERDES_RESET_STATUS));
    const uint32_t postcode = read_u32(hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::POSTCODE));
    const uint32_t pcs_status = read_u32(hal.get_eth_debug_reg_addr(tt_metal::EthDebugReg::PCS_STATUS));
    const uint32_t aerisc_reset_pc = read_u32(hal.get_eth_debug_reg_addr(tt_metal::EthDebugReg::ERISC0_RESET_PC));
    const uint32_t subordinate_aerisc_reset_pc =
        read_u32(hal.get_eth_debug_reg_addr(tt_metal::EthDebugReg::ERISC1_RESET_PC));
    const uint32_t risc_soft_reset = read_u32(hal.get_eth_debug_reg_addr(tt_metal::EthDebugReg::RISC_SOFT_RESET));

    const uint32_t heartbeat_end = read_u32(heartbeat_addr);

    // Always-on eth firmware stage breadcrumbs (independent of watcher). Distinguishes whether each erisc
    // is in base FW, Metal application FW, or a launched kernel when it stalled.
    const std::string fw_stages = format_eth_fw_stage_slots(
        hal,
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH,
        read_eth_fw_stage_slots(
            hal, cluster, device_id, virtual_core, tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH));

    log_critical(
        tt::LogMetal,
        "Device {}: Virtual core {}, Port status: {:#x}, Retrain count: {:#x}, Rx link up: {:#x}, "
        "Train status: {:#x}, PCS status: {:#x}, SerDes reset status: {:#x}, Postcode: {:#x}, "
        "ERISC0 reset PC: {:#x}, ERISC1 reset PC: {:#x}, RISC soft reset: {:#x}, "
        "Heartbeat start: {:#x}, Heartbeat end: {:#x}, Heartbeat changed: {}, "
        "Eth FW stage: {}",
        device_id,
        virtual_core.str(),
        port_status,
        retrain_count,
        rx_link_up,
        train_status,
        pcs_status,
        serdes_reset_status,
        postcode,
        aerisc_reset_pc,
        subordinate_aerisc_reset_pc,
        risc_soft_reset,
        heartbeat_start,
        heartbeat_end,
        heartbeat_start != heartbeat_end,
        fw_stages);
}

}  // namespace

std::optional<std::string> get_watcher_error_message_in_test_mode(
    tt::tt_metal::MetalContext& context, ChipId device_id) {
    const auto& rtoptions = tt::tt_metal::MetalEnvAccessor(context.get_env()).impl().get_rtoptions();
    if (rtoptions.get_watcher_enabled() && rtoptions.get_test_mode_enabled() && context.watcher_server()) {
        auto& watcher = *context.watcher_server();
        if (watcher.killed_due_to_error() || !watcher.exception_message().empty()) {
            return fmt::format(
                "Device {}: Aborting wait due to watcher error: {}", device_id, watcher.exception_message());
        }
    }
    return std::nullopt;
}

void throw_if_watcher_tripped_in_test_mode(tt::tt_metal::MetalContext& context, ChipId device_id) {
    if (auto error_message = get_watcher_error_message_in_test_mode(context, device_id)) {
        TT_THROW("{}", *error_message);
    }
}

void wait_until_cores_done(
    tt::tt_metal::MetalContext& context,
    tt::ChipId device_id,
    int run_state,
    std::unordered_set<tt::tt_metal::CoreCoord>& not_done_phys_cores,
    int timeout_ms) {
    auto& env = tt::tt_metal::MetalEnvAccessor(context.get_env()).impl();
    // poll the cores until the set of not done cores is empty
    [[maybe_unused]] int loop_count = 1;
#ifdef DEBUG
    const bool debug_logging_enabled =
        tt::LoggerRegistry::instance().get(tt::LogMetal)->should_log(spdlog::level::debug);
#endif
    auto start = std::chrono::high_resolution_clock::now();
    const auto& rtoptions = env.get_rtoptions();
    bool is_simulator = rtoptions.get_simulator_enabled();
    const bool is_remote_device = env.get_cluster().get_associated_mmio_device(device_id) != device_id;
    // timeout_ms == 0 means infinite wait on sim; on silicon it means use configured operation timeout.
    // Callers that need a bounded wait on sim (e.g. dispatch-core teardown) pass an explicit timeout_ms > 0.
    if (timeout_ms == 0 && !is_simulator) {
        timeout_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(rtoptions.get_timeout_duration_for_operations())
                .count();
    }
    tt::tt_metal::internal::DeviceErrorWatch error_watch(context, device_id);
    while (!not_done_phys_cores.empty()) {
        throw_if_watcher_tripped_in_test_mode(context, device_id);
        error_watch.poll();

        if (timeout_ms > 0) {
            auto now = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (elapsed > timeout_ms) {
                for (const auto& core : not_done_phys_cores) {
                    // only prints if the core is an active ethernet core
                    print_aerisc_training_status(env, device_id, core);
                }
                std::string cores = fmt::format("{}", fmt::join(not_done_phys_cores, ", "));

                error_watch.check_now();
                context.on_dispatch_timeout_detected();

                TT_THROW(
                    "Device {}: Timeout ({} ms) waiting for physical cores to finish: {}.",
                    device_id,
                    timeout_ms,
                    cores);
            }
        }

#ifdef DEBUG
        // Print not-done cores. The sleep paces this output, so it must not run when the
        // message is filtered out: polls cost ~6 us, so 100 ms per 1000 of them slows every
        // wait by up to 17x for a line nobody sees at the default log level.
        if (loop_count % 1000 == 0 && debug_logging_enabled) {
            log_debug(
                tt::LogMetal, "Device {}: Not done phys cores: {}", device_id, fmt::join(not_done_phys_cores, " "));
            usleep(100000);
        }
#endif

        for (auto it = not_done_phys_cores.begin(); it != not_done_phys_cores.end();) {
            const auto& phys_core = *it;

            bool is_done = llrt::internal_::check_if_riscs_on_specified_core_done(env, device_id, phys_core, run_state);
            if (is_done) {
                log_debug(tt::LogMetal, "Device {}: Phys cores just done: {}", device_id, phys_core.str());
                it = not_done_phys_cores.erase(it);
            } else {
                ++it;
            }
        }
        loop_count++;

        // Continuously polling cores here can cause other host-driven noc transactions (dprint, watcher) to drastically
        // slow down for remote devices. So when debugging with these features, add a small delay to allow other
        // host-driven transactions through.
        if (is_remote_device &&
            (rtoptions.get_watcher_enabled() || rtoptions.get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

void wait_for_idle(
    tt::tt_metal::MetalContext& context,
    ChipId device_id,
    const std::vector<std::vector<tt::tt_metal::CoreCoord>>& logical_cores) {
    std::unordered_set<tt::tt_metal::CoreCoord> not_done_cores;
    auto& env = tt::tt_metal::MetalEnvAccessor(context.get_env()).impl();
    const auto& hal = env.get_hal();
    const auto& cluster = env.get_cluster();
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        CoreType core_type = hal.get_core_type(index);
        const auto& logical_cores_of_type = logical_cores[index];
        for (const auto& logical_core : logical_cores_of_type) {
            auto physical_core =
                cluster.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, core_type);
            not_done_cores.insert(physical_core);
        }
    }
    wait_until_cores_done(context, device_id, tt_metal::dev_msgs::RUN_MSG_GO, not_done_cores);
}

void send_msg_to_eth_mailbox(
    tt::tt_metal::MetalEnvImpl& env,
    tt::ChipId device_id,
    const tt::tt_metal::CoreCoord& virtual_core,
    tt_metal::FWMailboxMsg msg_type,
    int mailbox_index,
    std::vector<uint32_t> args,
    bool wait_for_ack,
    int timeout_ms) {
    constexpr auto k_sleep_time = std::chrono::nanoseconds{5};
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    if (!hal.get_dispatch_feature_enabled(tt::tt_metal::DispatchFeature::ETH_MAILBOX_API)) {
        TT_THROW("Ethernet mailbox API not supported on device {}", device_id);
    }

    TT_ASSERT(
        get_core_type(env, device_id, virtual_core) == tt_metal::HalProgrammableCoreType::ACTIVE_ETH,
        "target core for send_msg_to_eth_mailbox {} (virtual) must be an active ethernet core",
        virtual_core.str());

    const auto max_args = hal.get_eth_fw_mailbox_arg_count();
    const auto mailbox_addr = hal.get_eth_fw_mailbox_address(mailbox_index);
    const auto status_mask = hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::ETH_MSG_STATUS_MASK);
    const auto call = hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::ETH_MSG_CALL);
    const auto done_message = hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::ETH_MSG_DONE);

    // Check mailbox is empty/ready
    tt_cxy_pair target(device_id, virtual_core);
    uint32_t initial_mailbox_val = 0;
    cluster.read_reg(&initial_mailbox_val, target, mailbox_addr);
    uint32_t msg_status = initial_mailbox_val & status_mask;
    {
        const auto start_time = std::chrono::steady_clock::now();
        while (msg_status != done_message && msg_status != 0) {
            uint32_t mailbox_val = 0;
            cluster.read_reg(&mailbox_val, target, mailbox_addr);
            msg_status = mailbox_val & status_mask;
            const auto timenow = std::chrono::steady_clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(timenow - start_time).count();
            if (elapsed > timeout_ms) {
                log_debug(
                    tt::LogMetal,
                    "Device {}: Timed out while waiting for ack when trying to launch Metal ethernet firmware on "
                    "ethernet core {}. Last message status: {:#x}",
                    device_id,
                    virtual_core.str(),
                    mailbox_val);

                TT_THROW("Device {} Firmware update is required. Minimum tt-firmware version is 18.10.0", device_id);
            }
            std::this_thread::sleep_for(k_sleep_time);
        }
    }

    // Must write args first.
    // Pad remaining args to zero
    args.resize(max_args, 0);
    uint32_t first_arg_addr = hal.get_eth_fw_mailbox_arg_addr(mailbox_index, 0);
    cluster.write_reg(args.data(), tt_cxy_pair(device_id, virtual_core), first_arg_addr);
    cluster.l1_barrier(device_id);

    const auto msg_val = hal.get_eth_fw_mailbox_val(msg_type);
    const uint32_t msg = call | msg_val;
    log_debug(
        tt::LogLLRuntime,
        "Device {}: Eth {} Mailbox {:#x} Command {:#x}, {}",
        device_id,
        virtual_core.str(),
        mailbox_addr,
        msg,
        fmt::join(args, ", "));
    cluster.write_reg(std::vector<uint32_t>{msg}.data(), tt_cxy_pair(device_id, virtual_core), mailbox_addr);
    cluster.l1_barrier(device_id);

    // Wait for ack
    if (wait_for_ack) {
        const auto start_time = std::chrono::steady_clock::now();
        do {
            uint32_t mailbox_val = 0;
            cluster.read_reg(&mailbox_val, target, mailbox_addr);
            msg_status = mailbox_val & status_mask;
            const auto timenow = std::chrono::steady_clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(timenow - start_time).count();
            if (elapsed > timeout_ms) {
                log_debug(
                    tt::LogMetal,
                    "Device {}: Timed out while waiting for ack when trying to launch Metal ethernet firmware on "
                    "ethernet core {}. Last message status: {:#x}",
                    device_id,
                    virtual_core.str(),
                    mailbox_val);

                TT_THROW("Device {} Firmware update is required. Minimum tt-firmware version is 18.10.0", device_id);
            }
            std::this_thread::sleep_for(k_sleep_time);
        } while (msg_status != done_message);
    }
}

namespace {

// ERISC0 cannot return to base firmware by itself while a kernel hangs on it. Resets the Ethernet core and lets ERISC0
// continue at the address that active erisc firmware left in its mailbox, which leads back to base firmware. Does
// nothing if ERISC0 does not run that firmware.
void restart_hung_erisc0(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId device_id, const tt::tt_metal::CoreCoord& virtual_core) {
    constexpr auto k_CoreType = tt_metal::HalProgrammableCoreType::ACTIVE_ETH;
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    const tt_cxy_pair target(device_id, virtual_core);
    auto factory = hal.get_dev_msgs_factory(k_CoreType);
    auto halt_msg = factory.create<tt_metal::dev_msgs::ncrisc_halt_msg_t>();
    cluster.read_core(
        halt_msg.data(),
        halt_msg.size(),
        target,
        hal.get_dev_addr(k_CoreType, tt_metal::HalL1MemAddrType::MAILBOX) +
            factory.offset_of<tt_metal::dev_msgs::mailboxes_t>(tt_metal::dev_msgs::mailboxes_t::Field::ncrisc_halt));
    const uint32_t resume_addr = halt_msg.view().resume_addr();
    uint32_t reset_pc = 0;
    cluster.read_reg(&reset_pc, target, hal.get_eth_debug_reg_addr(tt_metal::EthDebugReg::ERISC0_RESET_PC));
    // A chip reset changes the reset PC but can leave the mailbox as it was
    if (resume_addr == 0 || resume_addr != reset_pc) {
        return;
    }
    log_warning(
        tt::LogMetal,
        "Device {}: a kernel hangs on active ethernet core {}. Restarting the core to return it to base firmware",
        device_id,
        virtual_core.str());
    cluster.assert_risc_reset_at_core(target, tt::umd::RiscType::ALL_TENSIX);
    cluster.deassert_risc_reset_at_core(target, tt::umd::RiscType::ERISC0);
}

}  // namespace

void return_to_base_firmware_and_wait_for_heartbeat(
    tt::tt_metal::MetalEnvImpl& env,
    tt::ChipId device_id,
    const tt::tt_metal::CoreCoord& virtual_core,
    int timeout_ms) {
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    if (!hal.get_dispatch_feature_enabled(tt::tt_metal::DispatchFeature::ETH_MAILBOX_API)) {
        TT_THROW("Ethernet mailbox API not supported on device {}", device_id);
    }

    tt_cxy_pair target{static_cast<size_t>(device_id), virtual_core};
    const auto heartbeat_addr = hal.get_eth_fw_mailbox_val(tt_metal::FWMailboxMsg::HEARTBEAT);

    uint32_t heartbeat_val = 0;
    cluster.read_reg(&heartbeat_val, target, heartbeat_addr);

    constexpr auto k_sleep_time = std::chrono::nanoseconds{5};
    std::this_thread::sleep_for(k_sleep_time);

    uint32_t previous_heartbeat_val = 0;
    cluster.read_reg(&previous_heartbeat_val, target, heartbeat_addr);

    const auto start = std::chrono::steady_clock::now();
    constexpr int k_restart_after_ms = 2000;
    bool restarted = false;

    // Below steps can be skipped if we already have a heartbeat from the base firmware
    while (heartbeat_val == previous_heartbeat_val) {
        std::this_thread::sleep_for(k_sleep_time);
        // Try sending the stop message again
        tt::llrt::internal_::set_metal_eth_fw_run_flag(env, device_id, virtual_core, false);
        previous_heartbeat_val = heartbeat_val;
        cluster.read_reg(&heartbeat_val, target, heartbeat_addr);
        if (timeout_ms > 0) {
            const auto now = std::chrono::steady_clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (!restarted && elapsed > k_restart_after_ms) {
                restart_hung_erisc0(env, device_id, virtual_core);
                restarted = true;
            }
            if (elapsed > timeout_ms) {
                print_aerisc_training_status(env, device_id, virtual_core);
                TT_THROW(
                    "Device {}: Timed out while waiting for active ethernet core {} to become active again. "
                    "Try resetting the board. Minimum tt-firmware version is 18.10.0",
                    device_id,
                    virtual_core.str());
            }
        }
    }
}

void set_metal_eth_fw_run_flag(
    tt::tt_metal::MetalEnvImpl& env, tt::ChipId device_id, const tt::tt_metal::CoreCoord& virtual_core, bool enable) {
    constexpr auto k_CoreType = tt_metal::HalProgrammableCoreType::ACTIVE_ETH;
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    if (!hal.get_dispatch_feature_enabled(tt::tt_metal::DispatchFeature::ETH_MAILBOX_API)) {
        TT_THROW("Ethernet mailbox API not supported on device {}", device_id);
    }
    tt::tt_metal::DeviceAddr mailbox_addr = hal.get_dev_addr(k_CoreType, tt::tt_metal::HalL1MemAddrType::MAILBOX);
    tt::tt_metal::DeviceAddr run_flag_addr =
        mailbox_addr + hal.get_dev_msgs_factory(k_CoreType)
                           .offset_of<tt::tt_metal::dev_msgs::mailboxes_t>(
                               tt::tt_metal::dev_msgs::mailboxes_t::Field::aerisc_run_flag);
    std::vector<uint32_t> en = {enable};
    cluster.write_reg(en.data(), tt_cxy_pair(device_id, virtual_core), run_flag_addr);
    cluster.l1_barrier(device_id);
}

}  // namespace internal_

}  // namespace tt::llrt
