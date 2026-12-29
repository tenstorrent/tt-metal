// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cctype>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <fmt/base.h>
#include <fmt/ranges.h>
#include "internal/tt-2xx/quasar/tensix_neo_reg.h"
#include "llrt/hal/tt-2xx/quasar/qa_att_windows.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

#include "tt_metal/fabric/control_plane.hpp"
#include "llrt.hpp"
#include "llrt/hal.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "hostdev/debug_ring_buffer_common.h"
#include "watcher_device_reader.hpp"
#include <impl/debug/watcher_server.hpp>
#include <llrt/tt_cluster.hpp>
#include "internal/tt-2xx/quasar/overlay/remapper_common.hpp"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"

using namespace tt::tt_metal;
using std::string;

namespace {  // Helper functions

// Helper function to get string rep of riscv type
// TODO: Remove this and switch to HAL's generic names (such as TENSIX_DM_0),
// or move it to HAL and make it arch-dependent.
const char* get_riscv_name(const Hal& hal, HalProgrammableCoreType core_type, uint32_t processor_index) {
    switch (core_type) {
        case HalProgrammableCoreType::TENSIX: {
            auto num_processors = hal.get_num_risc_processors(core_type);
            TT_FATAL(
                processor_index < num_processors,
                "Watcher data corrupted, unexpected processor index {} on core {} (max {})",
                processor_index,
                core_type,
                num_processors - 1);
            return hal.get_processor_class_name(core_type, processor_index, false).c_str();
        }
        case HalProgrammableCoreType::ACTIVE_ETH:
            if (hal.has_eth_base_firmware()) {
                static const char* const names[] = {"erisc", "subordinate_erisc"};
                TT_FATAL(
                    processor_index < 2,
                    "Watcher data corrupted, unexpected processor index {} on core {}",
                    processor_index,
                    core_type);
                return names[processor_index];
            }
            // Without base firmware an active Ethernet core is a Keraunos CCE: its harts are named as an idle core's.
            [[fallthrough]];
        case HalProgrammableCoreType::IDLE_ETH: {
            if (hal.get_arch() == tt::ARCH::QUASAR) {
                // A Keraunos CCE runs eight harts.
                static const char* const names[] = {
                    "ierisc0", "ierisc1", "ierisc2", "ierisc3", "ierisc4", "ierisc5", "ierisc6", "ierisc7"};
                const auto num_processors = hal.get_num_risc_processors(core_type);
                TT_FATAL(
                    processor_index < num_processors && processor_index < std::size(names),
                    "Watcher data corrupted, unexpected processor index {} on core {} (max {})",
                    processor_index,
                    core_type,
                    num_processors - 1);
                return names[processor_index];
            }
            static const char* const names[] = {"ierisc", "subordinate_ierisc"};
            TT_FATAL(
                processor_index < 2,
                "Watcher data corrupted, unexpected processor index {} on core {}",
                processor_index,
                core_type);
            return names[processor_index];
        }
        case HalProgrammableCoreType::DRAM: {
            auto num_processors = hal.get_num_risc_processors(core_type);
            TT_FATAL(
                processor_index < num_processors,
                "Watcher data corrupted, unexpected processor index {} on core {} (max {})",
                processor_index,
                core_type,
                num_processors - 1);
            if (hal.get_arch() == tt::ARCH::QUASAR) {
                static const char* const names[] = {
                    "drisc0", "drisc1", "drisc2", "drisc3", "drisc4", "drisc5", "drisc6", "drisc7"};
                return names[processor_index];
            }
            return "drisc";
        }
        case HalProgrammableCoreType::DISPATCH: {
            auto num_processors = hal.get_num_risc_processors(core_type);
            TT_FATAL(
                processor_index < num_processors,
                "Watcher data corrupted, unexpected processor index {} on core {} (max {})",
                processor_index,
                core_type,
                num_processors - 1);
            return hal.get_processor_class_name(core_type, processor_index, false).c_str();
        }
        case HalProgrammableCoreType::COUNT: TT_THROW("unsupported core type");
    }
    TT_THROW("unreachable");
}

// Helper function to determine core type from virtual coord. TODO: Remove this once we fix code types.
tt::CoreType core_type_from_virtual_core(tt::Cluster& cluster, tt::ChipId device_id, const CoreCoord& virtual_coord) {
    if (cluster.is_worker_core(virtual_coord, device_id)) {
        return tt::CoreType::WORKER;
    }
    if (cluster.is_ethernet_core(virtual_coord, device_id)) {
        return tt::CoreType::ETH;
    }

    const metal_SocDescriptor& soc_desc = cluster.get_soc_desc(device_id);

    const std::vector<tt::umd::CoreCoord>& translated_dram_cores =
        soc_desc.get_cores(tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED);
    if (std::find(translated_dram_cores.begin(), translated_dram_cores.end(), virtual_coord) !=
        translated_dram_cores.end()) {
        return tt::CoreType::DRAM;
    }

    const std::vector<tt::umd::CoreCoord>& translated_dispatch_cores =
        soc_desc.get_cores(tt::CoreType::DISPATCH, tt::CoordSystem::TRANSLATED);
    if (std::find(translated_dispatch_cores.begin(), translated_dispatch_cores.end(), virtual_coord) !=
        translated_dispatch_cores.end()) {
        return tt::CoreType::DISPATCH;
    }

    tt::CoreType core_type =
        soc_desc.translate_coord_to(virtual_coord, tt::CoordSystem::NOC0, tt::CoordSystem::NOC0).core_type;
    if (core_type == tt::CoreType::TENSIX) {
        core_type = tt::CoreType::WORKER;
    }
    return core_type;
}

// Helper function to convert noc coord -> virtual coord. TODO: Remove this once we fix code types.
CoreCoord virtual_noc_coordinate(
    const Hal& hal, tt::Cluster& cluster, tt::ChipId device_id, uint8_t noc_index, CoreCoord coord) {
    if (cluster.arch() == tt::ARCH::BLACKHOLE) {
        return coord;
    }
    auto grid_size = cluster.get_soc_desc(device_id).grid_size;
    if (coord.x >= grid_size.x || coord.y >= grid_size.y) {
        // Coordinate already in virtual space: NOC0 and NOC1 are the same
        return coord;
    }  // Coordinate passed in can be NOC0 or NOC1. The noc_index corresponds to
    // the system this coordinate belongs to.
    // Use this to convert to NOC0 coordinates and then derive Virtual Coords from it.
    CoreCoord physical_coord = {
        hal.noc_coordinate(noc_index, grid_size.x, coord.x), hal.noc_coordinate(noc_index, grid_size.y, coord.y)};
    return cluster.get_virtual_coordinate_from_physical_coordinates(device_id, physical_coord);
}

// Under ATT a unicast operand carries no coordinates. Decode it through the active map: the window
// and endpoint row it reaches and the offset inside that target. Tiles are reported in the
// kernel-visible frame, which is the frame the XY uses, so the messages keep the same shape.
string get_att_unicast_target_str(std::string_view map_name, uint64_t operand) {
    const quasar_att::MapInfo* info = quasar_att::find_map(map_name);
    if (info == nullptr) {
        return fmt::format("Unknown core (ATT map '{}' is not known) [operand=0x{:016x}]", map_name, operand);
    }
    const noc_att::MapData& map = info->map;
    const noc_att::OperandTarget target = noc_att::classify_operand(map, operand);
    // An endpoint word is (y << 6) | x in the NOC_NODE_ID frame; the map's offset takes it back to the
    // frame the host publishes.
    const auto descriptor_coord = [&map](uint32_t word) -> std::optional<CoreCoord> {
        const int64_t x = static_cast<int64_t>(word & 0x3f) - map.node_id_offset_x;
        const int64_t y = static_cast<int64_t>((word >> 6) & 0x3f) - map.node_id_offset_y;
        if (x < 0 || y < 0) {
            return std::nullopt;
        }
        return CoreCoord{static_cast<std::size_t>(x), static_cast<std::size_t>(y)};
    };
    const auto coord_str = [&](uint32_t word) {
        const auto coord = descriptor_coord(word);
        return coord.has_value() ? coord->str() : fmt::format("node word 0x{:03x}", word);
    };
    using Kind = noc_att::OperandTarget::Kind;
    switch (target.kind) {
        case Kind::Self: return fmt::format("its own core (ATT self window) L1[addr=0x{:08x}]", target.local_address);
        case Kind::Worker:
        case Kind::FullTile: {
            const auto coord = descriptor_coord(target.endpoint_word);
            const bool dispatch_tile = target.kind == Kind::FullTile && coord.has_value() &&
                                       noc_att::resolve(map, noc_att::Address::dispatch(coord->x, coord->y, 0)).valid;
            return fmt::format(
                "{} core w/ virtual coords {} L1[addr=0x{:08x}]",
                dispatch_tile ? "Dispatch" : "Tensix",
                coord_str(target.endpoint_word),
                target.local_address);
        }
        case Kind::Dram: {
            string where = target.endpoint_known ? fmt::format("w/ virtual coords {}", coord_str(target.endpoint_word))
                                                 : fmt::format("at ATT selector {}", target.selector);
            if (target.bank != noc_att::DRAM_BANK_UNKNOWN) {
                where += fmt::format(" (bank {})", target.bank);
            }
            return fmt::format("DRAM core {} DRAM[addr=0x{:08x}]", where, target.local_address);
        }
        case Kind::Invalid:
        default:
            if (target.window == noc_att::WindowClass::Invalid) {
                return fmt::format(
                    "Unknown core (ATT operand 0x{:016x} matches no window of map '{}')", operand, map_name);
            }
            return fmt::format(
                "Unknown core (ATT operand 0x{:016x} names selector {} of a window of map '{}', which lists no "
                "tile for it)",
                operand,
                target.selector,
                map_name);
    }
}

// Helper function to get string rep of noc target.
string get_noc_target_str(
    MetalEnvImpl& env,
    tt::ChipId device_id,
    HalProgrammableCoreType programmable_core_type,
    int noc,
    dev_msgs::debug_sanitize_addr_msg_t::ConstView san) {
    const auto& hal = env.get_hal();
    auto& cluster = env.get_cluster();
    const std::optional<std::string_view> att_map =
        hal.get_arch() == tt::ARCH::QUASAR ? env.get_rtoptions().get_noc_att_map() : std::nullopt;
    auto get_core_and_mem_type = [&hal, &cluster](
                                     tt::ChipId device_id, CoreCoord& noc_coord, int noc) -> std::pair<string, string> {
        // Get the virtual coord from the noc coord
        CoreCoord virtual_core = virtual_noc_coordinate(hal, cluster, device_id, noc, noc_coord);
        tt::CoreType core_type;
        try {
            core_type = core_type_from_virtual_core(cluster, device_id, virtual_core);
        } catch (std::runtime_error& e) {
            // We may not be able to get a core type if the virtual coords are bad.
            return {"Unknown", ""};
        }
        switch (core_type) {
            case tt::CoreType::DRAM: return {"DRAM", "DRAM"};
            case tt::CoreType::DISPATCH: return {"Dispatch", "L1"};
            case tt::CoreType::ETH: return {"Ethernet", "L1"};
            case tt::CoreType::PCIE: return {"PCIe", "PCIE"};
            case tt::CoreType::WORKER: return {"Tensix", "L1"};
            default: return {"Unknown", ""};
        }
    };
    string out = fmt::format(
        "{} using noc{} tried to {} {} {} bytes {} local L1[{:#08x}] {} ",
        get_riscv_name(hal, programmable_core_type, san.which_risc()),
        noc,
        san.is_multicast() ? "multicast" : "unicast",
        san.is_write() ? "write" : "read",
        san.len(),
        san.is_write() ? "from" : "to",
        san.l1_addr(),
        san.is_write() ? "to" : "from");

    if (san.is_multicast()) {
        CoreCoord target_virtual_noc_core_start = {
            hal.get_noc_mcast_addr_start_x(san.noc_addr()), hal.get_noc_mcast_addr_start_y(san.noc_addr())};
        CoreCoord target_virtual_noc_core_end = {
            hal.get_noc_mcast_addr_end_x(san.noc_addr()), hal.get_noc_mcast_addr_end_y(san.noc_addr())};
        auto type_and_mem = get_core_and_mem_type(device_id, target_virtual_noc_core_start, noc);
        out += fmt::format(
            "{} core range w/ virtual coords {}-{} {}",
            type_and_mem.first,
            target_virtual_noc_core_start.str(),
            target_virtual_noc_core_end.str(),
            type_and_mem.second);
    } else if (att_map.has_value()) {
        out += get_att_unicast_target_str(*att_map, san.noc_addr());
        return out;
    } else {
        CoreCoord target_virtual_noc_core = {
            hal.get_noc_ucast_addr_x(san.noc_addr()), hal.get_noc_ucast_addr_y(san.noc_addr())};
        auto type_and_mem = get_core_and_mem_type(device_id, target_virtual_noc_core, noc);
        out += fmt::format(
            "{} core w/ virtual coords {} {}", type_and_mem.first, target_virtual_noc_core.str(), type_and_mem.second);
    }

    out += fmt::format("[addr=0x{:08x}]", hal.get_noc_local_addr(san.noc_addr()));
    return out;
}

string get_l1_target_str(
    const Hal& hal,
    HalProgrammableCoreType programmable_core_type,
    dev_msgs::debug_sanitize_addr_msg_t::ConstView san) {
    string out = fmt::format(
        "{} core overflowed L1 with access to {:#x} of length {}",
        get_riscv_name(hal, programmable_core_type, san.which_risc()),
        san.l1_addr(),
        san.len());
    return out;
}

// Quasar Tensix MPSC head (api/debug/ring_buffer.h). A read at +4*(inc+8) posts `inc` and returns the
// pre-increment value, so inc == 0 reads the head without changing it.
constexpr uint64_t watcher_ring_buf_sem_peek_addr =
    TENSIX_GLOBAL_REGS_SEMAPHORE_REGS_SEMAPHORE_31__REG_ADDR + 4 * (0 + 8);

// A NOC sanitize or assert record still partially written after this many consecutive polls is reported.
constexpr uint32_t max_partial_sanitize_polls = 3;

dev_msgs::launch_msg_t::ConstView get_valid_launch_message(dev_msgs::mailboxes_t::ConstView mbox_data) {
    uint32_t launch_msg_read_ptr = mbox_data.launch_msg_rd_ptr();
    TT_FATAL(
        launch_msg_read_ptr < mbox_data.launch().size(),
        "No launch message found at read pointer {}. Was TT-Metalium initialized on this system?",
        launch_msg_read_ptr);
    if (mbox_data.launch()[launch_msg_read_ptr].kernel_config().enables() == 0) {
        launch_msg_read_ptr = (launch_msg_read_ptr - 1 + dev_msgs::launch_msg_buffer_num_entries) %
                              dev_msgs::launch_msg_buffer_num_entries;
    }
    return mbox_data.launch()[launch_msg_read_ptr];
}

// True when the core keeps its MPSC ring-buffer head outside the mailbox: Quasar Tensix and dispatch cores. False on
// Quasar CCE cores (DRAM, IDLE_ETH, ACTIVE_ETH) and on every other architecture.
bool mpsc_head_outside_mailbox(const Hal& hal, HalProgrammableCoreType core_type) {
    return hal.get_arch() == tt::ARCH::QUASAR && core_type != HalProgrammableCoreType::DRAM &&
           core_type != HalProgrammableCoreType::IDLE_ETH && core_type != HalProgrammableCoreType::ACTIVE_ETH;
}

}  // anonymous namespace

namespace tt::tt_metal {

// Struct containing relevant info for stack usage
struct stack_usage_info_t {
    CoreCoord virtual_coord;
    uint16_t stack_free = uint16_t(~0);
    uint16_t kernel_id{};
};

struct PausedCoreInfo {
    CoreCoord virtual_coord;
    uint32_t processor_index{};

    bool operator<(const PausedCoreInfo& other) const {
        return std::tie(virtual_coord, processor_index) < std::tie(other.virtual_coord, other.processor_index);
    }
};

// Information that needs to be kept around on a per-dump basis, shared per-core
struct WatcherDeviceReader::DumpData {
    std::set<PausedCoreInfo> paused_cores;
    std::map<HalProcessorIdentifier, stack_usage_info_t> highest_stack_usage;
    std::map<int, bool> used_kernel_names;
};

class WatcherDeviceReader::Core {
private:
    CoreCoord virtual_coord_;
    HalProgrammableCoreType programmable_core_type_;
    std::string core_str_;
    std::vector<std::byte> l1_read_buf_;
    // Quasar MPSC head, read at snapshot time
    uint32_t ring_buf_head_ = 0;
    dev_msgs::mailboxes_t::ConstView mbox_data_;
    dev_msgs::launch_msg_t::ConstView launch_msg_;
    const WatcherDeviceReader& reader_;
    DumpData& dump_data_;

    void DumpL1Status() const;
    void DumpNocSanitizeStatus(int noc) const;
    void DumpAssertStatus() const;
    void DumpPauseStatus() const;
    void DumpEthLinkStatus() const;
    void DumpRingBuffer(bool to_stdout = false) const;
    void DumpMpscRingBuffer(bool to_stdout = false) const;
    void EmitRingBuffer(const std::vector<std::string>& lines, bool to_stdout) const;
    void DumpRunState(uint32_t state) const;
    void DumpLaunchMessage() const;
    void DumpWaypoints(bool to_stdout = false) const;
    void DumpEthFwStage() const;
    void DumpSyncRegs() const;
    // Returns NEO TC keys (neo_id * NUM_TENSIX_TILE_COUNTERS_FOR_DM + tc_id) the bypass dump must skip:
    // counters of armed remapper pairs and the NEO copies a pair cuts off.
    std::unordered_set<uint32_t> DumpTileCountersWithRemapper() const;
    void DumpTileCountersBypass(const std::unordered_set<uint32_t>& skip_tc_keys = {}) const;
    void DumpStackUsage() const;
    void LogRunningKernels() const;
    std::string GetKernelName(uint32_t processor_index) const;
    void ValidateKernelIDs() const;
    void SetEnableFlags(uint32_t enables) const;

    Core(
        CoreCoord virtual_coord,
        HalProgrammableCoreType programmable_core_type,
        std::string core_str,
        std::vector<std::byte> l1_read_buf,
        uint32_t ring_buf_head,
        dev_msgs::Factory dev_msgs_factory,
        const WatcherDeviceReader& reader,
        DumpData& dump_data) :
        virtual_coord_(virtual_coord),
        programmable_core_type_(programmable_core_type),
        core_str_(std::move(core_str)),
        l1_read_buf_(std::move(l1_read_buf)),
        ring_buf_head_(ring_buf_head),
        mbox_data_(dev_msgs_factory.create_view<dev_msgs::mailboxes_t>(l1_read_buf_.data())),
        launch_msg_(get_valid_launch_message(mbox_data_)),
        reader_(reader),
        dump_data_(dump_data) {}

public:
    static Core Create(
        CoreCoord logical_coord,
        HalProgrammableCoreType programmable_core_type,
        const WatcherDeviceReader& reader,
        DumpData& dump_data);

    void Dump() const;
};

WatcherDeviceReader::WatcherDeviceReader(
    FILE* f,
    ChipId device_id,
    const std::vector<string>& kernel_names,
    std::mutex& kernel_names_mutex,
    tt::tt_metal::MetalEnvImpl& env,
    WatcherServer& watcher_server) :
    f(f),
    device_id(device_id),
    env(env),
    watcher_server(watcher_server),
    kernel_names(kernel_names),
    kernel_names_mutex(kernel_names_mutex) {
    // On init, read out eth link retraining register so that we can see if retraining has occurred. WH only for now.
    if (env.get_cluster().arch() == ARCH::WORMHOLE_B0 && env.get_rtoptions().get_watcher_enabled()) {
        std::vector<uint32_t> read_data;
        for (const CoreCoord& eth_core : env.get_control_plane().get_active_ethernet_cores(device_id)) {
            CoreCoord virtual_core =
                env.get_cluster().get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
            read_data = env.get_cluster().read_core(
                device_id,
                virtual_core,
                env.get_hal().get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::RETRAIN_COUNT),
                sizeof(uint32_t));
            logical_core_to_eth_link_retraining_count[eth_core] = read_data[0];
        }
    }

    const auto& hal = env.get_hal();
    uint32_t core_count = hal.get_programmable_core_type_count();
    for (uint32_t i = 0; i < core_count; i++) {
        auto core_type = hal.get_programmable_core_type(i);
        symbols_info_cache_.emplace(core_type, get_enable_symbols_info(env.get_hal(), core_type));
    }
}

WatcherDeviceReader::~WatcherDeviceReader() {
    // On close, read out eth link retraining register so that we can see if retraining has occurred.
    if (env.get_cluster().arch() == ARCH::WORMHOLE_B0 && env.get_rtoptions().get_watcher_enabled()) {
        std::vector<uint32_t> read_data;
        for (const CoreCoord& eth_core : env.get_control_plane().get_active_ethernet_cores(device_id)) {
            CoreCoord virtual_core =
                env.get_cluster().get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
            read_data = env.get_cluster().read_core(
                device_id,
                virtual_core,
                env.get_hal().get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::RETRAIN_COUNT),
                sizeof(uint32_t));
            uint32_t num_events = read_data[0] - logical_core_to_eth_link_retraining_count[eth_core];
            if (num_events > 0) {
                log_warning(
                    tt::LogMetal,
                    "Device {} virtual ethernet core {}: Watcher detected {} link retraining events.",
                    device_id,
                    virtual_core,
                    num_events);
            }
            if (f) {
                fprintf(
                    f,
                    "%s\n",
                    fmt::format(
                        "\tDevice {} Ethernet Core {} retraining events: {}", device_id, virtual_core, num_events)
                        .c_str());
            }
        }
    }
}

void WatcherDeviceReader::Dump(FILE* file) {
    // If specified, override the existing file destination
    if (file != nullptr) {
        this->f = file;
    }

    // At this point, file should be valid.
    TT_ASSERT(this->f != nullptr);

    if (f != stdout && f != stderr) {
        log_debug(tt::LogMetal, "Watcher checking device {}", device_id);
    }

    DumpData dump_data;

    // Dump worker cores
    CoreCoord grid_size = env.get_cluster().get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    for (uint32_t y = 0; y < grid_size.y; y++) {
        for (uint32_t x = 0; x < grid_size.x; x++) {
            CoreCoord coord = {x, y};
            Core::Create(coord, HalProgrammableCoreType::TENSIX, *this, dump_data).Dump();
        }
    }

    // Dump eth cores
    for (const CoreCoord& eth_core : env.get_control_plane().get_active_ethernet_cores(device_id)) {
        Core::Create(eth_core, HalProgrammableCoreType::ACTIVE_ETH, *this, dump_data).Dump();
    }
    for (const CoreCoord& eth_core : env.get_control_plane().get_inactive_ethernet_cores(device_id)) {
        Core::Create(eth_core, HalProgrammableCoreType::IDLE_ETH, *this, dump_data).Dump();
    }

    // Dump DRAM cores (Blackhole only)
    {
        const auto& hal = env.get_hal();
        bool has_dram_fw = hal.has_programmable_core_type(HalProgrammableCoreType::DRAM);
        if (has_dram_fw) {
            const auto& soc_d = env.get_cluster().get_soc_desc(device_id);
            // get_metal_dram_cores omits the syseng-owned NOC0 endpoints (no Metal DRISC firmware),
            // whose launch message / debug mailbox is never initialized and would read as garbage.
            for (const auto& logical_dram_core : soc_d.get_metal_dram_cores(CoordSystem::LOGICAL)) {
                Core::Create(logical_dram_core, HalProgrammableCoreType::DRAM, *this, dump_data).Dump();
            }
        }
    }

    // Dump dispatch-engine cores (Quasar only)
    {
        const auto& hal = env.get_hal();
        if (hal.has_programmable_core_type(HalProgrammableCoreType::DISPATCH)) {
            const auto& soc_d = env.get_cluster().get_soc_desc(device_id);
            for (const auto& logical_dispatch_core :
                 tt::tt_metal::detail::get_quasar_soc_dispatch_engine_logical_cores(soc_d)) {
                Core::Create(logical_dispatch_core, HalProgrammableCoreType::DISPATCH, *this, dump_data).Dump();
            }
        }
    }

    for (auto k_id : dump_data.used_kernel_names) {
        fprintf(f, "k_id[%3d]: %s\n", k_id.first, kernel_name(k_id.first).c_str());
    }

    const auto& hal = env.get_hal();
    // Print stack usage report for this device/dump
    if (!dump_data.highest_stack_usage.empty()) {
        fprintf(f, "Stack usage summary:");
        for (auto& [processor, info] : dump_data.highest_stack_usage) {
            const auto* processor_name = get_riscv_name(
                hal,
                processor.core_type,
                hal.get_processor_index(processor.core_type, processor.processor_class, processor.processor_type));
            // Threshold of free space for warning.
            constexpr uint32_t min_threshold = 64;
            fprintf(
                f,
                "\n\t%s highest stack usage: %u bytes free, on core %s, running kernel %s",
                processor_name,
                info.stack_free,
                info.virtual_coord.str().c_str(),
                kernel_name(info.kernel_id).c_str());
            if (info.stack_free == 0) {
                // We had no free stack, this probably means we
                // overflowed, but it could be a remarkable coincidence.
                fprintf(f, " (OVERFLOW)");
                log_fatal(
                    tt::LogMetal,
                    "Watcher detected stack overflow on Device {} Core {}: "
                    "{}! Kernel {} uses (at least) all of the stack.",
                    device_id,
                    info.virtual_coord.str(),
                    processor_name,
                    kernel_name(info.kernel_id).c_str());
            } else if (info.stack_free < min_threshold) {
                fprintf(f, " (Close to overflow)");
                log_warning(
                    tt::LogMetal,
                    "Watcher detected stack had fewer than {} bytes free on Device {} Core {}: "
                    "{}! Kernel {} leaves {} bytes unused.",
                    min_threshold,
                    device_id,
                    info.virtual_coord.str(),
                    processor_name,
                    kernel_name(info.kernel_id).c_str(),
                    info.stack_free);
            }
        }
        fprintf(f, "\n");
    }

    // Handle any paused cores, wait for user input.
    if (!dump_data.paused_cores.empty()) {
        string paused_cores_str = "Paused cores: ";
        for (const auto& [virtual_core, processor_index] : dump_data.paused_cores) {
            paused_cores_str += fmt::format(
                "{}:{}, ",
                virtual_core.str(),
                get_riscv_name(hal, llrt::get_core_type(env, device_id, virtual_core), processor_index));
        }
        paused_cores_str += "\n";
        fprintf(f, "%s", paused_cores_str.c_str());
        log_info(tt::LogMetal, "{}Press ENTER to unpause core(s) and continue...", paused_cores_str);
        if (!env.get_rtoptions().get_watcher_auto_unpause()) {
            while (std::cin.get() != '\n') {
                ;
            }
        }

        // Unpause each one by flipping its bit of unpause. Only the host writes that word, so reading it back and
        // writing it can't undo anything the device wrote; the device clears its own flag once it sees the change.
        for (const auto& [virtual_core, processor_index] : dump_data.paused_cores) {
            auto programmable_core_type = llrt::get_core_type(env, device_id, virtual_core);
            auto dev_msgs_factory = hal.get_dev_msgs_factory(programmable_core_type);
            uint64_t addr =
                hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::WATCHER) +
                dev_msgs_factory.offset_of<dev_msgs::watcher_msg_t>(dev_msgs::watcher_msg_t::Field::pause_status) +
                dev_msgs_factory.offset_of<dev_msgs::debug_pause_msg_t>(dev_msgs::debug_pause_msg_t::Field::unpause);
            uint32_t unpause = 0;
            env.get_cluster().read_core(
                &unpause, sizeof(unpause), {static_cast<size_t>(device_id), virtual_core}, addr);
            unpause ^= 1u << processor_index;
            env.get_cluster().write_core(
                &unpause, sizeof(unpause), {static_cast<size_t>(device_id), virtual_core}, addr);
        }
    }
    fflush(f);
}

WatcherDeviceReader::Core WatcherDeviceReader::Core::Create(
    CoreCoord logical_coord,
    HalProgrammableCoreType programmable_core_type,
    const WatcherDeviceReader& reader,
    DumpData& dump_data) {
    const auto& rtoptions = reader.env.get_rtoptions();
    const auto& hal = reader.env.get_hal();
    CoreType core_type = hal.get_core_type(hal.get_programmable_core_type_index(programmable_core_type));
    CoreCoord virtual_coord = reader.env.get_cluster().get_virtual_coordinate_from_logical_coordinates(
        reader.device_id, logical_coord, core_type);

    // Print device id, core coords (logical)
    string core_type_str;
    if (programmable_core_type == HalProgrammableCoreType::ACTIVE_ETH) {
        core_type_str = "acteth";
    } else if (programmable_core_type == HalProgrammableCoreType::IDLE_ETH) {
        core_type_str = "idleth";
    } else if (programmable_core_type == HalProgrammableCoreType::DRAM) {
        core_type_str = "dram";
    } else if (programmable_core_type == HalProgrammableCoreType::DISPATCH) {
        core_type_str = "dispatch";
    } else {
        core_type_str = "worker";
    }
    string core_coord_str = fmt::format(
        "core(x={:2},y={:2}) virtual(x={:2},y={:2})",
        logical_coord.x,
        logical_coord.y,
        virtual_coord.x,
        virtual_coord.y);
    if (rtoptions.get_watcher_phys_coords()) {
        CoreCoord phys_core = reader.env.get_cluster().get_physical_coordinate_from_logical_coordinates(
            reader.device_id, logical_coord, core_type, true);
        core_coord_str += fmt::format(" phys(x={:2},y={:2})", phys_core.x, phys_core.y);
    }
    auto core_str = fmt::format("Device {} {} {}", reader.device_id, core_type_str, core_coord_str);
    fprintf(reader.f, "%s: ", core_str.c_str());

    uint64_t mailbox_addr = hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::MAILBOX);

    auto dev_msgs_factory = hal.get_dev_msgs_factory(programmable_core_type);
    uint32_t mailbox_read_size =
        dev_msgs_factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::watcher) +
        dev_msgs_factory.size_of<dev_msgs::watcher_msg_t>();
    // Watcher only reads the mailbox up to the end of the watcher struct.
    // Should be ok if we never access past that.
    std::vector<std::byte> l1_read_buf(mailbox_read_size);
    reader.env.get_cluster().read_core(
        l1_read_buf.data(), l1_read_buf.size(), {static_cast<size_t>(reader.device_id), virtual_coord}, mailbox_addr);

    // Quasar's MPSC head lives outside the mailbox: in a semaphore register on Tensix, in its own L1 line on
    // dispatch engines. Read it here with the rest of the snapshot. Gated on the same condition as
    // DumpMpscRingBuffer(), the only consumer: on Tensix, with the ring buffer disabled the firmware never
    // initializes semaphore 31, so touching it would fault. CCE cores (Mimir DRISC, Keraunos Ethernet) have no
    // such register and keep the head in the mailbox.
    uint32_t ring_buf_head = 0;
    if (!rtoptions.watcher_ring_buffer_disabled() && mpsc_head_outside_mailbox(hal, programmable_core_type)) {
        uint64_t head_addr = (programmable_core_type == HalProgrammableCoreType::DISPATCH)
                                 ? hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::RING_BUF_HEAD)
                                 : watcher_ring_buf_sem_peek_addr;
        reader.env.get_cluster().read_core(
            &ring_buf_head, sizeof(ring_buf_head), {static_cast<size_t>(reader.device_id), virtual_coord}, head_addr);
    }

    return Core(
        virtual_coord,
        programmable_core_type,
        std::move(core_str),
        std::move(l1_read_buf),
        ring_buf_head,
        dev_msgs_factory,
        reader,
        dump_data);
}

void WatcherDeviceReader::Core::Dump() const {
    const auto& rtoptions = reader_.env.get_rtoptions();
    bool is_eth_core =
        (programmable_core_type_ == HalProgrammableCoreType::ACTIVE_ETH ||
         programmable_core_type_ == HalProgrammableCoreType::IDLE_ETH);
    bool is_dram_core = (programmable_core_type_ == HalProgrammableCoreType::DRAM);
    bool is_dispatch_core = (programmable_core_type_ == HalProgrammableCoreType::DISPATCH);

    ValidateKernelIDs();

    // Whether or not watcher data is available depends on a flag set on the device.
    bool enabled = false;
    if (mbox_data_.watcher().enable() == dev_msgs::WatcherEnabled) {
        enabled = true;
    } else if (mbox_data_.watcher().enable() != dev_msgs::WatcherDisabled) {
        TT_THROW(
            "Watcher read invalid watcher.enable on {}. Read {}, valid values are {} and {}.",
            core_str_,
            mbox_data_.watcher().enable(),
            dev_msgs::WatcherEnabled,
            dev_msgs::WatcherDisabled);
    }

    if (enabled) {
        // Dump state only gathered if device is compiled w/ watcher
        if (!rtoptions.watcher_status_disabled()) {
            DumpWaypoints();
        }
        // DumpL1Status() is TENSIX-specific: it asserts programmable_core_type_ == TENSIX and
        // checks L1[0] for the TENSIX firmware launch value, so skip non-TENSIX cores (ETH, DRAM, DISPATCH).
        if (!is_eth_core && !is_dram_core && !is_dispatch_core) {
            DumpL1Status();
        }
        if (!rtoptions.watcher_noc_sanitize_disabled()) {
            const auto NUM_NOCS_ = reader_.env.get_hal().get_num_nocs();
            for (uint32_t noc = 0; noc < NUM_NOCS_; noc++) {
                DumpNocSanitizeStatus(noc);
            }
        }
        if (!rtoptions.watcher_assert_disabled()) {
            DumpAssertStatus();
        }
        if (!rtoptions.watcher_pause_disabled()) {
            DumpPauseStatus();
        }

        if (is_eth_core && !rtoptions.watcher_eth_link_status_disabled()) {
            DumpEthLinkStatus();
        }
    }

    // Dump state always available
    DumpLaunchMessage();
    // Always-on Metal ethernet firmware stage breadcrumb (written unconditionally by eth FW, so it is
    // available even when the core was not compiled with watcher instrumentation).
    if (is_eth_core) {
        DumpEthFwStage();
    }
    // Ethernet, DRAM and dispatch cores don't use the sync reg. Dispatch engines have no NEOs, so their NEO tile
    // counter and remapper registers don't exist, and on Trinity a host read of them never returns.
    if (!is_eth_core && !is_dram_core && !is_dispatch_core && rtoptions.get_watcher_dump_all()) {
        // Reading registers while running can cause hangs, only read if
        // requested explicitly
        DumpSyncRegs();
    }

    auto kernel_config = launch_msg_.kernel_config();
    fprintf(reader_.f, "\nk_ids:");
    auto num_processors = reader_.env.get_hal().get_num_risc_processors(programmable_core_type_);
    for (size_t i = 0; i < num_processors; i++) {
        const char* separator = (i > 0) ? "|" : "";
        fprintf(reader_.f, "%s%3d", separator, kernel_config.watcher_kernel_ids()[i]);
    }
    if (!is_eth_core && !is_dram_core && rtoptions.get_watcher_text_start()) {
        uint32_t kernel_config_base = kernel_config.kernel_config_base()[0];
        fprintf(reader_.f, " text_start:");
        for (size_t i = 0; i < num_processors; i++) {
            const char* separator = (i > 0) ? "|" : "";
            fprintf(reader_.f, "%s0x%x", separator, kernel_config_base + kernel_config.kernel_text_offset()[i]);
        }
    }

    // Ring buffer at the end because it can print a bunch of data, same for stack usage
    if (enabled) {
        if (!rtoptions.watcher_stack_usage_disabled()) {
            DumpStackUsage();
        }
        if (!rtoptions.watcher_ring_buffer_disabled()) {
            DumpRingBuffer();
        }
    }

    fprintf(reader_.f, "\n");

    fflush(reader_.f);
}

void WatcherDeviceReader::Core::DumpL1Status() const {
    const auto& hal = reader_.env.get_hal();
    // The L1[0] canary guards the reset jump that generate_risc_startup_addr writes at L1[0]. The
    // qsr.s1 simulator boots the DM from the tile-reset shadow register instead, so L1[0] is not the
    // live reset vector there and DM firmware data may overwrite it; skip the canary on that model only.
    if (reader_.env.get_rtoptions().is_qsr_s1_simulator()) {
        return;
    }
    // Read L1 address 0, looking for memory corruption
    std::vector<uint32_t> data;
    const auto l1_base = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    data = reader_.env.get_cluster().read_core(reader_.device_id, virtual_coord_, l1_base, sizeof(uint32_t));
    TT_ASSERT(programmable_core_type_ == HalProgrammableCoreType::TENSIX);
    uint32_t core_type_idx = hal.get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    auto fw_launch_value = hal.get_jit_build_config(core_type_idx, 0, 0).fw_launch_addr_value;
    if (data[0] != fw_launch_value) {
        LogRunningKernels();
        TT_THROW("Watcher found corruption at L1[0] on core {}: read {}", virtual_coord_.str(), data[0]);
    }
}

void WatcherDeviceReader::Core::DumpNocSanitizeStatus(int noc) const {
    auto san = mbox_data_.watcher().sanitize()[noc];
    string error_msg;

    // Quasar DMs publish this record through the cache and flush it to L1 a 64B line at a time, so a
    // poll can see it partially written. Re-check a partial record on later polls instead of failing.
    // A published value never equals its field's sentinel.
    const bool all_sentinel =
        san.noc_addr() == DEBUG_SANITIZE_SENTINEL_OK_64 && san.l1_addr() == DEBUG_SANITIZE_SENTINEL_OK_32 &&
        san.len() == DEBUG_SANITIZE_SENTINEL_OK_32 && san.which_risc() == DEBUG_SANITIZE_SENTINEL_OK_16 &&
        san.is_multicast() == DEBUG_SANITIZE_SENTINEL_OK_8 && san.is_write() == DEBUG_SANITIZE_SENTINEL_OK_8 &&
        san.is_target() == DEBUG_SANITIZE_SENTINEL_OK_8;
    const bool no_sentinel =
        san.noc_addr() != DEBUG_SANITIZE_SENTINEL_OK_64 && san.l1_addr() != DEBUG_SANITIZE_SENTINEL_OK_32 &&
        san.len() != DEBUG_SANITIZE_SENTINEL_OK_32 && san.which_risc() != DEBUG_SANITIZE_SENTINEL_OK_16 &&
        san.is_multicast() != DEBUG_SANITIZE_SENTINEL_OK_8 && san.is_write() != DEBUG_SANITIZE_SENTINEL_OK_8 &&
        san.is_target() != DEBUG_SANITIZE_SENTINEL_OK_8;
    const bool complete = san.return_code() == dev_msgs::DebugSanitizeOK ? all_sentinel : no_sentinel;
    const std::pair<CoreCoord, int> record_key{virtual_coord_, noc};
    if (!complete) {
        if (++reader_.partial_sanitize_polls_[record_key] < max_partial_sanitize_polls) {
            return;
        }
        error_msg = fmt::format(
            "Watcher unexpected noc debug state on core {}, partially written record noc{} risc {} {{0x{:08x}, {} }} "
            "return code {}",
            virtual_coord_.str(),
            noc,
            san.which_risc(),
            san.noc_addr(),
            san.len(),
            san.return_code());
        error_msg += " (corrupted noc sanitization state - sanitization memory overwritten)";
        log_warning(tt::LogMetal, "Watcher detected NOC error and stopped device:");
        log_warning(tt::LogMetal, "{}: {}", core_str_, error_msg);
        DumpWaypoints(true);
        DumpRingBuffer(true);
        LogRunningKernels();
        reader_.watcher_server.set_exception_message(fmt::format("{}: {}", core_str_, error_msg));
        TT_THROW("{}: {}", core_str_, error_msg);
    }
    reader_.partial_sanitize_polls_.erase(record_key);

    switch (san.return_code()) {
        case dev_msgs::DebugSanitizeOK: break;
        case dev_msgs::DebugSanitizeNocAddrUnderflow:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += string(san.is_target() ? " (NOC target" : " (Local L1") + " address underflow).";
            break;
        case dev_msgs::DebugSanitizeNocAddrOverflow:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += string(san.is_target() ? " (NOC target" : " (Local L1") + " address overflow).";
            break;
        case dev_msgs::DebugSanitizeNocAddrZeroLength:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (zero length transaction).";
            break;
        case dev_msgs::DebugSanitizeNocTargetInvalidXY:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (NOC target address did not map to any known Tensix/Ethernet/DRAM/PCIE core).";
            break;
        case dev_msgs::DebugSanitizeNocMulticastNonWorker:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (multicast to non-worker core).";
            break;
        case dev_msgs::DebugSanitizeNocMulticastInvalidRange:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (multicast invalid range).";
            break;
        case dev_msgs::DebugSanitizeNocAlignment:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (invalid address alignment in NOC transaction).";
            break;
        case dev_msgs::DebugSanitizeNocMixedVirtualandPhysical:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (mixing virtual and virtual coordinates in Mcast).";
            break;
        case dev_msgs::DebugSanitizeInlineWriteDramUnsupported:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (inline dw writes do not support DRAM destination addresses).";
            break;
        case dev_msgs::DebugSanitizeNocAddrMailbox:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += string(san.is_target() ? " (NOC target" : " (Local L1") + " overwrites mailboxes).";
            break;
        case dev_msgs::DebugSanitizeNocLinkedTransactionViolation:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += fmt::format(" (submitting a non-mcast transaction when there's a linked transaction).");
            break;
        case dev_msgs::DebugSanitizeL1AddrOverflow:
            error_msg = get_l1_target_str(reader_.env.get_hal(), programmable_core_type_, san);
            error_msg += " (read or write past the end of local memory).";
            break;
        case dev_msgs::DebugSanitizeEthDestL1AddrOverflow:
            error_msg = get_l1_target_str(reader_.env.get_hal(), programmable_core_type_, san);
            error_msg += " (ethernet send to core with L1 destination overflow).";
            break;
        case dev_msgs::DebugSanitizeEthSrcL1AddrOverflow:
            error_msg = get_l1_target_str(reader_.env.get_hal(), programmable_core_type_, san);
            error_msg += " (ethernet send with L1 source overflow).";
            break;
        case dev_msgs::DebugSanitizeCBOutOfBounds:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (NOC transaction overflows a circular buffer).";
            break;
        case dev_msgs::DebugSanitizeNocInvalidTxnId:
            error_msg = fmt::format(
                "{} used invalid NoC transaction id {} (exceeds max {}).",
                get_riscv_name(reader_.env.get_hal(), programmable_core_type_, san.which_risc()),
                san.l1_addr(),
                san.len());
            break;
        case dev_msgs::DebugSanitizeNocSharedCmdBuf: {
            // Only the two data movement RISCs of a Tensix core share a NOC; which_risc is 0 or 1.
            const uint32_t other_risc = san.which_risc() == 0 ? 1 : 0;
            error_msg = fmt::format(
                "{} issued a NoC command on noc{} command buffer {}, which {} has also used on it (its command "
                "buffers: {:#x}). Two dedicated-NOC data movement kernels sharing a NOC "
                "(DataMovement1XXConfig::dedicated_noc_sharing) must program disjoint command buffers.",
                get_riscv_name(reader_.env.get_hal(), programmable_core_type_, san.which_risc()),
                noc,
                san.l1_addr(),
                get_riscv_name(reader_.env.get_hal(), programmable_core_type_, other_risc),
                san.len());
        } break;
        case dev_msgs::DebugSanitizeNocReadToRegAddr:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg +=
                " (NOC read lands in a local register; on Quasar the NIU can strand the response and stall L1 "
                "writes, reads must land in L1).";
            break;
        case dev_msgs::DebugSanitizeNocMulticastOutsideNodeSet:
            error_msg = get_noc_target_str(reader_.env, reader_.device_id, programmable_core_type_, noc, san);
            error_msg += " (multicast rectangle reaches nodes outside the destination).";
            break;
        default:
            error_msg = fmt::format(
                "Watcher unexpected data corruption, noc debug state on core {}, unknown failure code: {}",
                virtual_coord_.str(),
                san.return_code());
            error_msg += " (corrupted noc sanitization state - unknown failure code).";
    }

    // If we logged an error, print to stdout and throw.
    if (!error_msg.empty()) {
        log_warning(tt::LogMetal, "Watcher detected NOC error and stopped device:");
        log_warning(tt::LogMetal, "{}: {}", core_str_, error_msg);
        DumpWaypoints(true);
        DumpRingBuffer(true);
        LogRunningKernels();
        // Save the error string for checking later in unit tests.
        reader_.watcher_server.set_exception_message(fmt::format("{}: {}", core_str_, error_msg));
        TT_THROW("{}: {}", core_str_, error_msg);
    }
}

void WatcherDeviceReader::Core::DumpAssertStatus() const {
    auto assert_status = mbox_data_.watcher().assert_status();
    // On the qsr.s1 model an assert record can reach the host partially written through the cached L1
    // alias: the firmware claims the record before filling it, and its TRISC boot assert shows up with
    // the claim but failure code 0, or with a garbled claim. On that model only, such a record is
    // reported and polling continues.
    const bool qsr_s1 = reader_.env.get_rtoptions().is_qsr_s1_simulator();
    const bool tolerant_record = qsr_s1;
    if (assert_status.tripped() == dev_msgs::DebugAssertOK) {
        if (assert_status.line_num() == DEBUG_SANITIZE_SENTINEL_OK_16 &&
            assert_status.which() == DEBUG_SANITIZE_SENTINEL_OK_8) {
            reader_.partial_assert_polls_.erase(virtual_coord_);
            return;  // no assert tripped, nothing to do
        }
        // assert_and_hang() writes tripped last, so a record read as OK with its other fields set may be one the
        // device is still writing: read it again at the next dump.
        if (++reader_.partial_assert_polls_[virtual_coord_] < max_partial_sanitize_polls) {
            return;
        }
        if (tolerant_record) {
            log_warning(
                tt::LogMetal,
                "Watcher assert record on {} reported OK with non-sentinel fields (which={} line=0x{:x}); ignoring "
                "(qsr.s1 simulator, partial record)",
                core_str_,
                assert_status.which(),
                assert_status.line_num());
            return;
        }
        TT_THROW(
            "Watcher unexpected assert state on core {}, reported OK but got processor {}, line {}.",
            virtual_coord_.str(),
            assert_status.which(),
            assert_status.line_num());
    }
    if (tolerant_record) {
        // The firmware claims the record (claim == DEBUG_ASSERT_CLAIMED) before filling it, so a tripped record
        // without the claim was not written by assert_and_hang().
        log_warning(
            tt::LogMetal,
            "Watcher assert record on {}: tripped={} which={} line_num=0x{:x} claim=0x{:x} hw_fault_info=0x{:016x}",
            core_str_,
            assert_status.tripped(),
            assert_status.which(),
            assert_status.line_num(),
            assert_status.claim(),
            assert_status.hw_fault_info());
    }
    std::string error_msg = fmt::format(
        "{}: {} ", core_str_, get_riscv_name(reader_.env.get_hal(), programmable_core_type_, assert_status.which()));
    std::string assert_msg = get_debug_assert_message(
        static_cast<dev_msgs::debug_assert_type_t>(assert_status.tripped()),
        assert_status.line_num(),
        assert_status.hw_fault_info());
    if (assert_msg.empty()) {
        LogRunningKernels();
        if (tolerant_record) {
            DumpWaypoints(true);
            DumpRingBuffer(true);
            log_warning(
                tt::LogMetal,
                "Watcher assert record on {} has unknown failure code {}; continuing to poll (qsr.s1 simulator, "
                "partial record)",
                core_str_,
                assert_status.tripped());
            return;
        }
        TT_THROW(
            "Watcher data corruption, noc assert state on core {} unknown failure code: {}.\n",
            virtual_coord_.str(),
            assert_status.tripped());
    }
    error_msg += assert_msg;
    error_msg += fmt::format(" Current kernel: {}.", GetKernelName(assert_status.which()));
    log_warning(tt::LogMetal, "Watcher stopped the device due to tripped assert, see watcher log for more details");
    log_warning(tt::LogMetal, "{}", error_msg);
    DumpWaypoints(true);
    DumpRingBuffer(true);
    LogRunningKernels();
    if (qsr_s1 && assert_status.claim() != dev_msgs::DEBUG_ASSERT_CLAIMED) {
        log_warning(
            tt::LogMetal,
            "Watcher assert record on {} noted; continuing to poll (qsr.s1 simulator, partial record)",
            core_str_);
        return;
    }
    reader_.watcher_server.set_exception_message(error_msg);
    TT_THROW("Watcher detected tripped assert and stopped device.");
}

void WatcherDeviceReader::Core::DumpPauseStatus() const {
    auto pause_status = mbox_data_.watcher().pause_status();
    const auto& hal = reader_.env.get_hal();
    // Just record which cores are paused, printing handled at the end.
    auto num_processors = hal.get_num_risc_processors(programmable_core_type_);
    uint32_t unpause = pause_status.unpause();
    for (uint32_t processor_index = 0; processor_index < num_processors; processor_index++) {
        auto pause = pause_status.flags()[processor_index];
        if (pause == 1 || pause == 2) {
            // Paused until its unpause bit changes from pause - 1. If it already has, we let it go in an earlier
            // dump and it hasn't cleared its flag yet.
            if (((unpause >> processor_index) & 1) == static_cast<uint32_t>(pause - 1)) {
                dump_data_.paused_cores.insert({virtual_coord_, processor_index});
            }
        } else if (pause > 2) {
            string error_reason = fmt::format(
                "Watcher data corruption, pause state on core {} unknown code: {}.\n", virtual_coord_.str(), pause);
            log_warning(tt::LogMetal, "{}: {}", core_str_, error_reason);
            DumpWaypoints(true);
            DumpRingBuffer(true);
            LogRunningKernels();
            // Save the error string for checking later in unit tests.
            reader_.watcher_server.set_exception_message(fmt::format("{}: {}", core_str_, error_reason));
            TT_THROW("{}", error_reason);
        }
    }
}

void WatcherDeviceReader::Core::DumpEthLinkStatus() const {
    auto eth_link_status = mbox_data_.watcher().eth_status();
    if (eth_link_status.link_down() == 0) {
        return;
    }
    auto noc0_core = reader_.env.get_cluster()
                         .get_soc_desc(reader_.device_id)
                         .translate_coord_to(virtual_coord_, CoordSystem::TRANSLATED, CoordSystem::NOC0);
    string error_msg = fmt::format(
        "Watcher detected that active eth link on virtual core {} (noc0 core: {}) went down after training.\n",
        virtual_coord_.str(),
        noc0_core.str());
    log_warning(tt::LogMetal, "{}", error_msg);
    DumpWaypoints();
    DumpRingBuffer();
    LogRunningKernels();
    reader_.watcher_server.set_exception_message(fmt::format("{}: {}", core_str_, error_msg));
    TT_THROW("{}: {}", core_str_, error_msg);
}

void WatcherDeviceReader::Core::DumpRingBuffer(bool to_stdout) const {
    const auto& hal = reader_.env.get_hal();

    // On Quasar and Blackhole, use MPSC ring buffer format
    if (hal.has_mpsc_ring_buffer()) {
        DumpMpscRingBuffer(to_stdout);
        return;
    }

    // WH: SPSC ring buffer - cast byte array wrapper to impl struct
    const auto* ring_buf_data =
        reinterpret_cast<const debug_spsc_ring_buf_msg_t*>(mbox_data_.watcher().debug_ring_buf().data().data());

    EmitRingBuffer(FormatRingBuffer(reader_.env.get_hal(), *ring_buf_data, programmable_core_type_), to_stdout);
}

// Either dumps to stdout or to the log file.
void WatcherDeviceReader::Core::EmitRingBuffer(const std::vector<std::string>& lines, bool to_stdout) const {
    if (lines.empty()) {
        return;
    }
    string out = "\n\tdebug_ring_buffer=\n\t" + fmt::format("{}", fmt::join(lines, "\n\t"));
    if (to_stdout) {
        log_info(tt::LogMetal, "Last ring buffer status: {}", out);
    } else {
        fprintf(reader_.f, "%s", out.c_str());
    }
}

void WatcherDeviceReader::Core::DumpMpscRingBuffer(bool to_stdout) const {
    const auto& hal = reader_.env.get_hal();
    const auto* rb =
        reinterpret_cast<const debug_mpsc_ring_buf_view_t*>(mbox_data_.watcher().debug_ring_buf().data().data());

    uint32_t capacity = hal.get_ring_buffer_capacity();
    uint32_t mask = capacity - 1;  // capacity is a power of two
    // Quasar keeps head outside the mailbox, snapshotted alongside it, except on CCE cores (Mimir DRISC,
    // Keraunos Ethernet), which keep it in the mailbox as Blackhole does.
    uint32_t head = mpsc_head_outside_mailbox(hal, programmable_core_type_) ? ring_buf_head_ : rb->head;

    // Check every slot: head restarts at 0 after a rewind, so a small head doesn't mean few entries.
    std::vector<uint32_t> data, thread_indices;  // newest first
    data.reserve(capacity);
    thread_indices.reserve(capacity);
    for (uint32_t i = 0; i < capacity; i++) {
        const auto& slot = rb->slots[(head - 1 - i) & mask];
        // write_id is thread_idx + 1, so 0 means the slot was never written.
        if (slot.write_id == 0) {
            continue;
        }
        data.push_back(slot.data);
        thread_indices.push_back(slot.write_id - 1);
    }

    EmitRingBuffer(FormatRingBuffer(reader_.env.get_hal(), data, thread_indices, programmable_core_type_), to_stdout);
}

void WatcherDeviceReader::Core::DumpRunState(uint32_t state) const {
    char code = 'U';
    if (state == dev_msgs::RUN_MSG_INIT) {
        code = 'I';
    } else if (state == dev_msgs::RUN_MSG_GO) {
        code = 'G';
    } else if (state == dev_msgs::RUN_MSG_DONE) {
        code = 'D';
    } else if (state == dev_msgs::RUN_MSG_RESET_READ_PTR) {
        code = 'R';
    } else if (state == dev_msgs::RUN_MSG_RESET_READ_PTR_FROM_HOST) {
        code = 'H';
    } else if (state == dev_msgs::RUN_MSG_REPLAY_TRACE) {
        code = 'T';
    } else if (state == dev_msgs::RUN_SYNC_MSG_LOAD) {
        code = 'L';
    } else if (state == dev_msgs::RUN_SYNC_MSG_WAITING_FOR_RESET) {
        code = 'W';
    } else if (state == dev_msgs::RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
        code = 'S';
    } else if (state == dev_msgs::RUN_SYNC_MSG_DFB_DRAINING) {
        code = 'E';
    }
    if (code == 'U') {
        LogRunningKernels();
        TT_THROW(
            "Watcher data corruption, unexpected run state on core{}: {} (expected {}, {}, {}, {}, {}, {}, {}, {}, {}, "
            "or {})",
            virtual_coord_.str(),
            state,
            dev_msgs::RUN_MSG_INIT,
            dev_msgs::RUN_MSG_GO,
            dev_msgs::RUN_MSG_DONE,
            dev_msgs::RUN_MSG_RESET_READ_PTR,
            dev_msgs::RUN_MSG_RESET_READ_PTR_FROM_HOST,
            dev_msgs::RUN_MSG_REPLAY_TRACE,
            dev_msgs::RUN_SYNC_MSG_LOAD,
            dev_msgs::RUN_SYNC_MSG_WAITING_FOR_RESET,
            dev_msgs::RUN_SYNC_MSG_INIT_SYNC_REGISTERS,
            dev_msgs::RUN_SYNC_MSG_DFB_DRAINING);
    } else {
        fprintf(reader_.f, "%c", code);
    }
}

void WatcherDeviceReader::Core::SetEnableFlags(uint32_t enables) const {
    const auto& hal = reader_.env.get_hal();
    // Get enable flags symbols for watcher log
    const auto& symbols = reader_.get_cached_enable_symbols(programmable_core_type_);
    TT_ASSERT(!symbols.empty(), "No enable symbols found for core type {}", static_cast<int>(programmable_core_type_));

    if (hal.get_arch() == tt::ARCH::QUASAR) {
        // On Quasar, we use a new format to represent enable/disable: hex bitmask for all processor types
        if (programmable_core_type_ == HalProgrammableCoreType::TENSIX) {
            // Enables bits: [0, 1, .. dm_count): one per DM processor
            uint32_t dm_count = hal.get_processor_types_count(
                programmable_core_type_, static_cast<uint32_t>(HalProcessorClassType::DM));
            uint32_t num_fw_binaries = hal.get_processor_class_num_fw_binaries(
                hal.get_programmable_core_type_index(programmable_core_type_),
                static_cast<uint32_t>(HalProcessorClassType::COMPUTE));
            uint32_t num_triscs = hal.get_processor_types_count(
                programmable_core_type_, static_cast<uint32_t>(HalProcessorClassType::COMPUTE));
            uint32_t num_clusters = num_triscs / num_fw_binaries;  // Neo0, Neo1, Neo2, Neo3

            fprintf(reader_.f, "%s%X ", symbols[0].c_str(), enables & ((1u << dm_count) - 1));
            uint32_t cluster_val = 0;

            // On Quasar, compute clusters are all enabled as one unit
            // So just poll enable bit of first TRISC of each compute cluster
            // Enables bits: [dm_count + c*num_fw_binaries]
            for (uint32_t c = 0; c < num_clusters; c++) {
                if (enables & (1u << (dm_count + c * num_fw_binaries))) {
                    cluster_val |= (1u << c);
                }
            }
            fprintf(reader_.f, "%s%X ", symbols[1].c_str(), cluster_val);
        } else {
            // ETH on Quasar: single E: hex symbol, all processor bits
            fprintf(reader_.f, "%s%X ", symbols[0].c_str(), enables);
        }
    } else {
        // WH/BH: case-toggle format
        for (size_t i = 0; i < symbols.size(); i++) {
            for (char c : symbols[i]) {
                fputc((enables & (1u << i)) ? c : (char)tolower(static_cast<unsigned char>(c)), reader_.f);
            }
        }
    }
}

void WatcherDeviceReader::Core::DumpLaunchMessage() const {
    auto subordinate_sync = mbox_data_.subordinate_sync();
    const auto& hal = reader_.env.get_hal();
    fprintf(reader_.f, "rmsg:");
    if (launch_msg_.kernel_config().mode() == dev_msgs::DISPATCH_MODE_DEV) {
        fprintf(reader_.f, "D");
    } else if (launch_msg_.kernel_config().mode() == dev_msgs::DISPATCH_MODE_HOST) {
        fprintf(reader_.f, "H");
    } else {
        LogRunningKernels();
        TT_THROW(
            "Watcher data corruption, unexpected launch mode on core {}: {} (expected {} or {})",
            virtual_coord_.str(),
            launch_msg_.kernel_config().mode(),
            dev_msgs::DISPATCH_MODE_DEV,
            dev_msgs::DISPATCH_MODE_HOST);
    }

    if (launch_msg_.kernel_config().brisc_noc_id() == 0 || launch_msg_.kernel_config().brisc_noc_id() == 1) {
        fprintf(reader_.f, "%d", launch_msg_.kernel_config().brisc_noc_id());
    } else {
        LogRunningKernels();
        TT_THROW(
            "Watcher data corruption, unexpected brisc noc_id on core {}: {} (expected 0 or 1)",
            virtual_coord_.str(),
            launch_msg_.kernel_config().brisc_noc_id());
    }
    if (mbox_data_.go_message_index() < dev_msgs::go_message_num_entries) {
        // The go message for the launch message slot the core is on.
        auto go_ring = mbox_data_.go_messages()[mbox_data_.go_message_index()].slot();
        DumpRunState(go_ring[mbox_data_.launch_msg_rd_ptr() % go_ring.size()].signal());
    } else {
        LogRunningKernels();
        TT_THROW(
            "Watcher data corruption, unexpected go message index on core {}: {} (expected < {})",
            virtual_coord_.str(),
            mbox_data_.go_message_index(),
            dev_msgs::go_message_num_entries);
    }

    fprintf(reader_.f, "|");
    auto num_processors = hal.get_num_risc_processors(programmable_core_type_);
    uint32_t all_enable_mask = (1u << num_processors) - 1;
    uint32_t enables = launch_msg_.kernel_config().enables();
    if (enables & ~all_enable_mask) {
        LogRunningKernels();
        TT_THROW(
            "Watcher data corruption, unexpected kernel enable on core {}: {} (expected only low bits set)",
            virtual_coord_.str(),
            enables);
    }

    // Set the processor enable flags per log line entry
    SetEnableFlags(enables);

    fprintf(reader_.f, " h_id:%3d ", launch_msg_.kernel_config().host_assigned_id());
    uint32_t num_subordinates = hal.get_num_risc_processors(programmable_core_type_) - 1;
    uint32_t dm_subordinates =
        hal.get_processor_types_count(programmable_core_type_, static_cast<uint32_t>(HalProcessorClassType::DM)) - 1;
    if (num_subordinates > 0) {
        fprintf(reader_.f, "smsg:");
        // On Quasar TENSIX, subordinate_sync.map() layout is:
        // dm1 .. dm7, padding, neo0_trisc0, neo0_trisc1 .. neo3_trisc3
        // so we must skip the padding byte between DM and NEO entries.
        const bool skip_padding =
            (hal.get_arch() == tt::ARCH::QUASAR) && (programmable_core_type_ == HalProgrammableCoreType::TENSIX);
        for (uint32_t i = 0, dumped = 0; dumped < num_subordinates; ++i) {
            if (skip_padding && (i == dm_subordinates)) {
                continue;
            }
            DumpRunState(subordinate_sync.map()[i]);
            dumped++;
        }
        fprintf(reader_.f, " ");
    }
}

void WatcherDeviceReader::Core::DumpWaypoints(bool to_stdout) const {
    auto debug_waypoint = mbox_data_.watcher().debug_waypoint();
    std::vector<std::string> risc_status;
    risc_status.reserve(debug_waypoint.size());

    for (auto cpu : debug_waypoint) {
        auto& status = risc_status.emplace_back();
        for (char v : cpu.waypoint()) {
            if (v == 0) {
                break;
            }
            if (isprint(v)) {
                status += v;
            } else {
                LogRunningKernels();
                TT_THROW(
                    "Watcher data corrupted, unexpected debug status on core {}, unprintable character {}",
                    virtual_coord_.str(),
                    (int)v);
            }
        }
    }
    // Pad riscv status to 4 chars for alignment
    if (to_stdout) {
        log_info(tt::LogMetal, "Last waypoint: {:>4}", fmt::join(risc_status, ","));
    } else {
        fmt::print(reader_.f, "{:>4}  ", fmt::join(risc_status, ","));
    }
}

void WatcherDeviceReader::Core::DumpEthFwStage() const {
    const auto& hal = reader_.env.get_hal();
    const std::vector<uint32_t> slots = tt::llrt::read_eth_fw_stage_slots(
        hal, reader_.env.get_cluster(), reader_.device_id, virtual_coord_, programmable_core_type_);
    if (slots.empty()) {
        // FW stage breadcrumb not mapped for this arch (only instrumented on Blackhole).
        return;
    }
    fprintf(
        reader_.f,
        "fw_stage:%s  ",
        tt::llrt::format_eth_fw_stage_slots(hal, programmable_core_type_, slots, "|").c_str());
}

void WatcherDeviceReader::Core::DumpSyncRegs() const {
    const auto& hal = reader_.env.get_hal();

    if (hal.has_stream_registers()) {
        uint32_t operand_start_stream = hal.get_operand_start_stream();
        uint32_t max_dfbs = hal.get_num_dataflow_buffers();

        // Read back all of the stream state, most of it is unused
        std::vector<uint32_t> data;
        for (uint32_t operand = 0; operand < max_dfbs; operand++) {
            uint32_t base = hal.get_noc_overlay_start_addr() +
                            ((operand_start_stream + operand) * hal.get_noc_stream_reg_space_size());

            uint32_t rcvd_addr = base + (hal.get_noc_stream_remote_dest_buf_size_reg_index() * sizeof(uint32_t));
            data = reader_.env.get_cluster().read_core(reader_.device_id, virtual_coord_, rcvd_addr, sizeof(uint32_t));
            uint32_t rcvd = data[0];

            uint32_t ackd_addr = base + (hal.get_noc_stream_remote_dest_buf_start_reg_index() * sizeof(uint32_t));
            data = reader_.env.get_cluster().read_core(reader_.device_id, virtual_coord_, ackd_addr, sizeof(uint32_t));
            uint32_t ackd = data[0];

            if (rcvd != ackd) {
                fprintf(reader_.f, "cb[%u](rcv %u!=ack %u) ", operand, rcvd, ackd);
            }
        }
    }

    // Reads posted/acked tile counters used in DFB synchronization.
    // Mismatch indicates a stalled producer/consumer relationship.
    // Remapper may be globally enabled while STRIDED DFBs still use default mirroring, and a core
    // can mix remapped + plain TCs — dump both, skipping remapper-covered TCs in the bypass path.
    if (hal.has_tile_counter_registers()) {
        std::unordered_set<uint32_t> remapped_tc_keys;
        if (hal.has_remapper()) {
            auto data = reader_.env.get_cluster().read_core(
                reader_.device_id, virtual_coord_, hal.get_remapper_global_control_addr(), sizeof(uint32_t));
            if ((data[0] & 0x1) != 0) {
                remapped_tc_keys = DumpTileCountersWithRemapper();
            }
        }
        DumpTileCountersBypass(remapped_tc_keys);
    }
}

void WatcherDeviceReader::Core::DumpTileCountersBypass(const std::unordered_set<uint32_t>& skip_tc_keys) const {
    const auto& hal = reader_.env.get_hal();

    // NEO side for reading tiles_available directly
    // In bypass mode, producer/consumer share same TC
    uint32_t neo_tc_base_addr = hal.get_neo_tile_counters_base_addr();
    uint32_t neo_tc_stride = hal.get_neo_tile_counters_stride();
    uint32_t neo_tc_size = hal.get_neo_tile_counters_size();
    uint32_t neo_tc_tiles_available_offset = hal.get_neo_tile_counters_tiles_available_offset();
    uint32_t neo_tc_buffer_capacity_offset = hal.get_neo_tile_counters_buffer_capacity_offset();

    for (uint32_t i = 0; i < hal.get_num_tile_counters(); i++) {
        if (skip_tc_keys.contains(i)) {
            continue;
        }
        uint32_t neo_id = i / dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM;
        uint32_t tc_id = i % dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM;

        uint32_t neo_tc_base = neo_tc_base_addr + (neo_id * neo_tc_stride) + (tc_id * neo_tc_size);

        auto capacity_data = reader_.env.get_cluster().read_core(
            reader_.device_id, virtual_coord_, neo_tc_base + neo_tc_buffer_capacity_offset, sizeof(uint32_t));
        uint32_t buffer_capacity = capacity_data[0];

        auto tiles_avail_data = reader_.env.get_cluster().read_core(
            reader_.device_id, virtual_coord_, neo_tc_base + neo_tc_tiles_available_offset, sizeof(uint32_t));
        uint32_t tiles_to_consume = tiles_avail_data[0];

        // tiles_to_consume > 0 means posted != acked (consumer has unprocessed tiles)
        // Sanity: tiles_to_consume can't exceed buffer_capacity
        if (tiles_to_consume != 0 && tiles_to_consume <= buffer_capacity) {
            // Bypass mode: producer/consumer share same TC; producer identity not available without DFB config
            fprintf(reader_.f, "\n  remapper:N/A NEO_%u tc_id:%u tiles_to_consume:%u", neo_id, tc_id, tiles_to_consume);
        }
    }
}

// Dump tile counter mismatches for programmed remapper pairs.
// Remapper maps clientL (1 endpoint) <-> clientR (up to 4 endpoints):
//   - clientL_is_producer=true:  1 producer (clientL) -> 1-4 consumers (clientR)
//   - clientL_is_producer=false: 1-4 producers (clientR) -> 1 consumer (clientL)
// tiles_to_consume = posted - acked; non-zero indicates stuck tiles.
// Returns the NEO TC keys DumpTileCountersBypass must skip: counters of armed pairs and the NEO copies a pair cuts off.
std::unordered_set<uint32_t> WatcherDeviceReader::Core::DumpTileCountersWithRemapper() const {
    const auto& hal = reader_.env.get_hal();
    std::unordered_set<uint32_t> remapped_tc_keys;

    uint32_t neo_tc_base_addr = hal.get_neo_tile_counters_base_addr();
    uint32_t neo_tc_stride = hal.get_neo_tile_counters_stride();
    uint32_t neo_tc_size = hal.get_neo_tile_counters_size();
    uint32_t neo_tc_tiles_available_offset = hal.get_neo_tile_counters_tiles_available_offset();
    uint32_t neo_tc_buffer_capacity_offset = hal.get_neo_tile_counters_buffer_capacity_offset();

    auto claim_neo_tc = [&](uint32_t client_id, uint32_t tc_id) {
        if (tc_id >= dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM) {
            return;
        }
        uint32_t neo_id = client_id % overlay::NEO_0;
        remapped_tc_keys.insert(neo_id * dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM + tc_id);
    };

    auto read_tiles_to_consume = [&](uint32_t client_id, uint32_t tc_id) -> std::pair<uint32_t, uint32_t> {
        uint32_t neo_id = client_id % overlay::NEO_0;
        uint32_t neo_tc_base = neo_tc_base_addr + (neo_id * neo_tc_stride) + (tc_id * neo_tc_size);
        auto capacity_data = reader_.env.get_cluster().read_core(
            reader_.device_id, virtual_coord_, neo_tc_base + neo_tc_buffer_capacity_offset, sizeof(uint32_t));
        auto tiles_avail_data = reader_.env.get_cluster().read_core(
            reader_.device_id, virtual_coord_, neo_tc_base + neo_tc_tiles_available_offset, sizeof(uint32_t));
        return {tiles_avail_data[0], capacity_data[0]};
    };

    for (uint32_t pair_idx = 0; pair_idx < hal.get_remapper_num_pairs(); pair_idx++) {
        uint32_t clientL_addr =
            hal.get_remapper_client_l_config_base_addr() + pair_idx * hal.get_remapper_pair_stride();
        uint32_t clientR_addr =
            hal.get_remapper_client_r_config_base_addr() + pair_idx * hal.get_remapper_pair_stride();

        auto clientL_data =
            reader_.env.get_cluster().read_core(reader_.device_id, virtual_coord_, clientL_addr, sizeof(uint32_t));
        auto clientR_data =
            reader_.env.get_cluster().read_core(reader_.device_id, virtual_coord_, clientR_addr, sizeof(uint32_t));

        overlay::tClientL_Config_Reg_u clientL;
        overlay::tClientR_Config_Reg_u clientR;
        clientL.val = clientL_data[0];
        clientR.val = clientR_data[0];

        if (clientL.f.valid == 0) {
            continue;
        }

        uint32_t id_R[4] = {clientR.f.id_0, clientR.f.id_1, clientR.f.id_2, clientR.f.id_3};
        uint32_t cnt_sel_R[4] = {clientR.f.cnt_sel_0, clientR.f.cnt_sel_1, clientR.f.cnt_sel_2, clientR.f.cnt_sel_3};
        bool clientL_is_producer = clientL.f.clientl_is_producer;

        if (clientL_is_producer) {
            // 1 producer (clientL) -> 1 to possibly many consumers (clientR)
            uint32_t prod_id = clientL.f.id_L;
            uint32_t prod_tc_id = clientL.f.cnt_sel_L;
            claim_neo_tc(prod_id, prod_tc_id);

            for (uint32_t slot = 0; slot < 4; slot++) {
                if (!(clientL.f.valid & (1 << slot))) {
                    continue;
                }
                uint32_t cons_id = id_R[slot];
                uint32_t cons_tc_id = cnt_sel_R[slot];
                claim_neo_tc(cons_id, cons_tc_id);
                if (cons_id < overlay::NEO_0) {
                    continue;
                }

                auto [tiles_to_consume, buffer_capacity] = read_tiles_to_consume(cons_id, cons_tc_id);
                if (tiles_to_consume != 0 && tiles_to_consume <= buffer_capacity) {
                    fprintf(reader_.f, "\n  remapper[%u] ", pair_idx);
                    fprintClientName(reader_.f, prod_id);
                    fprintf(reader_.f, " tc_id:%u -> ", prod_tc_id);
                    fprintClientName(reader_.f, cons_id);
                    fprintf(reader_.f, " tc_id:%u tiles_to_consume:%u", cons_tc_id, tiles_to_consume);
                }
            }
        } else {
            // 1 to possibly many producers (clientR) -> 1 consumer (clientL)
            uint32_t cons_id = clientL.f.id_L;
            uint32_t cons_tc_id = clientL.f.cnt_sel_L;
            claim_neo_tc(cons_id, cons_tc_id);

            for (uint32_t slot = 0; slot < 4; slot++) {
                if (!(clientL.f.valid & (1 << slot))) {
                    continue;
                }
                claim_neo_tc(id_R[slot], cnt_sel_R[slot]);
            }
            if (cons_id < overlay::NEO_0) {
                continue;
            }

            auto [tiles_to_consume, buffer_capacity] = read_tiles_to_consume(cons_id, cons_tc_id);
            if (tiles_to_consume != 0 && tiles_to_consume <= buffer_capacity) {
                fprintf(reader_.f, "\n  remapper[%u] ", pair_idx);
                for (uint32_t slot = 0; slot < 4; slot++) {
                    if (!(clientL.f.valid & (1 << slot))) {
                        continue;
                    }
                    fprintClientName(reader_.f, id_R[slot]);
                    fprintf(reader_.f, " ");
                }
                fprintf(reader_.f, "-> ");
                fprintClientName(reader_.f, cons_id);
                fprintf(reader_.f, " tc_id:%u tiles_to_consume:%u", cons_tc_id, tiles_to_consume);
            }
        }
    }
    return remapped_tc_keys;
}

void WatcherDeviceReader::Core::DumpStackUsage() const {
    auto stack_usage_mbox = mbox_data_.watcher().stack_usage();
    const auto& hal = reader_.env.get_hal();
    auto num_processors = hal.get_num_risc_processors(programmable_core_type_);
    for (uint32_t processor_index = 0; processor_index < num_processors; processor_index++) {
        const auto& usage = stack_usage_mbox.cpu()[processor_index];
        if (usage.min_free()) {
            auto [processor_class, processor_type] =
                hal.get_processor_class_and_type_from_index(programmable_core_type_, processor_index);
            HalProcessorIdentifier processor = {
                programmable_core_type_, processor_class, static_cast<int>(processor_type)};
            auto& slot = dump_data_.highest_stack_usage[processor];
            if (usage.min_free() <= slot.stack_free) {
                slot = {virtual_coord_, static_cast<uint16_t>(usage.min_free() - 1), usage.watcher_kernel_id()};
            }
        }
    }
}

void WatcherDeviceReader::Core::ValidateKernelIDs() const {
    const auto& hal = reader_.env.get_hal();
    auto num_processors = hal.get_num_risc_processors(programmable_core_type_);
    for (size_t i = 0; i < num_processors; i++) {
        uint16_t watcher_kernel_id = launch_msg_.kernel_config().watcher_kernel_ids()[i];
        if (watcher_kernel_id >= reader_.num_kernel_names()) {
            TT_THROW(
                "Watcher data corruption, unexpected {} kernel id on Device {} core {}: {} (last valid {})",
                get_riscv_name(hal, programmable_core_type_, i),
                reader_.device_id,
                virtual_coord_.str(),
                watcher_kernel_id,
                reader_.num_kernel_names());
        }
        dump_data_.used_kernel_names[watcher_kernel_id] = true;
    }
}

void WatcherDeviceReader::Core::LogRunningKernels() const {
    const auto& hal = reader_.env.get_hal();
    auto num_processors = hal.get_num_risc_processors(programmable_core_type_);
    log_info(tt::LogMetal, "While running kernels:");
    for (size_t i = 0; i < num_processors; i++) {
        log_info(tt::LogMetal, " {}: {}", get_riscv_name(hal, programmable_core_type_, i), GetKernelName(i));
    }
}

std::string WatcherDeviceReader::Core::GetKernelName(uint32_t processor_index) const {
    TT_FATAL(processor_index < launch_msg_.kernel_config().watcher_kernel_ids().size(), "processor_index out of range");
    return reader_.kernel_name(launch_msg_.kernel_config().watcher_kernel_ids()[processor_index]);
}

std::string WatcherDeviceReader::kernel_name(size_t kernel_id) const {
    const std::lock_guard<std::mutex> lock(kernel_names_mutex);
    if (kernel_id >= kernel_names.size()) {
        return fmt::format("<unregistered kernel id {}>", kernel_id);
    }
    return kernel_names[kernel_id];
}

size_t WatcherDeviceReader::num_kernel_names() const {
    const std::lock_guard<std::mutex> lock(kernel_names_mutex);
    return kernel_names.size();
}

}  // namespace tt::tt_metal
