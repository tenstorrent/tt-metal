// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <enchantum/enchantum.hpp>

#include <cstdint>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/mesh/legacy/device.hpp>
#include "erisc_datamover_builder.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "impl/streaming_profiler/sync/link_sync.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/telemetry/code_profiling_types.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_trimming_types.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <vector>
#include <map>
#include <fmt/format.h>

#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_trid_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/connection_writer_adapter.hpp"
#include "tt_metal/fabric/builder/fabric_master_router_selection.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/llrt/hal.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include "tt_metal/llrt/rtoptions.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_metal {
class Program;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {

size_t FabricEriscDatamoverBuilder::get_max_packet_payload_size_for_arch(tt::ARCH arch) {
    switch (arch) {
        case tt::ARCH::WORMHOLE_B0: return max_packet_payload_size_bytes_wormhole;
        case tt::ARCH::BLACKHOLE: return max_packet_payload_size_bytes_blackhole;
        default:
            TT_FATAL(false, "Custom packet sizes not supported for architecture: {}", tt::arch_to_str(arch));
            return 0;  // unreachable
    }
}

// The channel structure is as follows:
//              &header->  |----------------| channel_base_address
//                         |    header      |
//             &payload->  |----------------|
//                         |                |
//                         |    payload     |
//                         |                |
//        &channel_sync->  |----------------|
//                         |  channel_sync  |
//                         ------------------
//

/**
 * Configure RISC settings based on architecture and RISC ID.
 * This function centralizes the per-ERISC configuration logic for easy modification.
 *
 * @param risc_id The RISC ID (0 or 1)
 * @param arch The architecture (WORMHOLE_B0 or BLACKHOLE)
 * @param enable_handshake Output parameter for handshake enable
 * @param enable_context_switch Output parameter for context switch enable
 * @param enable_interrupts Output parameter for interrupts enable
 * @param is_sender_channel_serviced Output parameter for sender channel service flags
 * @param is_receiver_channel_serviced Output parameter for receiver channel service flags
 */
namespace {
// The router's support matrix (fabric_erisc_router.cpp; the kernel keeps only the invariants every build has): the
// configurations the router is built and validated for. Every router kernel's compile-time args pass through here, so
// a configuration outside the matrix fails on the host, with its reason, instead of building a router for it.
void validate_router_config(tt::ARCH arch, const std::unordered_map<std::string, uint32_t>& named_args) {
    const auto arg = [&](const char* name) { return named_args.at(name); };
    const bool is_2d = arg("IS_2D_FABRIC") != 0;
    const bool udm_mode = arg("UDM_MODE") != 0;
    const bool tensix_mux_mode = arg("FABRIC_TENSIX_EXTENSION_MUX_MODE") != 0 && !udm_mode;
    const bool has_vc1 = arg("ACTUAL_VC1_SENDER_CHANNELS") > 0;
    const uint32_t vc2_sender_channels = arg("ACTUAL_VC2_SENDER_CHANNELS");
    const uint32_t num_active_eriscs = arg("NUM_ACTIVE_ERISCS");
    const bool deadlock_avoidance = arg("ENABLE_DEADLOCK_AVOIDANCE") != 0;
    const uint32_t local_tensix_connections = arg("NUM_DS_OR_LOCAL_TENSIX_CONNECTIONS");

    TT_FATAL(
        arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0,
        "the router supports Blackhole and Wormhole only");
    TT_FATAL(arch != tt::ARCH::WORMHOLE_B0 || num_active_eriscs == 1, "the router runs on one ERISC on Wormhole");
    // VC1 traffic would go router to router around the muxes, but the host gives VC1's sender channels no slots there.
    TT_FATAL(!(tensix_mux_mode && has_vc1), "VC1 with the Tensix mux extension is not supported");
    // VC2 as FabricBuilderConfig builds it (Blackhole 2D, not UDM or the mux), with or without VC1: one worker channel
    // into a receiver channel of its own that only delivers (neighbour exchange), counter credits.
    const bool vc2_forwards = named_args.contains("VC2_DOWNSTREAM_EDM_SIZE");
    TT_FATAL(
        vc2_sender_channels == 0 ||
            (is_2d && arg("VC2_USES_COUNTER_CREDITS") != 0 &&
             (vc2_forwards || (vc2_sender_channels == 1 && arg("DISABLE_RX_CH2_FORWARDING") != 0))),
        "VC2 is supported as neighbour exchange on 2D routers, or forwarding on inter-domain fabrics");
    TT_FATAL(!vc2_forwards || (!udm_mode && !tensix_mux_mode), "VC2 forwards on fabrics without UDM or the mux");
    TT_FATAL(arg("ENABLE_FIRST_LEVEL_ACK_VC2") == 0, "first-level acks on VC2 are not supported");
    TT_FATAL(arg("VC2_CROSSOVER_TO_VC1") == 0, "VC2's crossover onto VC1 is not supported");
    // UDM as connect_to_local_tensix_builder builds it: one ERISC, 2D meshes, one local Tensix connection (the relay).
    TT_FATAL(
        !udm_mode || (num_active_eriscs == 1 && is_2d && !has_vc1 && !deadlock_avoidance && !tensix_mux_mode &&
                      local_tensix_connections == 1),
        "UDM is supported on one-ERISC 2D meshes with one relay");
    // The speedy path as ENABLE_SPEEDY_VC0 selects it: no bubble flow control or first-level acks on VC0, VC0's
    // receiver forwarding off.
    TT_FATAL(
        arg("ENABLE_SPEEDY_VC0") == 0 || (!deadlock_avoidance && arg("ENABLE_FIRST_LEVEL_ACK_VC0") == 0 &&
                                         arg("DISABLE_RX_CH0_FORWARDING") != 0 && !udm_mode),
        "the speedy path needs VC0 without bubble flow control, first-level acks or receiver forwarding");
    TT_FATAL(arg("ENABLE_RISC_CPU_DATA_CACHE") == 0, "the CPU data cache is not supported");
    TT_FATAL(arg("ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA") == 0, "the TX queue's spin-wait send is not supported");
    TT_FATAL(
        arg("PERF_TELEMETRY_MODE") == 0 || arg("PERF_TELEMETRY_MODE") == 1,
        "the perf recorder supports low-resolution bandwidth only");
    TT_FATAL(!tensix_mux_mode || num_active_eriscs == 1, "Tensix mux mode is supported on one ERISC");
    TT_FATAL(
        local_tensix_connections == 0 || tensix_mux_mode || udm_mode,
        "local Tensix connections are supported in mux mode and UDM only");
}

// No two credit or bookkeeping regions of a router may overlap, nor the far receivers it writes into, nor two roles
// share a stream register (the pinned dual-use ids in fabric_stream_assignment.hpp excepted). Channel buffers: the
// graph's.
void validate_router_resources(
    const std::unordered_map<std::string, uint32_t>& named_args,
    const RouterChannelLayout& peer_layout,
    const FabricEriscDatamoverConfig& config,
    const FabricNodeId& node,
    uint32_t eth_chan) {
    const size_t slot_bytes = named_args.at("CHANNEL_BUFFER_SIZE");
    struct Region {
        std::string name;
        size_t begin, end;
    };
    const auto overlaps = [&](std::vector<Region> regions, const char* what) {
        std::sort(regions.begin(), regions.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
        for (size_t i = 1; i < regions.size(); ++i) {
            TT_FATAL(
                regions[i].begin >= regions[i - 1].end,
                "router {} chan {}: {} {} [{:#x}, {:#x}) overlaps {} [{:#x}, {:#x})",
                node,
                eth_chan,
                what,
                regions[i].name,
                regions[i].begin,
                regions[i].end,
                regions[i - 1].name,
                regions[i - 1].begin,
                regions[i - 1].end);
        }
    };
    std::vector<Region> local;
    // each counter array is sized by the router config (by topology), so take its stride from the config
    const size_t counters = config.to_sender_channel_remote_completion_counters_base_addr -
                            config.to_sender_channel_remote_ack_counters_base_addr;
    for (const char* name :
         {"TO_SENDER_REMOTE_ACK_COUNTERS_BASE_ADDR",
          "TO_SENDER_REMOTE_COMPLETION_COUNTERS_BASE_ADDR",
          "LOCAL_RECEIVER_ACK_COUNTERS_BASE_ADDR",
          "LOCAL_RECEIVER_COMPLETION_COUNTERS_BASE_ADDR"}) {
        local.push_back({name, named_args.at(name), named_args.at(name) + counters});
    }
    for (const char* name :
         {"HANDSHAKE_ADDR",
          "TERMINATION_SIGNAL_ADDR",
          "EDM_LOCAL_SYNC_PTR_ADDR",
          "EDM_STATUS_PTR_ADDR",
          "EDM_LOCAL_TENSIX_SYNC_PTR_ADDR",
          "NOTIFY_WORKER_OF_READ_COUNTER_UPDATE_SRC_ADDR"}) {
        if (const auto it = named_args.find(name); it != named_args.end() && it->second != 0) {
            local.push_back({name, it->second, it->second + FabricEriscDatamoverConfig::field_size});
        }
    }
    if (config.inter_domain_ctrl_address != 0) {
        local.push_back(
            {"inter-domain control",
             config.inter_domain_ctrl_address,
             config.inter_domain_ctrl_address + config.inter_domain_ctrl_size});
    }
    local.push_back(
        {"sender bookkeeping", config.sender_channels_bookkeeping_start, config.sender_channels_bookkeeping_end});
    overlaps(std::move(local), "L1");
    std::vector<Region> far;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t c = 0; c < peer_layout.receivers[vc].size(); ++c) {
            const auto& r = peer_layout.receivers[vc][c];
            if (r.num_slots != 0) {
                far.push_back(
                    {fmt::format("far vc{} receiver {}", vc, c),
                     r.base_address,
                     r.base_address + r.num_slots * slot_bytes});
            }
        }
    }
    overlaps(std::move(far), "far L1");
    std::map<uint32_t, std::vector<std::string>> streams;
    // The registers this router uses itself: not the ones it writes on other routers ("_REMOTE_").
    const auto is_own = [&](const std::string& name) {
        if (name.find("_REMOTE_") != std::string::npos) {
            return false;
        }
        if (name.ends_with("_STREAM_ID") || (name.starts_with("TO_SENDER_") && name.ends_with("_ID"))) {
            return true;
        }
        for (uint32_t c = 0; c < named_args.at("NUM_RECEIVER_CHANNELS"); ++c) {
            if (name == fmt::format("TO_RECEIVER_{}_PKTS_SENT_ID", c)) {
                return true;
            }
        }
        return false;
    };
    for (const auto& [name, id] : named_args) {
        if (is_own(name) && id < StreamRegAssignments::num_eth_stream_registers) {
            streams[id].push_back(name);
        }
    }
    for (auto& [id, names] : streams) {
        std::sort(names.begin(), names.end());
        TT_FATAL(
            names.size() == 1 || id == StreamRegAssignments::Scratch::eth_retrain_link_sync_stream_id ||
                id == StreamRegAssignments::Scratch::multi_risc_teardown_sync_stream_id,
            "router {} chan {}: stream register {} serves {}",
            node,
            eth_chan,
            id,
            names);
    }
}

// Returns true when fabric 2-ERISC should be considered enabled for builders.
// This is disabled for Wormhole and enabled for Blackhole when 2-eriscs can be dispatched to
// and if we are not building with the tensix mux extension (due to stack size issue).
bool is_fabric_two_erisc_enabled(const FabricContext& fabric_context) {
    // Force-disable if the override is present
    bool force_disable_2_erisc = fabric_context.get_rtoptions().get_disable_fabric_2_erisc_mode();
    if (force_disable_2_erisc) {
        log_debug(tt::LogFabric, "Disabling fabric 2-ERISC mode due to force disable");
        return false;
    }

    const auto& hal = fabric_context.get_hal();
    // by default, enable only single erisc mode for future architectures as well to simplify bringup
    bool arch_bh = hal.get_arch() == tt::ARCH::BLACKHOLE;

    // out of stack size issue on the erisc, to be investigated
    bool tensix_extensions_enabled = fabric_context.is_tensix_enabled();

    bool single_erisc_dispatch = hal.get_num_risc_processors(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH) < 2;

    // 2d dynamic fabric doesn't properly support 2-erisc yet but is being deprecated anyways so we
    // simply disable 2-erisc on it for now.
    // Issue [#32419](https://github.com/tenstorrent/tt-metal/issues/32419)
    return arch_bh && !tensix_extensions_enabled && !single_erisc_dispatch;
}

void configure_risc_settings(
    size_t num_riscv_cores,
    size_t risc_id,
    tt::ARCH arch,
    bool enable_2_erisc_mode,
    bool& enable_handshake,
    bool& enable_context_switch,
    bool& enable_interrupts) {
    if (arch == tt::ARCH::WORMHOLE_B0) {
        // Wormhole: All RISC cores handle both sender and receiver channels
        enable_handshake = true;
        enable_context_switch = true;
        enable_interrupts = false;
    } else if (arch == tt::ARCH::BLACKHOLE) {
        if (num_riscv_cores == 1) {
            enable_handshake = true;
            enable_context_switch = enable_2_erisc_mode;
            enable_interrupts = false;
        } else {
            // Blackhole: Distribute sender/receiver across two RISC cores
            if (risc_id == 0) {
                // ERISC0: Handle sender channels only
                enable_handshake = true;
                enable_context_switch = true;
                enable_interrupts = false;
            } else if (risc_id == 1) {
                // ERISC1: Handle receiver channels only
                enable_handshake = false;
                enable_context_switch = false;
                enable_interrupts = false;
            } else {
                TT_THROW("Invalid RISC ID {} for BLACKHOLE architecture", risc_id);
            }
        }
    } else {
        TT_THROW("Unsupported architecture for RISC configuration: {}", enchantum::to_string(arch));
    }
}

size_t get_num_riscv_cores(const FabricContext& fabric_context) {
    if (is_fabric_two_erisc_enabled(fabric_context)) {
        size_t nriscs =
            fabric_context.get_hal().get_num_risc_processors(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
        return nriscs;
    }
    return 1;
}

// Helper to determine if a RISC core should service sender channels
// On Blackhole with 2 ERISCs: ERISC0 services senders, ERISC1 does not
// On Wormhole or Blackhole with 1 ERISC: all RISCs service both
bool should_risc_service_sender_channels(tt::ARCH arch, size_t num_riscv_cores, size_t risc_id) {
    if (arch == tt::ARCH::BLACKHOLE && num_riscv_cores == 2) {
        return risc_id == 0;  // Only ERISC0 services senders
    }
    return true;  // Wormhole or single-ERISC mode: all service senders
}

// Helper to determine if a RISC core should service receiver channels
// On Blackhole with 2 ERISCs: ERISC1 services receivers, ERISC0 does not
// On Wormhole or Blackhole with 1 ERISC: all RISCs service both
bool should_risc_service_receiver_channels(tt::ARCH arch, size_t num_riscv_cores, size_t risc_id) {
    if (arch == tt::ARCH::BLACKHOLE && num_riscv_cores == 2) {
        return risc_id == 1;  // Only ERISC1 services receivers
    }
    return true;  // Wormhole or single-ERISC mode: all service receivers
}

}  // anonymous namespace

static std::pair<bool, bool> compute_edge_facing_flags(
    const ControlPlane& control_plane, const FabricNodeId& local_fabric_node_id, uint32_t my_eth_channel) {
    const auto& intermesh_chans = control_plane.get_intermesh_facing_eth_chans(local_fabric_node_id);
    const auto& intramesh_chans = control_plane.get_intramesh_facing_eth_chans(local_fabric_node_id);
    if (intermesh_chans.empty()) {
        return {false, false};
    }
    const bool is_intermesh =
        std::find(intermesh_chans.begin(), intermesh_chans.end(), my_eth_channel) != intermesh_chans.end();
    const bool is_intramesh =
        std::find(intramesh_chans.begin(), intramesh_chans.end(), my_eth_channel) != intramesh_chans.end();
    return {is_intermesh, is_intramesh};
}

FabricRiscConfig::FabricRiscConfig(uint32_t risc_id, tt::ARCH arch, size_t num_riscv_cores, bool enable_2_erisc_mode) :
    noc_(risc_id == 0 ? tt::tt_metal::NOC::NOC_0 : tt::tt_metal::NOC::NOC_1),
    iterations_between_ctx_switch_and_teardown_checks_(
        FabricEriscDatamoverConfig::default_iterations_between_ctx_switch_and_teardown_checks),
    enable_handshake_(true),
    enable_context_switch_(true),
    enable_interrupts_(true) {
    configure_risc_settings(
        num_riscv_cores,
        risc_id,
        arch,
        enable_2_erisc_mode,
        this->enable_handshake_,
        this->enable_context_switch_,
        this->enable_interrupts_);
}

FabricEriscDatamoverConfig::FabricEriscDatamoverConfig(const FabricContext& fabric_context, Topology topology) :
    arch(fabric_context.get_hal().get_arch()), topology(topology) {
    const auto& hal = fabric_context.get_hal();
    const auto& rtoptions = fabric_context.get_rtoptions();
    const size_t erisc_l1_unreserved_base =
        hal.get_dev_addr(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt::tt_metal::HalL1MemAddrType::UNRESERVED);
    const size_t erisc_l1_unreserved_size =
        hal.get_dev_size(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt::tt_metal::HalL1MemAddrType::UNRESERVED);

    const bool is_2D_routing = is_2D_topology(topology);
    // Allocate L1 addresses for global max sender channels so layout is stable across all configs
    uint32_t num_sender_channels =
        is_2D_routing ? builder_config::get_max_sender_channel_count(rtoptions.get_fabric_inter_domain())
                      : builder_config::get_sender_channel_count(false);
    // VC2 forwards exactly when inter-domain is on (FabricBuilderContext)
    uint32_t num_downstream_edms =
        builder_config::get_downstream_edm_count(is_2D_routing, rtoptions.get_fabric_inter_domain());
    // Global
    size_t next_l1_addr = erisc_l1_unreserved_base;

    // https://github.com/tenstorrent/tt-metal/issues/26354 to track fix for this hack where we always set aside the
    // memory for the telemetry buffer in Blackhole
    if (rtoptions.get_enable_fabric_bw_telemetry() || this->arch == tt::ARCH::BLACKHOLE) {
        // Avoid a bug on BH, always allocate the space for the telemetry buffer
        this->perf_telemetry_buffer_address = next_l1_addr;
        next_l1_addr += perf_telemetry_buffer_size;
    }

    // Allocate code profiling buffer (conditionally enabled)
    if (rtoptions.get_enable_fabric_code_profiling_rx_ch_fwd()) {
        // Buffer size: max timer types * 16 bytes per result
        constexpr size_t code_profiling_buffer_size =
            get_max_code_profiling_timer_types() * sizeof(CodeProfilingTimerResult);
        this->code_profiling_buffer_address = next_l1_addr;
        next_l1_addr += code_profiling_buffer_size;
    } else {
        this->code_profiling_buffer_address = 0;  // Not allocated
    }

    // Allocate channel trimming capture buffer (conditionally enabled)
    if (rtoptions.get_enable_channel_trimming_capture()) {
        this->datapath_usage_l1_address = next_l1_addr;
        this->datapath_usage_buffer_size = sizeof(ChannelTrimmingOverrides);
        next_l1_addr += this->datapath_usage_buffer_size;
        next_l1_addr = tt::align(next_l1_addr, eth_word_l1_alignment);
    } else {
        this->datapath_usage_l1_address = 0;
        this->datapath_usage_buffer_size = 0;
    }

    this->handshake_addr = next_l1_addr;
    next_l1_addr += 2 * eth_channel_sync_size;

    if (rtoptions.get_fabric_inter_domain()) {
        TT_FATAL(
            is_fabric_two_erisc_enabled(fabric_context),
            "inter-domain fabric needs two-ERISC routers (Blackhole, 2-ERISC mode on)");
        this->inter_domain_ctrl_address = next_l1_addr;
        this->inter_domain_ctrl_size =
            hal.get_fabric_telemetry_factory(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH)
                .size_of<fabric_telemetry::InterDomainRouterControl>();
        next_l1_addr += tt::align(this->inter_domain_ctrl_size, eth_word_l1_alignment);
    }

    // issue: https://github.com/tenstorrent/tt-metal/issues/29073. TODO: Re-enable after hang is resolved.
    // Ethernet txq IDs on WH are 0,1 and on BH are 0,1,2.
    if (is_fabric_two_erisc_enabled(fabric_context)) {
        this->receiver_txq_id = 1;
    }
    this->num_riscv_cores = get_num_riscv_cores(fabric_context);
    for (uint32_t risc_id = 0; risc_id < this->num_riscv_cores; risc_id++) {
        this->risc_configs.emplace_back(
            risc_id, this->arch, this->num_riscv_cores, rtoptions.get_enable_2_erisc_mode());
    }
    // temporary work-around for BH until 2-erisc is enabled. We are required to switch entirely to noc1 for
    // routers when only using a single erisc because erisc0 will be used by base FW and may periodically use
    // noc0 for link health related functionality.
    if (requires_forced_assignment_to_noc1()) {
        for (uint32_t risc_id = 0; risc_id < this->num_riscv_cores; risc_id++) {
            this->risc_configs[risc_id].set_configured_noc(tt::tt_metal::NOC::NOC_1);
        }
    }

    {
        // Reserved unconditionally rather than only for multi-TXQ: this constructor sees only a
        // topology, so it cannot tell whether the counter form was selected, and always reserving keeps
        // the L1 layout stable across configurations. The cost is roughly 192 bytes of channel
        // buffering.
        //
        // counters are packed contiguously in memory, This can lead to resends of values but
        // this is safe for free running counters, which are enabled in this mode.
        size_t num_words_consumed_per_counter = tt::align(sizeof(uint32_t) * num_sender_channels, field_size);
        // Only the multi-TXQ (counter) form needs the wider clear. Keep the single-TXQ clear at one word:
        // the wider clear at an unaligned address changes how many Ethernet commands UMD issues per
        // remote write during bring-up, which shifts the Ethernet core UMD ends up using for all
        // subsequent remote reads.
        if (this->multi_txq_enabled()) {
            this->router_buffer_clear_size_words = num_words_consumed_per_counter;
        }

        next_l1_addr = tt::align(next_l1_addr, field_size);

        this->to_sender_channel_remote_ack_counters_base_addr = next_l1_addr;
        next_l1_addr += num_words_consumed_per_counter;

        this->to_sender_channel_remote_completion_counters_base_addr = next_l1_addr;
        next_l1_addr += num_words_consumed_per_counter;

        this->receiver_channel_remote_ack_counters_base_addr = next_l1_addr;
        next_l1_addr += num_words_consumed_per_counter;

        this->receiver_channel_remote_completion_counters_base_addr = next_l1_addr;
        next_l1_addr += num_words_consumed_per_counter;
    }

    this->edm_channel_ack_addr = next_l1_addr;
    this->termination_signal_address =
        edm_channel_ack_addr +
        (4 * eth_channel_sync_size);  // pad extra bytes to match old EDM so handshake logic will still work
    this->edm_local_sync_address = termination_signal_address + field_size;
    this->edm_status_address = edm_local_sync_address + field_size;

    uint32_t buffer_address = edm_status_address + field_size;

    // ----------- Sender Channels
    this->sender_channels_bookkeeping_start = buffer_address;
    for (uint32_t i = 0; i < num_sender_channels; i++) {
        this->sender_channels_buffer_index_address[i] = buffer_address;
        buffer_address += field_size;
        // Connection info layout:
        // 0: buffer_index_rdptr -> Tells EDM the address in worker L1 to update EDM's copy of channel rdptr
        // 1: worker_teardown_semaphore_address -> Tells EDM where to signal connection teardown completion in
        // worker's L1 2: WorkerXY (as uint32_t) 3: Hold's EDM's rdptr for the buffer index in the channel
        this->sender_channels_worker_conn_info_base_address[i] = buffer_address;
        buffer_address += sizeof(tt::tt_fabric::EDMChannelWorkerLocationInfo);
        this->sender_channels_local_flow_control_semaphore_address[i] = buffer_address;
        buffer_address += field_size;
        this->sender_channels_producer_terminate_connection_address[i] = buffer_address;
        buffer_address += field_size;
        // persistent mode field
        this->sender_channels_connection_semaphore_address[i] = buffer_address;
        buffer_address += field_size;
        // persistent mode field
        this->sender_channels_buffer_index_semaphore_address[i] = buffer_address;
        buffer_address += field_size;
    }
    this->sender_channels_bookkeeping_end = buffer_address;
    // ----------- Receiver Channels
    for (uint32_t i = 0; i < num_downstream_edms; i++) {
        // persistent mode field
        this->receiver_channels_downstream_teardown_semaphore_address[i] = buffer_address;
        buffer_address += field_size;
    }

    // ----------- Local Tensix Relay Connection (UDM mode only)
    // Dedicated connection buffer index for the local tensix relay interface
    this->tensix_relay_connection_buffer_index_id = buffer_address;
    buffer_address += field_size;

    // Issue: https://github.com/tenstorrent/tt-metal/issues/29249. Move it back to after edm_local_sync_address once
    // the hang is root caused for multiprocess test.
    this->edm_local_tensix_sync_address = buffer_address;
    buffer_address += field_size;

    // location for temporarily store the src address when performing inline writes to L1 with spoof
    if (this->arch == tt::ARCH::BLACKHOLE) {
        this->notify_worker_of_read_counter_update_src_address = buffer_address;
        buffer_address += field_size;
    }

    // Channel Allocations
    this->max_l1_loading_size = erisc_l1_unreserved_size + erisc_l1_unreserved_base;
    if (rtoptions.get_streaming_profiler_enabled()) {
        this->max_l1_loading_size =
            tt::tt_metal::streaming_profiler::link_sync::router_l1_limit(fabric_context, this->max_l1_loading_size);
    }
    auto buffer_region_start = (buffer_address + buffer_alignment) & ~(buffer_alignment - 1);  // Align
    auto available_channel_buffering_space = max_l1_loading_size - buffer_region_start;
    this->available_buffer_memory_regions.emplace_back(buffer_region_start, available_channel_buffering_space);
}

FabricEriscDatamoverConfig::FabricEriscDatamoverConfig(
    const FabricContext& fabric_context,
    std::size_t channel_buffer_size_bytes,
    Topology topology,
    FabricEriscDatamoverOptions options,
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& receiver_channels_per_vc) :
    FabricEriscDatamoverConfig(fabric_context, topology) {
    this->channel_buffer_size_bytes = channel_buffer_size_bytes;

    // Set channel counts from parameters
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        this->num_used_sender_channels_per_vc[vc] = sender_channels_per_vc[vc];
        this->num_used_receiver_channels_per_vc[vc] = receiver_channels_per_vc[vc];
        log_debug(
            tt::LogFabric,
            "  VC{}: {} senders, {} receivers",
            vc,
            this->num_used_sender_channels_per_vc[vc],
            this->num_used_receiver_channels_per_vc[vc]);
    }

    // Set total counts for backward compatibility
    this->num_used_sender_channels = std::accumulate(
        this->num_used_sender_channels_per_vc.begin(), this->num_used_sender_channels_per_vc.end(), size_t{0});
    this->num_used_receiver_channels = std::accumulate(
        this->num_used_receiver_channels_per_vc.begin(), this->num_used_receiver_channels_per_vc.end(), size_t{0});

    // num_fwd_paths = total sender channels - 1 (worker channel)
    this->num_fwd_paths = this->num_used_sender_channels - 1;

    for (uint32_t i = 0; i < this->num_used_sender_channels; i++) {
        TT_FATAL(
            (sender_channels_buffer_index_address[i] % eth_word_l1_alignment == 0),
            "sender_channels_buffer_index_address[{}] {} must be aligned to {} bytes",
            i,
            sender_channels_buffer_index_address[i],
            eth_word_l1_alignment);
        TT_FATAL(
            (sender_channels_worker_conn_info_base_address[i] % eth_word_l1_alignment == 0),
            "sender_channels_worker_conn_info_base_address[{}] {} must be aligned to {} bytes",
            i,
            sender_channels_worker_conn_info_base_address[i],
            eth_word_l1_alignment);
        TT_FATAL(
            (sender_channels_local_flow_control_semaphore_address[i] % eth_word_l1_alignment == 0),
            "sender_channels_local_flow_control_semaphore_address[{}] {} must be aligned to {} bytes",
            i,
            sender_channels_local_flow_control_semaphore_address[i],
            eth_word_l1_alignment);
        TT_FATAL(
            (sender_channels_producer_terminate_connection_address[i] % eth_word_l1_alignment == 0),
            "sender_channels_producer_terminate_connection_address[{}] {} must be aligned to {} bytes",
            i,
            sender_channels_producer_terminate_connection_address[i],
            eth_word_l1_alignment);
        // Load-bearing: the producer reads this block as a whole SenderChannelProducerCursor in a
        // single NOC read at connection open, so it must be aligned, not merely 4B aligned.
        TT_FATAL(
            (sender_channels_buffer_index_semaphore_address[i] % eth_word_l1_alignment == 0),
            "sender_channels_buffer_index_semaphore_address[{}] {} must be aligned to {} bytes",
            i,
            sender_channels_buffer_index_semaphore_address[i],
            eth_word_l1_alignment);
    }
    TT_FATAL(
        std::unordered_set<size_t>(
            sender_channels_buffer_index_address.begin(),
            sender_channels_buffer_index_address.begin() + this->num_used_sender_channels)
                .size() == this->num_used_sender_channels,
        "FabricEriscDatamoverConfig was constructed with illegal buffer index address");

    const size_t min_buffer_size = sizeof(tt::tt_fabric::PacketHeader);
    TT_FATAL(
        channel_buffer_size_bytes >= min_buffer_size,
        "FabricEriscDatamoverConfig was constructed with `channel_buffer_size_bytes` argument set smaller than "
        "minimum "
        "size of {}",
        min_buffer_size);
    this->channel_buffer_size_bytes = channel_buffer_size_bytes;

    // Compute available channel buffering space from memory regions
    size_t available_channel_buffering_space = std::accumulate(
        this->available_buffer_memory_regions.begin(),
        this->available_buffer_memory_regions.end(),
        size_t{0},
        [](size_t sum, const MemoryRegion& region) { return sum + region.get_size(); });

    // Create the static channel allocator with per-VC channel distribution
    auto static_allocator = std::make_shared<tt::tt_fabric::FabricStaticSizedChannelsAllocator>(
        topology,
        options,
        this->num_used_sender_channels_per_vc,
        this->num_used_receiver_channels_per_vc,
        this->channel_buffer_size_bytes,
        available_channel_buffering_space,
        this->available_buffer_memory_regions);

    this->channel_allocator = static_allocator;
    this->channel_buffers_end_address = static_allocator->get_channel_buffers_end_address();

    // The channel progress log is carved top-down from max_l1_loading_size after slot selection so turning it on
    // leaves channel buffer addresses and slot counts unchanged whenever it fits in the leftover tail.
    if (fabric_context.get_rtoptions().get_enable_fabric_channel_progress_log()) {
        const size_t pre_log_l1_end = this->max_l1_loading_size;
        const size_t channel_progress_log_addr =
            tt::round_down(pre_log_l1_end - sizeof(RouterChannelProgressLog), eth_word_l1_alignment);
        const size_t channel_progress_log_reserved_bytes = pre_log_l1_end - channel_progress_log_addr;
        this->channel_progress_log_l1_address = channel_progress_log_addr;
        this->max_l1_loading_size = channel_progress_log_addr;
        TT_FATAL(
            this->channel_buffers_end_address <= this->max_l1_loading_size,
            "TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG needs {} B at the top of usable router L1 ({} B log aligned "
            "to {} B), but only {} B are left above the channel buffers (channel buffers end at {:#x}, log starts at "
            "{:#x}, usable L1 ends at {:#x}, slot size {} B). Use a different fabric channel buffer size, or turn the "
            "log off.",
            channel_progress_log_reserved_bytes,
            sizeof(RouterChannelProgressLog),
            eth_word_l1_alignment,
            pre_log_l1_end - this->channel_buffers_end_address,
            this->channel_buffers_end_address,
            this->channel_progress_log_l1_address,
            pre_log_l1_end,
            this->channel_buffer_size_bytes);
        this->available_buffer_memory_regions.back().size =
            this->max_l1_loading_size - this->available_buffer_memory_regions.back().start_address;
    }

    // set default noc and cmd bufs (current setup in TG 4U)
    for (uint32_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        this->receiver_channel_forwarding_noc_ids[i] = FabricEriscDatamoverConfig::DEFAULT_RECEIVER_FORWARDING_NOC;
        this->receiver_channel_forwarding_data_cmd_buf_ids[i] = NocCmdBuf::WR_REG_CMD_BUF;
        this->receiver_channel_forwarding_sync_cmd_buf_ids[i] = NocCmdBuf::RD_CMD_BUF;
        this->receiver_channel_local_write_noc_ids[i] = FabricEriscDatamoverConfig::DEFAULT_RECEIVER_LOCAL_WRITE_NOC;
        this->receiver_channel_local_write_cmd_buf_ids[i] = NocCmdBuf::WR_CMD_BUF;

        if (requires_forced_assignment_to_noc1()) {
            this->receiver_channel_forwarding_noc_ids[i] =
                FabricEriscDatamoverConfig::BLACKHOLE_SINGLE_ERISC_MODE_RECEIVER_FORWARDING_NOC;
            this->receiver_channel_local_write_noc_ids[i] =
                FabricEriscDatamoverConfig::BLACKHOLE_SINGLE_ERISC_MODE_RECEIVER_LOCAL_WRITE_NOC;
            this->receiver_channel_forwarding_data_cmd_buf_ids[i] = NocCmdBuf::WR_CMD_BUF;
        }
    }
    for (uint32_t i = 0; i < builder_config::num_max_sender_channels; i++) {
        this->sender_channel_ack_noc_ids[i] = FabricEriscDatamoverConfig::DEFAULT_SENDER_ACK_NOC;
        this->sender_channel_ack_cmd_buf_ids[i] = NocCmdBuf::AT_CMD_BUF;

        if (requires_forced_assignment_to_noc1()) {
            this->sender_channel_ack_noc_ids[i] =
                FabricEriscDatamoverConfig::BLACKHOLE_SINGLE_ERISC_MODE_SENDER_ACK_NOC;
        }
    }
    this->set_edm_noc_vcs(FabricEriscDatamoverConfig::DEFAULT_NOC_VC);
}

void get_runtime_args_for_edm_termination_infos(
    const std::vector<edm_termination_info_t>& edm_termination_infos, std::vector<uint32_t>& args_out) {
    args_out.reserve(args_out.size() + (edm_termination_infos.size() * 4) + 1);
    args_out.push_back(edm_termination_infos.size());
    for (const auto& info : edm_termination_infos) {
        args_out.push_back(info.edm_noc_x);
        args_out.push_back(info.edm_noc_y);
        args_out.push_back(info.distance);
        args_out.push_back(info.termination_addr);
        log_trace(
            tt::LogTest,
            "EDM termination info: x={}, y={}, distance={}, termination_addr={}",
            info.edm_noc_x,
            info.edm_noc_y,
            info.distance,
            info.termination_addr);
    }
}

// TODO: will be deprecated. currently for ethernet dispatch case
//       ethernet core need to have same memory mapping as worker
void append_worker_to_fabric_edm_sender_rt_args(
    const SenderWorkerAdapterSpec& connection,
    size_t sender_worker_flow_control_semaphore_id,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out) {
    auto edm_noc_xy = tt::tt_fabric::WorkerXY(connection.edm_noc_x, connection.edm_noc_y);

    TT_FATAL(
        (sender_worker_flow_control_semaphore_id & 0xFFFF) == sender_worker_flow_control_semaphore_id,
        "sender_worker_flow_control_semaphore_id is not being interpreted as a semaphore ID for worker connection");

    const std::vector<uint32_t> values = {
        connection.edm_direction,
        edm_noc_xy.to_uint32(),
        static_cast<uint32_t>(connection.edm_buffer_base_addr),
        static_cast<uint32_t>(connection.num_buffers_per_channel),
        static_cast<uint32_t>(connection.edm_l1_sem_addr),
        static_cast<uint32_t>(connection.edm_connection_handshake_addr),
        static_cast<uint32_t>(connection.edm_worker_location_info_addr),
        static_cast<uint32_t>(connection.buffer_size_bytes),
        static_cast<uint32_t>(connection.buffer_index_semaphore_id),
        static_cast<uint32_t>(sender_worker_flow_control_semaphore_id),
        static_cast<uint32_t>(sender_worker_terminate_semaphore_id),
        static_cast<uint32_t>(sender_worker_buffer_index_semaphore_id)};
    args_out.reserve(args_out.size() + values.size());
    std::ranges::copy(values, std::back_inserter(args_out));
}

void append_worker_to_fabric_edm_sender_rt_args(
    chan_id_t eth_channel,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out) {
    const std::vector<uint32_t> values = {
        eth_channel,
        static_cast<uint32_t>(sender_worker_terminate_semaphore_id),
        static_cast<uint32_t>(sender_worker_buffer_index_semaphore_id)};
    args_out.reserve(args_out.size() + values.size());
    std::ranges::copy(values, std::back_inserter(args_out));
}

// TODO: will be deprecated. non device init fabric case
void append_worker_to_fabric_edm_sender_rt_args(
    const tt::Cluster& cluster,
    const tt::tt_metal::Hal& hal,
    const SenderWorkerAdapterSpec& connection,
    ChipId chip_id,
    const tt::tt_metal::CoreRangeSet& worker_cores,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out) {
    chan_id_t eth_channel = cluster
                                .get_logical_ethernet_core_from_virtual(
                                    chip_id, tt::tt_metal::CoreCoord(connection.edm_noc_x, connection.edm_noc_y))
                                .y;

    // copy "only" connections[eth_channel] to L1, not the whole tensix_fabric_connections_l1_info_t
    // because this function is called several times for same device which overwrites info written by previous calls
    tt::tt_fabric::tensix_fabric_connections_l1_info_t fabric_connections = {};
    auto& connection_info = fabric_connections.read_only[eth_channel];
    connection_info.edm_direction = connection.edm_direction;
    connection_info.edm_noc_x = connection.edm_noc_x;
    connection_info.edm_noc_y = connection.edm_noc_y;
    connection_info.edm_buffer_base_addr = connection.edm_buffer_base_addr;
    connection_info.num_buffers_per_channel = connection.num_buffers_per_channel;
    connection_info.edm_connection_handshake_addr = connection.edm_connection_handshake_addr;
    connection_info.edm_worker_location_info_addr = connection.edm_worker_location_info_addr;
    connection_info.buffer_size_bytes = connection.buffer_size_bytes;
    connection_info.buffer_index_semaphore_id = connection.buffer_index_semaphore_id;
    // This non-device-init path is the local worker-style VC0 contract, so preserve the
    // sender-channel-0 free-slots stream id when rewriting the entry. The router's stream assignment
    // pins the VC0 free-slots base to the same constant.
    connection_info.worker_free_slots_stream_id = connection_interface::sender_channel_0_free_slots_stream_id;
    // NOTE: valid_connections_mask is not copied to L1 from performance reason
    //       because this callstack will be deprecated and not used in WorkerToFabricEdmSenderImpl yet
    //       we want to reduce the number of write_core calls
    fabric_connections.valid_connections_mask |= (1u << eth_channel);

    size_t connection_offset = offsetof(tt::tt_fabric::tensix_fabric_connections_l1_info_t, read_only) +
                               (eth_channel * sizeof(tt::tt_fabric::fabric_connection_info_t));
    // Write to Tensix cores
    std::vector<tt::tt_metal::CoreCoord> worker_core_coords = corerange_to_cores(worker_cores, std::nullopt, true);
    for (const auto& logical_core : worker_core_coords) {
        tt::tt_metal::CoreCoord tensix_core =
            cluster.get_virtual_coordinate_from_logical_coordinates(chip_id, logical_core, CoreType::WORKER);
        cluster.write_core(
            &connection_info,
            sizeof(tt::tt_fabric::fabric_connection_info_t),
            tt_cxy_pair(chip_id, tensix_core),
            hal.get_dev_addr(
                tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS) +
                connection_offset);
    }

    const std::vector<uint32_t> values = {
        eth_channel,
        static_cast<uint32_t>(sender_worker_terminate_semaphore_id),
        static_cast<uint32_t>(sender_worker_buffer_index_semaphore_id)};
    args_out.reserve(args_out.size() + values.size());
    std::ranges::copy(values, std::back_inserter(args_out));
}

size_t log_worker_to_fabric_edm_sender_rt_args(
    const std::vector<uint32_t>& args [[maybe_unused]], size_t starting_arg_idx) {
    log_trace(tt::LogFabric, "Worker to fabric EDM Sender has {} RT Args: {}", args.size(), args);
    log_trace(tt::LogFabric, "arg[{}]: edm_noc_xy {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: edm_buffer_base_addr {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: num_buffers_per_channel {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: edm_l1_sem_addr {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: edm_connection_handshake_addr {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: edm_worker_location_info_addr {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: buffer_size_bytes {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(tt::LogFabric, "arg[{}]: buffer_index_semaphore_id {}", starting_arg_idx, args[starting_arg_idx++]);
    log_trace(
        tt::LogFabric,
        "arg[{}]: sender_worker_flow_control_semaphore_id {}",
        starting_arg_idx,
        args[starting_arg_idx++]);
    log_trace(
        tt::LogFabric,
        "arg[{}]: sender_worker_buffer_index_semaphore_id {}",
        starting_arg_idx,
        args[starting_arg_idx++]);
    return starting_arg_idx + 10;
}

FabricEriscDatamoverBuilder::FabricEriscDatamoverBuilder(
    const FabricContext& fabric_context,
    CoreType dispatch_core_type,
    const tt::tt_metal::CoreCoord& my_eth_core_logical,
    size_t my_noc_x,
    size_t my_noc_y,
    const FabricNodeId& local_fabric_node_id,
    const FabricNodeId& peer_fabric_node_id,

    const std::array<std::optional<size_t>, builder_config::max_downstream_edms>&
        receiver_channels_downstream_flow_control_semaphore_id,
    const std::array<std::optional<size_t>, builder_config::max_downstream_edms>&
        receiver_channels_downstream_teardown_semaphore_id,
    const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_flow_control_semaphore_id,
    const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_connection_semaphore_id,
    const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_buffer_index_semaphore_id,

    const FabricEriscDatamoverConfig& config,
    eth_chan_directions direction,
    std::vector<bool>&& sender_channel_injection_flags,
    bool deadlock_avoidance,
    bool build_in_worker_connection_mode,
    bool has_tensix_extension,
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_sender_channels_per_vc,
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_receiver_channels_per_vc,
    std::optional<ChannelTrimmingOverrides> channel_trimming_overrides,
    std::optional<Vc0TrimFastPathInfo> vc0_trim_fast_path_info,
    const RouterGraphInputs* graph_inputs,
    std::optional<uint32_t> host_rdma_channel) :
    FabricDatamoverBuilderBase(my_noc_x, my_noc_y, direction),
    fabric_context_(fabric_context),
    dispatch_core_type_(dispatch_core_type),
    my_eth_core_logical(my_eth_core_logical),
    my_eth_channel(my_eth_core_logical.y),
    config(config),
    local_fabric_node_id(local_fabric_node_id),
    peer_fabric_node_id(peer_fabric_node_id),
    is_inter_mesh(local_fabric_node_id.mesh_id != peer_fabric_node_id.mesh_id),
    handshake_address(config.handshake_addr),
    channel_buffer_size(config.channel_buffer_size_bytes),
    local_sender_channels_connection_info_addr(config.sender_channels_worker_conn_info_base_address),
    termination_signal_ptr(config.termination_signal_address),
    edm_local_sync_ptr(config.edm_local_sync_address),
    edm_local_tensix_sync_ptr(config.edm_local_tensix_sync_address),
    edm_status_ptr(config.edm_status_address),

    // this is the receiver channel's local sem for flow controlling with downstream fabric sender
    receiver_channels_downstream_flow_control_semaphore_id(receiver_channels_downstream_flow_control_semaphore_id),
    receiver_channels_downstream_teardown_semaphore_id(receiver_channels_downstream_teardown_semaphore_id),
    sender_channels_flow_control_semaphore_id(sender_channels_flow_control_semaphore_id),
    sender_channels_connection_semaphore_id(sender_channels_connection_semaphore_id),
    sender_channels_buffer_index_semaphore_id(sender_channels_buffer_index_semaphore_id),
    sender_channel_is_traffic_injection_channel_array(std::move(sender_channel_injection_flags)),
    actual_sender_channels_per_vc_(actual_sender_channels_per_vc),
    actual_receiver_channels_per_vc_(actual_receiver_channels_per_vc),
    vc0_trim_fast_path_info_(vc0_trim_fast_path_info),
    host_rdma_channel_(host_rdma_channel),
    build_in_worker_connection_mode(build_in_worker_connection_mode),
    has_tensix_extension(has_tensix_extension),
    // First level ack is enabled to support bubble flow control
    enable_first_level_ack(
        config.topology == tt::tt_fabric::Topology::Ring || config.topology == tt::tt_fabric::Topology::Torus) {
    // The config's sender counts stay the fabric's maxima: they size the kernel's sender tables, the per-link counter
    // arrays (indexed by the peer's sender channel) and the stream-register map, which every router shares. Its
    // receiver counts are this router's own where a fabric graph builds it: the kernel numbers its receivers through
    // the explicit map (RECEIVER_CHANNEL_OF_VC<v>), and a VC may have none (an inter-domain router's VC0). The channel
    // buffers are this router's own (below).
    if (graph_inputs != nullptr && actual_receiver_channels_per_vc.has_value()) {
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            TT_FATAL(
                (*actual_receiver_channels_per_vc)[vc] <= config.num_used_receiver_channels_per_vc[vc],
                "the router has {} VC{} receivers, more than the fabric's {}",
                (*actual_receiver_channels_per_vc)[vc],
                vc,
                config.num_used_receiver_channels_per_vc[vc]);
        }
        this->config.num_used_receiver_channels_per_vc = *actual_receiver_channels_per_vc;
        this->config.num_used_receiver_channels = std::accumulate(
            this->config.num_used_receiver_channels_per_vc.begin(),
            this->config.num_used_receiver_channels_per_vc.end(),
            size_t{0});
    }
    // Validate injection flags vector size matches the number of sender channels
    TT_FATAL(
        sender_channel_is_traffic_injection_channel_array.size() == config.num_used_sender_channels,
        "Internal error: injection_flags vector size {} does not match num_used_sender_channels {}",
        sender_channel_is_traffic_injection_channel_array.size(),
        config.num_used_sender_channels);

    // Initialize per-RISC channel servicing flags
    const auto& sender_counts = actual_sender_channels_per_vc.value_or(this->config.num_used_sender_channels_per_vc);
    const auto& receiver_counts =
        actual_receiver_channels_per_vc.value_or(this->config.num_used_receiver_channels_per_vc);

    size_t num_riscv_cores = this->config.risc_configs.size();
    for (size_t risc_id = 0; risc_id < num_riscv_cores; ++risc_id) {
        this->is_sender_channel_serviced_[risc_id].fill(false);
        this->is_receiver_channel_serviced_[risc_id].fill(false);

        if (this->is_mux_mode()) {
            // MUX mode: the router services only the sender channels the mux doesn't carry (the worker channel)
            for (size_t channel = 0; channel < builder_config::num_max_sender_channels; ++channel) {
                this->is_sender_channel_serviced_[risc_id][channel] = !this->is_sender_channel_carried_by_mux(channel);
            }

            // All receiver channels serviced in MUX mode
            size_t receiver_offset = 0;
            for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                size_t num_channels = receiver_counts[vc];
                for (size_t i = 0; i < num_channels; ++i) {
                    this->is_receiver_channel_serviced_[risc_id][receiver_offset + i] = true;
                }
                receiver_offset += num_channels;
            }
        } else {
            // Normal mode: Enable channels based on per-VC counts AND this RISC's responsibility
            bool services_senders =
                should_risc_service_sender_channels(this->config.arch, this->config.num_riscv_cores, risc_id);
            bool services_receivers =
                should_risc_service_receiver_channels(this->config.arch, this->config.num_riscv_cores, risc_id);

            if (services_senders && graph_inputs != nullptr) {
                for (size_t i = 0; i < graph_inputs->serviced.size(); ++i) {
                    this->is_sender_channel_serviced_[risc_id][i] = graph_inputs->serviced[i];
                }
            } else if (services_senders) {
                size_t sender_offset = 0;
                for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                    size_t num_channels = sender_counts[vc];
                    for (size_t i = 0; i < num_channels; ++i) {
                        this->is_sender_channel_serviced_[risc_id][sender_offset + i] = true;
                    }
                    sender_offset += num_channels;
                }
            }

            if (services_receivers) {
                // an inter-domain router's peer sends only into its VC2 receiver: its VC0 receiver stays idle
                const bool inter_domain_router = graph_inputs != nullptr && graph_inputs->inter_domain;
                size_t receiver_offset = 0;
                for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                    size_t num_channels = receiver_counts[vc];
                    for (size_t i = 0; i < num_channels; ++i) {
                        this->is_receiver_channel_serviced_[risc_id][receiver_offset + i] =
                            !(inter_domain_router && vc == 0);
                    }
                    receiver_offset += num_channels;
                }
            }
        }
    }

    // Apply channel trimming overrides (from imported profile) after normal initialization.
    // Skipped for an express fabric: an imported capture describes the queue graph it was captured
    // against, and express gives a router a different sender/downstream shape, so replaying it can
    // disable a channel this router genuinely uses.
    const bool express_routing_enabled =
        fabric_context.get_control_plane().express_routing_enabled(local_fabric_node_id.mesh_id);
    const bool vc2_forwards = fabric_context.get_builder_context().get_intermesh_vc_config().vc2_forwards;
    if (channel_trimming_overrides.has_value() && vc2_forwards) {
        log_warning(tt::LogFabric, "Channel trimming overrides ignored: VC2 forwards (inter-domain fabric)");
    }
    if (channel_trimming_overrides.has_value() && !express_routing_enabled && !vc2_forwards) {
        apply_channel_trimming_overrides(channel_trimming_overrides.value());
    }

    std::fill(
        sender_channel_connection_liveness_check_disable_array.begin(),
        sender_channel_connection_liveness_check_disable_array.end(),
        false);
    deadlock_avoidance_ = deadlock_avoidance;
    if (graph_inputs != nullptr) {
        inter_domain_ = graph_inputs->inter_domain;
        on_domain_edge_ = graph_inputs->on_domain_edge;
        vc2_domain_ = graph_inputs->vc2_domain;
        graph_first_level_ack_ = graph_inputs->first_level_ack;
    }

    TT_FATAL(
        config.channel_allocator.get() != nullptr,
        "Channel allocator is not set. Failed to build TT-Fabric router. Internal error.");
    const auto* fabric_allocator =
        dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(config.channel_allocator.get());
    TT_FATAL(
        fabric_allocator != nullptr,
        "Channel allocator must be a FabricStaticSizedChannelsAllocator. Failed to build TT-Fabric router. Internal "
        "error.");
    // Lay out this router's own sender channels; its link peer and upstream routers read the result from it.
    auto router_allocator =
        graph_inputs != nullptr
            ? std::make_shared<tt::tt_fabric::FabricStaticSizedChannelsAllocator>(*fabric_allocator, graph_inputs->layout)
            : std::make_shared<tt::tt_fabric::FabricStaticSizedChannelsAllocator>(*fabric_allocator, sender_counts);
    this->config.channel_buffers_end_address = router_allocator->get_channel_buffers_end_address();
    this->config.channel_allocator = router_allocator;
    if (graph_inputs != nullptr) {
        layout_ = graph_inputs->layout;
    } else {
        layout_ = router_allocator->get_layout();
        assign_registers_by_position(
            layout_, fabric_context.get_builder_context().get_stream_assignment(local_fabric_node_id.mesh_id));
    }
    layout_.host_rdma_sender = host_rdma_channel;
    if (graph_inputs != nullptr && graph_inputs->link_peer.has_value()) {
        layout_.link_peer = graph_inputs->link_peer;
    } else if (!inter_domain_) {
        layout_.link_peer = fabric_context.get_control_plane().get_connected_mesh_chip_chan_ids(
            this->local_fabric_node_id, this->my_eth_channel);
    }
    auto* static_allocator = router_allocator.get();
    this->receiver_channel_to_downstream_adapter =
        std::make_shared<tt::tt_fabric::StaticSizedChannelConnectionWriterAdapter>(
            fabric_context.get_builder_context(), *static_allocator, config.topology, direction);

    // Add this log right at the beginning of the constructor body
    log_debug(
        tt::LogFabric,
        "FabricEriscDatamoverBuilder config for device (local chip_id: {}, peer chip_id: {}): "
        "buffer_size={}, topology={}, num_sender_ch={}, num_receiver_ch={}, direction={}",
        local_fabric_node_id.chip_id,
        peer_fabric_node_id.chip_id,
        config.channel_buffer_size_bytes,
        static_cast<int>(config.topology),
        config.num_used_sender_channels,
        config.num_used_receiver_channels,
        static_cast<int>(direction));

    configure_telemetry_settings();
}

void FabricEriscDatamoverBuilder::configure_telemetry_settings() {
    const auto& telemetry_rtoptions = fabric_context_.get_rtoptions();
    const auto& telemetry_settings = telemetry_rtoptions.get_fabric_telemetry_settings();
    const bool telemetry_globally_enabled = telemetry_rtoptions.get_enable_fabric_telemetry() &&
                                            telemetry_settings.enabled && telemetry_settings.stats_mask != 0;
    const auto local_physical_chip_id =
        fabric_context_.get_control_plane().get_physical_chip_id_from_fabric_node_id(this->local_fabric_node_id);
    for (uint32_t risc_id = 0; risc_id < this->config.num_riscv_cores; risc_id++) {
        bool telemetry_enabled_on_erisc =
            telemetry_globally_enabled &&
            telemetry_settings.is_telemetry_enabled(
                static_cast<uint32_t>(local_physical_chip_id), static_cast<uint32_t>(this->my_eth_channel), risc_id);
        this->config.risc_configs[risc_id].set_telemetry_enabled(telemetry_enabled_on_erisc);
        this->config.risc_configs[risc_id].set_telemetry_stats_mask(telemetry_settings.stats_mask);
    }
}

void FabricEriscDatamoverBuilder::get_telemetry_compile_time_args(
    uint32_t risc_id, std::unordered_map<std::string, uint32_t>& named_args) const {
    const auto& risc_config = config.risc_configs[risc_id];
    const bool telemetry_enabled = risc_config.telemetry_enabled();

    const auto& rtoptions = fabric_context_.get_rtoptions();
    named_args["ENABLE_FABRIC_TELEMETRY"] = static_cast<uint32_t>(telemetry_enabled);

    // Add telemetry statistic mask (per ERISC)
    const uint8_t stats_mask = telemetry_enabled ? risc_config.telemetry_stats_mask() : 0;
    named_args["FABRIC_TELEMETRY_STATS_MASK"] = static_cast<uint32_t>(stats_mask);

    uint32_t bw_telemetry_mode = static_cast<uint32_t>(rtoptions.get_enable_fabric_bw_telemetry() ? 1 : 0);
    named_args["PERF_TELEMETRY_MODE"] = bw_telemetry_mode;

    // Add telemetry buffer address (16B aligned)
    named_args["PERF_TELEMETRY_BUFFER_ADDR"] = static_cast<uint32_t>(config.perf_telemetry_buffer_address);

    // Add code profiling arguments (conditionally enabled)
    if (rtoptions.get_enable_fabric_code_profiling_rx_ch_fwd()) {
        // Enable RECEIVER_CHANNEL_FORWARD timer (bit 0)
        uint32_t code_profiling_enabled_timers =
            static_cast<uint32_t>(CodeProfilingTimerType::RECEIVER_CHANNEL_FORWARD);
        named_args["CODE_PROFILING_ENABLED_TIMERS"] = code_profiling_enabled_timers;

        // Add code profiling buffer address (16B aligned)
        named_args["CODE_PROFILING_BUFFER_ADDR"] = static_cast<uint32_t>(config.code_profiling_buffer_address);
    } else {
        // Code profiling disabled - add zeros
        named_args["CODE_PROFILING_ENABLED_TIMERS"] = 0;
        named_args["CODE_PROFILING_BUFFER_ADDR"] = 0;
    }
}

std::array<uint32_t, 2> FabricEriscDatamoverBuilder::get_downstream_edm_array_sizes() const {
    // Size = position of highest set bit + 1 (e.g., mask 0x5 = size 3, mask 0x3 = size 2)
    auto calc_array_size_from_mask = [](uint32_t mask) -> uint32_t {
        return std::numeric_limits<uint32_t>::digits - std::countl_zero(mask);
    };

    const bool needs_vc1 = this->get_router_shape().has_vc1;  // VC1's downstream block (get_router_shape)
    uint32_t vc0_downstream_edm_size =
        calc_array_size_from_mask(this->receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(0));
    uint32_t vc1_downstream_edm_size =
        needs_vc1
            ? calc_array_size_from_mask(this->receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(1))
            : 0;

    // Ensure minimum size of 1 to avoid zero-sized arrays (causes undefined behavior when accessed)
    // Even if mask is 0 (no downstream connections), we need at least 1 element for the array template
    if (vc0_downstream_edm_size == 0) {
        vc0_downstream_edm_size = 1;
    }
    if (needs_vc1 && vc1_downstream_edm_size == 0) {
        vc1_downstream_edm_size = 1;
    }
    return {vc0_downstream_edm_size, vc1_downstream_edm_size};
}

MasterRouterCandidate FabricEriscDatamoverBuilder::describe_master_router_candidate() const {
    const bool is_intramesh_router_on_edge =
        compute_edge_facing_flags(fabric_context_.get_control_plane(), this->local_fabric_node_id, this->my_eth_channel)
            .second;
    return MasterRouterCandidate{
        .eth_chan = static_cast<chan_id_t>(this->my_eth_channel),
        .facing = this->direction_,
        .is_2d_fabric = fabric_context_.is_2D_routing_enabled(),
        .is_intermesh_router = this->is_inter_mesh,
        .is_intramesh_router_on_edge = is_intramesh_router_on_edge,
        .downstream_count_by_vc = this->get_downstream_edm_array_sizes(),
    };
}

void FabricEriscDatamoverBuilder::emit_stream_registers(
    std::unordered_map<std::string, uint32_t>& named_args, const PeerReceiversBySenderVc& far_receivers) const {
    const auto get = [&named_args](const std::string& name) {
        const auto it = named_args.find(name);
        TT_FATAL(it != named_args.end(), "router arg {} is not emitted before the stream registers", name);
        return it->second;
    };
    const uint32_t max_sender_channels = get("MAX_NUM_SENDER_CHANNELS");
    // own senders, by the kernel's channel index
    const std::array<uint32_t, builder_config::MAX_NUM_VCS> num_senders = {
        get("ACTUAL_VC0_SENDER_CHANNELS"), get("ACTUAL_VC1_SENDER_CHANNELS"), get("ACTUAL_VC2_SENDER_CHANNELS")};
    uint32_t channel = 0;
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < num_senders[vc]; ++i) {
            named_args[fmt::format("SENDER_CH_{}_FREE_SLOTS_STREAM_ID", channel++)] =
                layout_.senders[vc].at(i).credit_register;
        }
    }
    for (; channel < max_sender_channels; ++channel) {
        named_args[fmt::format("SENDER_CH_{}_FREE_SLOTS_STREAM_ID", channel)] = k_unused_stream_id;
    }
    // own receivers, and the far one each VC's senders write into
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        if (const uint32_t rx = get(fmt::format("RECEIVER_CHANNEL_OF_VC{}", vc)); rx != 0xff) {
            named_args[fmt::format("TO_RECEIVER_{}_PKTS_SENT_ID", rx)] = layout_.receivers[vc].at(0).credit_register;
        }
        named_args[fmt::format("VC{}_REMOTE_RECEIVER_PKTS_SENT_ID", vc)] =
            far_receivers[vc].has_value() ? far_receivers[vc]->credit_register : k_unused_stream_id;
    }
    // Downstream entries, by the VC whose local registers keep their credit copies. An entry with no downstream router
    // is never written; its register is the one the mesh's table has at the position the direction ranking gives it
    // (an inter-domain scatter bank, kept in VC0's registers, has VC2's positions).
    const auto& table = fabric_context_.get_builder_context().get_stream_assignment(local_fabric_node_id.mesh_id);
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        const uint32_t positions =
            get(fmt::format("DOWNSTREAM_VC{}_SENDER_POSITIONS", vc == 0 && inter_domain_scatter_ ? 2 : vc));
        for (uint32_t e = 0; e < num_downstream_free_slots_names_per_vc; ++e) {
            const uint32_t position =
                (positions >> (e * downstream_sender_position_bits)) & ((1u << downstream_sender_position_bits) - 1);
            const auto connected = receiver_channel_to_downstream_adapter->get_downstream_free_slots_register(vc, e);
            named_args[fmt::format("VC{}_DOWNSTREAM_EDGE_{}_REMOTE_FREE_SLOTS_STREAM_ID", vc, e + 1)] =
                connected.has_value() ? *connected : table.sender_free_slots_at(position);
        }
    }
    // the relays' targets; the kernel names both registers on every router
    named_args["INTER_DOMAIN_RELAY_REMOTE_FREE_SLOTS_STREAM_ID"] =
        inter_domain_relay_ ? inter_domain_relay_->free_slots_register : table.sender_free_slots_at(0);
    named_args["INTER_DOMAIN_RX_RELAY_REMOTE_STREAM_ID"] = inter_domain_receive_relay_
                                                               ? inter_domain_receive_relay_->packets_received_register
                                                               : table.receiver_packets_received(0);
}

std::unordered_map<std::string, uint32_t> FabricEriscDatamoverBuilder::get_compile_time_args(uint32_t risc_id) const {
    TT_ASSERT(inter_domain_ || this->local_fabric_node_id != this->peer_fabric_node_id);
    // The router's shape, which the kernel reads back from these args (read_router_shape) and walks its runtime args by
    const RouterShape router_shape = this->get_router_shape();
    const uint32_t max_sender_channels = router_shape.max_sender_channels;

    // Tie break policy for selecting the handshake master:
    // 1. If both nodes are on the same mesh, compare chip_ids
    // 2. If nodes are on different meshes, compare mesh_ids (since chip_ids can alias across meshes)
    auto peer_tie_break_id = (local_fabric_node_id.mesh_id == peer_fabric_node_id.mesh_id)
                                 ? peer_fabric_node_id.chip_id
                                 : *(peer_fabric_node_id.mesh_id);
    auto local_tie_break_id = (local_fabric_node_id.mesh_id == peer_fabric_node_id.mesh_id)
                                  ? local_fabric_node_id.chip_id
                                  : *(local_fabric_node_id.mesh_id);
    bool is_handshake_master = local_tie_break_id < peer_tie_break_id;

    // TODO print allocations

    // TODO: promote to user-configurable parameter (user could be just control plane based on arch in this case)
    // specifies if we do spin waits on eth_txq_busy in send_next_data
    const bool eth_txq_spin_wait_send_next_data = false;
    const bool eth_txq_spin_wait_receiver_send_completion_ack = false;

    // TODO: allow specification per eth txq
    const size_t default_num_eth_txq_data_packet_accept_ahead = 32;
    // By default have the ERISC cores context switch to base routing FW every 4K cycles during the peer handshake.
    // This allows host to write Fabric kernels to remote chips over ethernet, when ERISC cores already running fabric
    // are waiting for the handshake to complete.
    const size_t default_handshake_context_switch_timeout = 4096;
    size_t num_sender_channels = config.num_used_sender_channels;
    size_t num_receiver_channels = config.num_used_receiver_channels;

    uint32_t my_eth_channel_ = [&]() -> uint32_t {
        if (dispatch_core_type_ == CoreType::WORKER) {
            return this->my_eth_channel;
        }
        if (dispatch_core_type_ == CoreType::ETH) {
            return tt::tt_fabric::USE_DYNAMIC_CREDIT_ADDR;
        }
        TT_THROW("Fabric Mux does not support core type {}", enchantum::to_string(dispatch_core_type_));
    }();

    const auto& control_plane = fabric_context_.get_control_plane();
    auto local_physical_chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(this->local_fabric_node_id);
    const auto& soc_desc = fabric_context_.get_cluster().get_soc_desc(local_physical_chip_id);

    const auto& fabric_context = fabric_context_;

    auto sender_channel_to_check = get_worker_connected_sender_channel();

    const auto remote_routing_direction =
        control_plane.get_forwarding_direction(this->peer_fabric_node_id, this->local_fabric_node_id);

    uint32_t remote_worker_sender_channel = 0;
    bool skip_src_ch_id_update = false;
    // when there is no remote router paired with current router, don't care about skip_src_ch_id_update and set it to
    // false
    if (remote_routing_direction.has_value()) {
        skip_src_ch_id_update = this->has_tensix_extension;
        remote_worker_sender_channel = get_worker_connected_sender_channel();
    }

    // UPDATE_PKT_HDR_ON_RX_CH is gone: it chose between an RX-side and a sender-side realisation of
    // the legacy 2D hop-program advance, and 2D action-map transit does not advance anything. 1D keeps
    // its own decrement/shift/refill, which never consulted this flag.

    // TODO: this validation should be done in the allocator with the channel IDs passed in
    auto* channel_allocator = config.channel_allocator.get();
    auto* const static_channel_allocator =
        dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(channel_allocator);
    TT_FATAL(static_channel_allocator != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator.");
    TT_FATAL(
        static_channel_allocator->get_sender_channel_number_of_slots(sender_channel_to_check) > 0,
        "Sender channel on direction {} num buffers must be greater than 0",
        sender_channel_to_check);
    // every receiver the router has holds a ring (a VC may have none: an inter-domain router's VC0)
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t i = 0; i < config.num_used_receiver_channels_per_vc[vc]; ++i) {
            TT_FATAL(
                static_channel_allocator->get_receiver_channel_number_of_slots(vc, i) > 0,
                "VC{} receiver channel {} has no slots",
                vc,
                i);
        }
    }

    // The router across the link published its receivers before any kernel is emitted (FabricBuilderContext). With no
    // router there this launch, its receivers are taken to match this router's, as stock does.
    PeerLayout peer = NullPeerLayout{};
    if (layout_.link_peer.has_value()) {
        const auto& [link_peer_node, link_peer_chan] = *layout_.link_peer;
        peer = fabric_context.get_builder_context().get_peer_router_channel_layout(link_peer_node, link_peer_chan);
    }
    const RouterChannelLayout peer_layout =
        std::holds_alternative<NullPeerLayout>(peer)
            ? layout_
            : std::get<std::reference_wrapper<const RouterChannelLayout>>(peer).get();

    constexpr bool enable_risc_cpu_data_cache = false;

    // Compute edge-facing flags for this ethernet core/channel
    const auto [is_intermesh_router_on_edge, is_intramesh_router_on_edge] =
        compute_edge_facing_flags(control_plane, this->local_fabric_node_id, this->my_eth_channel);

    // Actual downstream EDM counts (actual connections made)
    const uint32_t num_vc0_downstream_edms = router_shape.downstreams_vc0;

    const bool needs_vc1 = router_shape.has_vc1;  // VC1's downstream block (get_router_shape)
    // VC1 downstream EDM count (only relevant for multi-mesh 2D routing)
    const uint32_t num_vc1_downstream_edms = router_shape.downstreams_vc1;

    const auto [vc0_downstream_edm_size, vc1_downstream_edm_size] = this->get_downstream_edm_array_sizes();
    const bool vc2_forwards = router_shape.vc2_forwards;
    const uint32_t num_vc2_downstream_edms = router_shape.downstreams_vc2;
    const uint32_t vc2_downstream_edm_size = std::max<uint32_t>(
        1, std::bit_width(this->receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(2)));
    // The kernel takes the downstream teardown semaphores in VC order (VC0's, then VC1's, then VC2's): one past the
    // allocated ones is an unwritten -1, and zeroing it hangs the router at init
    const uint32_t num_teardown_semaphores = builder_config::get_downstream_edm_count(
        fabric_context.is_2D_routing_enabled(),
        fabric_context.get_builder_context().get_intermesh_vc_config().vc2_forwards);
    TT_FATAL(
        num_vc0_downstream_edms + num_vc1_downstream_edms + num_vc2_downstream_edms <= num_teardown_semaphores,
        "Router on eth channel {} has {} + {} + {} downstream routers (VC0 + VC1 + VC2), more than the {} teardown "
        "semaphores",
        this->my_eth_channel,
        num_vc0_downstream_edms,
        num_vc1_downstream_edms,
        num_vc2_downstream_edms,
        num_teardown_semaphores);

    const size_t actual_sender_channels_vc0 = this->get_actual_sender_channel_count(0);
    const size_t actual_sender_channels_vc1 = this->get_actual_sender_channel_count(1);
    const size_t actual_sender_channels_vc2 = this->get_actual_sender_channel_count(2);

    auto is_host_rdma_channel = [&](size_t channel_id) -> bool { return host_rdma_channel_ == channel_id; };
    // A worker channel: the first sender channel of each VC whose routing mode has a worker, which a worker (or the
    // fabric's mux) connects to at run time; every other sender channel is forwarded into by an upstream router.
    // VC0: the worker-connected channel; VC1 (inter-mesh): none; VC2 (neighbour exchange): its one channel. A channel
    // position's role, whether or not trimming services it.
    auto is_worker_channel = [&](size_t channel_id) -> bool {
        const size_t vc2_first = actual_sender_channels_vc0 + actual_sender_channels_vc1;
        return channel_id == get_worker_connected_sender_channel() || is_host_rdma_channel(channel_id) ||
               (actual_sender_channels_vc2 > 0 && channel_id == vc2_first &&
                !fabric_context.get_builder_context().get_intermesh_vc_config().vc2_forwards);
    };
    auto should_force_internal_sender_skip = [&](size_t channel_id) -> bool {
        if (channel_id >= num_sender_channels || channel_trimming_overrides_.has_value()) {
            return false;
        }

        if (!this->is_sender_channel_serviced_[risc_id][channel_id]) {
            return false;
        }

        const bool has_static_peer = this->sender_channel_connection_liveness_check_disable_array[channel_id];

        return !is_worker_channel(channel_id) && !has_static_peer;
    };

    const auto& builder_context = fabric_context.get_builder_context();
    const auto& global_overrides = builder_context.get_channel_trimming_global_overrides();
    const bool router_has_real_capture_entry = has_real_channel_trimming_capture_entry(
        builder_context.get_channel_trimming_overrides(), local_physical_chip_id, my_eth_channel);
    // Speedy, super-speedy, trim bypass, and channel remapping all stay off for an express fabric.
    // Express changes the per-router shape those paths were derived against -- five VC0 senders on a
    // cardinal router, a single downstream on a DOR-unwired X-facing one -- so a topology inferred from
    // the trim capture no longer describes the queue graph the router runs.
    const bool express_routing_enabled = control_plane.express_routing_enabled(this->local_fabric_node_id.mesh_id);

    // Global overrides replace the sender/receiver enablement decision for a VC,
    // but they do not rewrite the imported per-router "forwarded-to" capture.
    // Once a VC is overridden, we stop using that forwarding capture to infer a
    // speedy-safe topology and fall back to the conservative non-speedy path.
    std::array<bool, builder_config::MAX_NUM_VCS> can_use_forwarding_capture_by_vc{};
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        can_use_forwarding_capture_by_vc[vc] = !express_routing_enabled && !global_overrides.per_vc[vc].has_override();
    }

    // `ComputeMeshRouterBuilder` precomputes the local VC0 trim
    // shape, including whether a terminal-only router has an exact upstream
    // peer that makes the speedy receiver path safe on this link.
    // Gated with the rest of the trim bypass above, so deadlock avoidance and first-level ack stay at
    // their untrimmed setting rather than being relaxed by a trim shape.
    const bool vc0_trim_fast_path_usable = !express_routing_enabled && vc0_trim_fast_path_info_.has_value();
    const bool vc0_is_terminal_or_source_only_after_trim =
        vc0_trim_fast_path_usable && vc0_trim_fast_path_info_->terminal_or_source_only;
    // As the caller asked FabricContext::router_needs_deadlock_avoidance; trimming may turn it off below.
    const bool base_enable_deadlock_avoidance = deadlock_avoidance_;
    const bool vc1_forwards = actual_sender_channels_vc1 > 0;
    const bool final_enable_deadlock_avoidance = deadlock_avoidance_after_trim(
        base_enable_deadlock_avoidance, vc0_is_terminal_or_source_only_after_trim, vc1_forwards);
    const auto fabric_topology = fabric_context.get_fabric_topology();
    // Bubble flow control counts the far receiver's free slots, which first-level ACKs return on arrival.
    const bool final_enable_first_level_ack_vc0 = final_enable_deadlock_avoidance;
    const bool final_enable_first_level_ack_vc1 =
        final_enable_deadlock_avoidance && builder_config::bubble_flow_control_enabled_on_vc(1, fabric_topology);
    // The fabric graph validated its first-level ACKs; the kernel must run the same (the graph models no trim).
    if (!vc0_is_terminal_or_source_only_after_trim) {
        const std::array<bool, 2> kernel = {final_enable_first_level_ack_vc0, final_enable_first_level_ack_vc1};
        for (size_t vc = 0; vc < kernel.size(); ++vc) {
            TT_FATAL(
                !graph_first_level_ack_[vc].has_value() || kernel[vc] == *graph_first_level_ack_[vc],
                "Router at fabric node {}, Ethernet channel {}: VC{} first-level ACKs are {} but the fabric graph has "
                "them {}",
                this->local_fabric_node_id,
                this->my_eth_channel,
                vc,
                kernel[vc] ? "on" : "off",
                graph_first_level_ack_[vc].value_or(false) ? "on" : "off");
        }
    }
    TT_FATAL(
        !(this->udm_mode && final_enable_deadlock_avoidance),
        "The fabric router does not support UDM (FabricTensixConfig::UDM) with deadlock avoidance (a torus or ring "
        "axis): router at fabric node {}, Ethernet channel {}",
        this->local_fabric_node_id,
        this->my_eth_channel);

    // Bubble flow control, per VC: each VC's injection threshold comes from its own far receiver.
    std::array<uint32_t, builder_config::MAX_NUM_VCS> bubble_flow_control_injection_min_free_slots{};
    if (final_enable_deadlock_avoidance) {
        constexpr size_t k_receiver_channel = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            if (!builder_config::bubble_flow_control_enabled_on_vc(vc, fabric_topology) ||
                peer_layout.receivers[vc].empty()) {
                continue;
            }
            const size_t remote_slots = peer_layout.receivers[vc].at(k_receiver_channel).num_slots;
            TT_FATAL(
                remote_slots >= builder_config::bubble_flow_control_protected_receiver_min_slots,
                "Bubble flow control is enabled on VC{} but its downstream receiver has only {} buffer slot(s); at "
                "least {} are required or injection channels can never send.",
                vc,
                remote_slots,
                builder_config::bubble_flow_control_protected_receiver_min_slots);
            bubble_flow_control_injection_min_free_slots[vc] =
                builder_config::bubble_flow_control_injection_min_free_slots(
                    static_cast<uint32_t>(remote_slots), config.arch);
        }
    }
    // Preserve the existing explicit single-sender behavior, allow the same
    // fast path when trimming collapses a wider VC0 router to the worker-only
    // shape, and optionally enable a terminal-only speedy receiver when the
    // host has already proven that the exact peer on this link is the
    // matching worker-only source router.
    const bool stock_speedy_vc0 = !express_routing_enabled && !final_enable_deadlock_avoidance &&
                                  vc0_speedy_path_enabled(
                                      actual_sender_channels_vc0,
                                      base_enable_deadlock_avoidance,
                                      vc0_trim_fast_path_info_.value_or(Vc0TrimFastPathInfo{}));
    // One VC0 sender because that is all the router has, not because trimming left one, does not say that its VC0
    // receiver forwards nothing, and the speedy path turns forwarding off (DISABLE_RX_CH0_FORWARDING). So it also needs
    // no VC0 downstream here. (The receiver credits each packet's source channel, router_receiver.hpp, so the peer's
    // sender count does not matter.)
    const bool enable_speedy_vc0 =
        stock_speedy_vc0 && (vc0_trim_fast_path_info_.has_value() || num_vc0_downstream_edms == 0);

    // ===== Build named compile-time args (all non-pool/channel-mapping args) =====
    std::unordered_map<std::string, uint32_t> named_args;
    const bool enable_capture = config.datapath_usage_l1_address != 0;
    const bool is_2d_fabric = fabric_context.is_2D_routing_enabled();
    if (enable_capture && is_2d_fabric) {
        named_args["PACKED_DOWNSTREAM_VC0_SENDER_CHANNEL_IDS"] =
            receiver_channel_to_downstream_adapter->get_packed_downstream_sender_channel_ids(0);
        named_args["PACKED_DOWNSTREAM_VC1_SENDER_CHANNEL_IDS"] =
            needs_vc1 ? receiver_channel_to_downstream_adapter->get_packed_downstream_sender_channel_ids(1) : 0;
    }

    // --- Stream IDs (increment-on-write registers) ---
    //
    // The assignment is fabric-scoped and lives in FabricBuilderContext. Here it gives this router's local registers
    // (credit copies, scratch); the ones it shares with other routers come from the channel layouts
    // (emit_stream_registers).
    const StreamAssignment& stream_assignment = builder_context.get_stream_assignment(local_fabric_node_id.mesh_id);
    const CreditTransportPlan& credit_plan = stream_assignment.plan();

    named_args["VC0_USES_COUNTER_CREDITS"] = credit_plan.vc0_uses_counters ? 1 : 0;
    named_args["VC1_USES_COUNTER_CREDITS"] = credit_plan.vc1_uses_counters ? 1 : 0;
    named_args["VC2_USES_COUNTER_CREDITS"] = credit_plan.vc2_uses_counters ? 1 : 0;

    // Where each VC's senders start in the fabric-wide stream-credit tables (TO_SENDER_<p>_PKTS_*).
    named_args["VC1_FABRIC_POSITION_START"] = stream_assignment.sender_flat_base(1);
    named_args["VC2_FABRIC_POSITION_START"] = stream_assignment.sender_flat_base(2);

    // Where this router's traffic lands on each downstream router: the fabric position of the sender channel it
    // takes there, per downstream entry. The kernel's channel-trimming capture records it.
    named_args["DOWNSTREAM_VC0_SENDER_POSITIONS"] =
        receiver_channel_to_downstream_adapter->get_packed_downstream_sender_fabric_positions(
            0, stream_assignment.sender_flat_base(0));
    named_args["DOWNSTREAM_VC1_SENDER_POSITIONS"] =
        needs_vc1 ? receiver_channel_to_downstream_adapter->get_packed_downstream_sender_fabric_positions(
                        1, stream_assignment.sender_flat_base(1))
                  : 0;
    named_args["DOWNSTREAM_VC2_SENDER_POSITIONS"] =
        vc2_forwards ? receiver_channel_to_downstream_adapter->get_packed_downstream_sender_fabric_positions(
                           2, stream_assignment.sender_flat_base(2))
                     : 0;

    // Every declared stream-register name, filled from the assignment or the inactive-consumer
    // sentinel. Emplaced with a duplicate check so a collision fails here rather than being absorbed.
    for (const auto& [name, value] : stream_assignment.named_args()) {
        TT_FATAL(named_args.emplace(name, value).second, "Duplicate compile-time arg {}", name);
    }

    // --- Max channel counts (always global max — instance counts use NUM_SENDER/RECEIVER_CHANNELS) ---
    named_args["MAX_NUM_SENDER_CHANNELS"] = max_sender_channels;
    named_args["MAX_NUM_RECEIVER_CHANNELS"] = static_cast<uint32_t>(builder_config::num_max_receiver_channels);
    named_args["MAX_NUM_VCS"] = static_cast<uint32_t>(builder_config::MAX_NUM_VCS);

    // --- Downstream tensix connections ---
    named_args["NUM_DS_OR_LOCAL_TENSIX_CONNECTIONS"] = this->num_downstream_tensix_connections;

    // --- Main configuration args ---
    named_args["NUM_SENDER_CHANNELS"] = static_cast<uint32_t>(num_sender_channels);
    named_args["NUM_RECEIVER_CHANNELS"] = static_cast<uint32_t>(num_receiver_channels);
    // The receiver channel of each VC: the router's receivers numbered in VC order, one per VC that has one (the order
    // of the allocation entries and transaction IDs below); 0xff where the VC has none
    std::array<std::optional<uint32_t>, builder_config::MAX_NUM_VCS> receiver_channel_of_vc{};
    {
        uint32_t next = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            TT_FATAL(
                config.num_used_receiver_channels_per_vc[vc] <= 1,
                "VC{} has {} receiver channels; the router has one per VC",
                vc,
                config.num_used_receiver_channels_per_vc[vc]);
            if (config.num_used_receiver_channels_per_vc[vc] == 1) {
                receiver_channel_of_vc[vc] = next++;
            }
            named_args[fmt::format("RECEIVER_CHANNEL_OF_VC{}", vc)] = receiver_channel_of_vc[vc].value_or(0xff);
        }
        TT_FATAL(
            next == num_receiver_channels, "{} receiver channels by VC, {} on the router", next, num_receiver_channels);
    }
    named_args["NUM_DOWNSTREAM_CHANNELS"] = static_cast<uint32_t>(config.num_fwd_paths);
    // Each downstream takes a teardown semaphore from one dense table; one past its end is sent as -1, which the
    // router would zero at init.
    const uint32_t num_teardown_sems = builder_config::get_downstream_edm_count(
        fabric_context.is_2D_routing_enabled(), builder_context.get_intermesh_vc_config().vc2_forwards);
    TT_FATAL(
        num_vc0_downstream_edms + num_vc1_downstream_edms + num_vc2_downstream_edms <= num_teardown_sems,
        "Router at M={},D={} chan {} has {}+{}+{} VC0/VC1/VC2 downstreams, more than its {} teardown semaphores",
        local_fabric_node_id.mesh_id,
        local_fabric_node_id.chip_id,
        this->my_eth_channel,
        num_vc0_downstream_edms,
        num_vc1_downstream_edms,
        num_vc2_downstream_edms,
        num_teardown_sems);
    named_args["NUM_DOWNSTREAM_SENDERS_VC0"] = num_vc0_downstream_edms;
    named_args["NUM_DOWNSTREAM_SENDERS_VC1"] = num_vc1_downstream_edms;
    named_args["VC1_DOWNSTREAM_BLOCK"] = needs_vc1 ? 1 : 0;
    if (vc2_forwards) {
        named_args["NUM_DOWNSTREAM_SENDERS_VC2"] = num_vc2_downstream_edms;
        named_args["VC2_DOWNSTREAM_EDM_SIZE"] = vc2_downstream_edm_size;
        named_args["OPEN_DOWNSTREAM_VC2_CONNECTIONS"] = 1;
    }
    if (vc2_domain_) {
        named_args["VC2_DOMAIN_Y"] = vc2_domain_->y;
        named_args["VC2_DOMAIN_X"] = vc2_domain_->x;
        named_args["VC2_DOMAIN_Y_SIZE"] = vc2_domain_->rows;
        named_args["VC2_DOMAIN_X_SIZE"] = vc2_domain_->cols;
        named_args["VC2_DOMAIN_FACING"] = static_cast<uint32_t>(vc2_domain_->facing);
        uint32_t routers = 0;
        for (size_t d = 0; d < vc2_domain_->routers.size(); ++d) {
            routers |= static_cast<uint32_t>(vc2_domain_->routers[d]) << (4 * d);
        }
        named_args["VC2_DOMAIN_ROUTERS"] = routers;
        named_args["VC2_DOMAIN_TRANSLATES"] = vc2_domain_->translates ? 1 : 0;
    }
    named_args["WAIT_FOR_HOST_SIGNAL"] = static_cast<uint32_t>(this->wait_for_host_signal ? 1 : 0);
    named_args["SWITCH_INTERVAL"] = static_cast<uint32_t>(this->firmware_context_switch_interval);
    named_args["ETH_TXQ_SEQ_UPDATE_TIMEOUT"] = this->eth_txq_seq_update_timeout;
    named_args["ETH_FEC_DECODER_BYPASS"] = this->eth_fec_decoder_bypass ? 1 : 0;
    named_args["ETH_TXQ_RESEND_TIMEOUT"] = this->eth_txq_resend_timeout;
    named_args["FUSE_RECEIVER_FLUSH_AND_COMPLETION_PTR"] = this->fuse_receiver_flush_and_completion_ptr;
    named_args["ENABLE_DEADLOCK_AVOIDANCE"] = final_enable_deadlock_avoidance ? 1 : 0;
    if (final_enable_deadlock_avoidance) {
        named_args["BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC0"] =
            bubble_flow_control_injection_min_free_slots[0];
        named_args["BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC1"] =
            bubble_flow_control_injection_min_free_slots[1];
    }
    named_args["ENABLE_SPEEDY_VC0"] = enable_speedy_vc0 ? 1 : 0;
    named_args["IS_INTERMESH_ROUTER"] = this->is_inter_mesh;
    named_args["IS_HANDSHAKE_SENDER"] = is_handshake_master;
    named_args["HANDSHAKE_ADDR"] = static_cast<uint32_t>(this->handshake_address);
    if (inter_domain_) {
        named_args["INTER_DOMAIN_ROUTER"] = 1;
        named_args["INTER_DOMAIN_CTRL_ADDR"] = static_cast<uint32_t>(config.inter_domain_ctrl_address);
    }
    if (inter_domain_relay_) {
        named_args[inter_domain_relay_->split ? "INTER_DOMAIN_SPLIT" : "INTER_DOMAIN_RELAY"] = 1;
        named_args["INTER_DOMAIN_RELAY_NUM_SLOTS"] = inter_domain_relay_->num_slots;
        // the kernel keeps its copy of the target's free slots in VC0's first downstream register, which this router
        // never forwards on (a perimeter router has no VC0 receiver)
        TT_FATAL(
            receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(0) == 0,
            "inter-domain router {} chan {} relays but forwards on VC0",
            local_fabric_node_id,
            my_eth_channel);
    }
    if (inter_domain_scatter_) {
        TT_FATAL(
            !inter_domain_relay_,
            "inter-domain router {} chan {} both relays (or splits) and scatters",
            local_fabric_node_id,
            my_eth_channel);
        // the scatter bank mirrors the router's own VC2 downstreams on the partner plane
        TT_FATAL(
            receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(0) ==
                receiver_channel_to_downstream_adapter->get_downstream_edm_mask_for_vc(2),
            "inter-domain router {} chan {} scatters into directions it does not land in on its own plane",
            local_fabric_node_id,
            my_eth_channel);
        named_args["INTER_DOMAIN_SCATTER"] = 1;
    }
    if (inter_domain_receive_relay_) {
        // an aux router: its VC2 receiver relays into the owner's receive relay (scenario 4)
        TT_FATAL(
            !inter_domain_scatter_ && !(inter_domain_relay_ && !inter_domain_relay_->split),
            "inter-domain aux router {} chan {} also relays or scatters",
            local_fabric_node_id,
            my_eth_channel);
        named_args["INTER_DOMAIN_RX_RELAY"] = 1;
        named_args["INTER_DOMAIN_RX_RELAY_NUM_SLOTS"] = inter_domain_receive_relay_->num_slots;
    }
    if (inter_domain_receive_relayed_) {
        // an owner: its idle VC0 receiver channel takes the aux router's VC2 arrivals (scenario 4)
        TT_FATAL(
            !inter_domain_scatter_ && !(inter_domain_relay_ && !inter_domain_relay_->split),
            "inter-domain router {} chan {} takes a receive relay and also relays or scatters",
            local_fabric_node_id,
            my_eth_channel);
        named_args["INTER_DOMAIN_RX_RELAYED"] = 1;
    }
    named_args["CHANNEL_BUFFER_SIZE"] = static_cast<uint32_t>(this->channel_buffer_size);
    named_args["FABRIC_TENSIX_EXTENSION_MUX_MODE"] = this->has_tensix_extension;
    named_args["ENABLE_FIRST_LEVEL_ACK_VC0"] = final_enable_first_level_ack_vc0 ? 1 : 0;
    // Sender and receiver of a link must agree; the fabric graph checks it.
    named_args["ENABLE_FIRST_LEVEL_ACK_VC1"] = final_enable_first_level_ack_vc1 ? 1 : 0;
    // VC2 (neighbour exchange): one hop and no bubble flow control, so no first-level acks.
    named_args["ENABLE_FIRST_LEVEL_ACK_VC2"] = 0;
    // Whether VC2's receiver forwards onto VC1's downstream routers here (crossover, as FABRIC_2D_VC0_CROSSOVER_TO_VC1
    // is for VC0). Neighbour exchange never forwards.
    named_args["VC2_CROSSOVER_TO_VC1"] = 0;
    named_args["ENABLE_RISC_CPU_DATA_CACHE"] = enable_risc_cpu_data_cache;
    named_args["VC0_DOWNSTREAM_EDM_SIZE"] = vc0_downstream_edm_size;
    named_args["VC1_DOWNSTREAM_EDM_SIZE"] = vc1_downstream_edm_size;
    named_args["ACTUAL_VC0_SENDER_CHANNELS"] = static_cast<uint32_t>(actual_sender_channels_vc0);
    named_args["ACTUAL_VC1_SENDER_CHANNELS"] = static_cast<uint32_t>(actual_sender_channels_vc1);
    named_args["ACTUAL_VC2_SENDER_CHANNELS"] = static_cast<uint32_t>(actual_sender_channels_vc2);

    // --- Remote channel info (always emitted; 0 when inactive) ---
    named_args["SKIP_SRC_CH_ID_UPDATE"] = skip_src_ch_id_update ? 1 : 0;
    named_args["REMOTE_WORKER_SENDER_CHANNEL"] = remote_worker_sender_channel;

    // --- UDM mode (always emitted; 0 when inactive) ---
    named_args["UDM_MODE"] = router_shape.udm_mode ? 1 : 0;
    named_args["LOCAL_RELAY_NUM_BUFFERS"] = this->udm_mode ? this->local_tensix_relay_num_buffers : 0;

    // --- Sender channel connection info addresses (always emit MAX entries) ---
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("LOCAL_SENDER_CH_{}_CONN_INFO_ADDR", i)] =
            static_cast<uint32_t>(config.sender_channels_worker_conn_info_base_address[i]);
    }
    // --- Status pointers ---
    named_args["TERMINATION_SIGNAL_ADDR"] = static_cast<uint32_t>(this->termination_signal_ptr);
    named_args["EDM_LOCAL_SYNC_PTR_ADDR"] = static_cast<uint32_t>(this->edm_local_sync_ptr);
    named_args["EDM_LOCAL_TENSIX_SYNC_PTR_ADDR"] = static_cast<uint32_t>(this->edm_local_tensix_sync_ptr);
    named_args["EDM_STATUS_PTR_ADDR"] = static_cast<uint32_t>(this->edm_status_ptr);
    named_args["NOTIFY_WORKER_OF_READ_COUNTER_UPDATE_SRC_ADDR"] =
        static_cast<uint32_t>(config.notify_worker_of_read_counter_update_src_address);

    // --- Channel servicing flags (always emit MAX entries) ---
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("IS_SENDER_CHANNEL_{}_SERVICED", i)] =
            static_cast<uint32_t>(this->is_sender_channel_serviced_[risc_id][i]);
    }
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("IS_RECEIVER_CHANNEL_{}_SERVICED", i)] =
            static_cast<uint32_t>(this->is_receiver_channel_serviced_[risc_id][i]);
    }

    // --- Downstream connection open gates (trimming-aware) ---
    // Receiver 0 services VC0 downstreams. For VC1 the consuming receiver depends on the VC1 mode:
    // crossover routers (inter-mesh full-mesh) forward into the VC1 downstream array from receiver
    // 0's crossover step (their VC1 receiver step is compiled out), while VC1-serviced routers
    // consume it from receiver 1. Gating VC1 opens on receiver 1 unconditionally breaks crossover
    // routers once trimming legitimately clears their (always-idle) receiver 1.
    {
        const auto& intermesh_config = builder_context.get_intermesh_vc_config();
        const bool vc0_crossover_to_vc1 = intermesh_config.vc0_crossover_to_vc1_for(this->is_inter_mesh);
        const bool vc1_serviced = intermesh_config.vc1_serviced_for(this->is_inter_mesh);
        // by VC through the receiver map (a VC may have no receiver channel; channel 0 is not always VC0's)
        const auto serviced_vc = [&](uint32_t vc) {
            return receiver_channel_of_vc[vc].has_value() &&
                   this->is_receiver_channel_serviced_[risc_id][*receiver_channel_of_vc[vc]];
        };
        const bool open_vc0_downstreams = serviced_vc(0);
        const bool open_vc1_downstreams = (vc0_crossover_to_vc1 && serviced_vc(0)) || (vc1_serviced && serviced_vc(1));
        named_args["OPEN_DOWNSTREAM_VC0_CONNECTIONS"] = static_cast<uint32_t>(open_vc0_downstreams);
        named_args["OPEN_DOWNSTREAM_VC1_CONNECTIONS"] = static_cast<uint32_t>(open_vc1_downstreams);
    }

    // --- Structural per-RISC role flags (untrimmed — do NOT gate on trimming) ---
    // Used for role obligations (e.g. TXQ1 init) where "which RISC" is a structural property of the
    // 2-erisc split, not a workload property that trimming may change.
    named_args["RISC_SERVICES_SENDER_CHANNELS"] = static_cast<uint32_t>(should_risc_service_sender_channels(config.arch, config.num_riscv_cores, risc_id));
    named_args["RISC_SERVICES_RECEIVER_CHANNELS"] =
        static_cast<uint32_t>(should_risc_service_receiver_channels(config.arch, config.num_riscv_cores, risc_id));

    // --- RISC configuration ---
    named_args["ENABLE_ETHERNET_HANDSHAKE"] = config.risc_configs[risc_id].enable_handshake();
    named_args["ENABLE_CONTEXT_SWITCH"] = config.risc_configs[risc_id].enable_context_switch();
    named_args["ENABLE_INTERRUPTS"] = config.risc_configs[risc_id].enable_interrupts();
    named_args["SENDER_TXQ_ID"] = static_cast<uint32_t>(config.sender_txq_id);
    named_args["RECEIVER_TXQ_ID"] = static_cast<uint32_t>(config.receiver_txq_id);
    named_args["ITERATIONS_BETWEEN_CTX_SWITCH_AND_TEARDOWN_CHECKS"] =
        static_cast<uint32_t>(config.risc_configs[risc_id].iterations_between_ctx_switch_and_teardown_checks());
    named_args["IS_2D_FABRIC"] = fabric_context.is_2D_routing_enabled();
    named_args["MY_DIRECTION"] = this->direction_;
    named_args["NUM_ETH_PORTS"] = soc_desc.get_num_eth_channels();

    // --- ETH TXQ configuration ---
    named_args["ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA"] = eth_txq_spin_wait_send_next_data;
    named_args["ETH_TXQ_SPIN_WAIT_RECEIVER_SEND_COMPLETION_ACK"] = eth_txq_spin_wait_receiver_send_completion_ack;
    named_args["DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD"] = default_num_eth_txq_data_packet_accept_ahead;
    named_args["DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT"] = default_handshake_context_switch_timeout;
    named_args["IDLE_CONTEXT_SWITCHING"] = static_cast<uint32_t>(
        this->firmware_context_switch_type == FabricEriscDatamoverContextSwitchType::WAIT_FOR_IDLE);
    named_args["MY_ETH_CHANNEL"] = my_eth_channel_;
    named_args["MY_ERISC_ID"] = risc_id;
    named_args["NUM_ACTIVE_ERISCS"] = static_cast<uint32_t>(this->get_configured_risc_count());
    named_args["FORCE_ALL_PATHS_TO_USE_SAME_NOC"] = config.requires_forced_assignment_to_noc1();
    named_args["IS_INTERMESH_ROUTER_ON_EDGE"] = is_intermesh_router_on_edge;
    // Exits (a packet to deliver here bound for another mesh leaves toward it) run on routers whose packets may leave
    // the mesh at this chip. With pass-through that includes an intermesh router: a packet landing from one mesh may
    // have its exit to the next on this same chip, which a landed route otherwise delivers here.
    named_args["IS_INTRAMESH_ROUTER_ON_EDGE"] =
        is_intramesh_router_on_edge || on_domain_edge_ ||
        (is_intermesh_router_on_edge && builder_context.requires_intermesh_vc_mesh_pass_through());

    // --- 2D action-map args (every 2D router; the kernel reads them under FABRIC_2D) ---
    // No longer keyed on express_routing_enabled: every 2D mesh runs the action-map decode, so every 2D
    // router needs its coordinate bounds and its landing-intercept flags.
    if (fabric_context.is_2D_routing_enabled()) {
        // Same accessor and scope the route-table packer and worker runtime metadata use. These are
        // the router's coordinate bounds, so a disagreement with the packed L1 2D route table reads
        // the wrong row.
        const auto mesh_shape =
            control_plane.get_physical_mesh_shape(this->local_fabric_node_id.mesh_id, MeshScope::GLOBAL);
        named_args["MESH_Y_SIZE"] = mesh_shape[0];
        named_args["MESH_X_SIZE"] = mesh_shape[1];
        // Both carrier VCs accept intermesh landings: neighboring workers inject on VC0, so landings
        // are not confined to VC1. VC2 is excluded by builder policy.
        for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
            // intermesh landings: receiver channels 0 and 1 by position (stock's rule; not VC-keyed where a router
            // has no VC1 receiver); inter-domain landings: VC2's receiver channel
            const bool lands_vc2 = inter_domain_ && receiver_channel_of_vc[2] == i;
            named_args[fmt::format("IS_RECEIVER_CHANNEL_{}_INTERMESH_INGRESS", i)] =
                ((is_inter_mesh && i < 2) || lands_vc2) ? 1 : 0;
        }
    }

    // --- Sender channel per-channel arrays (always emit MAX entries; 0 for unused) ---
    for (size_t i = 0; i < max_sender_channels; i++) {
        const bool has_static_peer =
            (i < num_sender_channels) ? this->sender_channel_connection_liveness_check_disable_array[i] : false;
        named_args[fmt::format("SENDER_CH_{}_LIVE_CHECK_SKIP", i)] =
            (i < num_sender_channels) ? static_cast<uint32_t>(has_static_peer || should_force_internal_sender_skip(i))
                                      : 0;
    }
    for (size_t i = 0; i < max_sender_channels; i++) {
        // Gate the bringup wait on trimming: a trimmed sender channel is never stepped, so it must
        // not wait for its upstream receiver to open the connection (a fully-trimmed receiver never
        // opens). Safe because a serviced static sender implies its upstream receiver forwarded
        // during capture and is therefore still serviced.
        // (Kernel-side gating exists only in the multi-TXQ branch of wait_for_static_connection_to_ready;
        // the common non-multi-TXQ branch intentionally has no serviced gate.)
        named_args[fmt::format("SENDER_CH_{}_WAIT_STATIC_CONNECTION", i)] =
            (i < num_sender_channels) ? static_cast<uint32_t>(
                                            this->sender_channel_connection_liveness_check_disable_array[i] &&
                                            this->is_sender_channel_serviced_[risc_id][i])
                                      : 0;
    }
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("SENDER_CH_{}_WORKER_CONNECTION_SEMAPHORE_ADDR", i)] =
            (i < num_sender_channels && is_worker_channel(i))
                ? static_cast<uint32_t>(config.sender_channels_connection_semaphore_address[i])
                : 0;
    }
    // Which sender channel positions are worker channels (is_worker_channel above), whether or not trimming services
    // them. LIVE_CHECK_SKIP is the connection protocol, which differs from the role on a channel trimming forces on.
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("SENDER_CH_{}_IS_WORKER_CHANNEL", i)] =
            (i < num_sender_channels) ? static_cast<uint32_t>(is_worker_channel(i)) : 0;
    }
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("SENDER_CH_{}_IS_INJECTION", i)] =
            (i < num_sender_channels)
                ? static_cast<uint32_t>(this->sender_channel_is_traffic_injection_channel_array.at(i))
                : 0;
    }
    for (size_t i = 0; i < max_sender_channels; i++) {
        named_args[fmt::format("SENDER_CH_{}_ACK_NOC_ID", i)] =
            (i < num_sender_channels) ? static_cast<uint32_t>(config.sender_channel_ack_noc_ids[i]) : 0;
    }
    // A worker channel's credits go out on a command buffer of their own, so the router can keep it programmed for
    // them: VC0's worker channel on WR, VC2's on WR_REG. Every other channel keeps the config's (the atomics buffer).
    using NocCmdBuf = FabricEriscDatamoverConfig::NocCmdBuf;
    const bool rd_cmd_buf_unused_by_receiver =
        !should_risc_service_receiver_channels(config.arch, config.num_riscv_cores, risc_id);
    for (size_t i = 0; i < max_sender_channels; i++) {
        NocCmdBuf ack_cmd_buf = config.sender_channel_ack_cmd_buf_ids[i];
        if (i < num_sender_channels && is_host_rdma_channel(i)) {
            ack_cmd_buf = rd_cmd_buf_unused_by_receiver ? NocCmdBuf::RD_CMD_BUF : NocCmdBuf::WR_CMD_BUF;
        } else if (i < num_sender_channels && is_worker_channel(i)) {
            ack_cmd_buf =
                i == get_worker_connected_sender_channel() ? NocCmdBuf::WR_CMD_BUF : NocCmdBuf::WR_REG_CMD_BUF;
        }
        named_args[fmt::format("SENDER_CH_{}_ACK_CMD_BUF_ID", i)] =
            (i < num_sender_channels) ? static_cast<uint32_t>(ack_cmd_buf) : 0;
    }

    // --- Receiver channel per-channel arrays (always emit MAX entries; 0 for unused) ---
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("RX_CH_{}_FWD_NOC_ID", i)] =
            (i < num_receiver_channels) ? static_cast<uint32_t>(config.receiver_channel_forwarding_noc_ids[i]) : 0;
    }
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("RX_CH_{}_FWD_DATA_CMD_BUF_ID", i)] =
            (i < num_receiver_channels) ? static_cast<uint32_t>(config.receiver_channel_forwarding_data_cmd_buf_ids[i])
                                        : 0;
    }
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("RX_CH_{}_FWD_SYNC_CMD_BUF_ID", i)] =
            (i < num_receiver_channels) ? static_cast<uint32_t>(config.receiver_channel_forwarding_sync_cmd_buf_ids[i])
                                        : 0;
    }
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("RX_CH_{}_LOCAL_WRITE_NOC_ID", i)] =
            (i < num_receiver_channels) ? static_cast<uint32_t>(config.receiver_channel_local_write_noc_ids[i]) : 0;
    }
    for (size_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
        named_args[fmt::format("RX_CH_{}_LOCAL_WRITE_CMD_BUF_ID", i)] =
            (i < num_receiver_channels) ? static_cast<uint32_t>(config.receiver_channel_local_write_cmd_buf_ids[i]) : 0;
    }
    // the router's NoCs and local-write command buffer (one per router; every receiver channel it has uses them)
    named_args["EDM_TO_DOWNSTREAM_NOC"] = static_cast<uint32_t>(config.receiver_channel_forwarding_noc_ids[0]);
    named_args["EDM_LOCAL_WRITE_NOC"] = static_cast<uint32_t>(config.receiver_channel_local_write_noc_ids[0]);
    named_args["EDM_LOCAL_WRITE_CMD_BUF"] = static_cast<uint32_t>(config.receiver_channel_local_write_cmd_buf_ids[0]);
    named_args["EDM_NOC_VC_FORWARD"] = config.edm_noc_vc_forward;
    named_args["EDM_NOC_VC_LOCAL_WRITE"] = config.edm_noc_vc_local_write;

    // --- Telemetry ---
    get_telemetry_compile_time_args(risc_id, named_args);

    if (this->fabric_context_.get_rtoptions().get_streaming_profiler_enabled()) {
        const bool is_receiver_risc =
            should_risc_service_receiver_channels(config.arch, config.num_riscv_cores, risc_id);
        tt::tt_metal::streaming_profiler::link_sync::add_router_compile_args(
            this->fabric_context_, is_receiver_risc, this->local_fabric_node_id, this->my_eth_core_logical, named_args);
    }

    // Addresses are emitted unconditionally because the regions are now always reserved, so the
    // compile-time selection above cannot disagree with the L1 map.
    named_args["TO_SENDER_REMOTE_ACK_COUNTERS_BASE_ADDR"] =
        static_cast<uint32_t>(config.to_sender_channel_remote_ack_counters_base_addr);
    named_args["TO_SENDER_REMOTE_COMPLETION_COUNTERS_BASE_ADDR"] =
        static_cast<uint32_t>(config.to_sender_channel_remote_completion_counters_base_addr);
    named_args["LOCAL_RECEIVER_ACK_COUNTERS_BASE_ADDR"] =
        static_cast<uint32_t>(config.receiver_channel_remote_ack_counters_base_addr);
    named_args["LOCAL_RECEIVER_COMPLETION_COUNTERS_BASE_ADDR"] =
        static_cast<uint32_t>(config.receiver_channel_remote_completion_counters_base_addr);

    // --- Host signal args (defaults; compute_mesh_router_builder overrides when wait_for_host_signal) ---
    named_args["IS_LOCAL_HANDSHAKE_MASTER"] = 0;
    named_args["LOCAL_HANDSHAKE_MASTER_ETH_CHAN"] = 0;
    named_args["NUM_LOCAL_EDMS"] = 0;
    named_args["EDM_CHANNELS_MASK"] = 0;

    // --- Channel trimming (named args) ---
    named_args["ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE"] = enable_capture ? 1 : 0;
    if (enable_capture) {
        named_args["RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS"] =
            static_cast<uint32_t>(config.datapath_usage_l1_address);
    }

    // --- Channel progress log (named args) ---
    // The address is fed only with the log on.
    const bool enable_channel_progress_log = config.channel_progress_log_l1_address != 0;
    named_args["ENABLE_CHANNEL_PROGRESS_LOG"] = enable_channel_progress_log ? 1 : 0;
    if (enable_channel_progress_log) {
        named_args["CHANNEL_PROGRESS_LOG_L1_ADDRESS"] = static_cast<uint32_t>(config.channel_progress_log_l1_address);
    }

    // Disabling RX forwarding is separate from "receiver saw traffic":
    // receiver_channel_data_forwarded also covers local-only delivery, so use the
    // forwarded-to capture together with locally-observed NOC writes when it is
    // trustworthy and fall back to the safe non-speedy default otherwise.
    auto compute_disable_rx_forwarding = [&](size_t vc) -> uint32_t {
        if (vc == 0 && enable_speedy_vc0) {
            return 1;
        }
        if (!router_has_real_capture_entry) {
            return 0;
        }
        if (!channel_trimming_overrides_.has_value() || !can_use_forwarding_capture_by_vc[vc]) {
            return 0;
        }
        const bool has_downstream_forwarding =
            channel_trimming_overrides_->sender_channel_forwarded_to_bitfield_by_vc[vc] != 0;
        const bool has_local_chip_delivery = channel_trimming_overrides_->used_noc_send_type_by_vc_bitfield[vc] != 0;
        const bool should_disable_rx_forwarding = !has_downstream_forwarding && !has_local_chip_delivery;
        return static_cast<uint32_t>(should_disable_rx_forwarding);
    };
    named_args["DISABLE_RX_CH0_FORWARDING"] = compute_disable_rx_forwarding(0);
    named_args["DISABLE_RX_CH1_FORWARDING"] = compute_disable_rx_forwarding(1);
    named_args["DISABLE_RX_CH2_FORWARDING"] =
        fabric_context_.get_builder_context().get_intermesh_vc_config().vc2_forwards ? 0 : 1;
    // A receiver channel left serviced (the capture saw it consume packets) while its VC shows neither forwards nor
    // local writes contradicts itself: every packet a receiver consumes is forwarded or written here. The router takes
    // the two flags as agreeing (forwarding is off on a serviced channel only where the channel delivers every packet:
    // VC2's, VC0's on a speedy router), so such a capture is a capture failure.
    for (size_t vc = 0; vc < 2; vc++) {
        const auto channel = receiver_channel_of_vc[vc];
        const bool delivers_only = vc == 0 && enable_speedy_vc0;
        TT_FATAL(
            !channel.has_value() || delivers_only || !this->is_receiver_channel_serviced_[risc_id][*channel] ||
                compute_disable_rx_forwarding(vc) == 0,
            "Channel trimming capture is inconsistent for the router at fabric node {}, Ethernet channel {}: receiver "
            "channel {} (VC{}) consumed packets but the capture records neither forwards nor local writes on its VC. "
            "Recapture the channel trimming profile.",
            this->local_fabric_node_id,
            this->my_eth_channel,
            channel.value_or(0),
            vc);
    }

    // Receiver transaction IDs, per receiver channel: its completion group size, its number of IDs and its first ID,
    // from the channel's final slot count and whether it is credited slot by slot (fabric_trid_allocator.hpp). Unused
    // channels: 1 / 0 / 0.
    {
        namespace trids = tt::tt_fabric::trid_allocator;
        std::vector<trids::ReceiverChannel> receivers;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            // Channels credited slot by slot: under first-level acks (held completion credits stall bubble flow
            // control), and on a Wormhole channel that forwards (its credits share the one TX queue with data, and a
            // held group stalls a forwarding chain).
            const bool first_level_ack = named_args.at(fmt::format("ENABLE_FIRST_LEVEL_ACK_VC{}", vc)) != 0;
            const bool wormhole_forwards = config.arch == tt::ARCH::WORMHOLE_B0 &&
                                           named_args.at(fmt::format("DISABLE_RX_CH{}_FORWARDING", vc)) == 0;
            const bool credit_each_slot = first_level_ack || wormhole_forwards;
            for (size_t i = 0; i < config.num_used_receiver_channels_per_vc[vc]; ++i) {
                receivers.push_back(
                    {static_channel_allocator->get_receiver_channel_number_of_slots(vc, i), credit_each_slot});
            }
        }
        TT_FATAL(
            receivers.size() == num_receiver_channels,
            "receiver transaction IDs: {} receiver channels by VC, {} on the router",
            receivers.size(),
            num_receiver_channels);
        const trids::Assignment ids = trids::assign_transaction_ids(receivers);
        TT_FATAL(
            !ids.error.has_value(),
            "receiver transaction IDs at fabric node {}, Ethernet channel {}: {}",
            this->local_fabric_node_id,
            this->my_eth_channel,
            ids.error.value_or(""));
        for (size_t c = 0; c < builder_config::num_max_receiver_channels; ++c) {
            const bool used = c < ids.channels.size();
            named_args[fmt::format("RX_CH_{}_COMPLETION_GROUP_SIZE", c)] =
                used ? static_cast<uint32_t>(ids.channels[c].group_size) : 1;
            named_args[fmt::format("RX_CH_{}_NUM_TRIDS", c)] =
                used ? static_cast<uint32_t>(ids.channels[c].num_ids) : 0;
            named_args[fmt::format("RX_CH_{}_TRID_START", c)] = used ? static_cast<uint32_t>(ids.channels[c].start) : 0;
            if (used) {
                const trids::ChannelIds& ch = ids.channels[c];
                log_debug(
                    tt::LogFabric,
                    "Fabric receiver transaction IDs: fabric node {}, Ethernet channel {}, RX_CH_{}: {} slots in "
                    "groups of {}{}: {} groups, IDs {}..{} ({})",
                    this->local_fabric_node_id,
                    this->my_eth_channel,
                    c,
                    receivers[c].slots,
                    ch.group_size,
                    receivers[c].credit_each_slot ? " (credited per slot)" : "",
                    ch.groups,
                    ch.start,
                    ch.start + ch.num_ids - 1,
                    ch.num_ids >= ch.groups ? "one per group" : fmt::format("shared: group & {}", ch.num_ids - 1));
            }
        }
        // The send relay's NoC copies need a transaction ID no receiver write carries, or each waits for the other's:
        // the VC0 receiver's first where the router has one (idle, but for a receive relay's), else a spare one.
        const bool vc0_ids = receiver_channel_of_vc[0].has_value();
        named_args["INTER_DOMAIN_RELAY_TRID"] =
            vc0_ids || ids.used_ids == trids::noc_transaction_ids ? 0 : static_cast<uint32_t>(ids.used_ids);
    }

    // Credit amortization named compile-time args
    uint32_t sender_amort_freq = 0;
    uint32_t receiver_amort_freq = 0;
    if (enable_speedy_vc0) {
        auto* static_alloc =
            dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(config.channel_allocator.get());
        if (static_alloc != nullptr) {
            uint32_t receiver_slots = static_cast<uint32_t>(static_alloc->get_receiver_channel_number_of_slots(0));
            uint32_t sender_slots = static_cast<uint32_t>(static_alloc->get_sender_channel_number_of_slots(0));
            receiver_amort_freq = std::max<uint32_t>(std::min<uint32_t>(4u, receiver_slots / 2), 1);
            sender_amort_freq = std::max<uint32_t>(std::min<uint32_t>(2u, sender_slots / 2), 1);

            if (vc0_trim_fast_path_info_.has_value()) {
                // Intentionally use the default payload here, rather than the configured
                // maximum packet size. The original packet-count cadence was tuned for
                // this byte budget; using an override-aware maximum would make the cap a no-op.
                const uint32_t reference_packet_size_bytes =
                    static_cast<uint32_t>(FabricEriscDatamoverBuilder::default_packet_payload_size_bytes) +
                    static_cast<uint32_t>(fabric_context.get_fabric_packet_header_size_bytes());
                sender_amort_freq = limit_credit_amortization_frequency_by_packet_size(
                    sender_amort_freq,
                    reference_packet_size_bytes,
                    vc0_trim_fast_path_info_->local_sender_max_packet_size_bytes,
                    !vc0_trim_fast_path_info_->terminal_only_nonforwarding);
                receiver_amort_freq = limit_credit_amortization_frequency_by_packet_size(
                    receiver_amort_freq,
                    reference_packet_size_bytes,
                    vc0_trim_fast_path_info_->peer_sender_max_packet_size_bytes);
            }
        }
    }
    named_args["SENDER_CREDIT_AMORTIZATION_FREQUENCY"] = sender_amort_freq;
    named_args["RECEIVER_CREDIT_AMORTIZATION_FREQUENCY"] = receiver_amort_freq;

    // Channel allocations: this router's channels, then the link peer's receivers its senders write into
    auto* static_alloc_ptr = dynamic_cast<FabricStaticSizedChannelsAllocator*>(config.channel_allocator.get());
    TT_FATAL(static_alloc_ptr != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator");
    const std::array<size_t, builder_config::MAX_NUM_VCS> kernel_sender_channels_per_vc = {
        actual_sender_channels_vc0, actual_sender_channels_vc1, actual_sender_channels_vc2};
    static_alloc_ptr->emit_channel_allocations_ct_args(
        named_args, kernel_sender_channels_per_vc, num_sender_channels, num_receiver_channels);
    // one endpoint per sender VC: the peer's receiver of the VC its senders write into, wherever it sits on the peer
    const auto far_receivers = resolve_peer_receivers(peer_layout, kernel_sender_channels_per_vc, inter_domain_);
    emit_peer_receiver_allocations_ct_args(named_args, far_receivers);

    // Downstream sender channel slot counts
    receiver_channel_to_downstream_adapter->emit_ct_args(named_args);

    emit_stream_registers(named_args, far_receivers);

    validate_router_config(config.arch, named_args);
    validate_router_resources(named_args, peer_layout, config, local_fabric_node_id, my_eth_channel);
    return named_args;
}

FabricRouterDiagnosticBufferMap FabricEriscDatamoverConfig::get_telemetry_and_metadata_buffer_map() const {
    FabricRouterDiagnosticBufferMap map;

    if (perf_telemetry_buffer_address != 0) {
        map.perf_telemetry = {perf_telemetry_buffer_address, perf_telemetry_buffer_size};
    }

    // Code profiling: size from timer type count
    if (code_profiling_buffer_address != 0) {
        constexpr size_t code_profiling_buffer_size =
            get_max_code_profiling_timer_types() * sizeof(CodeProfilingTimerResult);
        map.code_profiling = {code_profiling_buffer_address, code_profiling_buffer_size};
    }

    // Channel trimming capture
    if (datapath_usage_l1_address != 0) {
        map.channel_trimming_capture = {datapath_usage_l1_address, datapath_usage_buffer_size};
    }

    if (channel_progress_log_l1_address != 0) {
        map.channel_progress_log = {channel_progress_log_l1_address, sizeof(RouterChannelProgressLog)};
    }

    return map;
}

MemoryRegion FabricEriscDatamoverConfig::get_unallocated_l1_region() const {
    TT_FATAL(
        channel_buffers_end_address <= max_l1_loading_size,
        "Channel buffers end at {:#x}, past max_l1_loading_size at {:#x}.",
        channel_buffers_end_address,
        max_l1_loading_size);
    return MemoryRegion(channel_buffers_end_address, max_l1_loading_size - channel_buffers_end_address);
}

size_t FabricEriscDatamoverBuilder::get_actual_sender_channel_count(uint32_t vc) const {
    return actual_sender_channels_per_vc_.has_value() ? actual_sender_channels_per_vc_.value()[vc]
                                                      : config.num_used_sender_channels_per_vc[vc];
}

RouterShape FabricEriscDatamoverBuilder::get_router_shape() const {
    const bool fabric_vc2_forwards = fabric_context_.get_builder_context().get_intermesh_vc_config().vc2_forwards;
    const auto& adapter = *this->receiver_channel_to_downstream_adapter;
    // a downstream block where a receiver forwards on the VC: its own receiver, or connections made on it (VC0 crossing
    // over onto VC1's downstreams); not from the router's senders of the VC
    const bool needs_vc1 =
        config.num_used_receiver_channels_per_vc[1] > 0 || adapter.get_downstream_edm_mask_for_vc(1) != 0;
    const bool vc2_forwards = fabric_vc2_forwards && (config.num_used_receiver_channels_per_vc[2] > 0 ||
                                                      adapter.get_downstream_edm_mask_for_vc(2) != 0);
    // Each member is emitted as the arg read_router_shape reads it from
    return RouterShape{
        .max_sender_channels = builder_config::get_max_sender_channel_count(fabric_vc2_forwards),
        .downstreams_vc0 = adapter.get_downstream_edm_count_for_vc(0),
        .downstreams_vc1 = needs_vc1 ? adapter.get_downstream_edm_count_for_vc(1) : 0,
        .downstreams_vc2 = vc2_forwards ? adapter.get_downstream_edm_count_for_vc(2) : 0,
        .has_vc1 = needs_vc1,
        .vc2_forwards = vc2_forwards,
        .udm_mode = this->udm_mode,
        .inter_domain_relay = inter_domain_relay_.has_value(),
        .inter_domain_receive_relay =
            inter_domain_receive_relay_.has_value() || inter_domain_receive_relayed_.has_value(),
    };
}

RouterRuntimeArgValues FabricEriscDatamoverBuilder::get_runtime_arg_values() const {
    RouterRuntimeArgValues values{};
    for (size_t i = 0; i < builder_config::num_max_sender_channels; i++) {
        values.connection_semaphores[i] = static_cast<uint32_t>(this->sender_channels_connection_semaphore_id[i]);
        // each channel's own buffer-index word: the router zeroes it at launch for every serviced channel, and after a
        // reconnect for each worker channel (restart_worker_channels)
        values.producer_cursors[i] = static_cast<uint32_t>(this->sender_channels_buffer_index_semaphore_id[i]);
        // The teardown semaphores are kept for max_downstream_edms connections; past that, -1.
        values.teardown_sems[i] =
            i < builder_config::max_downstream_edms
                ? static_cast<uint32_t>(this->receiver_channels_downstream_teardown_semaphore_id[i].value_or(-1))
                : static_cast<uint32_t>(-1);
    }
    const auto& adapter = *this->receiver_channel_to_downstream_adapter;
    adapter.fill_downstream_block(0, values.vc0_args);
    const RouterShape shape = this->get_router_shape();
    if (shape.has_vc1) {
        adapter.fill_downstream_block(1, values.vc1_args);
    }
    if (shape.vc2_forwards) {
        adapter.fill_downstream_block(2, values.vc2_args);
    }
    adapter.fill_relay_block(values.relay);
    // An inter-domain router relaying (its link down) or splitting: its relay target (router_inter_domain_relay.hpp).
    // Its connection's teardown word is the UDM relay's buffer-index word, which a non-UDM router does not use.
    if (inter_domain_relay_) {
        TT_FATAL(!udm_mode, "inter-domain relay under UDM");
        values.inter_domain_relay = {
            .first_slot_addr = inter_domain_relay_->first_slot_addr,
            .noc_x = inter_domain_relay_->noc_x,
            .noc_y = inter_domain_relay_->noc_y,
            .registration = inter_domain_relay_->registration_addr,
            .location_info = inter_domain_relay_->location_info_addr,
            .teardown_word = static_cast<uint32_t>(config.tensix_relay_connection_buffer_index_id)};
    }
    // Scenario 4: on an aux router, where the owner's receive relay is; on an owner, the aux router it credits.
    if (inter_domain_receive_relay_) {
        TT_FATAL(!udm_mode, "inter-domain receive relay under UDM");
        values.inter_domain_receive_relay = {
            .noc_x = inter_domain_receive_relay_->noc_x,
            .noc_y = inter_domain_receive_relay_->noc_y,
            .first_slot_addr = inter_domain_receive_relay_->first_slot_addr};
    } else if (inter_domain_receive_relayed_) {
        TT_FATAL(!udm_mode, "inter-domain receive relay under UDM");
        values.inter_domain_receive_relay = {
            .noc_x = inter_domain_receive_relayed_->aux_noc_x,
            .noc_y = inter_domain_receive_relayed_->aux_noc_y,
            .first_slot_addr = 0};
    }
    return values;
}

RouterRoles FabricEriscDatamoverBuilder::get_router_roles(uint32_t risc_id) const {
    const auto& sender_serviced = this->is_sender_channel_serviced_.at(risc_id);
    const auto& receiver_serviced = this->is_receiver_channel_serviced_.at(risc_id);
    return RouterRoles{
        .sender = std::any_of(
            sender_serviced.begin(),
            sender_serviced.begin() + this->get_router_shape().max_sender_channels,
            std::identity{}),
        .receiver = std::ranges::any_of(receiver_serviced, std::identity{}),
    };
}

std::vector<uint32_t> FabricEriscDatamoverBuilder::get_runtime_args(uint32_t risc_id) const {
    const RouterShape shape = this->get_router_shape();
    const RouterRoles roles = this->get_router_roles(risc_id);
    const RouterRuntimeArgValues values = this->get_runtime_arg_values();
    // The kernel reads N entries of each downstream block, one per connected downstream: the mask must have as many.
    const auto check_downstream_block = [](const RouterDownstreamBlockValues& block, uint32_t n, uint32_t vc) {
        TT_FATAL(
            static_cast<uint32_t>(std::popcount(block.mask)) == n,
            "VC{} downstream mask {:#x} names {} downstreams, but the router reads {}",
            vc,
            block.mask,
            std::popcount(block.mask),
            n);
    };
    check_downstream_block(values.vc0_args, shape.downstreams_vc0, 0);
    if (shape.has_vc1) {
        check_downstream_block(values.vc1_args, shape.downstreams_vc1, 1);
    }
    if (shape.vc2_forwards) {
        check_downstream_block(values.vc2_args, shape.downstreams_vc2, 2);
    }
    return pack_router_runtime_args(values, shape, roles);
}

FabricEriscDatamoverBuilder FabricEriscDatamoverBuilder::build(
    const FabricContext& fabric_context,
    CoreType dispatch_core_type,
    tt::tt_metal::IDevice* device,
    tt::tt_metal::Program& /*program*/,
    const tt::tt_metal::CoreCoord& ethernet_core,
    const FabricNodeId& local_fabric_node_id,
    const FabricNodeId& peer_fabric_node_id,
    const FabricEriscDatamoverConfig& config,
    std::vector<bool>&& sender_channel_injection_flags,
    bool deadlock_avoidance,
    bool build_in_worker_connection_mode,
    eth_chan_directions direction,
    bool has_tensix_extension,
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_sender_channels_per_vc,
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_receiver_channels_per_vc,
    std::optional<ChannelTrimmingOverrides> channel_trimming_overrides,
    std::optional<Vc0TrimFastPathInfo> vc0_trim_fast_path_info,
    const RouterGraphInputs* graph_inputs,
    std::optional<uint32_t> host_rdma_channel) {
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_buffer_index_semaphore_id{};
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_flow_control_semaphore_id{};
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_connection_semaphore_id{};
    std::array<std::optional<size_t>, builder_config::max_downstream_edms>
        receiver_channels_downstream_flow_control_semaphore_id;
    std::array<std::optional<size_t>, builder_config::max_downstream_edms>
        receiver_channels_downstream_teardown_semaphore_id;

    log_debug(
        tt::LogFabric,
        "FABRIC NODE ID: M={},D={} eth=(x={},y={})\n"
        "\tnum_sender_channels={}, num_receiver_channels={}\n"
        "\tchannel_allocator={}\n",

        local_fabric_node_id.mesh_id,
        local_fabric_node_id.chip_id,
        ethernet_core.x,
        ethernet_core.y,
        config.num_used_sender_channels,
        config.num_used_receiver_channels,
        *config.channel_allocator);

    if (build_in_worker_connection_mode) {
        for (uint32_t i = 0; i < builder_config::num_max_receiver_channels; i++) {
            receiver_channels_downstream_flow_control_semaphore_id[i] = 0;
            receiver_channels_downstream_teardown_semaphore_id[i] = 0;
        }
        // Sender channel 0 uses addresses instead of ids in persistent mode
        sender_channels_buffer_index_semaphore_id[0] = config.sender_channels_buffer_index_semaphore_address[0];
        sender_channels_flow_control_semaphore_id[0] = config.sender_channels_local_flow_control_semaphore_address[0];
        sender_channels_connection_semaphore_id[0] = config.sender_channels_connection_semaphore_address[0];
        for (uint32_t i = 1; i < builder_config::num_max_sender_channels; i++) {
            sender_channels_flow_control_semaphore_id[i] = 0;
            sender_channels_connection_semaphore_id[i] = 0;
            sender_channels_buffer_index_semaphore_id[i] = 0;
        }
        // VC2 supports a worker connection, so if it's present we'll add the relevant book-keeping
        const auto& sender_counts = actual_sender_channels_per_vc.value_or(config.num_used_sender_channels_per_vc);
        const auto vc2_flat = sender_counts[0] + sender_counts[1];
        if (sender_counts[2] > 0) {
            sender_channels_buffer_index_semaphore_id[vc2_flat] =
                config.sender_channels_buffer_index_semaphore_address[vc2_flat];
            sender_channels_flow_control_semaphore_id[vc2_flat] =
                config.sender_channels_local_flow_control_semaphore_address[vc2_flat];
            sender_channels_connection_semaphore_id[vc2_flat] =
                config.sender_channels_connection_semaphore_address[vc2_flat];
        }
    } else {
        const bool is_2D_routing = fabric_context.is_2D_routing_enabled();

        uint32_t num_downstream_edms = builder_config::get_downstream_edm_count(
            is_2D_routing, fabric_context.get_builder_context().get_intermesh_vc_config().vc2_forwards);

        for (uint32_t i = 0; i < num_downstream_edms; i++) {
            receiver_channels_downstream_flow_control_semaphore_id[i] = 0;
            receiver_channels_downstream_teardown_semaphore_id[i] =
                config.receiver_channels_downstream_teardown_semaphore_address[i];
        }

        // Initialize ALL max sender channels (up to 9 for Z routers) with their addresses
        // This ensures that if is_sender_channel_serviced[i] is true for any channel,
        // the address is valid (not 0)
        for (uint32_t i = 0; i < builder_config::num_max_sender_channels; i++) {
            sender_channels_buffer_index_semaphore_id[i] = config.sender_channels_buffer_index_semaphore_address[i];
            sender_channels_flow_control_semaphore_id[i] =
                config.sender_channels_local_flow_control_semaphore_address[i];
            sender_channels_connection_semaphore_id[i] = config.sender_channels_connection_semaphore_address[i];
        }
    }
    return FabricEriscDatamoverBuilder(
        fabric_context,
        dispatch_core_type,
        ethernet_core,
        device->ethernet_core_from_logical_core(ethernet_core).x,
        device->ethernet_core_from_logical_core(ethernet_core).y,
        local_fabric_node_id,
        peer_fabric_node_id,

        receiver_channels_downstream_flow_control_semaphore_id,
        receiver_channels_downstream_teardown_semaphore_id,
        sender_channels_flow_control_semaphore_id,
        sender_channels_connection_semaphore_id,
        sender_channels_buffer_index_semaphore_id,

        config,
        direction,
        std::move(sender_channel_injection_flags),
        deadlock_avoidance,
        build_in_worker_connection_mode,
        has_tensix_extension,
        actual_sender_channels_per_vc,
        actual_receiver_channels_per_vc,
        channel_trimming_overrides,
        vc0_trim_fast_path_info,
        graph_inputs,
        host_rdma_channel);
}

SenderWorkerAdapterSpec FabricEriscDatamoverBuilder::build_connection_to_fabric_channel(
    uint32_t vc, uint32_t absolute_channel_id, uint32_t vc_relative_channel_id) const {
    TT_FATAL(
        vc < builder_config::MAX_NUM_VCS,
        "VC index {} exceeds maximum supported VCs ({}). Got vc: {}",
        vc,
        builder_config::MAX_NUM_VCS,
        vc);

    // Both absolute and VC-relative channel IDs are passed from upstream caller
    // - absolute_channel_id: used for flat arrays (sender_channel_connection_liveness_check_disable_array)
    // - vc_relative_channel_id: used for VC-aware allocator calls
    // Both are already validated by ComputeMeshRouterBuilder::establish_connections_to_router

    auto* channel_allocator = config.channel_allocator.get();
    auto* const static_channel_allocator =
        dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(channel_allocator);
    TT_FATAL(static_channel_allocator != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator.");

    // Use VC-aware allocator getters with VC-relative channel ID
    size_t sender_channels_num_buffer =
        static_channel_allocator->get_sender_channel_number_of_slots(vc, vc_relative_channel_id);

    TT_FATAL(sender_channels_num_buffer != 0, "sender_channels_num_buffer should not be 0!");

    // Use absolute index for flat arrays in FabricEriscDatamoverBuilder
    this->sender_channel_connection_liveness_check_disable_array[absolute_channel_id] = true;
    return SenderWorkerAdapterSpec{
        this->noc_x_,
        this->noc_y_,
        static_channel_allocator->get_sender_channel_base_address(vc, vc_relative_channel_id),  // Use VC-relative ID
        sender_channels_num_buffer,
        this->sender_channels_flow_control_semaphore_id[absolute_channel_id],
        this->sender_channels_connection_semaphore_id[absolute_channel_id],
        this->config.sender_channels_worker_conn_info_base_address[absolute_channel_id],
        this->config.channel_buffer_size_bytes,
        this->sender_channels_buffer_index_semaphore_id[absolute_channel_id],
        eth_chan_directions::EAST,
        layout_.senders[vc].at(vc_relative_channel_id).credit_register};
}

// Base class override for backward compatibility (treats channel_id as both absolute and VC0-relative)
SenderWorkerAdapterSpec FabricEriscDatamoverBuilder::build_connection_to_fabric_channel(uint32_t channel_id) const {
    // For VC0, absolute == VC-relative
    return build_connection_to_fabric_channel(0, channel_id, channel_id);  // Default to VC0
}

void FabricEriscDatamoverBuilder::setup_inter_domain_relay(
    FabricEriscDatamoverBuilder& target, uint32_t absolute_channel_id, uint32_t vc_relative_channel_id) {
    TT_FATAL(
        inter_domain_, "fabric router {} chan {} relays but is not inter-domain", local_fabric_node_id, my_eth_channel);
    TT_FATAL(
        !inter_domain_relay_.has_value(),
        "inter-domain router {} chan {} relays into two routers",
        local_fabric_node_id,
        my_eth_channel);
    // marks the target channel as having a static producer (it waits for this router to connect)
    const auto spec = target.build_connection_to_fabric_channel(0, absolute_channel_id, vc_relative_channel_id);
    // a relayed packet goes whole, at this domain's size: only a router's own link splits for a peer with smaller ones
    TT_FATAL(
        spec.buffer_size_bytes == config.channel_buffer_size_bytes,
        "inter-domain router {} chan {} relays {} B packets into {} B slots",
        local_fabric_node_id,
        my_eth_channel,
        config.channel_buffer_size_bytes,
        spec.buffer_size_bytes);
    inter_domain_relay_ = InterDomainRelay{
        .noc_x = static_cast<uint32_t>(target.get_noc_x()),
        .noc_y = static_cast<uint32_t>(target.get_noc_y()),
        .first_slot_addr = static_cast<uint32_t>(spec.edm_buffer_base_addr),
        .num_slots = static_cast<uint32_t>(spec.num_buffers_per_channel),
        .registration_addr = static_cast<uint32_t>(spec.edm_connection_handshake_addr),
        .location_info_addr = static_cast<uint32_t>(spec.edm_worker_location_info_addr),
        .free_slots_register = spec.free_slots_register.value()};
}

void FabricEriscDatamoverBuilder::setup_inter_domain_receive_relay(FabricEriscDatamoverBuilder& owner) {
    TT_FATAL(
        inter_domain_ && owner.inter_domain_,
        "fabric router {} chan {}: a receive relay runs between inter-domain routers",
        local_fabric_node_id,
        my_eth_channel);
    TT_FATAL(
        !inter_domain_receive_relay_.has_value() && !owner.inter_domain_receive_relayed_.has_value(),
        "inter-domain router {} chan {}: one receive relay per aux router and per owner",
        local_fabric_node_id,
        my_eth_channel);
    // the owner's VC0 receiver channel
    TT_FATAL(
        !owner.layout_.receivers[0].empty(),
        "inter-domain router {} chan {}: the owner has no VC0 receiver channel for a receive relay",
        local_fabric_node_id,
        my_eth_channel);
    const auto& queue = owner.layout_.receivers[0].front();
    inter_domain_receive_relay_ = InterDomainReceiveRelay{
        .noc_x = static_cast<uint32_t>(owner.get_noc_x()),
        .noc_y = static_cast<uint32_t>(owner.get_noc_y()),
        .first_slot_addr = queue.base_address,
        .num_slots = queue.num_slots,
        .packets_received_register = queue.credit_register};
    TT_FATAL(
        inter_domain_receive_relay_->num_slots > 0,
        "inter-domain router {} chan {}: the owner's VC0 receiver channel has no slots for a receive relay",
        local_fabric_node_id,
        my_eth_channel);
    owner.inter_domain_receive_relayed_ = InterDomainReceiveRelayed{
        .aux_noc_x = static_cast<uint32_t>(get_noc_x()), .aux_noc_y = static_cast<uint32_t>(get_noc_y())};
}

void FabricEriscDatamoverBuilder::setup_downstream_vc_connection(
    FabricDatamoverBuilderBase* downstream_builder,
    uint32_t upstream_vc_idx,
    uint32_t downstream_vc_idx,
    uint32_t absolute_channel_id,
    uint32_t vc_relative_channel_id) {
    TT_FATAL(
        upstream_vc_idx < builder_config::MAX_NUM_VCS,
        "Upstream VC index {} exceeds maximum supported VCs ({})",
        upstream_vc_idx,
        builder_config::MAX_NUM_VCS);
    TT_FATAL(
        downstream_vc_idx < builder_config::MAX_NUM_VCS,
        "Downstream VC index {} exceeds maximum supported VCs ({})",
        downstream_vc_idx,
        builder_config::MAX_NUM_VCS);

    const bool is_2D_routing = fabric_context_.is_2D_routing_enabled();

    // VC1 is only supported for 2D routing
    if (upstream_vc_idx == 1 || downstream_vc_idx == 1) {
        TT_FATAL(is_2D_routing, "VC1 is only supported for 2D routing");
    }

    // Validate upstream VC1 usage
    if (upstream_vc_idx == 1) {
        TT_FATAL(
            config.num_used_receiver_channels_per_vc[1] > 0,
            "VC1 receiver channels not configured on upstream router.");
    }

    const auto ds_noc_x = downstream_builder->get_noc_x();
    const auto ds_noc_y = downstream_builder->get_noc_y();
    eth_chan_directions ds_dir = downstream_builder->get_direction();

    // Build connection using absolute and VC-relative indices (both computed and validated by caller)
    // For ERISC builders, use the VC-aware overload; for others, use base class interface (defaults to VC0)
    SenderWorkerAdapterSpec adapter_spec;
    if (auto* downstream_erisc_builder = dynamic_cast<FabricEriscDatamoverBuilder*>(downstream_builder)) {
        adapter_spec = downstream_erisc_builder->build_connection_to_fabric_channel(
            downstream_vc_idx, absolute_channel_id, vc_relative_channel_id);
    } else {
        // For non-ERISC builders (e.g., TENSIX), use base class interface (treats as VC0-relative)
        adapter_spec = downstream_builder->build_connection_to_fabric_channel(vc_relative_channel_id);
    }

    if (auto* downstream_tensix_builder = dynamic_cast<FabricTensixDatamoverBuilder*>(downstream_builder)) {
        this->num_downstream_tensix_connections++;
        downstream_tensix_builder->append_upstream_routers_noc_xy(this->noc_x_, this->noc_y_);
    }

    auto* channel_allocator = config.channel_allocator.get();
    auto* const static_channel_allocator =
        dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(channel_allocator);
    TT_FATAL(static_channel_allocator != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator.");
    auto* adapter_ptr = this->receiver_channel_to_downstream_adapter.get();
    TT_FATAL(adapter_ptr != nullptr, "Adapter is not set. Failed to build TT-Fabric router. Internal error.");
    adapter_ptr->add_downstream_connection(
        adapter_spec,
        upstream_vc_idx,
        absolute_channel_id,
        vc_relative_channel_id,
        ds_dir,
        tt::tt_metal::CoreCoord(ds_noc_x, ds_noc_y),
        is_2D_routing);
}

size_t FabricEriscDatamoverBuilder::get_configured_risc_count() const { return this->config.risc_configs.size(); }

tt::tt_metal::KernelBuildOptLevel FabricEriscDatamoverBuilder::get_kernel_opt_level() const {
    // User override via TT_METAL_FABRIC_OPT_LEVEL takes priority
    auto opt_level_override = fabric_context_.get_rtoptions().get_fabric_kernel_opt_level();
    if (opt_level_override.has_value()) {
        return opt_level_override.value();
    }
    // Os (optimize for size) where the router would not fit in code space at O3, with VC1 and VC2 both active; O3
    // (optimize for performance) otherwise.
    // An inter-domain router that scatters (a second VC2 forward path, its scatter bank) is Os too.
    const bool vc1_active = this->config.num_used_receiver_channels_per_vc[1] > 0;
    const bool vc2_active = this->config.num_used_receiver_channels_per_vc[2] > 0;
    return (vc1_active && vc2_active) || inter_domain_scatter_ ? tt::tt_metal::KernelBuildOptLevel::Os
                                                               : tt::tt_metal::KernelBuildOptLevel::O3;
}

void FabricEriscDatamoverBuilder::teardown_from_host(
    tt::tt_metal::IDevice* d, tt::tt_fabric::TerminationSignal termination_signal) const {
    std::vector<uint32_t> val(1, termination_signal);
    tt::tt_metal::detail::WriteToDeviceL1(
        d,
        d->logical_core_from_ethernet_core(tt::tt_metal::CoreCoord(this->noc_x_, this->noc_y_)),
        config.termination_signal_address,
        val,
        CoreType::ETH);
}

void FabricEriscDatamoverBuilder::set_firmware_context_switch_interval(size_t interval) {
    this->firmware_context_switch_interval = interval;
}

void FabricEriscDatamoverBuilder::set_wait_for_host_signal(bool wait_for_host_signal) {
    this->wait_for_host_signal = wait_for_host_signal;
}

void FabricEriscDatamoverBuilder::set_firmware_context_switch_type(FabricEriscDatamoverContextSwitchType type) {
    this->firmware_context_switch_type = type;
}

void FabricEriscDatamoverBuilder::set_eth_fec_decoder_bypass(bool bypass, uint32_t txq_resend_timeout_cycles) {
    this->eth_fec_decoder_bypass = bypass;
    this->eth_txq_resend_timeout = txq_resend_timeout_cycles;
}

void FabricEriscDatamoverBuilder::set_eth_txq_seq_update_timeout(uint32_t cycles) {
    this->eth_txq_seq_update_timeout = cycles;
}

bool FabricEriscDatamoverBuilder::is_mux_mode() const {
    return this->has_tensix_extension &&
           this->fabric_context_.get_fabric_tensix_config() == tt::tt_fabric::FabricTensixConfig::MUX;
}

bool FabricEriscDatamoverBuilder::is_sender_channel_carried_by_mux(size_t channel) const {
    return this->is_mux_mode() && channel != get_worker_connected_sender_channel();
}

void FabricEriscDatamoverBuilder::apply_channel_trimming_overrides(const ChannelTrimmingOverrides& overrides) {
    this->channel_trimming_overrides_ = overrides;

    // Disable sender channels that were not used (bit clear in bitfield)
    for (auto& risc_channels : this->is_sender_channel_serviced_) {
        for (size_t ch = 0; ch < risc_channels.size(); ch++) {
            if (!overrides.is_sender_channel_used(ch)) {
                risc_channels[ch] = false;
            }
        }
    }

    // Disable receiver channels that did not forward data (bit clear in bitfield)
    for (auto& risc_channels : this->is_receiver_channel_serviced_) {
        for (size_t ch = 0; ch < risc_channels.size(); ch++) {
            if (!overrides.is_receiver_channel_data_forwarded(ch)) {
                risc_channels[ch] = false;
            }
        }
    }

    log_debug(
        tt::LogFabric,
        "Applied channel trimming overrides: sender_used=0x{:04X} rx_fwd=0x{:04X}",
        overrides.sender_channel_used_bitfield_by_vc,
        overrides.receiver_channel_data_forwarded_bitfield_by_vc);
}
}  // namespace tt::tt_fabric
