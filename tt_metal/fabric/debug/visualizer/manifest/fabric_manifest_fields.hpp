// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <reflect>
#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_handshake_types.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

// The router facts the manifest reads straight from what the router kernel is fed, one entry each, in one table per
// place a field sits.
namespace tt::tt_fabric::manifest {

// The index a per-channel or per-edge argument's name takes in its {}.
enum class ArgIndex : uint8_t {
    NONE,
    // Over this router's own counts, as most per-channel tables are indexed.
    COMPACT,
    // The channel's VC, for an argument the builder emits once per VC.
    VC,
    // Over the fabric's maximum counts, as the free-slots stream table is indexed (StreamAssignment).
    FABRIC_POSITION,
    // The edge's VC in the first {}, and its edge number in the second.
    VC_AND_EDGE,
};

// One part of the router that indexed arguments are fed for, a VC, channel or edge, as the numbers that fill an
// argument's {}: its ArgIndex picks which (format_arg_name). describe_router makes one per part
// (RouterFieldIndices) and reads the part's arguments at it; the builder's feeds at any other are padding. Zero where
// the part has no such number, and for router and ERISC fields.
struct FieldIndex {
    // A channel's index over this router's own channel counts, as most per-channel tables are indexed.
    uint32_t compact = 0;
    // A sender channel's index over the fabric's maximum counts, as the free-slots stream table is indexed.
    uint32_t fabric_position = 0;
    uint32_t vc = 0;
    // A channel's index within its VC.
    uint32_t channel = 0;
    // An edge's number, from 1.
    uint32_t edge = 0;
};

// The VCs the builder feeds the bubble flow control injection threshold for (VC0 and VC1): VC2 is neighbour exchange,
// which has no bubble flow control.
inline constexpr std::uint32_t k_bubble_flow_control_vcs = 2;

// How the builder decides whether to feed a compile-time argument:
// - AlwaysEmitted: always fed; missing is a bug (read_erisc_arg).
// - EmittedWhen: fed iff the named router-wide compile-time argument is nonzero (read_gated_erisc_arg); missing gate
//   is a bug, and feeding when the gate is off or omitting when it is on is a bug.
// - OptionalArg: fed only in configs where the kernel reads it with has_named_ct_arg / NAMED_CT_ARG_OR
//   (read_optional_erisc_arg); absent leaves the member null.
struct AlwaysEmitted {};
struct EmittedWhen {
    std::string_view gate;
};
struct OptionalArg {};
using ArgEmission = std::variant<AlwaysEmitted, EmittedWhen, OptionalArg>;

// A compile-time argument, e.g. "EDM_STATUS_PTR_ADDR", or "SENDER_CH_{}_IS_INJECTION" for each channel.
struct CompileTimeArg {
    template <std::size_t N>
    constexpr CompileTimeArg(
        const char (&name)[N],
        ArgIndex index = ArgIndex::NONE,
        ArgEmission emission = AlwaysEmitted{},
        std::uint32_t fed_vcs = static_cast<std::uint32_t>(builder_config::MAX_NUM_VCS)) :
        name(name, N - 1), index(index), emission(emission), fed_vcs(fed_vcs) {}
    std::string_view name;
    ArgIndex index;
    ArgEmission emission;
    // For an ArgIndex::VC argument, how many VCs the builder feeds it for, from VC0 up. Parts on a later VC are never
    // fed it, so their member stays null instead of failing the gate.
    std::uint32_t fed_vcs;
};

// Which ERISC role receives a runtime argument (walk_router_runtime_args in fabric_router_runtime_args.h).
enum class RuntimeArgRole : uint8_t {
    SENDER,
    RECEIVER,
};

// A runtime argument, by the label parse_runtime_args gives its value, e.g. "SENDER_CH_{}_CONNECTION_SEMAPHORE_ID"
// for each channel, or "VC{}_DOWNSTREAM_EDGE_{}_BUFFER_BASE" for each edge (fabric_manifest_runtime_args.hpp).
// Explicit, so a bare name as a field's source is a CompileTimeArg.
struct RuntimeArg {
    template <std::size_t N>
    constexpr explicit RuntimeArg(const char (&name)[N], ArgIndex index, RuntimeArgRole role) :
        name(name, N - 1), index(index), role(role) {}
    std::string_view name;
    ArgIndex index;
    RuntimeArgRole role;
};

// What the kernel is fed that holds a field: the address, the stream id or the value.
using Source = std::variant<CompileTimeArg, RuntimeArg>;

// `arg`'s name (a CompileTimeArg's name or a RuntimeArg's label) for the part at `index`: each {} filled with the
// number its ArgIndex names. For example SENDER_CH_{}_IS_INJECTION (COMPACT) at compact 3 is SENDER_CH_3_IS_INJECTION.
template <typename Arg>
std::string format_arg_name(const Arg& arg, const FieldIndex& index) {
    const auto fill = [&](auto... numbers) { return fmt::format(fmt::runtime(arg.name), numbers...); };
    switch (arg.index) {
        case ArgIndex::NONE: return std::string(arg.name);
        case ArgIndex::COMPACT: return fill(index.compact);
        case ArgIndex::VC: return fill(index.vc);
        case ArgIndex::FABRIC_POSITION: return fill(index.fabric_position);
        case ArgIndex::VC_AND_EDGE: return fill(index.vc, index.edge);
    }
    TT_THROW("Fabric manifest: argument {} has an unknown index {}", arg.name, static_cast<int>(arg.index));
}

// A member every entry sets: it has no default, so an entry that leaves it out does not compile.
template <typename T>
struct Required {
    template <typename U>
        requires(!std::same_as<std::remove_cvref_t<U>, Required>)
    constexpr Required(U&& value) : value(std::forward<U>(value)) {}
    T value;
};

// ============ Source tables ============
//
// A typed fields struct (DownstreamEdgeFields, ...) holds what each ERISC is fed for one router, channel or edge, one
// member per input. Its source table, SourceTable<Fields>::sources, has one MemberSource per member, in declaration
// order, saying which input fills it; sources_match_members checks the two agree when the table is compiled. The member
// is the JSON key, and its type says what the input holds:
//
//   std::optional<L1At<T>>         an L1 address, of Ts; null at address 0, a buffer the builder didn't allocate
//   std::optional<StreamReg<T>>    a stream id, whose register holds a T; null at k_unused_stream_id
//   uint32_t                       a number
//   bool                           a flag, 0 or 1
//   an enum                        a configuration enum's value, which must name an enumerator
//   std::optional<any of the last three>   the same, for an input fed only in some configs
//                                          (EmittedWhen / OptionalArg / partial fed_vcs): null when it isn't fed

// Where one member of a typed fields struct comes from, and what it is.
struct MemberSource {
    // The member's name, and so its JSON key.
    Required<std::string_view> member;
    Source source;
    Required<FieldCategory> category;
    // A StreamReg member's role: the stream assignment checks its stream id, and the role gives its read mask.
    std::optional<StreamRegisterRole> role;
    // An L1At member's number of elements.
    uint32_t num_elements = 1;
    // For an L1At member, the member of the same struct whose value, on the same ERISC, says whether the kernel writes
    // the region: it's active when that value is nonzero. Null: the kernel writes it whenever it's allocated.
    std::optional<std::string_view> active_when;
};

// What one set of a source table's fields belongs to. It decides how the table's arguments are indexed: the router's
// take no index, a VC's take ArgIndex::VC, a channel's take ArgIndex::COMPACT (and ArgIndex::FABRIC_POSITION for
// senders), and an edge's take ArgIndex::VC_AND_EDGE. Its lower_enum_name is the fields' key in the manifest's
// field_categories.
enum class FieldsOwner : uint8_t { ROUTER, VC, SENDER_CHANNEL, RECEIVER_CHANNEL, DOWNSTREAM_EDGE };

// A typed fields struct's source table:
//   - `static constexpr FieldsOwner owner`: what the fields belong to.
//   - `static constexpr std::array<MemberSource, N> sources`: one per member.
// A table is also listed in SourcedFieldsTypes, below the tables, which every walk over all tables reads.
template <typename Fields>
struct SourceTable;

// A source table's rows (SourceTable<Fields>::sources), for code that takes any table's.
using SourceTableRows = std::span<const MemberSource>;

// What a typed fields member holds, with a gated member's optional taken off. UNSUPPORTED for a type the generic fill
// doesn't fill: sources_match_members rejects it.
enum class MemberKind : uint8_t { L1, STREAM_REG, NUMBER, FLAG, ENUM, UNSUPPORTED };

template <typename Member>
consteval MemberKind member_kind() {
    if constexpr (ttsl::is_specialization_v<Member, std::optional>) {
        using Value = typename Member::value_type;
        if constexpr (is_l1_at_v<Value>) {
            return MemberKind::L1;
        } else if constexpr (is_stream_reg_v<Value>) {
            return MemberKind::STREAM_REG;
        } else if constexpr (ttsl::is_specialization_v<Value, std::optional>) {
            return MemberKind::UNSUPPORTED;
        } else {
            return member_kind<Value>();
        }
    } else if constexpr (std::is_same_v<Member, bool>) {
        return MemberKind::FLAG;
    } else if constexpr (std::is_same_v<Member, uint32_t>) {
        return MemberKind::NUMBER;
    } else if constexpr (std::is_enum_v<Member>) {
        return MemberKind::ENUM;
    } else {
        return MemberKind::UNSUPPORTED;
    }
}

// The type of Fields' member at Index.
template <typename Fields, std::size_t Index>
using fields_member_t = std::remove_cvref_t<decltype(reflect::get<Index>(std::declval<Fields&>()))>;

// Whether the builder feeds `source` only in some configs or on some ERISCs (value-gated, presence-gated, only on a
// prefix of VCs, or a role-gated runtime arg).
constexpr bool is_gated(const Source& source) {
    if (std::holds_alternative<RuntimeArg>(source)) {
        return true;
    }
    const auto* arg = std::get_if<CompileTimeArg>(&source);
    return arg != nullptr &&
           (!std::holds_alternative<AlwaysEmitted>(arg->emission) ||
            (arg->index == ArgIndex::VC && arg->fed_vcs < static_cast<std::uint32_t>(builder_config::MAX_NUM_VCS)));
}

// Whether every enumerator of a stream register's value type fits under its role's read mask: otherwise the router
// could never read some value.
template <typename T>
constexpr bool stream_values_fit_mask(const StreamRegisterRole& role) {
    static_assert(sizeof(T) <= sizeof(uint32_t), "A stream register holds one word, so its value fits in a uint32_t");
    if constexpr (std::is_enum_v<T>) {
        const uint32_t read_mask = get_stream_register_read_mask(role);
        for (const T value : enchantum::values<T>) {
            if ((static_cast<uint32_t>(value) & ~read_mask) != 0) {
                return false;
            }
        }
    }
    return true;
}

// Validates that `candidate_source` is a valid source for a member of type `Member`.
template <typename Member>
constexpr bool source_fits_member(
    const MemberSource& candidate_source, SourceTableRows source_table, std::span<const MemberKind> kinds) {
    // Get the type of the member. If its unsupported, its not valid.
    constexpr MemberKind kind = member_kind<Member>();
    if constexpr (kind == MemberKind::UNSUPPORTED) {
        return false;
    } else {
        constexpr bool is_region = kind == MemberKind::L1 || kind == MemberKind::STREAM_REG;
        // A region member is optional for an unallocated buffer; any other is optional only when it has a gate.
        if (!is_region && ttsl::is_specialization_v<Member, std::optional> != is_gated(candidate_source.source)) {
            return false;
        }

        // A value gate is one compile-time argument for the whole router, so it names no channel or edge.
        if (const auto* arg = std::get_if<CompileTimeArg>(&candidate_source.source); arg != nullptr) {
            if (const auto* gated = std::get_if<EmittedWhen>(&arg->emission);
                gated != nullptr && (gated->gate.empty() || gated->gate.find("{}") != std::string_view::npos)) {
                return false;
            }
        }

        // Role is only used for stream registers.
        if (candidate_source.role.has_value() != (kind == MemberKind::STREAM_REG)) {
            return false;
        }

        // The read mask of a stream register represents the bits of the register that are used to store the value. If
        // any of the values that type T could take, where T is the type that the register holds, don't fit within the
        // read mask, then the router could never read some value properly.
        if constexpr (kind == MemberKind::STREAM_REG) {
            if (!stream_values_fit_mask<typename Member::value_type::value_type>(*candidate_source.role)) {
                return false;
            }
        }

        // Num elements must be greater than 0. For L1 regions, num_elements can be any positive integer. Else,
        // num_elements must be 1.
        if (!(candidate_source.num_elements > 0 && (kind == MemberKind::L1 || candidate_source.num_elements == 1))) {
            return false;
        }

        if (candidate_source.active_when.has_value()) {
            // active_when only used for l1 regions
            if (kind != MemberKind::L1) {
                return false;
            }

            // Find the gate in the source table. If it's not found, it's not valid.
            const auto gate = std::ranges::find_if(source_table, [&](const MemberSource& other) {
                return other.member.value == *candidate_source.active_when;
            });
            if (gate == source_table.end()) {
                return false;
            }

            // The gate must be a number or flag.
            const MemberKind gate_kind = kinds[std::distance(source_table.begin(), gate)];
            if (gate_kind != MemberKind::NUMBER && gate_kind != MemberKind::FLAG) {
                return false;
            }
        }
        return true;
    }
}

// Whether Fields' source table has one entry per member, in declaration order and named as the member, each able to
// fill its member's type.
template <typename Fields>
consteval bool sources_match_members() {
    // Validate that the # of members in the`Fields` struct = the # of entries in the source table
    constexpr std::size_t num_members = reflect::size<Fields>();
    if (SourceTable<Fields>::sources.size() != num_members) {
        return false;
    }

    return []<std::size_t... Index>(std::index_sequence<Index...>) {
        // Get the MemberKind of every member in `Fields`
        constexpr std::array<MemberKind, num_members> kinds{member_kind<fields_member_t<Fields, Index>>()...};
        const auto& sources = SourceTable<Fields>::sources;
        // True when:
        // 1. The source table's entry at `Index` has the same name as the struct member at `Index`
        // 2. The source table's entry at `Index` is a valid input source for the struct member at `Index`
        return (
            (sources[Index].member.value == reflect::member_name<Index, Fields>() &&
             source_fits_member<fields_member_t<Fields, Index>>(sources[Index], sources, kinds)) &&
            ...);
    }(std::make_index_sequence<num_members>{});
}

template <>
struct SourceTable<RouterFields> {
    static constexpr FieldsOwner owner = FieldsOwner::ROUTER;
    static constexpr auto sources = [] {
        using enum FieldCategory;
        return std::to_array<MemberSource>({
            // Lifecycle
            {
                .member = "edm_status",
                .source = "EDM_STATUS_PTR_ADDR",
                .category = LIFECYCLE,
            },
            {
                .member = "termination_signal",
                .source = "TERMINATION_SIGNAL_ADDR",
                .category = LIFECYCLE,
            },
            {
                .member = "local_sync",
                .source = "EDM_LOCAL_SYNC_PTR_ADDR",
                .category = LIFECYCLE,
            },
            {
                .member = "local_tensix_sync",
                .source = "EDM_LOCAL_TENSIX_SYNC_PTR_ADDR",
                .category = LIFECYCLE,
            },
            {
                .member = "handshake",
                .source = "HANDSHAKE_ADDR",
                .category = LIFECYCLE,
            },
            {
                .member = "handshake_sender",
                .source = "IS_HANDSHAKE_SENDER",
                .category = LIFECYCLE,
            },
            {
                .member = "erisc_sync",
                .source = "MULTI_RISC_TEARDOWN_SYNC_STREAM_ID",
                .category = LIFECYCLE,
                .role = ScratchRole::MULTI_RISC_TEARDOWN_SYNC,
            },
            {
                .member = "retrain_sync",
                .source = "ETH_RETRAIN_LINK_SYNC_STREAM_ID",
                .category = LIFECYCLE,
                .role = ScratchRole::ETH_RETRAIN_LINK_SYNC,
            },

            // Flow control
            {
                .member = "notify_worker_src",
                .source = "NOTIFY_WORKER_OF_READ_COUNTER_UPDATE_SRC_ADDR",
                .category = FLOW_CONTROL,
            },

            // Kernel parameters. Under DEBUG_PRINT_ENABLED the kernel ignores the context switch interval and the
            // handshake context switch timeout, and uses its own.
            {
                .member = "my_direction",
                .source = "MY_DIRECTION",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "has_tensix_extension",
                .source = "FABRIC_TENSIX_EXTENSION_MUX_MODE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "wait_for_host_signal",
                .source = "WAIT_FOR_HOST_SIGNAL",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "idle_context_switching",
                .source = "IDLE_CONTEXT_SWITCHING",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "context_switch_interval",
                .source = "SWITCH_INTERVAL",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "handshake_context_switch_timeout",
                .source = "DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "txq_spin_wait_completion_ack",
                .source = "ETH_TXQ_SPIN_WAIT_RECEIVER_SEND_COMPLETION_ACK",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "txq_accept_ahead",
                .source = "DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "txq_seq_update_timeout",
                .source = "ETH_TXQ_SEQ_UPDATE_TIMEOUT",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "risc_cpu_data_cache",
                .source = "ENABLE_RISC_CPU_DATA_CACHE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "vc0_bubble_flow_control",
                .source = "ENABLE_DEADLOCK_AVOIDANCE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "speedy_vc0",
                .source = "ENABLE_SPEEDY_VC0",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "forward_noc_vc",
                .source = "EDM_NOC_VC_FORWARD",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "local_write_noc_vc",
                .source = "EDM_NOC_VC_LOCAL_WRITE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "all_paths_use_same_noc",
                .source = "FORCE_ALL_PATHS_TO_USE_SAME_NOC",
                .category = KERNEL_PARAMS,
            },

            // Diagnostics
            {
                .member = "perf_telemetry",
                .source = "PERF_TELEMETRY_BUFFER_ADDR",
                .category = DIAGNOSTICS,
                .num_elements = static_cast<uint32_t>(FabricEriscDatamoverConfig::perf_telemetry_buffer_size),
                .active_when = "perf_telemetry_mode",
            },
            {
                .member = "code_profiling",
                .source = "CODE_PROFILING_BUFFER_ADDR",
                .category = DIAGNOSTICS,
                .num_elements = get_max_code_profiling_timer_types(),
                .active_when = "code_profiling_timers",
            },
            {
                .member = "channel_trimming_capture_enabled",
                .source = "ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE",
                .category = DIAGNOSTICS,
            },
            {
                .member = "channel_trimming_capture",
                .source =
                    CompileTimeArg{
                        "RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS",
                        ArgIndex::NONE,
                        EmittedWhen{"ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE"}},
                .category = DIAGNOSTICS,
                .active_when = "channel_trimming_capture_enabled",
            },
            {
                .member = "channel_progress_log_enabled",
                .source = "ENABLE_CHANNEL_PROGRESS_LOG",
                .category = DIAGNOSTICS,
            },
            {
                .member = "channel_progress_log",
                .source =
                    CompileTimeArg{
                        "CHANNEL_PROGRESS_LOG_L1_ADDRESS", ArgIndex::NONE, EmittedWhen{"ENABLE_CHANNEL_PROGRESS_LOG"}},
                .category = DIAGNOSTICS,
                .active_when = "channel_progress_log_enabled",
            },

            // What differs between a router's ERISCs by design: each one's role, its handshake, and its context
            // switching.
            {
                .member = "local_handshake_master",
                .source = "IS_LOCAL_HANDSHAKE_MASTER",
                .category = LIFECYCLE,
            },
            {
                .member = "handshake_enabled",
                .source = "ENABLE_ETHERNET_HANDSHAKE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "context_switch_enabled",
                .source = "ENABLE_CONTEXT_SWITCH",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "teardown_check_iterations",
                .source = "ITERATIONS_BETWEEN_CTX_SWITCH_AND_TEARDOWN_CHECKS",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "telemetry_stats_mask",
                .source = "FABRIC_TELEMETRY_STATS_MASK",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "telemetry_enabled",
                .source = "ENABLE_FABRIC_TELEMETRY",
                .category = DIAGNOSTICS,
            },
            {
                .member = "perf_telemetry_mode",
                .source = "PERF_TELEMETRY_MODE",
                .category = DIAGNOSTICS,
            },
            {
                .member = "code_profiling_timers",
                .source = "CODE_PROFILING_ENABLED_TIMERS",
                .category = DIAGNOSTICS,
            },
            {
                .member = "sender_txq",
                .source = "SENDER_TXQ_ID",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "receiver_txq",
                .source = "RECEIVER_TXQ_ID",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "intermesh_router",
                .source = "IS_INTERMESH_ROUTER",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "intermesh_edge",
                .source = "IS_INTERMESH_ROUTER_ON_EDGE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "intramesh_edge",
                .source = "IS_INTRAMESH_ROUTER_ON_EDGE",
                .category = KERNEL_PARAMS,
            },
            {
                .member = "mesh_x_size",
                .source = CompileTimeArg{"MESH_X_SIZE", ArgIndex::NONE, EmittedWhen{"IS_2D_FABRIC"}},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "mesh_y_size",
                .source = CompileTimeArg{"MESH_Y_SIZE", ArgIndex::NONE, EmittedWhen{"IS_2D_FABRIC"}},
                .category = KERNEL_PARAMS,
            },
        });
    }();
};
static_assert(sources_match_members<RouterFields>());

template <>
struct SourceTable<RouterVcFields> {
    static constexpr FieldsOwner owner = FieldsOwner::VC;
    static constexpr auto sources = [] {
        using enum FieldCategory;
        return std::to_array<MemberSource>({
            {
                .member = "first_level_ack",
                .source = CompileTimeArg{"ENABLE_FIRST_LEVEL_ACK_VC{}", ArgIndex::VC},
                .category = FLOW_CONTROL,
            },
            {
                .member = "injection_min_free_slots",
                .source =
                    CompileTimeArg{
                        "BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC{}",
                        ArgIndex::VC,
                        EmittedWhen{"ENABLE_DEADLOCK_AVOIDANCE"},
                        k_bubble_flow_control_vcs},
                .category = FLOW_CONTROL,
            },
            {
                .member = "forwarding_disabled",
                .source = CompileTimeArg{"DISABLE_RX_CH{}_FORWARDING", ArgIndex::VC},
                .category = KERNEL_PARAMS,
            },
            // Fed once per VC (DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY).
            {
                .member = "downstream_sender_num_slots",
                .source = CompileTimeArg{"VC{}_DOWNSTREAM_SENDER_NUM_BUFFERS", ArgIndex::VC},
                .category = FLOW_CONTROL,
            },
            {
                .member = "opens_downstream_connections",
                .source = CompileTimeArg{"OPEN_DOWNSTREAM_VC{}_CONNECTIONS", ArgIndex::VC, OptionalArg{}},
                .category = LIFECYCLE,
            },
            {
                .member = "downstream_edm_size",
                .source = CompileTimeArg{"VC{}_DOWNSTREAM_EDM_SIZE", ArgIndex::VC, OptionalArg{}},
                .category = KERNEL_PARAMS,
            },
        });
    }();
};
static_assert(sources_match_members<RouterVcFields>());

template <>
struct SourceTable<SenderChannelFields> {
    static constexpr FieldsOwner owner = FieldsOwner::SENDER_CHANNEL;
    static constexpr auto sources = [] {
        using enum FieldCategory;
        return std::to_array<MemberSource>({
            {
                .member = "is_injection_channel",
                .source = CompileTimeArg{"SENDER_CH_{}_IS_INJECTION", ArgIndex::COMPACT},
                .category = FLOW_CONTROL,
            },
            {
                .member = "free_slots",
                .source = CompileTimeArg{"SENDER_CHANNEL_{}_FREE_SLOTS_STREAM_ID", ArgIndex::FABRIC_POSITION},
                .category = FLOW_CONTROL,
                .role = StreamRole::SENDER_FREE_SLOTS,
            },
            {
                .member = "producer_credit_return_noc",
                .source = CompileTimeArg{"SENDER_CH_{}_ACK_NOC_ID", ArgIndex::COMPACT},
                .category = FLOW_CONTROL,
            },
            {
                .member = "producer_credit_return_cmd_buf",
                .source = CompileTimeArg{"SENDER_CH_{}_ACK_CMD_BUF_ID", ArgIndex::COMPACT},
                .category = FLOW_CONTROL,
            },
            {
                .member = "connection",
                .source = RuntimeArg{"SENDER_CH_{}_CONNECTION_SEMAPHORE_ID", ArgIndex::COMPACT, RuntimeArgRole::SENDER},
                .category = CONTROL_INFO,
            },
            {
                .member = "conn_info",
                .source = CompileTimeArg{"LOCAL_SENDER_CH_{}_CONN_INFO_ADDR", ArgIndex::COMPACT},
                .category = CONTROL_INFO,
            },
            {
                .member = "buffer_index_sem",
                // What the builder gives the router to reset at startup (get_runtime_args): set only on the channels
                // it treats as worker channels. A sibling router's adapter never keeps a cursor, so the others are 0,
                // which leaves the member null.
                .source =
                    RuntimeArg{"SENDER_CH_{}_BUFFER_INDEX_SEMAPHORE_ID", ArgIndex::COMPACT, RuntimeArgRole::SENDER},
                .category = CONTROL_INFO,
            },
            {
                .member = "static_connection",
                .source = CompileTimeArg{"SENDER_CH_{}_WAIT_STATIC_CONNECTION", ArgIndex::COMPACT},
                .category = CONTROL_INFO,
            },
            {
                .member = "live_check_skip",
                .source = CompileTimeArg{"SENDER_CH_{}_LIVE_CHECK_SKIP", ArgIndex::COMPACT},
                .category = CONTROL_INFO,
            },
        });
    }();
};
static_assert(sources_match_members<SenderChannelFields>());

template <>
struct SourceTable<ReceiverChannelFields> {
    static constexpr FieldsOwner owner = FieldsOwner::RECEIVER_CHANNEL;
    static constexpr auto sources = [] {
        using enum FieldCategory;
        return std::to_array<MemberSource>({
            {
                .member = "intermesh_ingress",
                .source =
                    CompileTimeArg{
                        "IS_RECEIVER_CHANNEL_{}_INTERMESH_INGRESS", ArgIndex::COMPACT, EmittedWhen{"IS_2D_FABRIC"}},
                .category = KERNEL_PARAMS,
            },
            // A NoC is a number, not an enum: NOC's RISCV_*_default aliases share its values, so they have no unique
            // name.
            {
                .member = "forward_noc",
                .source = CompileTimeArg{"RX_CH_{}_FWD_NOC_ID", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "forward_data_cmd_buf",
                .source = CompileTimeArg{"RX_CH_{}_FWD_DATA_CMD_BUF_ID", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "forward_sync_cmd_buf",
                .source = CompileTimeArg{"RX_CH_{}_FWD_SYNC_CMD_BUF_ID", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "local_write_noc",
                .source = CompileTimeArg{"RX_CH_{}_LOCAL_WRITE_NOC_ID", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "local_write_cmd_buf",
                .source = CompileTimeArg{"RX_CH_{}_LOCAL_WRITE_CMD_BUF_ID", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "pkts_sent",
                .source = CompileTimeArg{"TO_RECEIVER_{}_PKTS_SENT_ID", ArgIndex::COMPACT},
                .category = FLOW_CONTROL,
                .role = StreamRole::RECEIVER_PKTS_SENT,
            },
            // Transaction IDs
            {
                .member = "completion_group_size",
                .source = CompileTimeArg{"RX_CH_{}_COMPLETION_GROUP_SIZE", ArgIndex::COMPACT},
                .category = FLOW_CONTROL,
            },
            {
                .member = "num_trids",
                .source = CompileTimeArg{"RX_CH_{}_NUM_TRIDS", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
            {
                .member = "trid_start",
                .source = CompileTimeArg{"RX_CH_{}_TRID_START", ArgIndex::COMPACT},
                .category = KERNEL_PARAMS,
            },
        });
    }();
};
static_assert(sources_match_members<ReceiverChannelFields>());

template <>
struct SourceTable<DownstreamEdgeFields> {
    static constexpr FieldsOwner owner = FieldsOwner::DOWNSTREAM_EDGE;
    static constexpr auto sources = [] {
        using enum FieldCategory;
        return std::to_array<MemberSource>({
            {
                .member = "free_slots",
                .source = CompileTimeArg{"VC{}_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_{}_STREAM_ID", ArgIndex::VC_AND_EDGE},
                .category = FLOW_CONTROL,
                .role = StreamRole::DOWNSTREAM_FREE_SLOTS,
            },
            {
                .member = "teardown_sem",
                // get_runtime_args pushes -1 for a semaphore the builder has not set.
                .source = RuntimeArg{
                    "VC{}_DOWNSTREAM_EDGE_{}_TEARDOWN_SEMAPHORE_ID", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
            // The downstream wiring: where the landing channel is, which the router forwards into and opens its
            // connection to. Each word should be the landing channel's own (validate_manifest checks it).
            {
                .member = "landing_ring_buffer_base",
                .source = RuntimeArg{
                    "VC{}_DOWNSTREAM_EDGE_{}_BUFFER_BASE", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
            {
                .member = "landing_noc_x",
                .source = RuntimeArg{"VC{}_DOWNSTREAM_EDGE_{}_NOC_X", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
            {
                .member = "landing_noc_y",
                .source = RuntimeArg{"VC{}_DOWNSTREAM_EDGE_{}_NOC_Y", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
            {
                .member = "landing_connection",
                .source = RuntimeArg{
                    "VC{}_DOWNSTREAM_EDGE_{}_REGISTRATION_ADDR", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
            {
                .member = "landing_conn_info",
                .source = RuntimeArg{
                    "VC{}_DOWNSTREAM_EDGE_{}_LOCATION_INFO_ADDR", ArgIndex::VC_AND_EDGE, RuntimeArgRole::RECEIVER},
                .category = CONTROL_INFO,
            },
        });
    }();
};
static_assert(sources_match_members<DownstreamEdgeFields>());

// The number of {} an argument index fills.
constexpr size_t num_placeholders(ArgIndex index) {
    switch (index) {
        case ArgIndex::NONE: return 0;
        case ArgIndex::COMPACT:
        case ArgIndex::VC:
        case ArgIndex::FABRIC_POSITION: return 1;
        case ArgIndex::VC_AND_EDGE: return 2;
    }
    return 0;
}

constexpr size_t count_placeholders(std::string_view name) {
    size_t count = 0;
    for (size_t pos = name.find("{}"); pos != std::string_view::npos; pos = name.find("{}", pos + 2)) {
        ++count;
    }
    return count;
}

// Whether a table's sources agree with how its owner indexes them: an argument's name has as many {} as its index
// fills, each owner uses only its own ArgIndex values, and runtime arguments appear only on sender channels (COMPACT)
// and downstream edges (VC_AND_EDGE), since those are the parts parse_runtime_args labels values by.
constexpr bool sources_match_indexing(SourceTableRows sources, FieldsOwner owner) {
    for (const MemberSource& source : sources) {
        const bool valid = std::visit(
            [&]<typename Arg>(const Arg& arg) {
                if (count_placeholders(arg.name) != num_placeholders(arg.index)) {
                    return false;
                }
                constexpr bool is_runtime_arg = std::is_same_v<Arg, RuntimeArg>;
                switch (owner) {
                    case FieldsOwner::ROUTER: return !is_runtime_arg && arg.index == ArgIndex::NONE;
                    case FieldsOwner::VC: return !is_runtime_arg && arg.index == ArgIndex::VC;
                    case FieldsOwner::SENDER_CHANNEL:
                        return is_runtime_arg
                                   ? arg.index == ArgIndex::COMPACT
                                   : (arg.index == ArgIndex::COMPACT || arg.index == ArgIndex::FABRIC_POSITION);
                    case FieldsOwner::RECEIVER_CHANNEL: return !is_runtime_arg && arg.index == ArgIndex::COMPACT;
                    case FieldsOwner::DOWNSTREAM_EDGE: return arg.index == ArgIndex::VC_AND_EDGE;
                }
                return false;
            },
            source.source);
        if (!valid) {
            return false;
        }
    }
    return true;
}

// Every typed fields struct that has a source table. A new table is added here, and code that covers every table
// (for_each_source_table) picks it up.
using SourcedFieldsTypes =
    std::tuple<RouterFields, RouterVcFields, SenderChannelFields, ReceiverChannelFields, DownstreamEdgeFields>;

// Calls visit(std::type_identity<Fields>{}) for each Fields in SourcedFieldsTypes, in order. Its table is
// SourceTable<Fields>.
template <typename Visitor>
constexpr void for_each_source_table(Visitor&& visit) {
    [&]<typename... Fields>(std::type_identity<std::tuple<Fields...>>) {
        (visit(std::type_identity<Fields>{}), ...);
    }(std::type_identity<SourcedFieldsTypes>{});
}

constexpr bool all_source_tables_match_indexing() {
    bool valid = true;
    for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        valid = valid && sources_match_indexing(SourceTable<Fields>::sources, SourceTable<Fields>::owner);
    });
    return valid;
}
static_assert(all_source_tables_match_indexing());

// Whether each FieldsOwner has exactly one table in SourcedFieldsTypes. FieldsOwner's values are 0, 1, ...
constexpr bool each_owner_has_one_table() {
    std::array<uint32_t, enchantum::count<FieldsOwner>> tables_per_owner{};
    for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        ++tables_per_owner[static_cast<std::size_t>(SourceTable<Fields>::owner)];
    });
    return std::ranges::all_of(tables_per_owner, [](uint32_t count) { return count == 1; });
}
static_assert(each_owner_has_one_table());

// Every compile-time argument and define the router kernel is fed is read while describing the router, by a source
// table above or by describe_router's own code, or is listed as unrecorded with a reason; otherwise describe_router
// throws (RouterArgs::fail_on_unclaimed). An unrecorded argument is listed by pattern, where only {} stands for an
// index, so "TO_SENDER_{}_PKTS_ACKED_ID" covers every channel's and "VC2_RECEIVER_FREE_SLOTS_STREAM_ID" covers only
// itself; defines are matched exactly.

// Where the index at `pos` ends (a {} or a run of digits), or `pos` when no index starts there.
constexpr size_t skip_index(std::string_view name, size_t pos) {
    if (name.substr(pos, 2) == "{}") {
        return pos + 2;
    }
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        ++pos;
    }
    return pos;
}

// Whether argument `name` fits `pattern`: each {} in the pattern matches an index in the name (a run of digits, or a
// {} when the name is itself a pattern), and every other character, digits included, matches only itself.
constexpr bool matches_arg_pattern(std::string_view pattern, std::string_view name) {
    size_t i = 0;
    size_t j = 0;
    while (i < pattern.size()) {
        if (pattern.substr(i, 2) == "{}") {
            const size_t index_end = skip_index(name, j);
            if (index_end == j) {
                return false;
            }
            i += 2;
            j = index_end;
        } else if (j < name.size() && pattern[i] == name[j]) {
            ++i;
            ++j;
        } else {
            return false;
        }
    }
    return j == name.size();
}

// Whether two argument patterns share a name, as the check below needs of a table's pattern and an unrecorded one.
constexpr bool arg_patterns_overlap(std::string_view a, std::string_view b) {
    return matches_arg_pattern(a, b) || matches_arg_pattern(b, a);
}

// A kernel input the manifest leaves out, and why.
struct Unrecorded {
    std::string_view name;
    std::string_view reason;
};

inline constexpr std::string_view k_not_yet_described = "Not yet described.";
inline constexpr std::string_view k_not_read_by_router = "Not read by the router.";
inline constexpr std::string_view k_eth_fec_decoder_bypass =
    "Experimental Blackhole link setting (TT_METAL_FABRIC_ETH_FEC_DECODER_BYPASS): the teardown master router bypasses "
    "the link's RX FEC decoder and sets the TX queues' resend timeout (router_init.hpp). Not yet described.";
inline constexpr std::string_view k_erisc_role_unused =
    "Not read by the router: an ERISC's roles come from the channels it services (is_sender_role and is_receiver_role "
    "in router_common.hpp), which each channel's serviced_by_eriscs shows.";
inline constexpr std::string_view k_stream_credits_unused =
    "A stream register for the channel's credits, which the router doesn't read: it takes every VC's credits through "
    "L1 counters (the router's credit_counters).";
inline constexpr std::string_view k_amortization_unused =
    "Not read by the router: the kernel only checks it is nonzero on a speedy router "
    "(fabric_erisc_router_ct_args.hpp).";
inline constexpr std::string_view k_link_sync =
    "The streaming profiler's link sync, fed on Blackhole when the profiler is on "
    "(link_sync::add_router_compile_args). Not yet described.";

inline constexpr std::string_view k_software_credits =
    "A counter block of a router without stream registers, 0 on every router the manifest describes.";

inline constexpr auto k_unrecorded_compile_time_args = std::to_array<Unrecorded>({
    // Recorded elsewhere
    {"LOCAL_HANDSHAKE_MASTER_ETH_CHAN", "The local sync master's Ethernet channel, from KernelCreationContext."},
    {"NUM_LOCAL_EDMS", "The chip's local_sync num_routers, from KernelCreationContext."},
    {"EDM_CHANNELS_MASK", "The chip's local_sync router_channels_mask, from KernelCreationContext."},
    {"MY_ERISC_ID", "The ERISC's index in the router's eriscs, which the manifest lists in RISC order."},
    {"NUM_RECEIVER_CHANNELS",
     "The router's receiver count. The manifest lists the receivers from the builder's VC shape."},
    {"DOWNSTREAM_VC{}_SENDER_POSITIONS",
     "Each downstream edge's landing channel as a fabric position (the VC's flat base plus the landing channel), 4 "
     "bits per edge slot; a slot with no edge holds a filler the router never forwards to. Each edge records its "
     "landing channel."},
    {"SENDER_CH_{}_WORKER_CONNECTION_SEMAPHORE_ADDR",
     "A worker channel's connection semaphore, 0 on any other channel. The same L1 word as the sender's connection "
     "field, which reads it from the router's runtime args."},
    {"LOCAL_ALLOC_NUM_ENTRIES",
     "The number of channel allocation entries. Each channel records its own entry's slots as its ring buffer, and "
     "the entries no channel uses are claimed through the sender positions that point at them."},
    {"REMOTE_ALLOC_NUM_ENTRIES",
     "The number of the link peer's receiver allocation entries, one per receiver channel. Each receiver channel "
     "records the peer's at its index as its peer_receiver_slots."},

    // The same on every router
    {"MAX_NUM_VCS", "builder_config::MAX_NUM_VCS."},

    // Not read by the kernel, or carried by another input
    {"SKIP_SRC_CH_ID_UPDATE",
     "Not read: the kernel derives the flag from FABRIC_TENSIX_EXTENSION_MUX_MODE (fabric_erisc_router_ct_args.hpp)."},
    {"PACKED_DOWNSTREAM_VC{}_SENDER_CHANNEL_IDS",
     "The edges' landing channels, packed; fed only in 2D with channel trimming capture. Each edge records its own."},
    {"TO_SENDER_{}_PKTS_COMPLETED_ID", k_stream_credits_unused},
    {"TO_SENDER_{}_PKTS_ACKED_ID", k_stream_credits_unused},
    {"SENDER_CREDIT_AMORTIZATION_FREQUENCY", k_amortization_unused},
    {"RECEIVER_CREDIT_AMORTIZATION_FREQUENCY", k_amortization_unused},
    {"RISC_SERVICES_SENDER_CHANNELS", k_erisc_role_unused},
    {"RISC_SERVICES_RECEIVER_CHANNELS", k_erisc_role_unused},
    {"REMOTE_WORKER_SENDER_CHANNEL",
     "Not read by the router: in mux mode it takes the source channel of the packets it receives as 0."},
    {"ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA", "Not read by the router. The host requires 0 (validate_router_config)."},
    {"ENABLE_INTERRUPTS", k_not_read_by_router},
    {"VC2_RECEIVER_FREE_SLOTS_STREAM_ID", k_not_read_by_router},
    {"NUM_DOWNSTREAM_CHANNELS", k_not_read_by_router},
    {"FUSE_RECEIVER_FLUSH_AND_COMPLETION_PTR",
     "Not read by the router beyond a static_assert that it is 1 (fabric_erisc_router_ct_args.hpp)."},
    {"NUM_ETH_PORTS", k_not_read_by_router},

    // Without stream registers only
    {"TO_RECEIVER_PACKETS_SENT_COUNTERS_BASE_ADDR", k_software_credits},
    {"LOCAL_SENDER_PACKETS_SENT_COUNTERS_BASE_ADDR", k_software_credits},
    {"LOCAL_DOWNSTREAM_READ_COUNTERS_BASE_ADDR", k_software_credits},

    // Not yet described
    {"MY_ETH_CHANNEL", k_not_yet_described},
    {"NUM_DS_OR_LOCAL_TENSIX_CONNECTIONS", k_not_yet_described},
    {"LOCAL_RELAY_NUM_BUFFERS", k_not_yet_described},
    {"TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID", k_not_yet_described},

    // Experimental Ethernet link settings
    {"ETH_FEC_DECODER_BYPASS", k_eth_fec_decoder_bypass},
    {"ETH_TXQ_RESEND_TIMEOUT", k_eth_fec_decoder_bypass},

    // Fed by the streaming profiler
    {"LINK_SYNC_ROLE", k_link_sync},
    {"LINK_SYNC_L1_ADDR", k_link_sync},
    {"LINK_SYNC_CHECK", k_link_sync},
});

inline constexpr std::string_view k_fabric_wide_define =
    "Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines).";

inline constexpr auto k_unrecorded_defines = std::to_array<Unrecorded>({
    {"FABRIC_2D", "The same fact as IS_2D_FABRIC: both come from is_2D_routing_enabled."},
    {"ROUTING_MODE", k_fabric_wide_define},
    {"UDM_MODE", k_fabric_wide_define},
    {"FABRIC_1D_PKT_HDR_EXTENSION_WORDS", k_fabric_wide_define},
    {"FABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE", k_fabric_wide_define},
    {"FABRIC_EXPRESS_ENABLED", k_fabric_wide_define},
    {"FABRIC_EXPRESS_AXIS", "The mesh records it as express_axis."},
    {"FORCE_WATCHER_OFF", "CreateEthernetKernel adds it when watcher is disabled on Ethernet cores."},
});

inline constexpr std::string_view k_udm_relay =
    "The UDM relay connection (walk_router_relay_block). Not yet described.";

// The runtime argument words the manifest leaves out, by the label parse_runtime_args gives them, and why.
inline constexpr auto k_unrecorded_runtime_args = std::to_array<Unrecorded>({
    {"RELAY_PRESENT",
     "Whether the UDM router has a relay connection; the relay's words follow only when it does "
     "(walk_router_relay_block). Not yet described."},
    {"RELAY_BUFFER_BASE", k_udm_relay},
    {"RELAY_NOC_X", k_udm_relay},
    {"RELAY_NOC_Y", k_udm_relay},
    {"RELAY_REGISTRATION_ADDR", k_udm_relay},
    {"RELAY_LOCATION_INFO_ADDR", k_udm_relay},
    {"RELAY_FREE_SLOTS_STREAM_ID", k_udm_relay},
    {"RELAY_TEARDOWN_WORD", k_udm_relay},
});

// Whether a source table reads a `SourceArg` (CompileTimeArg or RuntimeArg) whose name `match`es.
template <typename SourceArg>
constexpr bool any_table_arg_pattern(const auto& match) {
    const auto table_has = [&](const auto& fields) {
        return std::ranges::any_of(fields, [&](const auto& field) {
            const auto* arg = std::get_if<SourceArg>(&field.source);
            return arg != nullptr && match(arg->name);
        });
    };
    bool found = false;
    for_each_source_table(
        [&]<typename Fields>(std::type_identity<Fields>) { found = found || table_has(SourceTable<Fields>::sources); });
    return found;
}

constexpr bool is_unrecorded_arg(std::string_view name) {
    return std::ranges::any_of(
        k_unrecorded_compile_time_args, [&](const Unrecorded& arg) { return matches_arg_pattern(arg.name, name); });
}

constexpr bool is_unrecorded_runtime_arg(std::string_view label) {
    return std::ranges::any_of(
        k_unrecorded_runtime_args, [&](const Unrecorded& arg) { return matches_arg_pattern(arg.name, label); });
}

constexpr bool is_unrecorded_define(std::string_view name) {
    return std::ranges::find(k_unrecorded_defines, name, &Unrecorded::name) != k_unrecorded_defines.end();
}

// An argument or runtime argument a source table reads cannot also be listed as unrecorded.
// RouterArgs::fail_on_unclaimed checks the same for what describe_router's own code reads.
static_assert(std::ranges::none_of(k_unrecorded_compile_time_args, [](const Unrecorded& arg) {
    return any_table_arg_pattern<CompileTimeArg>(
        [&](std::string_view pattern) { return arg_patterns_overlap(pattern, arg.name); });
}));
static_assert(std::ranges::none_of(k_unrecorded_runtime_args, [](const Unrecorded& arg) {
    return any_table_arg_pattern<RuntimeArg>(
        [&](std::string_view pattern) { return arg_patterns_overlap(pattern, arg.name); });
}));

}  // namespace tt::tt_fabric::manifest
