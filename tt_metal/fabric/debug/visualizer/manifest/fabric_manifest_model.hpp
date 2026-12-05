// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <reflect>
#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>
#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-umd/types/arch.hpp>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"

// The fabric manifest's model. At build time, describe_router describes each router whole, and each
// chip's FabricBuilder finishes its chip from them. At write time, describe fills the run, fabric, arch and meshes,
// placing each chip and copying in its finished local part, and the writer turns the whole model into JSON.
namespace tt::tt_fabric::manifest {

// What a multi-sampled region's change across capture's rounds says about its router. Capture reads a multi-sampled
// region once per round, as well as once in its full read.
enum class MultiSampleRole : uint8_t {
    // Written every pass of the router's loop, stuck or not: it moving says the loop runs.
    LOOP_HEARTBEAT,
    // The fabric telemetry area.
    FABRIC_TELEMETRY,
};

// The scratch stream registers the router keeps its ERISC syncs in. Each is pinned to one stream
// (StreamRegAssignments::Scratch), and the router writes it as a whole value.
enum class ScratchRole : uint8_t {
    // The ERISC sync at each init and teardown phase (EriscSyncPhase).
    MULTI_RISC_TEARDOWN_SYNC,
    // The context switch's state (CoordinatedEriscContextSwitchState).
    ETH_RETRAIN_LINK_SYNC,
};

// The stream a scratch role is pinned to.
constexpr uint32_t get_scratch_stream_id(ScratchRole role) {
    switch (role) {
        case ScratchRole::MULTI_RISC_TEARDOWN_SYNC:
            return StreamRegAssignments::Scratch::multi_risc_teardown_sync_stream_id;
        case ScratchRole::ETH_RETRAIN_LINK_SYNC: return StreamRegAssignments::Scratch::eth_retrain_link_sync_stream_id;
    }
    return k_unused_stream_id;
}

// What a stream register is to the router: an increment-on-write count the stream assignment placed (StreamRole), read
// from the stream's space-available register, or a scratch register it pins (ScratchRole), read from the stream's
// remote-source register.
using StreamRegisterRole = std::variant<StreamRole, ScratchRole>;

// The bits of a stream register's word the router reads for `role`: a count's under stream_count_mask, the ERISC
// sync's under k_erisc_sync_mask, and the context switch's whole word.
constexpr uint32_t get_stream_register_read_mask(const StreamRegisterRole& role) {
    if (std::holds_alternative<StreamRole>(role)) {
        return stream_count_mask;
    }
    switch (std::get<ScratchRole>(role)) {
        case ScratchRole::MULTI_RISC_TEARDOWN_SYNC: return k_erisc_sync_mask;
        case ScratchRole::ETH_RETRAIN_LINK_SYNC: return 0xFFFFFFFF;  // reads all bits
    }
    return 0;
}

// What a field or a typed member holds.
namespace content {

// A region of L1 memory.
struct L1 {
    // The first byte the region starts at.
    uint32_t address = 0;
    // The number of elements with type `type` in the region.
    uint32_t num_elements = 1;
    // The number of bytes each element takes up.
    uint32_t element_size = 0;
    // The type's registered name (fabric_manifest_type_registry.hpp).
    std::string type;
    // Null: capture reads the region once, in its full read. Otherwise it reads it in every round too.
    std::optional<MultiSampleRole> multi_sampled;
    // False when the run's options mean nothing writes the region, though it's allocated: its bytes are whatever the
    // L1 held.
    bool active = true;
};

// A stream register's word. Its value is the word under `read_mask`, read as `type`; bits outside the mask can hold
// other state the router doesn't read.
struct StreamReg {
    uint32_t stream_id = 0;
    uint32_t address = 0;
    // What the register is to the router.
    StreamRegisterRole role = StreamRole::SENDER_FREE_SLOTS;
    // The bits of the word the router reads (get_stream_register_read_mask).
    uint32_t read_mask = 0;
    // The type's registered name (fabric_manifest_type_registry.hpp).
    std::string type;
    // Null: capture reads the register once, in its full read. Otherwise it reads it in every round too.
    std::optional<MultiSampleRole> multi_sampled;
    // False when nothing writes the register in this run: its word is whatever the register held.
    bool active = true;
};

}  // namespace content

// A field that points to an L1 region holding element(s) of type T.
template <typename T>
struct L1At : content::L1 {
    using value_type = T;
};

// Registers an L1 region of `num_elements` Ts, `element_size` bytes apart from `address`, under T's registered name.
template <typename T>
L1At<T> register_l1_region(uint32_t address, uint32_t num_elements = 1, uint32_t element_size = sizeof(T)) {
    return L1At<T>{content::L1{
        .address = address,
        .num_elements = num_elements,
        .element_size = element_size,
        .type = std::string(get_manifest_type_name<T>())}};
}

// A field that points to a stream register holding a value of type T.
template <typename T>
struct StreamReg : content::StreamReg {
    using value_type = T;
};

// Types are only `L1At` if they are a specialization of `L1At<T>`.
template <typename M>
inline constexpr bool is_l1_at_v = false;
template <typename T>
inline constexpr bool is_l1_at_v<L1At<T>> = true;

// Types are only `StreamReg` if they are a specialization of `StreamReg<T>`.
template <typename M>
inline constexpr bool is_stream_reg_v = false;
template <typename T>
inline constexpr bool is_stream_reg_v<StreamReg<T>> = true;

// A channel's ring buffer: its slots, each starting with the run's packet header (FabricInfo::packet_header). The run
// picks the header type, so the model can't name it when it compiles; the region's `type` names it, and a reader picks
// the type from there. The one region the model holds without its type in its own.
struct RingBuffer : content::L1 {};

template <typename M>
inline constexpr bool is_ring_buffer_v = std::is_same_v<M, RingBuffer>;

// Registers a ring buffer of `num_slots` slots, `slot_size` bytes apart from `address`, each starting with a `Header`,
// under Header's registered name.
template <typename Header>
RingBuffer register_ring_buffer(uint32_t address, uint32_t num_slots, uint32_t slot_size) {
    return RingBuffer{register_l1_region<Header>(address, num_slots, slot_size)};
}

// Whether M holds a region: anything built on content::L1 or content::StreamReg.
template <typename M>
inline constexpr bool is_region_content_v =
    std::is_base_of_v<content::L1, M> || std::is_base_of_v<content::StreamReg, M>;

// Calls on_region(member_name, region) for each L1At<T> member of `fields` that holds a region and each StreamReg<T>
// member that holds a register, in declaration order, with the member as its type. A typed fields struct holds each as
// a std::optional, null when the builder allocated none. A member holding any other region, untyped or not optional,
// fails to build, so no region is skipped.
template <typename Fields, typename OnRegion>
void for_each_region_member(const Fields& fields, OnRegion&& on_region) {
    reflect::for_each(
        [&](auto index) {
            const auto& member = reflect::get<index>(fields);
            using Member = std::remove_cvref_t<decltype(member)>;

            // We only care about regions, which are L1At or StreamReg. These will always be wrapped by an optional as
            // the regions may or may not have been allocated by the builder.
            if constexpr (ttsl::is_specialization_v<Member, std::optional>) {
                using Value = typename Member::value_type;
                if constexpr (is_l1_at_v<Value>) {
                    // L1 region is allocated
                    if (member.has_value()) {
                        on_region(reflect::member_name<index>(fields), *member);
                    }
                } else if constexpr (is_stream_reg_v<Value>) {
                    // Stream reg is allocated
                    if (member.has_value()) {
                        on_region(reflect::member_name<index>(fields), *member);
                    }
                } else {
                    static_assert(
                        !is_region_content_v<Value>,
                        "A fields struct's region member is an std::optional<L1At<T>> or std::optional<StreamReg<T>>");
                }
            } else {
                static_assert(
                    !is_region_content_v<Member>,
                    "A fields struct's region member is an std::optional<L1At<T>> or std::optional<StreamReg<T>>");
            }
        },
        fields);
}

// Whether E's enumerators are 0, 1, 2, ..., so they can index an array.
template <typename E>
consteval bool has_dense_enumerators() {
    for (size_t index = 0; index < enchantum::count<E>; ++index) {
        if (enchantum::values<E>[index] != static_cast<E>(index)) {
            return false;
        }
    }
    return true;
}

// A T for each enumerator of E. Written as an object keyed by each enumerator's lower_enum_name, in E's order
// (ManifestSerializer<ByEnum>, fabric_manifest_serialize.hpp).
template <typename E, typename T>
    requires(has_dense_enumerators<E>())
struct ByEnum {
    using enum_type = E;
    // Indexed by E.
    std::array<T, enchantum::count<E>> entries;

    T& get(E key) { return entries.at(static_cast<size_t>(key)); }
    const T& get(E key) const { return entries.at(static_cast<size_t>(key)); }
};

// One of a router's L1 credit counter arrays (L1CreditCounters).
enum class CreditCounterArray : uint8_t {
    TO_SENDER_ACK,
    TO_SENDER_COMPLETION,
    RECEIVER_ACK,
    RECEIVER_COMPLETION,
};

// What carries a VC's sender credits on a mesh.
enum class CreditBacking : uint8_t {
    STREAM_REGISTER,
    L1_COUNTER,
};

// Whose sender channel each element of a credit counter array belongs to. Elements are indexed by sender channel,
// numbered densely across the router's VCs (its compact index).
enum class CreditCounterIndexedBy : uint8_t {
    // This router's sender channels (the to_sender arrays).
    OWN_SENDER_CHANNEL,
    // The sender channels of the router on the other end of the link (the receiver arrays).
    PEER_SENDER_CHANNEL,
};

// What names a router on its chip, and makes its key in the chip's routers, such as "E0" (router_key).
struct RouterKey {
    // The direction the builder built the router facing.
    eth_chan_directions direction = eth_chan_directions::EAST;
    routing_plane_id_t routing_plane = 0;

    bool operator==(const RouterKey&) const = default;
};

// A router on any chip, named by its chip and its key there.
struct RouterRef {
    FabricNodeId node{MeshId{0}, 0};
    RouterKey key;

    bool operator==(const RouterRef&) const = default;
};

// A sender channel on any router, named by its router, its VC and its index within the VC.
struct SenderChannelRef {
    RouterRef router;
    uint32_t vc = 0;
    uint32_t channel = 0;
    bool operator==(const SenderChannelRef&) const = default;
};

// The chip's local worker, as the producer of a sender channel.
struct Worker {};

// The router's tensix mux, which in mux mode feeds the worker channel with the worker's and the siblings' VC0
// traffic.
struct TensixMux {};

// A sibling router on the chip.
struct SiblingRouter {
    RouterRef router;
};

// Who writes into a sender channel.
using SenderChannelProducer = std::variant<Worker, TensixMux, SiblingRouter>;

// Why a channel's step runs or not.
enum class ChannelStatus : uint32_t {
    // An ERISC runs the channel's step.
    ACTIVE,
    // The kernel does not run the channel's VC on this router (no FABRIC_2D_VC<n>_SERVICED).
    VC_NOT_SERVICED,
    // A VC0 sender other than the worker channel, in mux mode. The tensix mux carries its traffic into the worker
    // channel, and the channel has no buffer slots.
    MUX,
    // The applied channel trimming profile turned the channel off.
    TRIMMED,
};

// Whose sender channel each element of `array` belongs to: this router's for the to_sender arrays, which count
// credits back to its own senders, and the peer's for the receiver arrays, which count credits for the peer's senders.
constexpr CreditCounterIndexedBy credit_counter_indexed_by(CreditCounterArray array) {
    switch (array) {
        case CreditCounterArray::TO_SENDER_ACK:
        case CreditCounterArray::TO_SENDER_COMPLETION: return CreditCounterIndexedBy::OWN_SENDER_CHANNEL;
        case CreditCounterArray::RECEIVER_ACK:
        case CreditCounterArray::RECEIVER_COMPLETION: return CreditCounterIndexedBy::PEER_SENDER_CHANNEL;
    }
    // Every CreditCounterArray is handled above.
    TT_FATAL(false, "unreachable: every CreditCounterArray is handled above");
}

// A router's L1 credit counter arrays, each one region, by CreditCounterArray, shared by every VC that uses counter
// credits. Whose sender channel each element belongs to is fixed by the array (credit_counter_indexed_by). Active when
// any of the router's ERISCs is fed VC<n>_USES_COUNTER_CREDITS.
using L1CreditCounters = ByEnum<CreditCounterArray, L1At<uint32_t>>;

// A core's coordinates on its chip.
struct CoreCoordinates {
    uint32_t x = 0;
    uint32_t y = 0;

    bool operator==(const CoreCoordinates&) const = default;
};

// Where a router runs on its chip: its Ethernet channel and that channel's core.
struct RouterPlacement {
    uint32_t eth_chan = 0;
    CoreCoordinates logical_core;
    CoreCoordinates virtual_core;
};

// Ethernet link information about a particular router.
struct EthLink {
    EdgeCapability edge_capability = EdgeCapability::INTRAMESH_CARDINAL;
    // Null when ControlPlane connects the channel to nothing, or to a channel the peer's builder built no router on.
    std::optional<RouterRef> peer;
    bool cross_host = false;
    bool wrap = false;
    bool dispatch_link = false;
};

// The structure of a router beyond its channels (RouterChannels has the VCs and the channels on each): its active
// ERISCs and its extensions.
struct RouterStructure {
    uint32_t num_active_eriscs = 0;
    bool channel_trimming_overrides_applied = false;
    bool has_tensix_extension = false;
};

// The group a fields member belongs to, set by its source table entry. The manifest writes each member's in
// field_categories, so decode and the UI can group fields by it.
enum class FieldCategory : uint8_t {
    LIFECYCLE,
    KERNEL_PARAMS,
    FLOW_CONTROL,
    CONTROL_INFO,
    DIAGNOSTICS,
};

// An element's key in its KeyedList. Not written as a member: the list writes it as the element's key
// (ManifestSerializer<KeyedList>, fabric_manifest_serialize.hpp).
template <typename T>
struct Key {
    using value_type = T;
    T value;
    bool operator==(const Key&) const = default;
};

// A list whose elements each have one Key member. Written as an object of the elements keyed by that member, in list
// order (ManifestSerializer<KeyedList>, fabric_manifest_serialize.hpp).
template <typename T>
struct KeyedList : std::vector<T> {
    using std::vector<T>::vector;
};

// A T for each of a router's ERISCs, indexed by ERISC id. Written as an object keyed erisc<N>, in ERISC id order
// (ManifestSerializer<ByErisc>, fabric_manifest_serialize.hpp).
template <typename T>
struct ByErisc : std::vector<T> {
    using std::vector<T>::vector;
};

// A T for each of a router's VCs, indexed by VC. Written as an object keyed vc<N>, in VC order
// (ManifestSerializer<ByVc>, fabric_manifest_serialize.hpp).
template <typename T>
struct ByVc : std::vector<T> {
    using std::vector<T>::vector;
};

// A T for each channel of one kind on a VC, indexed by the channel's index on the VC. Written as an object keyed ch<N>,
// in channel order (ManifestSerializer<ByChannel>, fabric_manifest_serialize.hpp).
template <typename T>
struct ByChannel : std::vector<T> {
    using std::vector<T>::vector;
};

// What each ERISC is fed for the router as a whole, one member per entry of its source table
// (SourceTable<RouterFields>, fabric_manifest_fields.hpp).
struct RouterFields {
    // Lifecycle
    std::optional<L1At<EDMStatus>> edm_status;
    std::optional<L1At<TerminationSignal>> termination_signal;
    std::optional<L1At<uint32_t>> local_sync;
    std::optional<L1At<uint32_t>> local_tensix_sync;
    std::optional<L1At<erisc::datamover::handshake::handshake_info_t>> handshake;
    bool handshake_sender = false;
    std::optional<StreamReg<uint32_t>> erisc_sync;
    std::optional<StreamReg<CoordinatedEriscContextSwitchState>> retrain_sync;

    // Flow control
    std::optional<L1At<uint32_t>> notify_worker_src;

    // Kernel parameters
    eth_chan_directions my_direction{};
    bool wait_for_host_signal = false;
    bool idle_context_switching = false;
    uint32_t context_switch_interval = 0;
    uint32_t handshake_context_switch_timeout = 0;
    bool txq_spin_wait_completion_ack = false;
    uint32_t txq_accept_ahead = 0;
    uint32_t txq_seq_update_timeout = 0;
    bool risc_cpu_data_cache = false;
    bool vc0_bubble_flow_control = false;
    // Fed only with deadlock avoidance on.
    std::optional<uint32_t> injection_min_free_slots;
    bool speedy_vc0 = false;
    // The router's pair of NoC VCs: forwards to the next router go out on one, writes to this chip on the other.
    uint32_t forward_noc_vc = 0;
    uint32_t local_write_noc_vc = 0;
    // Whether every path uses one NoC, which keeps the kernel from presetting its forward command buffers.
    bool all_paths_use_same_noc = false;

    // Diagnostics
    std::optional<L1At<std::byte>> perf_telemetry;
    std::optional<L1At<CodeProfilingTimerResult>> code_profiling;
    bool channel_trimming_capture_enabled = false;
    // Fed only with the channel trimming capture on.
    std::optional<L1At<ChannelTrimmingOverrides>> channel_trimming_capture;

    // What differs between a router's ERISCs by design: each one's role, its handshake, and its context switching.
    bool local_handshake_master = false;
    bool handshake_enabled = false;
    bool context_switch_enabled = false;
    bool opens_vc0_downstream_connections = false;
    bool opens_vc1_downstream_connections = false;
    uint32_t teardown_check_iterations = 0;
    uint32_t telemetry_stats_mask = 0;
    bool telemetry_enabled = false;
    uint32_t perf_telemetry_mode = 0;
    uint32_t code_profiling_timers = 0;
    uint32_t sender_txq = 0;
    uint32_t receiver_txq = 0;
    bool intermesh_router = false;
    bool intermesh_edge = false;
    bool intramesh_edge = false;
    uint32_t vc0_downstream_edm_size = 0;
    uint32_t vc1_downstream_edm_size = 0;
    // Fed only on 2D fabric.
    std::optional<uint32_t> mesh_x_size;
    std::optional<uint32_t> mesh_y_size;
};

// What each ERISC is fed for a sender channel, one member per entry of its source table
// (SourceTable<SenderChannelFields>, fabric_manifest_fields.hpp).
struct SenderChannelFields {
    bool first_level_ack = false;
    bool is_injection_channel = false;
    std::optional<StreamReg<uint32_t>> free_slots;
    uint32_t producer_credit_return_noc = 0;
    FabricEriscDatamoverConfig::NocCmdBuf producer_credit_return_cmd_buf{};
    std::optional<L1At<connection_interface::ConnectionValue>> connection;
    std::optional<L1At<EDMChannelWorkerLocationInfo>> conn_info;
    std::optional<L1At<SenderChannelProducerCursor>> buffer_index_sem;
    bool static_connection = false;
    bool live_check_skip = false;
};

// What each ERISC is fed for a receiver channel, one member per entry of its source table
// (SourceTable<ReceiverChannelFields>, fabric_manifest_fields.hpp).
struct ReceiverChannelFields {
    bool forwarding_disabled = false;
    // Fed only on 2D fabric.
    std::optional<bool> intermesh_ingress;
    uint32_t forward_noc = 0;
    FabricEriscDatamoverConfig::NocCmdBuf forward_data_cmd_buf{};
    FabricEriscDatamoverConfig::NocCmdBuf forward_sync_cmd_buf{};
    uint32_t downstream_sender_num_slots = 0;
    uint32_t local_write_noc = 0;
    FabricEriscDatamoverConfig::NocCmdBuf local_write_cmd_buf{};
    std::optional<StreamReg<uint32_t>> pkts_sent;
    uint32_t completion_group_size = 0;
    uint32_t num_trids = 0;
    uint32_t trid_start = 0;
};

// A sender channel that takes packets from its producer and sends them over Ethernet to the peer's receiver.
struct SenderChannel {
    ChannelStatus status = ChannelStatus::ACTIVE;
    // IDs of the ERISCs that run the channel's step.
    std::vector<uint32_t> serviced_by_eriscs;
    // Null when nothing feeds the channel.
    std::optional<SenderChannelProducer> producer;
    // Null when the channel has no slots.
    std::optional<RingBuffer> ring_buffer;
    // What each ERISC is fed for the channel.
    ByErisc<SenderChannelFields> fields;
};

// The slots of a receiver channel on the link peer, as this router is told them. Plain numbers, not a region: the slots
// are in the peer's L1.
struct PeerReceiverSlots {
    uint32_t base_address = 0;
    uint32_t num_slots = 0;
};

// A receiver channel that takes packets from the peer's senders over Ethernet, delivers them locally, and forwards
// them to sibling routers' senders.
struct ReceiverChannel {
    ChannelStatus status = ChannelStatus::ACTIVE;
    // IDs of the ERISCs that run the channel's step.
    std::vector<uint32_t> serviced_by_eriscs;
    // The VC whose downstream edges each ERISC gives the channel's step. Null on an ERISC that doesn't run the step,
    // or whose step forwards to no sibling.
    ByErisc<std::optional<uint32_t>> forwards_on_vc;
    // Null when the channel has no slots.
    std::optional<RingBuffer> ring_buffer;
    // The peer's receiver channel at the same index, which the senders writing over Ethernet on its VC fill.
    ByErisc<PeerReceiverSlots> peer_receiver_slots;
    // What each ERISC is fed for the channel.
    ByErisc<ReceiverChannelFields> fields;
};

// A router's channels, on each of its VCs: the sizes are the router's VC and channel counts.
struct RouterChannels {
    ByVc<ByChannel<SenderChannel>> senders;
    ByVc<ByChannel<ReceiverChannel>> receivers;
};

// What each ERISC is fed for a downstream edge, one member per entry of its source table
// (SourceTable<DownstreamEdgeFields>, fabric_manifest_fields.hpp).
struct DownstreamEdgeFields {
    std::optional<StreamReg<uint32_t>> free_slots;
    std::optional<L1At<uint32_t>> teardown_sem;
    // Where the landing channel is, as this router is told. Plain numbers, not regions: the addresses are in the
    // landing router's L1.
    uint32_t landing_ring_buffer_base = 0;
    uint32_t landing_noc_x = 0;
    uint32_t landing_noc_y = 0;
    uint32_t landing_connection = 0;
    uint32_t landing_conn_info = 0;
};

// A persistent connection on one VC from this router to a sender channel of a router on the same chip and routing
// plane. The receivers forwarding on the VC write through it. In mux mode a VC0 edge into a sibling ends at the
// sibling's tensix mux instead.
struct DownstreamEdge {
    // The edge's number, the kernel's EDGE_<n>: the sibling's compact index among this router's other directions,
    // plus one. Written as the edge's key, edge<n>.
    Key<uint32_t> number;
    // The sibling's sender channel the edge lands on, on the edge's VC.
    SenderChannelRef downstream_channel;
    bool through_tensix_mux = false;
    ByErisc<DownstreamEdgeFields> fields;
};

// The VCs the kernel has a downstream array for (VC<v>_DOWNSTREAM_EDM_SIZE): the others never forward to a sibling.
// Their lower_enum_names are the VCs' keys, vc0 and vc1.
enum class DownstreamArrayVc : uint8_t {
    VC0,
    VC1,
};

inline constexpr uint32_t k_num_vcs_with_downstream_array = enchantum::count<DownstreamArrayVc>;

// For each VC with a downstream array, the directions the router forwards packets to on it. Indexed by
// DownstreamArrayVc rather than a ByVc: it always has both, whatever VCs the router has.
using LiveDownstreams = ByEnum<DownstreamArrayVc, std::vector<eth_chan_directions>>;

// One RISC the router's kernel runs on.
struct Erisc {
    // The processor the kernel is created on, among the ones the HAL defines for the ERISC mode.
    tt::tt_metal::DataMovementProcessor processor = tt::tt_metal::DataMovementProcessor::RISCV_0;
    // The ERISC on the Ethernet core that the processor runs on, which indexes SoftResetRegister::reset_masks.
    uint32_t physical_erisc = 0;
    // The level the builder compiled and linked the kernel at (get_kernel_opt_level).
    tt::tt_metal::KernelBuildOptLevel opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
};

// Information about a router.
struct Router {
    // The router's direction and routing plane, which name it on its chip. Written as <direction><routing_plane>, such
    // as E0.
    Key<RouterKey> key;
    RouterPlacement placement;
    EthLink link;
    RouterStructure shape;
    // Always reserved, although not always used. Whether a VC uses them is its mesh's credit_transport backing.
    L1CreditCounters credit_counters;
    RouterChannels channels;
    // Each of the router's VCs' edges, ordered by edge.
    ByVc<KeyedList<DownstreamEdge>> intra_chip_downstream_edges;
    // The directions the router forwards packets to on each VC with a downstream array, in enum order, each once. The
    // router ignores a packet's action for any other direction. Null in 1D, where a packet's route says only whether
    // to forward, to the router's one downstream.
    std::optional<LiveDownstreams> live_downstreams;
    // What each ERISC is fed for the router as a whole.
    ByErisc<RouterFields> fields;
    // The RISCs the router's kernel runs on.
    ByErisc<Erisc> eriscs;
    // The L1 past the channel buffers, as raw bytes. Null when the router has no leftover L1. Never active: nothing is
    // placed there.
    std::optional<L1At<std::byte>> leftover_l1;
};

// How the chip's routers sync at startup through their local_sync words, as the router kernels are fed it
// (KernelCreationContext).
struct LocalSync {
    // The router that leads the sync.
    RouterRef master;
    uint32_t num_routers = 0;
    // Bit N is set for the router on Ethernet channel N.
    uint32_t router_channels_mask = 0;
};

// A 64-bit id written as 0x and 16 hex digits (make_asic_id_text), such as an ASIC id.
struct HexU64 {
    uint64_t value = 0;
    bool operator==(const HexU64&) const = default;
};

// What only a chip this rank drives has: its ids and what its routers are.
struct LocalChip {
    // Process-local id for the chip.
    ChipId physical_chip_id = 0;
    // Hardware id for the chip.
    HexU64 asic_id;
    ZPortRole z_port_role = ZPortRole::NONE;
    // Null when the chip has no routers.
    std::optional<LocalSync> local_sync;
    KeyedList<Router> routers;
};

// Information about a chip. Every chip in the mesh graph is listed, local or not; a chip this rank doesn't drive is
// remote, and has only its place.
struct Chip {
    // The chip's id in its mesh, written as C<chip_id>. Its FabricNodeId is its mesh's id and this
    // (get_fabric_node_id).
    Key<LogicalChipId> chip_id;
    // The chip's coordinates in its mesh.
    std::vector<uint32_t> mesh_coord;
    // Which host rank of the chip's mesh owns it
    std::optional<uint32_t> host_rank;
    // Null for a remote chip. A local chip that built no routers has a LocalChip with none.
    std::optional<LocalChip> local;
};

// What carries one VC's sender credits on a mesh.
struct VcCreditTransport {
    // Written as vc<N>.
    Key<uint32_t> vc;
    CreditBacking backing = CreditBacking::STREAM_REGISTER;
};

// Which axes of a 2D mesh wrap around.
struct MeshTorus {
    bool y = false;
    bool x = false;
};

// A mesh in the mesh graph, and its chips.
struct Mesh {
    // The mesh's id, written as M<mesh_id>.
    Key<MeshId> mesh_id;
    std::vector<uint32_t> shape;
    // Which axes wrap, as the mesh graph connects the mesh.
    MeshTorus torus;
    bool express_routing = false;
    // The axis the express links run along (the router's FABRIC_EXPRESS_AXIS define). Null when express routing is off.
    std::optional<Fabric2DAxis> express_axis;
    // Each VC's credit transport, in VC order. VCs no router has senders on are left out. Null on a mesh on another
    // host, which this host plans no credits for.
    std::optional<KeyedList<VcCreditTransport>> credit_transport;
    KeyedList<Chip> chips;
};

// The L1 areas on every router core that the architecture fixes, rather than the builder allocates, each as its type.
// The manifest keys each in the arch block's l1_areas by its member name, in this order. Adding one here adds it to the
// writer, the reader and for_each_arch_area; describe_arch_areas fails the build until it's described. Every router
// core writes each of them, so an arch area is always active: a region only some routers write is described on the
// router.
struct ArchAreas {
    // The word the router kernel writes its heartbeat to (HeartbeatProtocol). Multi-sampled as LOOP_HEARTBEAT.
    L1At<uint32_t> heartbeat;
    // Multi-sampled as FABRIC_TELEMETRY.
    L1At<FabricTelemetry> fabric_telemetry;
    L1At<routing_l1_info_t> routing_table;
    // Only on architectures with an Ethernet firmware mailbox.
    std::optional<L1At<uint32_t>> eth_fw_mailbox;
    // Base firmware's link status words, where the HAL gives an address for them (not on Wormhole).
    std::optional<L1At<uint32_t>> base_fw_port_status;
    std::optional<L1At<uint32_t>> base_fw_train_status;
    std::optional<L1At<uint32_t>> base_fw_retrain_count;
    std::optional<L1At<uint32_t>> base_fw_rx_link_up;
    std::optional<L1At<uint32_t>> base_fw_postcode;
};

// How the router kernel writes its heartbeat word (ArchAreas::heartbeat): magic | its 16-bit iteration count, every
// period_iters main-loop iterations.
struct HeartbeatProtocol {
    uint32_t magic = 0;
    uint32_t magic_mask = 0;
    uint32_t period_iters = 0;
};

// A 32-bit register on a router core.
struct CoreRegister {
    uint32_t address = 0;
};

struct SoftResetRegister {
    uint32_t address = 0;
    // Indexed by physical ERISC: the bit that holds it in reset.
    std::vector<uint32_t> reset_masks;
};

// A router core's soft reset and wall clock registers, in the order they're read.
struct CoreRegisters {
    SoftResetRegister soft_reset;
    // Reading the low word latches the high word, so the low word is read first.
    CoreRegister wall_clock_low;
    CoreRegister wall_clock_high;
};

// The whole L1 of the Ethernet core a router runs on: size_bytes bytes from address.
struct EthCoreL1 {
    uint32_t address = 0;
    uint32_t size_bytes = 0;
};

// How a NOC address splits into a core's NOC coordinates and an address on that core (NOC_XY_ADDR): the address is
// y << (local_bits + node_id_bits) | x << local_bits | the address on the core.
struct NocAddressLayout {
    // The bits the address on the core takes (NOC_ADDR_LOCAL_BITS).
    uint32_t local_bits = 0;
    // The bits each of x and y takes (NOC_ADDR_NODE_ID_BITS).
    uint32_t node_id_bits = 0;
};

// What the manifest describes of the architecture the routers run on.
struct Arch {
    tt::ARCH name = tt::ARCH::Invalid;
    EthCoreL1 l1;
    ArchAreas l1_areas;
    HeartbeatProtocol heartbeat_protocol;
    CoreRegisters core_registers;
    // FABRIC_TELEMETRY_VERSION: which layout of FabricTelemetry the fabric_telemetry area holds.
    uint32_t fabric_telemetry_version = 0;
    NocAddressLayout noc_address;
};

// ============ The whole manifest ============

// A tt-run sub-context: one fabric of a job tt-run split into several, each with its own MPI communicator.
struct Subcontext {
    uint32_t id = 0;
    // This process's rank within the sub-context, and the sub-context's number of ranks.
    uint32_t rank = 0;
    uint32_t size = 1;
};

// This process and the build it runs.
struct RunInfo {
    // The fabric run this manifest belongs to: made by rank 0 at fabric init and shared by every rank of the fabric. It
    // names the run's folder, such as "20261105T221500Z-1a2b3c4d".
    std::string run_id;
    // This process's rank in the whole job, and the job's number of ranks.
    uint32_t mpi_rank = 0;
    uint32_t world_size = 1;
    // Null when the job isn't split into sub-contexts.
    std::optional<Subcontext> subcontext;
    // The host this process runs on, as the physical system descriptor names it.
    std::string host_name;
    // When the manifest was written, in UTC, as ISO 8601.
    std::string written_at;
    visualizer::BuildIdentity build;
};

// The settings fabric was set up with: SetFabricConfig's arguments.
struct FabricSettings {
    FabricConfig fabric_config = FabricConfig::DISABLED;
    FabricReliabilityMode reliability_mode = FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
    // The most routing planes fabric opens per link. Null when it opens all of them.
    std::optional<uint8_t> num_routing_planes;
    FabricTensixConfig tensix_config = FabricTensixConfig::DISABLED;
    FabricUDMMode udm_mode = FabricUDMMode::DISABLED;
    FabricManagerMode fabric_manager = FabricManagerMode::DEFAULT;
    FabricRouterConfig router_config;
};

// The fabric's inter-mesh VC setup (FabricBuilderContext::get_intermesh_vc_config()), which decides whether routers
// have VC1 and VC2.
struct IntermeshVc {
    IntermeshVCMode mode = IntermeshVCMode::DISABLED;
    bool requires_vc1 = false;
    bool requires_vc2 = false;
    // TT_METAL_FABRIC_DISABLE_INTERMESH_VC: inter-mesh traffic lands on VC0 instead of VC1.
    bool intermesh_vc_disabled = false;
};

// One range of router L1 that fabric init zeroes before launch.
struct HostClear {
    uint32_t address = 0;
    uint32_t size_bytes = 0;
};

// This run's fabric: the settings it was set up with, and what FabricContext derived from them.
struct FabricInfo {
    FabricSettings config;
    Topology topology = Topology::Linear;
    bool is_2d_routing = false;
    // The registered name of the packet header type the run's routers use (packet_header_types.hpp).
    std::string packet_header;
    // The bytes a packet's header takes: the type's size, plus the UDMControlFields that follow it in UDM mode.
    size_t packet_header_size_bytes = 0;
    size_t max_payload_size_bytes = 0;
    size_t channel_buffer_size_bytes = 0;
    // 2D routing only.
    std::optional<uint32_t> routing_2d_route_buffer_size;
    // 1D routing only.
    std::optional<uint32_t> routing_1d_extension_words;
    bool multi_txq = false;
    // What fabric init zeroes in every router's L1 before launch (configure_fabric_cores).
    std::vector<HostClear> host_clears;
    IntermeshVc intermesh_vc;
};

// Everything the sources read for one rank's manifest, one member per block they fill. The writer turns it into the
// JSON, and derives the types and vocabulary blocks from it.
struct ManifestFacts {
    RunInfo run;
    FabricInfo fabric;
    Arch arch;
    KeyedList<Mesh> meshes;
};

// The facts' mesh, or null when the manifest has none by that id.
inline const Mesh* find_mesh(const ManifestFacts& facts, MeshId mesh_id) {
    const auto mesh =
        std::ranges::find_if(facts.meshes, [&](const Mesh& candidate) { return candidate.mesh_id.value == mesh_id; });
    return mesh == facts.meshes.end() ? nullptr : &*mesh;
}

// The FabricNodeId of `chip`, one of `mesh`'s chips.
inline FabricNodeId get_fabric_node_id(const Mesh& mesh, const Chip& chip) {
    return FabricNodeId(mesh.mesh_id.value, chip.chip_id.value);
}

// The facts' chip, or null when the manifest has none by that id.
inline const Chip* find_chip(const ManifestFacts& facts, FabricNodeId node) {
    const Mesh* mesh = find_mesh(facts, node.mesh_id);
    if (mesh == nullptr) {
        return nullptr;
    }
    const auto chip = std::ranges::find_if(
        mesh->chips, [&](const Chip& candidate) { return candidate.chip_id.value == node.chip_id; });
    return chip == mesh->chips.end() ? nullptr : &*chip;
}

// The facts' router, or null when the manifest has none by that reference: its chip is remote, or has no such router.
inline const Router* find_router(const ManifestFacts& facts, const RouterRef& ref) {
    const Chip* chip = find_chip(facts, ref.node);
    if (chip == nullptr || !chip->local.has_value()) {
        return nullptr;
    }
    const auto& routers = chip->local->routers;
    const auto router =
        std::ranges::find_if(routers, [&](const Router& candidate) { return candidate.key.value == ref.key; });
    return router == routers.end() ? nullptr : &*router;
}

// ============ Vocabulary ============

// One vocabulary list: its name, and the enum whose enumerators it names.
// The vocabulary block consists of several lists, each named by name.
template <typename T>
struct VocabularyList {
    using type = T;
    std::string_view name;
};

// The lists in the manifest's vocabulary block. A label is a key whose value is one name from a fixed set, such as a
// channel's "status"; its list names every value it can hold (channel_status lists every ChannelStatus).
inline constexpr std::tuple k_vocabulary_lists{
    VocabularyList<tt::ARCH>{"arch"},
    VocabularyList<FabricConfig>{"fabric_config"},
    VocabularyList<FabricReliabilityMode>{"reliability_mode"},
    VocabularyList<FabricTensixConfig>{"tensix_config"},
    VocabularyList<FabricUDMMode>{"udm_mode"},
    VocabularyList<FabricManagerMode>{"fabric_manager_mode"},
    VocabularyList<Topology>{"fabric_topology"},
    VocabularyList<CreditBacking>{"credit_backing"},
    VocabularyList<ZPortRole>{"z_port_role"},
    VocabularyList<EdgeCapability>{"edge_capability"},
    VocabularyList<FieldCategory>{"field_category"},
    VocabularyList<ChannelStatus>{"channel_status"},
    VocabularyList<tt::tt_metal::DataMovementProcessor>{"erisc_processor"},
    VocabularyList<tt::tt_metal::KernelBuildOptLevel>{"kernel_opt_level"},
    VocabularyList<IntermeshVCMode>{"intermesh_vc_mode"},
    VocabularyList<MultiSampleRole>{"multi_sample_role"},
    VocabularyList<StreamRole>{"stream_role"},
    VocabularyList<ScratchRole>{"scratch_role"},
    VocabularyList<eth_chan_directions>{"eth_chan_direction"},
    VocabularyList<FabricEriscDatamoverConfig::NocCmdBuf>{"noc_cmd_buf"},
};

}  // namespace tt::tt_fabric::manifest
