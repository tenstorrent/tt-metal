// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"

#include "internal/tt-1xx/risc_common.h"
#include "internal/ethernet/dataflow_api.h"
#include "edm_fabric_utils.hpp"
#include "fabric_edm_packet_header_validate.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "fabric_stream_regs.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "hostdevcommon/fabric_common.h"
#include "edm_fabric_flow_control_helpers.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_stream_regs.hpp"
#include "api/alignment.h"
#include "api/debug/assert.h"
#include "api/dataflow/fabric_connection_binding_token.h"

#include <cstdint>
#include <array>
#include <type_traits>

namespace tt::tt_fabric {

// Metal 2.0 fabric connection bindings (KernelAdvancedOptions::FabricConnectionBinding): each target of a binding owns
// a block of runtime args, [router ethernet channel, teardown semaphore id, buffer index semaphore id], followed on a
// 2D fabric by [destination chip id, destination mesh id].
namespace fabric_connection_binding {
#if defined(ARCH_QUASAR) && defined(IP_VARIANT_HORIZON)
inline constexpr uint32_t kWordsPerTarget = 2;
#elif defined(FABRIC_2D)
inline constexpr uint32_t kWordsPerTarget = 5;
#else
inline constexpr uint32_t kWordsPerTarget = 3;
#endif

// The index of the first runtime arg of target `target_index` of `token`.
constexpr uint32_t target_rta_word(FabricConnectionBindingToken token, uint32_t target_index) {
    return token.rta_word() + (target_index * kWordsPerTarget);
}
// The words of a target that this device leaves unconnected (a mesh neighbour target past the end of a line).
inline constexpr uint32_t kNotConnected = 0xFFFFFFFF;
// Whether target `target_index` of `token` is connected on this device: always, except for a mesh neighbour target that
// the device has no neighbour for (see FabricConnectionsSpec).
inline bool is_connected(FabricConnectionBindingToken token, uint32_t target_index) {
    return get_arg_val<uint32_t>(target_rta_word(token, target_index)) != kNotConnected;
}
}  // namespace fabric_connection_binding

// DATA_CMD_BUF / SYNC_CMD_BUF: the command buffers for payloads and credits, fixed at compile time for a sender that
// owns them (0xFF: chosen at init()).
template <
    bool I_USE_STREAM_REG_FOR_CREDIT_RECEIVE,
    uint8_t EDM_NUM_BUFFER_SLOTS = 0,
    uint8_t VC_ID = 0,
    uint8_t DATA_CMD_BUF = 0xFF,
    uint8_t SYNC_CMD_BUF = 0xFF>
struct WorkerToFabricEdmSenderBase;

// VC0/VC1: connection info read from L1 conn table populated by device-init.
template <bool I_USE_STREAM_REG_FOR_CREDIT_RECEIVE, uint8_t EDM_NUM_BUFFER_SLOTS = 0>
using WorkerToFabricEdmSenderImpl =
    WorkerToFabricEdmSenderBase<I_USE_STREAM_REG_FOR_CREDIT_RECEIVE, EDM_NUM_BUFFER_SLOTS>;

using WorkerToFabricEdmSender = WorkerToFabricEdmSenderImpl<false, 0>;

// VC2: infrastructure connection — addresses passed as runtime args, stream ID 30.
template <bool I_USE_STREAM_REG_FOR_CREDIT_RECEIVE, uint8_t EDM_NUM_BUFFER_SLOTS = 0>
using WorkerToFabricEdmSenderVC2Impl =
    WorkerToFabricEdmSenderBase<I_USE_STREAM_REG_FOR_CREDIT_RECEIVE, EDM_NUM_BUFFER_SLOTS, 2>;

using WorkerToFabricEdmSenderVC2 = WorkerToFabricEdmSenderVC2Impl<false, 0>;

namespace fabric_detail {
template <bool STATEFUL_NOC>
void update_credits_and_slots(WorkerToFabricEdmSender*);
}
/*
 * The WorkerToFabricEdmSenderImpl acts as an adapter between the worker and the EDM, it hides details
 * of the communication between worker and EDM to provide flexibility for the implementation to change
 * over time without kernel updates. Additionally, details for adapter setup w.r.t runtime args is also hidden.
 * The main functionality provided is:
 * - Opening a connection with the EDM
 * - Closing a connection with the EDM
 * - Flow control protocol between worker and EDM
 *
 * ### Flow Control Protocol:
 * The flow control protocol is rd/wr ptr based and is implemented as follows (from the worker's perspective):
 * The adapter has a local write pointer (wrptr) which is used to track the next buffer slot to write to. The adapter
 * also has a local memory slot that holds the remote read pointer (rdptr) of the EDM. The adapter uses the difference
 * between these two pointers (where rdptr trails wrptr) to determine if the EDM has space to accept a new packet.
 *
 * As the adapter writes into the EDM, it updates the local wrptr. As the EDM reads from its local L1 channel buffer,
 * it will notify the worker/adapter (here) by updating the worker remote_rdptr to carry the value of the EDM rdptr.
 */
template <
    bool I_USE_STREAM_REG_FOR_CREDIT_RECEIVE,
    uint8_t EDM_NUM_BUFFER_SLOTS,
    uint8_t VC_ID,
    uint8_t DATA_CMD_BUF,
    uint8_t SYNC_CMD_BUF>
struct WorkerToFabricEdmSenderBase {
    static_assert(VC_ID == 0 || VC_ID == 2, "Only VC_ID 0 and 2 are supported");
    static constexpr bool KEEPS_ROUTER_COORDINATE = DATA_CMD_BUF != 0xFF && SYNC_CMD_BUF != 0xFF;
#if defined(ARCH_BLACKHOLE)
    static constexpr bool SEND_CAN_SKIP_NOC_COUNTERS = noc_mode == DM_DEDICATED_NOC;
#else
    static constexpr bool SEND_CAN_SKIP_NOC_COUNTERS = false;
#endif
    // VC0 reads the pinned sender-channel-0 free-slots stream from connection_interface (its value
    // is the single authority); VC2 reads the aliased VC2 stream.
    static constexpr uint32_t STREAM_ID =
        VC_ID == 2 ? tt::tt_fabric::connection_interface::vc2_sender_free_slots_stream_id
                   : tt::tt_fabric::connection_interface::sender_channel_0_free_slots_stream_id;
    static constexpr bool ENABLE_STATEFUL_WRITE_CREDIT_TO_DOWNSTREAM_EDM =
#if !defined(DEBUG_PRINT_ENABLED) and !defined(WATCHER_ENABLED)
        true;
#else
        false;
#endif
    static constexpr bool USER_DEFINED_NUM_BUFFER_SLOTS = EDM_NUM_BUFFER_SLOTS != 0;
    // Temporary flag to distinguish between worker and EDM users of this adapter until we split it into
    // two separate adapters (they've started diverging quite a bit by now)
    //  --> Not splitting yet though to avoid change conflict issues with some other in flight changes
    static constexpr bool IS_WORKER = !I_USE_STREAM_REG_FOR_CREDIT_RECEIVE;
    static constexpr bool IS_POW2_NUM_BUFFERS = USER_DEFINED_NUM_BUFFER_SLOTS && is_power_of_2(EDM_NUM_BUFFER_SLOTS);
    static constexpr size_t BUFFER_SLOT_PTR_WRAP = EDM_NUM_BUFFER_SLOTS * 2;
    // HACK: Need a way to properly set this up

    WorkerToFabricEdmSenderBase() = default;

    // Builds the sender of the only target of a Metal 2.0 fabric connection binding.
    // precondition: the binding has exactly one target.
    static WorkerToFabricEdmSenderBase build_from_binding(FabricConnectionBindingToken token) {
        static_assert(VC_ID == 0, "A fabric connection binding holds a VC0 worker connection");
        ASSERT(token.num_targets() == 1);
        ASSERT(fabric_connection_binding::is_connected(token, 0));
        std::size_t arg_idx = fabric_connection_binding::target_rta_word(token, 0);
        return build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    }

    // my_core_type identifies the programmable core executing this adapter and selects
    // the core-specific address space used while resolving runtime arguments.
    // sem_args_are_l1_addresses selects whether the teardown and producer-cursor arguments
    // are program-semaphore IDs (default) or L1 addresses supplied directly.
    template <ProgrammableCoreType my_core_type, bool sem_args_are_l1_addresses = false>
    static WorkerToFabricEdmSenderBase build_from_args(std::size_t& arg_idx) {
        constexpr bool is_persistent_fabric = true;
        uint8_t direction;
        uint8_t edm_worker_x;
        uint8_t edm_worker_y;
        uint32_t edm_buffer_base_addr;
        uint8_t num_buffers_per_channel;
        uint32_t edm_l1_sem_id;
        uint32_t edm_connection_handshake_l1_addr;
        uint32_t edm_worker_location_info_addr;
        uint16_t buffer_size_bytes;
        uint32_t edm_copy_of_wr_counter_addr;
        volatile uint32_t* writer_send_sem_addr;
        uint32_t worker_free_slots_stream_id;  // used to update the available buffer slot on the receiving router
                                               // (decrement by 1 from the sending side for each packet)

        // TODO: https://github.com/tenstorrent/tt-metal/issues/24959
        // remove redundant nested constructor to avoid copy
        if constexpr (my_core_type == ProgrammableCoreType::TENSIX && VC_ID == 0) {
            // VC0: connection info is populated into the L1 conn table by device-init;
            // read it by eth channel index.
            tt_l1_ptr tensix_fabric_connections_l1_info_t* connection_info =
                reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
            uint32_t eth_channel = get_arg_val<uint32_t>(arg_idx++);
            const auto conn = &connection_info->read_only[eth_channel];
            const auto aligned_conn = &connection_info->read_write[eth_channel];
            direction = conn->edm_direction;
            edm_worker_x = conn->edm_noc_x;
            edm_worker_y = conn->edm_noc_y;
            edm_buffer_base_addr = conn->edm_buffer_base_addr;
            num_buffers_per_channel = conn->num_buffers_per_channel;
            edm_connection_handshake_l1_addr = conn->edm_connection_handshake_addr;
            edm_worker_location_info_addr = conn->edm_worker_location_info_addr;
            buffer_size_bytes = conn->buffer_size_bytes;
            edm_copy_of_wr_counter_addr = conn->buffer_index_semaphore_id;
            writer_send_sem_addr = reinterpret_cast<volatile uint32_t*>(
                reinterpret_cast<uintptr_t>(&aligned_conn->worker_flow_control_semaphore));
            worker_free_slots_stream_id = static_cast<uint32_t>(conn->worker_free_slots_stream_id);
        } else {
            // VC2 (TENSIX or ETH): addresses are passed directly as runtime args — no L1 conn table.
            // TODO: will be deprecated. currently for ethernet dispatch case
            //       ethernet core need to have same memory mapping as worker
            direction = static_cast<uint8_t>(get_arg_val<uint32_t>(arg_idx++));
            auto edm_worker_xy = WorkerXY::from_uint32(get_arg_val<uint32_t>(arg_idx++));
            edm_worker_x = edm_worker_xy.x;
            edm_worker_y = edm_worker_xy.y;
            edm_buffer_base_addr = get_arg_val<uint32_t>(arg_idx++);
            num_buffers_per_channel = static_cast<uint8_t>(get_arg_val<uint32_t>(arg_idx++));
            edm_l1_sem_id = get_arg_val<uint32_t>(arg_idx++);
            edm_connection_handshake_l1_addr = get_arg_val<uint32_t>(arg_idx++);
            edm_worker_location_info_addr = get_arg_val<uint32_t>(arg_idx++);
            buffer_size_bytes = static_cast<uint16_t>(get_arg_val<uint32_t>(arg_idx++));
            edm_copy_of_wr_counter_addr = get_arg_val<uint32_t>(arg_idx++);
            auto writer_send_sem_id = get_arg_val<uint32_t>(arg_idx++);
            writer_send_sem_addr =
                reinterpret_cast<volatile uint32_t*>(get_semaphore<my_core_type>(writer_send_sem_id));
            worker_free_slots_stream_id = STREAM_ID;
        }

        // DEAD CODE
        // Workers don't have a local stream ID, so we set to a placeholder (unused) value until the worker and EDM
        // codepaths are split
        const StreamId my_fc_stream_channel_id = StreamId{std::numeric_limits<uint32_t>::max()};

        const auto resolve_sem_arg = [](uint32_t arg) -> uintptr_t {
            if constexpr (sem_args_are_l1_addresses) {
                return static_cast<uintptr_t>(arg);
            } else {
                return get_semaphore<my_core_type>(arg);
            }
        };
        const uintptr_t teardown_address = resolve_sem_arg(get_arg_val<uint32_t>(arg_idx++));
        const uintptr_t buffer_index_address = resolve_sem_arg(get_arg_val<uint32_t>(arg_idx++));
        auto worker_teardown_sem_addr = reinterpret_cast<volatile uint32_t* const>(teardown_address);
        const auto worker_buffer_index_semaphore_addr = buffer_index_address;
        return WorkerToFabricEdmSenderBase(
            is_persistent_fabric,
            edm_worker_x,
            edm_worker_y,
            edm_buffer_base_addr,
            num_buffers_per_channel,
            edm_connection_handshake_l1_addr,
            edm_worker_location_info_addr,  // The EDM's location for `EDMChannelWorkerLocationInfo`
            buffer_size_bytes,
            edm_copy_of_wr_counter_addr,
            writer_send_sem_addr,
            worker_teardown_sem_addr,
            worker_buffer_index_semaphore_addr,
            worker_free_slots_stream_id,
            my_fc_stream_channel_id,
            write_reg_cmd_buf,
            write_at_cmd_buf);
    }

    template <ProgrammableCoreType my_core_type = ProgrammableCoreType::ACTIVE_ETH>
    FORCE_INLINE void init(
        bool connected_to_persistent_fabric,
        uint8_t edm_worker_x,
        uint8_t edm_worker_y,
        std::size_t edm_buffer_base_addr,
        uint8_t num_buffers_per_channel,
        std::size_t edm_connection_handshake_l1_id,
        std::size_t edm_worker_location_info_addr,  // The EDM's location for `EDMChannelWorkerLocationInfo`
        uint16_t buffer_size_bytes,
        size_t edm_buffer_index_id,
        volatile uint32_t* const from_remote_buffer_free_slots_ptr,  // For worker to locally track downstream EDM's
                                                                     // read counter. Only used by Worker. Downstream
                                                                     // EDM increments over noc when a slot is freed.
        volatile uint32_t* const worker_teardown_addr,
        uint32_t local_buffer_index_addr,
        uint32_t sender_channel_credits_stream_id,  // To update the downstream EDM's free slots. Sending worker or
                                                    // edm decrements over noc.
        StreamId worker_credits_stream_id,          // To locally track downstream EDM's free slots. Only used by EDM.
                                            // Sending EDM decrements locally. Downstream EDM increments over noc
                                            // when a slot is freed.
        uint8_t data_noc_cmd_buf = write_reg_cmd_buf,
        uint8_t sync_noc_cmd_buf = write_at_cmd_buf) {
        this->edm_buffer_addr = edm_buffer_base_addr;
        this->worker_credits_stream_id = worker_credits_stream_id.get();

        this->edm_buffer_local_free_slots_read_ptr =
            !I_USE_STREAM_REG_FOR_CREDIT_RECEIVE
                ? reinterpret_cast<volatile tt_reg_ptr uint32_t*>(from_remote_buffer_free_slots_ptr)
                : reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                      get_stream_reg_read_addr(this->worker_credits_stream_id));
        this->edm_buffer_remote_free_slots_update_addr = get_stream_reg_write_addr(sender_channel_credits_stream_id);
        this->edm_buffer_local_free_slots_update_ptr =
            !I_USE_STREAM_REG_FOR_CREDIT_RECEIVE
                ? reinterpret_cast<volatile tt_reg_ptr uint32_t*>(from_remote_buffer_free_slots_ptr)
                : reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                      get_stream_reg_write_addr(this->worker_credits_stream_id));
        this->edm_connection_handshake_l1_addr = connected_to_persistent_fabric
                                                     ? edm_connection_handshake_l1_id
                                                     : get_semaphore<my_core_type>(edm_connection_handshake_l1_id);
        ASSERT(is_l1_address(edm_connection_handshake_l1_addr));  // must be a L1 address
        this->edm_worker_location_info_addr = edm_worker_location_info_addr;
        ASSERT(is_l1_address(edm_worker_location_info_addr));  // must be a L1 address
        this->edm_copy_of_wr_counter_addr =
            connected_to_persistent_fabric ? edm_buffer_index_id : get_semaphore<my_core_type>(edm_buffer_index_id);
        ASSERT(is_l1_address(edm_copy_of_wr_counter_addr));  // must be a L1 address
        this->worker_teardown_addr = worker_teardown_addr;
        ASSERT(is_l1_address(reinterpret_cast<size_t>(worker_teardown_addr)));  // must be a L1 address
        // Local landing zone for the SenderChannelProducerCursor block read back in open_start().
        // Must be 16B aligned and own a full 16B slot, so that block read cannot disturb a
        // neighbouring semaphore.
        this->local_producer_cursor_addr = local_buffer_index_addr;
        ASSERT(is_l1_address(local_producer_cursor_addr));  // must be a L1 address
        this->edm_buffer_base_addr = edm_buffer_base_addr;
        this->buffer_size_bytes = buffer_size_bytes;
        this->num_buffers_per_channel = num_buffers_per_channel;
        this->edm_noc_x = edm_worker_x;
        this->edm_noc_y = edm_worker_y;
        if constexpr (KEEPS_ROUTER_COORDINATE) {
            this->router_coordinate.value = noc_coordinate(edm_worker_x, edm_worker_y, get_fabric_worker_noc());
        }
        // A command buffer fixed at compile time holds however the sender is built: build_from_args passes the
        // defaults.
        this->data_noc_cmd_buf = DATA_CMD_BUF != 0xFF ? DATA_CMD_BUF : data_noc_cmd_buf;
        this->sync_noc_cmd_buf = SYNC_CMD_BUF != 0xFF ? SYNC_CMD_BUF : sync_noc_cmd_buf;

        if constexpr (I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            // The EDM is guaranteed to know the number of free slots of the downstream EDM
            // becausen all EDMs are brought up/initialized at the same time
            init_ptr_val(this->worker_credits_stream_id, EDM_NUM_BUFFER_SLOTS);
        }
        if constexpr (USER_DEFINED_NUM_BUFFER_SLOTS) {
            for (size_t i = 0; i < EDM_NUM_BUFFER_SLOTS; ++i) {
                this->edm_buffer_slot_addrs[i] = this->edm_buffer_base_addr + (i * this->buffer_size_bytes);
            }
        }
    }

    template <ProgrammableCoreType my_core_type = ProgrammableCoreType::ACTIVE_ETH>
    FORCE_INLINE WorkerToFabricEdmSenderBase(
        bool connected_to_persistent_fabric,
        uint8_t edm_worker_x,
        uint8_t edm_worker_y,
        std::size_t edm_buffer_base_addr,
        uint8_t num_buffers_per_channel,
        std::size_t edm_connection_handshake_l1_id,
        std::size_t edm_worker_location_info_addr,  // The EDM's location for `EDMChannelWorkerLocationInfo`
        uint16_t buffer_size_bytes,
        size_t edm_buffer_index_id,
        volatile uint32_t* const from_remote_buffer_free_slots_ptr,
        volatile uint32_t* const worker_teardown_addr,
        uint32_t local_buffer_index_addr,
        uint32_t sender_channel_credits_stream_id,
        StreamId worker_credits_stream_id,
        uint8_t data_noc_cmd_buf = write_reg_cmd_buf,
        uint8_t sync_noc_cmd_buf = write_at_cmd_buf) {
        this->init<my_core_type>(
            connected_to_persistent_fabric,
            edm_worker_x,
            edm_worker_y,
            edm_buffer_base_addr,
            num_buffers_per_channel,
            edm_connection_handshake_l1_id,
            edm_worker_location_info_addr,
            buffer_size_bytes,
            edm_buffer_index_id,
            from_remote_buffer_free_slots_ptr,
            worker_teardown_addr,
            local_buffer_index_addr,
            sender_channel_credits_stream_id,
            worker_credits_stream_id,
            data_noc_cmd_buf,
            sync_noc_cmd_buf);
    }

    FORCE_INLINE uint32_t get_num_free_write_slots() const {
        /*
        Without this l1 invalidation `FlowControlAllToAllMeshLowLatency_size_1024_ntype_atomic_inc_ftype_mcast` fabric
        test hangs, while sending packets, waiting for space in the EDM buffer. This is despite disabling the use of the
        l1 data cache. More investigation is needed to discover the underlying issue.
        */
        invalidate_l1_cache();
        if constexpr (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            auto used_slots = this->buffer_slot_write_counter.counter - *this->edm_buffer_local_free_slots_read_ptr;
            return used_slots >= this->num_buffers_per_channel ? 0 : this->num_buffers_per_channel - used_slots;
        } else {
            return get_ptr_val(worker_credits_stream_id);
        }
    }

    // templatized num_slots to let callers implement bubble flow control without runtime overheads.
    template <size_t num_slots = 1>
    FORCE_INLINE bool edm_has_space_for_packet() const {
        return this->get_num_free_write_slots() >= num_slots;
    }

    FORCE_INLINE void wait_for_empty_write_slot() const {
        WAYPOINT("FWSW");
        while (!this->edm_has_space_for_packet<1>());
        WAYPOINT("FWSD");
    }

    FORCE_INLINE void send_payload_blocking(uint32_t cb_id, uint32_t num_pages, uint32_t page_size) {
        send_payload_impl<EDM_IO_BLOCKING_MODE::BLOCKING>(cb_id, num_pages, page_size);
    }
    template <bool posted = false>
    FORCE_INLINE void send_payload_without_header_non_blocking_from_address(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        send_payload_without_header_from_address_impl<EDM_IO_BLOCKING_MODE::NON_BLOCKING, posted>(
            source_address, size_bytes, noc);
    }
    template <bool posted = false>
    FORCE_INLINE void send_payload_flush_blocking_from_address(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        send_payload_from_address_impl<EDM_IO_BLOCKING_MODE::FLUSH_BLOCKING, posted>(source_address, size_bytes, noc);
    }
    template <bool posted = false>
    FORCE_INLINE void send_payload_flush_non_blocking_from_address(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        send_payload_from_address_impl<EDM_IO_BLOCKING_MODE::NON_BLOCKING, posted>(source_address, size_bytes, noc);
    }
    template <bool posted = false>
    FORCE_INLINE void send_payload_blocking_from_address(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        send_payload_from_address_impl<EDM_IO_BLOCKING_MODE::BLOCKING, posted>(source_address, size_bytes, noc);
    }

    /*
     * No CB
     */
    // Does not wait for CB. Assumes caller handles CB data availability
    template <bool posted = false>
    FORCE_INLINE void send_payload_non_blocking_from_address(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        send_payload_from_address_impl<EDM_IO_BLOCKING_MODE::NON_BLOCKING, posted>(source_address, size_bytes, noc);
    }

    // Non-stateful current-slot helper for payload+header pairs.
    // This avoids recomputing the destination EDM slot address for the header write.
    template <bool posted = false>
    FORCE_INLINE void send_current_slot_non_blocking(
        uintptr_t payload_source_l1_addr,
        size_t payload_size_bytes,
        uintptr_t header_source_l1_addr,
        uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(tt::tt_fabric::is_valid(
            *const_cast<PACKET_HEADER_TYPE*>(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(header_source_l1_addr))));

        const uint64_t buffer_address = this->compute_dest_buffer_slot_noc_addr(noc);
        send_chunk_from_address<EDM_IO_BLOCKING_MODE::NON_BLOCKING, posted>(
            payload_source_l1_addr, 1, payload_size_bytes, buffer_address + sizeof(PACKET_HEADER_TYPE), noc);
        send_chunk_from_address<EDM_IO_BLOCKING_MODE::NON_BLOCKING, posted>(
            header_source_l1_addr, 1, sizeof(PACKET_HEADER_TYPE), buffer_address, noc);
        post_send_payload_increment_pointers(noc);
    }

    template <bool posted = false>
    FORCE_INLINE void setup_stateful_send_cmd_bufs(uint8_t noc = get_fabric_worker_noc()) const {
        // In DM_DYNAMIC_NOC, write and write_reg traffic on a worker RISC alias to the same physical cmd buf.
        // Program the state only after generic worker-side NOC setup is complete, and avoid unrelated writes on
        // this RISC while the stateful send loop is active.
        const uint64_t edm_core_noc_addr = get_noc_addr(this->edm_noc_x, this->edm_noc_y, 0, noc);
        ncrisc_noc_write_set_state</*posted=*/posted, /*one_packet=*/false>(
            noc, this->data_noc_cmd_buf, edm_core_noc_addr, 0, NOC_UNICAST_WRITE_VC);

        const uint64_t credit_noc_addr =
            get_noc_addr(this->edm_noc_x, this->edm_noc_y, this->edm_buffer_remote_free_slots_update_addr, noc);
        const uint32_t packed_val = pack_value_for_inc_on_write_stream_reg_write(-1);
        // Keep the credit inline write non-posted for now; only the payload/header transport path is toggled by
        // `posted`.
        noc_inline_dw_write_set_state</*posted=*/false, /*set_val=*/true>(
            credit_noc_addr, packed_val, 0xF, this->sync_noc_cmd_buf, noc, NOC_UNICAST_WRITE_VC);
    }

    template <bool posted = false>
    FORCE_INLINE void send_current_slot_stateful_non_blocking(
        uintptr_t payload_source_l1_addr,
        uint32_t payload_size_bytes,
        uintptr_t header_source_l1_addr,
        uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(tt::tt_fabric::is_valid(
            *const_cast<PACKET_HEADER_TYPE*>(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(header_source_l1_addr))));

        const uint32_t slot_l1_addr = this->current_buffer_slot_l1_addr();
        this->issue_payload_to_current_slot_stateful<posted>(
            slot_l1_addr, payload_source_l1_addr, payload_size_bytes, noc);
        this->issue_header_to_current_slot_stateful<posted>(slot_l1_addr, header_source_l1_addr, noc);
        this->post_send_payload_increment_pointers</*stateful_api=*/true>(noc);
    }

    template <bool posted = false>
    FORCE_INLINE void send_current_slot_stateful_non_blocking_from_address(
        uintptr_t packet_source_l1_addr, uint32_t packet_size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(packet_size_bytes <= this->buffer_size_bytes);
        ASSERT(tt::tt_fabric::is_valid(
            *const_cast<PACKET_HEADER_TYPE*>(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_source_l1_addr))));

        const uint32_t slot_l1_addr = this->current_buffer_slot_l1_addr();
        ncrisc_noc_write_with_state<noc_mode, /*posted=*/posted, /*update_counter=*/true, /*one_packet=*/false>(
            noc, this->data_noc_cmd_buf, to_noc_local_l1_addr(packet_source_l1_addr), slot_l1_addr, packet_size_bytes);
        this->post_send_payload_increment_pointers</*stateful_api=*/true>(noc);
    }

    template <bool posted = false>
    FORCE_INLINE void send_current_slot_stateful_non_blocking_from_address_with_trid(
        uintptr_t packet_source_l1_addr,
        uint32_t packet_size_bytes,
        uint32_t trid,
        uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(packet_size_bytes <= this->buffer_size_bytes);
        ASSERT(tt::tt_fabric::is_valid(
            *const_cast<PACKET_HEADER_TYPE*>(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_source_l1_addr))));

        const uint32_t slot_l1_addr = this->current_buffer_slot_l1_addr();
        noc_async_write_one_packet_with_trid_with_state</*update_counter=*/true, posted>(
            to_noc_local_l1_addr(packet_source_l1_addr),
            slot_l1_addr,
            packet_size_bytes,
            trid,
            this->get_stateful_send_data_noc_cmd_buf(),
            noc);
        this->post_send_payload_increment_pointers</*stateful_api=*/true>(noc);
    }

    // Whether each send command buffer was ready for a command, as the caller last saw them (noc_cmd_buf_ready).
    struct SendCmdBufsStatus {
        bool data_ready;
        bool credit_ready;
    };

    // Aims the send command buffers at this connection's router, then sends as
    // send_current_slot_stateful_non_blocking_from_address_with_trid does. A sender connected to several routers can so
    // use one pair of buffers for all of them, set up once on any connection (setup_stateful_send_cmd_bufs). Needs
    // DATA_CMD_BUF and SYNC_CMD_BUF.
    //
    // `status` must have been read with nothing issued on the buffers since; a buffer it found busy is waited for. A
    // NoC register load takes several cycles and loads that overlap share them, so the caller can read it next to its
    // own NoC status.
    //
    // update_counter = false (Blackhole with a dedicated NoC only) leaves the NoC's software counters to the caller,
    // who adds each send before any write barrier: one write for the packet, posted if `posted`, and one non-posted
    // write for the credit.
    template <bool posted = false, bool update_counter = true>
    FORCE_INLINE void retarget_and_send_current_slot(
        uintptr_t packet_source_l1_addr,
        uint32_t packet_size_bytes,
        uint32_t trid,
        SendCmdBufsStatus status,
        uint8_t noc = get_fabric_worker_noc()) {
        static_assert(KEEPS_ROUTER_COORDINATE, "Fix the send command buffers with DATA_CMD_BUF and SYNC_CMD_BUF");
#if defined(ARCH_BLACKHOLE)
        if constexpr (noc_mode == DM_DEDICATED_NOC) {
            ASSERT(packet_size_bytes <= this->buffer_size_bytes);
            ASSERT(tt::tt_fabric::is_valid(*const_cast<PACKET_HEADER_TYPE*>(
                reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_source_l1_addr))));
            const uint32_t router = this->router_coordinate.value;
            ASSERT(router == noc_coordinate(this->edm_noc_x, this->edm_noc_y, noc));
            const uint8_t data_cmd_buf = this->get_stateful_send_data_noc_cmd_buf();
            const uint8_t credit_cmd_buf = this->get_stateful_send_sync_noc_cmd_buf();
            const uint32_t slot_l1_addr = this->current_buffer_slot_l1_addr();
            // Each buffer is checked once: only this send issues on them.
            if (!status.data_ready) {
                while (!noc_cmd_buf_ready(noc, data_cmd_buf)) {
                }
            }
            noc_cmd_buf_set_ret_addr_coordinate(noc, data_cmd_buf, router);
            ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(noc, data_cmd_buf, trid);
            ncrisc_noc_write_with_state<
                noc_mode,
                /*posted=*/posted,
                /*update_counter=*/update_counter,
                /*one_packet=*/false,
                /*skip_cmdbuf_chk=*/true>(
                noc, data_cmd_buf, to_noc_local_l1_addr(packet_source_l1_addr), slot_l1_addr, packet_size_bytes);
            this->advance_buffer_slot_write_index();
            // Only now: the credit buffer stays busy until the data ahead of its last credit has left, and waiting for
            // it before the write above would keep that write from queueing behind the data.
            if (!status.credit_ready) {
                while (!noc_cmd_buf_ready(noc, credit_cmd_buf)) {
                }
            }
            noc_fast_write_dw_inline_with_state<
                noc_mode,
                /*update_addr_lo=*/true,
                /*update_addr_hi=*/true,
                /*update_val=*/false,
                /*posted=*/false,
                /*update_counter=*/update_counter,
                InlineWriteDst::REG,
                /*skip_cmdbuf_chk=*/true>(
                noc, credit_cmd_buf, 0, this->edm_buffer_remote_free_slots_update_addr, router);
            if constexpr (I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
                increment_local_update_ptr_val(worker_credits_stream_id, -1);
            }
            return;
        }
#endif
        static_assert(
            update_counter || SEND_CAN_SKIP_NOC_COUNTERS, "Only Blackhole with a dedicated NoC can skip the counters");
        this->setup_stateful_send_cmd_bufs<posted>(noc);
        this->send_current_slot_stateful_non_blocking_from_address_with_trid<posted>(
            packet_source_l1_addr, packet_size_bytes, trid, noc);
    }

    FORCE_INLINE uint8_t get_stateful_send_data_noc_cmd_buf() const {
        if constexpr (DATA_CMD_BUF != 0xFF) {
            return DATA_CMD_BUF;
        } else {
            return this->data_noc_cmd_buf;
        }
    }

    static constexpr size_t edm_sender_channel_field_stride_bytes = 16;

    // Advanced usage API:
    // Starts the connection opening process but doesn't wait for the process complete. This avoids waiting
    // for the read barrier to complete before returning, saving some cycles for advanced users.
    // !!! IMPORTANT !!!
    // Must be called alongside (before) open_finish().
    template <
        bool SEND_CREDIT_ADDR = false,
        bool posted = false,
        uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void open_start() {
        const auto dest_noc_addr_coord_only = get_noc_addr(this->edm_noc_x, this->edm_noc_y, 0, WORKER_HANDSHAKE_NOC);

        tt::tt_fabric::EDMChannelWorkerLocationInfo* worker_location_info_ptr =
            reinterpret_cast<tt::tt_fabric::EDMChannelWorkerLocationInfo*>(edm_worker_location_info_addr);

        if constexpr (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            const uint64_t remote_producer_cursor_addr = dest_noc_addr_coord_only | edm_copy_of_wr_counter_addr;
            // Read back the whole SenderChannelProducerCursor block left by the previous producer on
            // this channel. Both fields are full width, so the write index is taken verbatim in
            // open_finish() rather than re-derived from the counter.
            ASSERT(local_producer_cursor_addr % 16 == 0);
            noc_async_read(
                remote_producer_cursor_addr,
                local_producer_cursor_addr,
                sizeof(tt::tt_fabric::SenderChannelProducerCursor),
                WORKER_HANDSHAKE_NOC);

            const uint64_t edm_read_free_slots_or_read_counter_addr =
                dest_noc_addr_coord_only | reinterpret_cast<size_t>(
                                               edm_worker_location_info_addr +
                                               offsetof(tt::tt_fabric::EDMChannelWorkerLocationInfo, edm_read_counter));
            // Read the read/pointer or buffer free slots
            noc_async_read(
                edm_read_free_slots_or_read_counter_addr,
                reinterpret_cast<size_t>(this->edm_buffer_local_free_slots_read_ptr),
                sizeof(uint32_t),  // also want to read the local write counter
                WORKER_HANDSHAKE_NOC);
        }
        const uint64_t dest_edm_location_info_addr =
            dest_noc_addr_coord_only |
            reinterpret_cast<size_t>(
                edm_worker_location_info_addr +
                offsetof(tt::tt_fabric::EDMChannelWorkerLocationInfo, worker_semaphore_address));
        // write the address of our local copy of read counter (that EDM is supposed to update)
        if constexpr (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            noc_inline_dw_write<InlineWriteDst::L1, posted>(
                dest_edm_location_info_addr,
                reinterpret_cast<size_t>(edm_buffer_local_free_slots_update_ptr),
                0xf,
                WORKER_HANDSHAKE_NOC);
        } else {
            noc_inline_dw_write<InlineWriteDst::L1, posted>(
                dest_edm_location_info_addr,
                reinterpret_cast<size_t>(edm_buffer_local_free_slots_update_ptr),
                0xf,
                WORKER_HANDSHAKE_NOC);
        }
        const uint64_t edm_teardown_semaphore_address_address =
            dest_noc_addr_coord_only |
            reinterpret_cast<uint64_t>(&(worker_location_info_ptr->worker_teardown_semaphore_address));
        // Write our local teardown ack address to EDM
        noc_inline_dw_write<InlineWriteDst::L1, posted>(
            edm_teardown_semaphore_address_address,
            reinterpret_cast<size_t>(worker_teardown_addr),
            0xf,
            WORKER_HANDSHAKE_NOC);
        // Write out core noc-xy coord to EDM
        const uint64_t connection_worker_xy_address =
            dest_noc_addr_coord_only | reinterpret_cast<uint64_t>(&(worker_location_info_ptr->worker_xy));
        noc_inline_dw_write<InlineWriteDst::L1, posted>(
            connection_worker_xy_address, WorkerXY(my_x[0], my_y[0]).to_uint32(), 0xf, WORKER_HANDSHAKE_NOC);
    }

    // Advanced usage API:
    // Completes the connection opening process. Induces a read barrier
    // !!! IMPORTANT !!!
    // Must be called alongside (after) open_start().
    template <bool posted = false, uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void open_finish() {
        const uint64_t edm_connection_handshake_noc_addr =
            get_noc_addr(this->edm_noc_x, this->edm_noc_y, edm_connection_handshake_l1_addr, WORKER_HANDSHAKE_NOC);
        noc_async_read_barrier(WORKER_HANDSHAKE_NOC);
        // Order here is important
        // We need to write our read counter value to the register before we signal the EDM
        // As EDM will potentially increment the register as well
        if constexpr (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            // Adopt the previous producer's cursor verbatim. The write index is NOT re-derived as
            // `write_counter % num_buffers`: the counter is free-running and wraps at 2^32, and that
            // derivation only survives the wrap when num_buffers divides 2^32 (i.e. for power-of-two
            // depths only). The router's own cursor is a pure mod-num_buffers counter that never
            // passes through a uint32, so at any other depth the two silently drift apart.
            invalidate_l1_cache();
            const auto* cursor = reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::SenderChannelProducerCursor*>(
                local_producer_cursor_addr);
            // Restores the bound the modulo used to provide implicitly.
            ASSERT(cursor->write_index < this->num_buffers_per_channel);
            this->buffer_slot_write_counter.reset();
            this->buffer_slot_write_counter.counter = cursor->write_counter;
            this->buffer_slot_write_counter.index = BufferIndex{static_cast<uint8_t>(cursor->write_index)};
            this->buffer_slot_index = this->buffer_slot_write_counter.get_buffer_index();
        } else {
            this->buffer_slot_index = BufferIndex(0);
        }

        noc_inline_dw_write<InlineWriteDst::L1, posted>(
            edm_connection_handshake_noc_addr,
            tt::tt_fabric::connection_interface::open_connection_value,
            0xf,
            WORKER_HANDSHAKE_NOC);
        *this->worker_teardown_addr = 0;
        if constexpr (!USER_DEFINED_NUM_BUFFER_SLOTS) {
            this->edm_buffer_addr =
                this->edm_buffer_base_addr + (this->get_buffer_slot_index() * this->buffer_size_bytes);
        }
    }

    // SEND_CREDIT_ADDR: True when the EDM sender is IDLE_ETH (mux) as it doesn't have credits on L1 static address
    //                   or some legacy code which skips connection info copy on Tensix L1 static address
    template <
        bool SEND_CREDIT_ADDR = false,
        bool posted = false,
        uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void open() {
        open_start<SEND_CREDIT_ADDR, posted, WORKER_HANDSHAKE_NOC>();
        open_finish<posted, WORKER_HANDSHAKE_NOC>();
    }

    // Advanced usage API:
    // Starts the connection closing process but doesn't wait for the process to complete. This avoids waiting
    // for the ack from the fabric before returning, saving some cycles for advanced users.
    // !!! IMPORTANT !!!
    // Must be called alongside (before) close_finish().
    template <bool posted = false, uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void close_start() {
        const auto dest_noc_addr_coord_only =
            get_noc_addr(this->edm_noc_x, this->edm_noc_y, 0, WORKER_HANDSHAKE_NOC) & ~(uint64_t)NOC_COORDINATE_MASK;

        // Persist the producer cursor for the next connection on this channel. Only
        // worker-style producers participate in this protocol: the block is read back
        // in open_start()/open_finish() under the same condition.
        if constexpr (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            const uint64_t remote_producer_cursor_addr = dest_noc_addr_coord_only | edm_copy_of_wr_counter_addr;
            noc_inline_dw_write<InlineWriteDst::L1, posted>(
                remote_producer_cursor_addr + offsetof(tt::tt_fabric::SenderChannelProducerCursor, write_counter),
                this->buffer_slot_write_counter.counter,
                0xF,
                WORKER_HANDSHAKE_NOC);
            noc_inline_dw_write<InlineWriteDst::L1, posted>(
                remote_producer_cursor_addr + offsetof(tt::tt_fabric::SenderChannelProducerCursor, write_index),
                static_cast<uint32_t>(this->get_buffer_slot_index()),
                0xF,
                WORKER_HANDSHAKE_NOC);
        } else {
            // Deliberate no-op: stream-reg (EDM-style) producers never read the cursor
            // block in open_start(), so there is nothing to hand off. This must stay a
            // no-op: writing a bare index here (as this branch used to) would leave an
            // incompatible encoding in a word the worker path reads back as a counter.
        }
        const uint64_t dest_edm_connection_state_addr = dest_noc_addr_coord_only | edm_connection_handshake_l1_addr;
        noc_inline_dw_write<InlineWriteDst::L1, posted>(
            dest_edm_connection_state_addr,
            tt::tt_fabric::connection_interface::close_connection_request_value,
            0xF,
            WORKER_HANDSHAKE_NOC);
    }

    // Advanced usage API:
    // Completes the connection closing process. Induces a write barrier
    // !!! IMPORTANT !!!
    // Must be called alongside (after) close_start().
    template <bool posted = false, uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void close_finish() {
        WAYPOINT("FCFW");
        if constexpr (posted) {
            noc_async_posted_writes_flushed(WORKER_HANDSHAKE_NOC);
        }
        noc_async_write_barrier(WORKER_HANDSHAKE_NOC);

        // Need to wait for the ack to teardown notice, from edm
        while (*this->worker_teardown_addr != 1) {
            invalidate_l1_cache();
        }
        WAYPOINT("FCFD");
        *(this->worker_teardown_addr) = 0;
    }

    template <bool posted = false, uint8_t WORKER_HANDSHAKE_NOC = get_fabric_worker_noc()>
    void close() {
        close_start<posted, WORKER_HANDSHAKE_NOC>();
        close_finish<posted, WORKER_HANDSHAKE_NOC>();
    }

    uint32_t edm_buffer_addr;

    std::array<uint32_t, EDM_NUM_BUFFER_SLOTS> edm_buffer_slot_addrs;

    uint32_t worker_credits_stream_id;
    // Local copy of the the free slots on the downstream router
    // Downstream router will increment this when it frees up a slot
    volatile tt_reg_ptr uint32_t* edm_buffer_local_free_slots_read_ptr;
    volatile tt_reg_ptr uint32_t* edm_buffer_local_free_slots_update_ptr;
    size_t edm_buffer_remote_free_slots_update_addr;
    size_t edm_connection_handshake_l1_addr;
    size_t edm_worker_location_info_addr;
    // Note that for persistent (fabric to fabric connections), this only gets read once and actually points to the
    // free slots addr
    size_t edm_copy_of_wr_counter_addr;
    // Worker-local landing zone for the SenderChannelProducerCursor block fetched in open_start().
    uint32_t local_producer_cursor_addr;

    volatile tt_l1_ptr uint32_t* worker_teardown_addr;
    size_t edm_buffer_base_addr;

    BufferIndex buffer_slot_index;

    // WORKER ONLY
    ChannelCounter<EDM_NUM_BUFFER_SLOTS> buffer_slot_write_counter;

    uint16_t buffer_size_bytes;
    uint8_t num_buffers_per_channel;

    // noc location of the edm we are connected to (where packets are sent to)
    uint8_t edm_noc_x;
    uint8_t edm_noc_y;
    // The same location as a command buffer's coordinate register holds it, for retarget_and_send_current_slot. Other
    // senders do not carry it.
    struct RouterCoordinate {
        uint32_t value;
    };
    struct NoRouterCoordinate {};
    [[no_unique_address]] std::conditional_t<KEEPS_ROUTER_COORDINATE, RouterCoordinate, NoRouterCoordinate>
        router_coordinate;

    // the cmd buffer is used for edm-edm path
    uint8_t data_noc_cmd_buf;
    uint8_t sync_noc_cmd_buf;

private:
    template <bool STATEFUL_NOC>
    friend void fabric_detail::update_credits_and_slots(WorkerToFabricEdmSender*);

    static FORCE_INLINE uint32_t noc_coordinate(uint32_t x, uint32_t y, uint8_t noc) {
        return static_cast<uint32_t>(get_noc_addr(x, y, 0, noc) >> NOC_ADDR_COORD_SHIFT);
    }

    FORCE_INLINE uint8_t get_stateful_send_sync_noc_cmd_buf() const {
        if constexpr (SYNC_CMD_BUF != 0xFF) {
            return SYNC_CMD_BUF;
        } else {
            return this->sync_noc_cmd_buf;
        }
    }

    template <bool stateful_api = false, bool enable_deadlock_avoidance = false>
    FORCE_INLINE void update_edm_buffer_free_slots(uint8_t noc = get_fabric_worker_noc()) {
        if constexpr (stateful_api) {
            if constexpr (enable_deadlock_avoidance) {
                noc_inline_dw_write_with_state<true, false, true, false, false, InlineWriteDst::REG>(
                    0,  // val unused
                    this->edm_buffer_remote_free_slots_update_addr,
                    this->sync_noc_cmd_buf,
                    noc);
            } else {
                noc_inline_dw_write_with_state<false, true, false, false, false, InlineWriteDst::REG>(
                    0,  // val unused
                    0,  // addr unused
                    this->sync_noc_cmd_buf,
                    noc);
            }
        } else {
            auto packed_val = pack_value_for_inc_on_write_stream_reg_write(-1);
            const uint64_t noc_sem_addr =
                get_noc_addr(this->edm_noc_x, this->edm_noc_y, this->edm_buffer_remote_free_slots_update_addr, noc);
            noc_inline_dw_write<InlineWriteDst::REG>(noc_sem_addr, packed_val, 0xf, noc);
        }
        if constexpr (I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
            // Write to the atomic increment stream register (write of -1 will subtract 1)
            increment_local_update_ptr_val(worker_credits_stream_id, -1);
        }
    }

    FORCE_INLINE uint8_t get_buffer_slot_index() const { return this->buffer_slot_index.get(); }

    FORCE_INLINE void advance_buffer_slot_write_index() {
        if constexpr (USER_DEFINED_NUM_BUFFER_SLOTS) {
            if (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
                // Mux uses this path
                buffer_slot_write_counter.counter++;
            }
            this->buffer_slot_index = BufferIndex{wrap_increment<EDM_NUM_BUFFER_SLOTS>(this->buffer_slot_index.get())};
        } else {
            if (!I_USE_STREAM_REG_FOR_CREDIT_RECEIVE) {
                buffer_slot_write_counter.counter++;
            }
            // init and open keep the slot address at base + index * size, so the next slot is one stride on, or the
            // base after the last.
            const uint32_t next_index = static_cast<uint32_t>(this->buffer_slot_index.get()) + 1;
            if (next_index == this->num_buffers_per_channel) {
                this->buffer_slot_index = BufferIndex{0};
                this->edm_buffer_addr = this->edm_buffer_base_addr;
            } else {
                this->buffer_slot_index = BufferIndex{static_cast<uint8_t>(next_index)};
                this->edm_buffer_addr += this->buffer_size_bytes;
            }
        }
    }

    FORCE_INLINE uint64_t compute_dest_buffer_slot_noc_addr(uint8_t noc = get_fabric_worker_noc()) const {
        // TODO: Worth it to precompute the full noc addr?
        if constexpr (USER_DEFINED_NUM_BUFFER_SLOTS) {
            return get_noc_addr(
                this->edm_noc_x, this->edm_noc_y, this->edm_buffer_slot_addrs[this->get_buffer_slot_index()], noc);
        } else {
            return get_noc_addr(this->edm_noc_x, this->edm_noc_y, this->edm_buffer_addr, noc);
        }
    }

    FORCE_INLINE uint32_t current_buffer_slot_l1_addr() const {
        if constexpr (USER_DEFINED_NUM_BUFFER_SLOTS) {
            return this->edm_buffer_slot_addrs[this->get_buffer_slot_index()];
        } else {
            return this->edm_buffer_addr;
        }
    }

    template <bool posted = false>
    FORCE_INLINE void issue_payload_to_current_slot_stateful(
        uint32_t slot_l1_addr,
        uintptr_t payload_source_l1_addr,
        uint32_t payload_size_bytes,
        uint8_t noc = get_fabric_worker_noc()) const {
        ncrisc_noc_write_with_state<noc_mode, /*posted=*/posted, /*update_counter=*/true, /*one_packet=*/false>(
            noc,
            this->data_noc_cmd_buf,
            to_noc_local_l1_addr(payload_source_l1_addr),
            slot_l1_addr + sizeof(PACKET_HEADER_TYPE),
            payload_size_bytes);
    }

    template <bool posted = false>
    FORCE_INLINE void issue_header_to_current_slot_stateful(
        uint32_t slot_l1_addr, uintptr_t header_source_l1_addr, uint8_t noc = get_fabric_worker_noc()) {
        ncrisc_noc_write_with_state<noc_mode, /*posted=*/posted, /*update_counter=*/true, /*one_packet=*/false>(
            noc,
            this->data_noc_cmd_buf,
            to_noc_local_l1_addr(header_source_l1_addr),
            slot_l1_addr,
            sizeof(PACKET_HEADER_TYPE));
    }

    template <bool stateful_api = false, bool enable_deadlock_avoidance = false>
    FORCE_INLINE void post_send_payload_increment_pointers(uint8_t noc = get_fabric_worker_noc()) {
        this->update_edm_buffer_free_slots<stateful_api, enable_deadlock_avoidance>(noc);
        this->advance_buffer_slot_write_index();
    }

    template <EDM_IO_BLOCKING_MODE blocking_mode, bool posted = false>
    FORCE_INLINE void send_payload_without_header_from_address_impl(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        uint64_t buffer_address = this->compute_dest_buffer_slot_noc_addr(noc);

        // skip past the first part of the buffer which will be occupied by the packet header
        send_chunk_from_address<blocking_mode, posted>(
            source_address, 1, size_bytes, buffer_address + sizeof(PACKET_HEADER_TYPE), noc);
    }
    template <EDM_IO_BLOCKING_MODE blocking_mode, bool posted = false>
    FORCE_INLINE void send_payload_from_address_impl(
        uintptr_t source_address, size_t size_bytes, uint8_t noc = get_fabric_worker_noc()) {
        uint64_t buffer_address = this->compute_dest_buffer_slot_noc_addr(noc);
        ASSERT(size_bytes <= this->buffer_size_bytes);
        ASSERT(tt::tt_fabric::is_valid(
            *const_cast<PACKET_HEADER_TYPE*>(reinterpret_cast<volatile PACKET_HEADER_TYPE*>(source_address))));
        send_chunk_from_address<blocking_mode, posted>(source_address, 1, size_bytes, buffer_address, noc);
        post_send_payload_increment_pointers(noc);
    }

    template <EDM_IO_BLOCKING_MODE blocking_mode>
    FORCE_INLINE void send_payload_impl(uint32_t cb_id, uint32_t num_pages, uint32_t page_size) {
        uint64_t buffer_address = this->compute_dest_buffer_slot_noc_addr();
        ASSERT(num_pages * page_size <= this->buffer_size_bytes);
        send_chunk<blocking_mode>(cb_id, num_pages, page_size, buffer_address);
        post_send_payload_increment_pointers();
    }
};

namespace fabric_detail{
    template <bool STATEFUL_NOC>
    void update_credits_and_slots(WorkerToFabricEdmSender* conn){
        conn->advance_buffer_slot_write_index();
        conn->update_edm_buffer_free_slots<STATEFUL_NOC>();
    }
} // namespace fabric_detail

}  // namespace tt::tt_fabric
