// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dispatch kernel
//  - receives data in pages from prefetch kernel into the dispatch buffer ring buffer
//  - processes commands with embedded data from the dispatch buffer to write/sync/etc w/ destination
//  - sync w/ prefetcher is via 2 semaphores, page_ready, page_done
//  - page size must be a power of 2
//  - # blocks must evenly divide the dispatch buffer size
//  - dispatch buffer base must be page size aligned

#include "api/dataflow/dataflow_api.h"
#include "internal/dataflow/dataflow_api_addrgen.h"
#include "api/debug/assert.h"
#include "api/debug/dprint.h"
#include "tt_metal/impl/dispatch/kernels/cq_commands.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_common.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_relay.hpp"
#include "tt_metal/impl/dispatch/kernels/realtime_profiler.hpp"
#include "tt_metal/impl/dispatch/kernels/telemetry.hpp"
#include "hostdevcommon/dispatch_telemetry_types.hpp"

#include <array>

// The command queue write interface controls writes to the completion region, host owns the completion region read
// interface Data requests from device and event states are written to the completion region

CQWriteInterface cq_write_interface;

constexpr uintptr_t dispatch_cb_base = DISPATCH_CB_BASE;
constexpr uint32_t dispatch_cb_log_page_size = DISPATCH_CB_LOG_PAGE_SIZE;
constexpr uint32_t dispatch_cb_pages = DISPATCH_CB_PAGES;
constexpr uint32_t my_dispatch_cb_sem_id = MY_DISPATCH_CB_SEM_ID;
constexpr uint32_t upstream_dispatch_cb_sem_id = UPSTREAM_DISPATCH_CB_SEM_ID;
constexpr uint32_t dispatch_d_shutdown_sem_id = DISPATCH_D_SHUTDOWN_SEM_ID;
constexpr uint32_t dispatch_cb_blocks = DISPATCH_CB_BLOCKS;
constexpr uint32_t upstream_sync_sem = UPSTREAM_SYNC_SEM;
constexpr uint32_t command_queue_base_addr = COMMAND_QUEUE_BASE_ADDR;
constexpr uint32_t completion_queue_base_addr = COMPLETION_QUEUE_BASE_ADDR;
constexpr uint32_t completion_queue_size = COMPLETION_QUEUE_SIZE;
constexpr uint32_t downstream_cb_base = DOWNSTREAM_CB_BASE;
constexpr uint32_t downstream_cb_size = DOWNSTREAM_CB_SIZE;
constexpr uint32_t my_downstream_cb_sem_id = MY_DOWNSTREAM_CB_SEM_ID;
constexpr uint32_t downstream_cb_sem_id = DOWNSTREAM_CB_SEM_ID;
constexpr uint32_t split_prefetch = SPLIT_PREFETCH;
constexpr uint32_t prefetch_h_noc_xy = PREFETCH_H_NOC_XY;
constexpr uint32_t prefetch_h_local_downstream_sem_addr = PREFETCH_H_LOCAL_DOWNSTREAM_SEM_ADDR;
constexpr uint32_t prefetch_h_max_credits = PREFETCH_H_MAX_CREDITS;
constexpr uint32_t packed_write_max_unicast_sub_cmds =
    PACKED_WRITE_MAX_UNICAST_SUB_CMDS;  // Number of cores in compute grid
constexpr uintptr_t dispatch_s_sync_sem_base_addr = DISPATCH_S_SYNC_SEM_BASE_ADDR;
constexpr uint32_t max_num_worker_sems = MAX_NUM_WORKER_SEMS;  // maximum number of worker semaphores
constexpr uint32_t mcast_go_signal_addr = MCAST_GO_SIGNAL_ADDR;
constexpr uint32_t mcast_go_ring_size = MCAST_GO_RING_SIZE;
constexpr uint32_t go_done_noc_x = GO_DONE_NOC_X;
constexpr uint32_t go_done_noc_y = GO_DONE_NOC_Y;
constexpr uint32_t distributed_dispatcher = DISTRIBUTED_DISPATCHER;
constexpr uint32_t host_completion_q_wr_ptr = HOST_COMPLETION_Q_WR_PTR;
constexpr uintptr_t dev_completion_q_wr_ptr = DEV_COMPLETION_Q_WR_PTR;
constexpr uintptr_t dev_completion_q_rd_ptr = DEV_COMPLETION_Q_RD_PTR;
constexpr uintptr_t dev_dispatch_progress_ptr = DEV_DISPATCH_PROGRESS_PTR;

constexpr uint32_t first_stream_used = FIRST_STREAM_USED;
constexpr uint32_t completion_counter_offset = COMPLETION_COUNTER_OFFSET;

// fabric mux connection
constexpr uint32_t fabric_header_rb_base = FABRIC_HEADER_RB_BASE;
constexpr uint32_t fabric_header_rb_entries = FABRIC_HEADER_RB_ENTRIES;
constexpr uint32_t my_fabric_sync_status_addr = MY_FABRIC_SYNC_STATUS_ADDR;

constexpr uint8_t fabric_mux_x = FABRIC_MUX_X;
constexpr uint8_t fabric_mux_y = FABRIC_MUX_Y;
constexpr uint8_t fabric_mux_num_buffers_per_channel = FABRIC_MUX_NUM_BUFFERS_PER_CHANNEL;
constexpr size_t fabric_mux_channel_buffer_size_bytes = FABRIC_MUX_CHANNEL_BUFFER_SIZE_BYTES;
constexpr size_t fabric_mux_channel_base_address = FABRIC_MUX_CHANNEL_BASE_ADDRESS;
constexpr size_t fabric_mux_connection_info_address = FABRIC_MUX_CONNECTION_INFO_ADDRESS;
constexpr size_t fabric_mux_connection_handshake_address = FABRIC_MUX_CONNECTION_HANDSHAKE_ADDRESS;
constexpr size_t fabric_mux_flow_control_address = FABRIC_MUX_FLOW_CONTROL_ADDRESS;
constexpr size_t fabric_mux_buffer_index_address = FABRIC_MUX_BUFFER_INDEX_ADDRESS;
constexpr size_t fabric_mux_status_address = FABRIC_MUX_STATUS_ADDRESS;
constexpr size_t fabric_mux_termination_signal_address = FABRIC_MUX_TERMINATION_SIGNAL_ADDRESS;
constexpr size_t worker_credits_stream_id = WORKER_CREDITS_STREAM_ID;

constexpr size_t fabric_worker_flow_control_sem = FABRIC_WORKER_FLOW_CONTROL_SEM;
constexpr size_t fabric_worker_teardown_sem = FABRIC_WORKER_TEARDOWN_SEM;
constexpr size_t fabric_worker_buffer_index_sem = FABRIC_WORKER_BUFFER_INDEX_SEM;

constexpr uint8_t num_hops = static_cast<uint8_t>(NUM_HOPS);

constexpr uint32_t ew_dim = EW_DIM;
constexpr uint32_t to_mesh_id = TO_MESH_ID;

constexpr bool is_2d_fabric = static_cast<bool>(FABRIC_2D);

constexpr uint32_t worker_mcast_grid = WORKER_MCAST_GRID;
constexpr uint32_t num_worker_cores_to_mcast = NUM_WORKER_CORES_TO_MCAST;

constexpr uint32_t is_d_variant = IS_D_VARIANT;
constexpr uint32_t is_h_variant = IS_H_VARIANT;

// The dispatch message entry limit also bounds the number of sub-devices.
static std::array<uint32_t, max_num_worker_sems> workers_per_sub_device = {0};

// Read and store telemetry values via local variables to avoid L1 reads
static uint32_t upstream_blocked_counter = 0;
static uint32_t program_counter = 0;

constexpr bool telemetry_enabled = !DISPATCH_TELEMETRY_DISABLED;
constexpr uint32_t dispatch_telemetry_base = DISPATCH_TELEMETRY_ADDR;
constexpr uintptr_t dispatch_telemetry_control_addr = DISPATCH_TELEMETRY_CONTROL_ADDR;
constexpr uint32_t upstream_blocked_count_addr =
    dispatch_telemetry_base +
    offsetof(tt::tt_metal::dispatch_telemetry_types::DispatchCoreTelemetry, upstream_blocked_count);
constexpr uint32_t upstream_unblocked_count_addr =
    dispatch_telemetry_base +
    offsetof(tt::tt_metal::dispatch_telemetry_types::DispatchCoreTelemetry, upstream_unblocked_count);
using DispatchTelemetryBlockGuard = TelemetryBlockGuard<
    upstream_blocked_count_addr,
    upstream_unblocked_count_addr,
    &upstream_blocked_counter,
    telemetry_enabled>;
volatile tt_l1_ptr tt::tt_metal::dispatch_telemetry_types::DispatchTelemetryControl* dispatch_telemetry_control =
    reinterpret_cast<volatile tt_l1_ptr tt::tt_metal::dispatch_telemetry_types::DispatchTelemetryControl*>(
        l1_uncached_addr(dispatch_telemetry_control_addr));

constexpr uint8_t upstream_noc_index = UPSTREAM_NOC_INDEX;
constexpr uint32_t upstream_noc_xy = uint32_t(NOC_XY_ENCODING(UPSTREAM_NOC_X, UPSTREAM_NOC_Y));
constexpr uint32_t downstream_noc_xy = uint32_t(NOC_XY_ENCODING(DOWNSTREAM_NOC_X, DOWNSTREAM_NOC_Y));
constexpr uint32_t dispatch_s_noc_xy = uint32_t(NOC_XY_ENCODING(DOWNSTREAM_SUBORDINATE_NOC_X, DOWNSTREAM_SUBORDINATE_NOC_Y));
constexpr uint8_t my_noc_index = NOC_INDEX;
constexpr uint32_t my_noc_xy = uint32_t(NOC_XY_ENCODING(MY_NOC_X, MY_NOC_Y));
#if !defined(IS_CQ_DRAM_BACKED) || IS_CQ_DRAM_BACKED == 0
#if defined(NOC_ATT_ENABLED)
#error "ATT fast dispatch requires DRAM-backed command queues: no ATT window maps host memory"
#endif
constexpr uint64_t pcie_noc_xy =
    uint64_t(NOC_XY_PCIE_ENCODING(NOC_X_PHYS_COORD(PCIE_NOC_X), NOC_Y_PHYS_COORD(PCIE_NOC_Y)));
#endif
constexpr uint32_t dispatch_cb_page_size = 1 << dispatch_cb_log_page_size;

constexpr uint32_t completion_queue_end_addr = completion_queue_base_addr + completion_queue_size;
constexpr uint32_t completion_queue_page_size = dispatch_cb_page_size;
constexpr uint32_t completion_queue_log_page_size = dispatch_cb_log_page_size;
constexpr uint32_t completion_queue_size_16B = completion_queue_size >> 4;
constexpr uint32_t completion_queue_page_size_16B = completion_queue_page_size >> 4;
constexpr uint32_t completion_queue_end_addr_16B = completion_queue_end_addr >> 4;
constexpr uint32_t completion_queue_base_addr_16B = completion_queue_base_addr >> 4;
constexpr uint32_t dispatch_cb_size = dispatch_cb_page_size * dispatch_cb_pages;
constexpr uintptr_t dispatch_cb_end = dispatch_cb_base + dispatch_cb_size;
constexpr uint32_t downstream_cb_end = downstream_cb_base + downstream_cb_size;
constexpr uint32_t programmable_core_type_idx = static_cast<uint32_t>(programmable_core_type);

constexpr bool dispatch_s_enabled = dispatch_d_shutdown_sem_id != 0;
// Quasar's NoC barriers don't use the software counters, so there is no write count to hand over to dispatch_s.
#ifndef ARCH_QUASAR
constexpr bool publish_noc_count = !distributed_dispatcher && dispatch_s_enabled;
#endif

// Break buffer into blocks, 1/n of the total (dividing equally)
// Do bookkeeping (release, etc) based on blocks
// Note: due to the current method of release pages, up to 1 block of pages
// may be unavailable to the prefetcher at any time
constexpr uint32_t dispatch_cb_pages_per_block = dispatch_cb_pages / dispatch_cb_blocks;

// Dispatch-core-local L1 region assigned by DispatchMemMap via
// CommandQueueDeviceAddrType::REALTIME_PROFILER_MSG. Address is supplied by host through
// the REALTIME_PROFILER_MSG_ADDR compile-time define; the same value is wired into the
// co-located cq_dispatch_subordinate kernel and the reserved RT-profiler tensix core, so
// all three view the same physical L1. The embedded program_id_fifo is the BRISC
// (producer) / dispatch_s NCRISC (consumer) handoff.
volatile tt_l1_ptr realtime_profiler_msg_t* rt_profiler_msg =
    reinterpret_cast<volatile tt_l1_ptr realtime_profiler_msg_t*>(REALTIME_PROFILER_MSG_ADDR);

static uintptr_t cmd_ptr;  // walks through pages in cb cmd by cmd
static uint32_t downstream_cb_data_ptr = downstream_cb_base;

static uint32_t write_offset[CQ_DISPATCH_MAX_WRITE_OFFSETS];  // added to write address on non-host writes

// Runtime args
static uint32_t my_dev_id;
static uint32_t to_dev_id;
static uint32_t router_direction;
using RelayClientType =
    CQRelayClient<fabric_mux_num_buffers_per_channel, fabric_mux_channel_buffer_size_bytes, fabric_header_rb_base>;

RelayClientType relay_client;

// Release policies are TU-local so we can use the local relay_client instance
struct NocReleasePolicy {
    template <uint8_t noc_idx, uint32_t noc_xy, uint32_t sem_id>
    static FORCE_INLINE void release(uint32_t pages) {
#ifdef ARCH_QUASAR
        fd_semaphore<sem_id, fd_upstream_sem_scope>().up(pages);
#else
        uint32_t sem_addr = get_semaphore<programmable_core_type>(sem_id);
        noc_semaphore_inc(get_noc_addr_helper(noc_xy, sem_addr), pages, noc_idx);
#endif
    }
};

struct RemoteReleasePolicy {
    template <uint8_t noc_idx, uint32_t noc_xy, uint32_t sem_id>
    static FORCE_INLINE void release(uint32_t pages) {
        relay_client.template release_pages<noc_idx, noc_xy, sem_id>(pages);
    }
};

using DispatchReleasePolicy = std::conditional_t<is_h_variant && !is_d_variant, RemoteReleasePolicy, NocReleasePolicy>;

using CBReaderType = CBReaderWithReleasePolicy<
    my_dispatch_cb_sem_id,
    dispatch_cb_log_page_size,
    dispatch_cb_blocks,
    upstream_noc_index,
    upstream_noc_xy,
    upstream_dispatch_cb_sem_id,
    dispatch_cb_pages_per_block,
    dispatch_cb_base,
    DispatchReleasePolicy>;

static CBReaderType dispatch_cb_reader;

// WH BRISC's branch predictor is a 16-entry table indexed by four bits of the branch address (bit 2, bit 3 ^ bit 4,
// bit 5 ^ bit 7, bit 6 ^ bit 8). Every branch that runs owns its entry, and branches that share an entry while both are
// running cost ~2 cycles per execution each, taken or not. A program's dispatch path runs far more than 16 branches, so
// with the predictor on, its speed depends on where code placement happens to put them: unrelated changes moved the
// dispatch benchmarks by up to ~7%. Dispatch therefore runs with the predictor off, where a taken branch costs 2 cycles
// and a not-taken one nothing, wherever the code lands. The hot paths are laid out to fall through (see
// dispatch_loop_d), and BranchPredictionScope turns the predictor back on around tight loops whose few branches can't
// share an entry.
#if defined(ARCH_WORMHOLE) && defined(COMPILE_FOR_BRISC)
#define DISPATCH_BRANCH_PREDICTION_CONTROL 1
static uint32_t branch_prediction_cfg;  // DISABLE_RISC_BP word with BRISC's predictor enabled

FORCE_INLINE void set_branch_prediction(bool enable) {
    volatile tt_reg_ptr uint32_t* cfg = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(TENSIX_CFG_BASE);
    cfg[DISABLE_RISC_BP_Disable_main_ADDR32] =
        enable ? branch_prediction_cfg : (branch_prediction_cfg | DISABLE_RISC_BP_Disable_main_MASK);
}

struct BranchPredictionScope {
    FORCE_INLINE BranchPredictionScope() { set_branch_prediction(true); }
    FORCE_INLINE ~BranchPredictionScope() { set_branch_prediction(false); }
};
#else
struct BranchPredictionScope {};
#endif

constexpr uint32_t packed_write_max_multicast_sub_cmds =
    get_packed_write_max_multicast_sub_cmds(packed_write_max_unicast_sub_cmds);
constexpr uint32_t max_write_packed_large_cmd =
    CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_MAX_SUB_CMDS * sizeof(CQDispatchWritePackedLargeSubCmd) / sizeof(uint32_t);
constexpr uint32_t max_write_packed_cmd =
    packed_write_max_unicast_sub_cmds * sizeof(CQDispatchWritePackedUnicastSubCmd) / sizeof(uint32_t);
constexpr uint32_t l1_cache_elements =
    (max_write_packed_cmd > max_write_packed_large_cmd) ? max_write_packed_cmd : max_write_packed_large_cmd;
constexpr uint32_t l1_cache_elements_rounded =
    ((l1_cache_elements + l1_to_local_cache_copy_chunk - 1) / l1_to_local_cache_copy_chunk) *
    l1_to_local_cache_copy_chunk;
static_assert(
    l1_cache_elements * sizeof(uint32_t) / sizeof(CQDispatchWritePackedLargeUnicastSubCmd) >=
    CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_MAX_SUB_CMDS);

// Used to send go signals asynchronously. Currently unused but this is a prototype for a GoSignalState
// ring buffer that can be used to store and then asynchronously send Go Signals.
struct GoSignalState {
    uint32_t go_signal;
    uint32_t wait_count;
};

extern "C" {
// These variables are used by triage to help report dispatcher state.
volatile uint32_t last_wait_count = 0;
volatile uint32_t last_wait_stream = 0;
constexpr uint32_t stream_addr0 = STREAM_REG_ADDR(0, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX);
constexpr uint32_t stream_addr1 = STREAM_REG_ADDR(1, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX);
constexpr uint32_t stream_width = MEM_WORD_ADDR_WIDTH;
volatile uint32_t last_event;
}

FORCE_INLINE volatile uint32_t* get_cq_completion_read_ptr() {
    return reinterpret_cast<volatile uint32_t*>(l1_uncached_addr(dev_completion_q_rd_ptr));
}

FORCE_INLINE volatile uint32_t* get_cq_completion_write_ptr() {
    return reinterpret_cast<volatile uint32_t*>(l1_uncached_addr(dev_completion_q_wr_ptr));
}

FORCE_INLINE volatile uint32_t* get_dispatch_progress_ptr() {
    return reinterpret_cast<volatile uint32_t*>(l1_uncached_addr(dev_dispatch_progress_ptr));
}

FORCE_INLINE
void completion_queue_reserve_back(uint32_t num_pages) {
    WAYPOINT("QRBW");
    // Transfer pages are aligned
    uint32_t data_size_16B = num_pages * completion_queue_page_size_16B;
    uint32_t completion_rd_ptr_and_toggle;
    uint32_t completion_rd_ptr;
    uint32_t completion_rd_toggle;
    uint32_t available_space;
    do {
        invalidate_l1_cache();
        completion_rd_ptr_and_toggle = *get_cq_completion_read_ptr();
        completion_rd_ptr = completion_rd_ptr_and_toggle & 0x7fffffff;
        completion_rd_toggle = completion_rd_ptr_and_toggle >> 31;
        // Toggles not equal means write ptr has wrapped but read ptr has not
        // so available space is distance from write ptr to read ptr
        // Toggles are equal means write ptr is ahead of read ptr
        // so available space is total space minus the distance from read to write ptr
        available_space =
            completion_rd_toggle != cq_write_interface.completion_fifo_wr_toggle
                ? completion_rd_ptr - cq_write_interface.completion_fifo_wr_ptr
                : (completion_queue_size_16B - (cq_write_interface.completion_fifo_wr_ptr - completion_rd_ptr));
    } while (data_size_16B > available_space);

    WAYPOINT("QRBD");
}

// This fn expects NOC coords to be preprogrammed
// Note that this fn does not increment any counters
FORCE_INLINE
void notify_host_of_completion_queue_write_pointer() {
    uint32_t completion_queue_write_ptr_addr = command_queue_base_addr + host_completion_q_wr_ptr;
    uint32_t completion_wr_ptr_and_toggle =
        cq_write_interface.completion_fifo_wr_ptr | (cq_write_interface.completion_fifo_wr_toggle << 31);
    volatile tt_l1_ptr uint32_t* completion_wr_ptr_addr = get_cq_completion_write_ptr();
    completion_wr_ptr_addr[0] = completion_wr_ptr_and_toggle;
#if defined(ARCH_QUASAR)
    // The NOC write below reads this word from L1, and on Quasar nothing orders a RoCC-issued NOC command after an
    // earlier store. Without the fence it can send the previous write pointer, and the host waits for data forever.
    asm volatile("fence" ::: "memory");
#endif
#if defined(FABRIC_RELAY)
#if defined(IS_CQ_DRAM_BACKED) && IS_CQ_DRAM_BACKED == 1
    uint64_t pcie_noc_xy = get_noc_addr_from_bank_id<true>(DRAM_BACKED_CQ_BANK_ID, 0);
#endif
    noc_async_write_pcie(
        static_cast<uint32_t>(dev_completion_q_wr_ptr), pcie_noc_xy | completion_queue_write_ptr_addr, 4);
#else
    cq_noc_async_write_with_state<CQ_NOC_SnDL>(
        static_cast<uint32_t>(dev_completion_q_wr_ptr), completion_queue_write_ptr_addr, 4);
#endif
}

FORCE_INLINE
void completion_queue_push_back(uint32_t num_pages) {
    // Transfer pages are aligned
    uint32_t push_size_16B = num_pages * completion_queue_page_size_16B;
    cq_write_interface.completion_fifo_wr_ptr += push_size_16B;

    if (cq_write_interface.completion_fifo_wr_ptr >= completion_queue_end_addr_16B) {
        cq_write_interface.completion_fifo_wr_ptr =
            cq_write_interface.completion_fifo_wr_ptr - completion_queue_end_addr_16B + completion_queue_base_addr_16B;
        // Flip the toggle
        cq_write_interface.completion_fifo_wr_toggle = not cq_write_interface.completion_fifo_wr_toggle;
    }

    // Notify host of updated completion wr ptr
    notify_host_of_completion_queue_write_pointer();
}

void process_write_host_h() {
    volatile tt_l1_ptr CQDispatchCmd* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmd*>(cmd_ptr);

    // We will send the cmd back in the first X bytes, this makes the logic of reserving/pushing completion queue
    // pages much simpler since we are always sending writing full pages (except for last page)
    uint64_t wlength = load_aligned<uint64_t>(&cmd->write_linear_host.length);
    bool is_event = cmd->write_linear_host.is_event;
    // DPRINT("process_write_host_h: length {}\n", length);
    uintptr_t data_ptr = cmd_ptr;
#if !defined(FABRIC_RELAY)
#if defined(IS_CQ_DRAM_BACKED) && IS_CQ_DRAM_BACKED == 1
    uint64_t pcie_noc_xy = get_noc_addr_from_bank_id<true>(DRAM_BACKED_CQ_BANK_ID, 0);
#endif
    // Programs NOC_CTRL, the destination coordinate and the PCIe routing bit in one go. The with_state issuers
    // below leave MID alone, so it stays set for the whole command and is cleared once at the end.
    cq_noc_async_write_init_state_pcie(pcie_noc_xy);
#endif
    constexpr uint32_t max_batch_size = ~(dispatch_cb_page_size - 1);
    if (is_event) {
        last_event = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(data_ptr + sizeof(CQDispatchCmd))[0];
    }
    while (wlength != 0) {
        transfer_length_t length = take_transfer_length(wlength, max_batch_size);
        while (length != 0) {
            // Get a page if needed
            uint32_t available_data = dispatch_cb_reader.wait_for_available_data_and_release_old_pages(data_ptr);
            uint32_t xfer_size = (length > available_data) ? available_data : length;
            uint32_t npages = (xfer_size + completion_queue_page_size - 1) / completion_queue_page_size;
            completion_queue_reserve_back(npages);
            uint32_t completion_queue_write_addr = cq_write_interface.completion_fifo_wr_ptr << 4;
            // completion_queue_write_addr will never be equal to completion_queue_end_addr due to
            // completion_queue_push_back wrap logic so we don't need to handle this case explicitly to avoid 0 sized
            // transactions
            if (completion_queue_write_addr + xfer_size > completion_queue_end_addr) {
                uint32_t last_chunk_size = completion_queue_end_addr - completion_queue_write_addr;
#if defined(FABRIC_RELAY)
#if defined(IS_CQ_DRAM_BACKED) && IS_CQ_DRAM_BACKED == 1
                uint64_t pcie_noc_xy = get_noc_addr_from_bank_id<true>(DRAM_BACKED_CQ_BANK_ID, 0);
#endif
                noc_async_write_pcie(
                    static_cast<uint32_t>(data_ptr), pcie_noc_xy | completion_queue_write_addr, last_chunk_size);
#else
                cq_noc_async_write_with_state_any_len(
                    static_cast<uint32_t>(data_ptr), completion_queue_write_addr, last_chunk_size);
                uint32_t num_noc_packets_written = div_up(last_chunk_size, NOC_MAX_BURST_SIZE);
                noc_increment_nonposted_writes_issued(noc_index, num_noc_packets_written);
                noc_increment_nonposted_writes_acked(noc_index, num_noc_packets_written);
#endif
                completion_queue_write_addr = completion_queue_base_addr;
                data_ptr += last_chunk_size;
                length -= last_chunk_size;
                xfer_size -= last_chunk_size;
            }
#if defined(FABRIC_RELAY)
#if defined(IS_CQ_DRAM_BACKED) && IS_CQ_DRAM_BACKED == 1
            uint64_t pcie_noc_xy = get_noc_addr_from_bank_id<true>(DRAM_BACKED_CQ_BANK_ID, 0);
#endif
            noc_async_write_pcie(static_cast<uint32_t>(data_ptr), pcie_noc_xy | completion_queue_write_addr, xfer_size);
#else
            cq_noc_async_write_with_state_any_len(
                static_cast<uint32_t>(data_ptr), completion_queue_write_addr, xfer_size);
            // completion_queue_push_back below will do a write to host, so we add 1 to the number of data packets
            // written
            uint32_t num_noc_packets_written = div_up(xfer_size, NOC_MAX_BURST_SIZE) + 1;
            noc_increment_nonposted_writes_issued(noc_index, num_noc_packets_written);
            noc_increment_nonposted_writes_acked(noc_index, num_noc_packets_written);
#endif

            // This will update the write ptr on device and host
            // We flush to ensure the ptr has been read out of l1 before we update it again
            completion_queue_push_back(npages);

            length -= xfer_size;
            data_ptr += xfer_size;
            noc_async_writes_flushed();
        }
    }
    cmd_ptr = data_ptr;
#if !defined(FABRIC_RELAY)
    noc_async_write_clear_pcie_state(noc_index, NCRISC_WR_CMD_BUF);
#endif
}

void process_exec_buf_end_h() {
    if constexpr (split_prefetch) {
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            get_semaphore<programmable_core_type>(prefetch_h_local_downstream_sem_addr));

        noc_semaphore_inc(
            get_noc_addr_helper(prefetch_h_noc_xy, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sem_addr))),
            prefetch_h_max_credits,
            noc_index);
    }

    cmd_ptr += sizeof(CQDispatchCmd);
}

// Default mechanism rather than fd_upstream_sem_scope: dispatch_h's upstream stage is on another core.
CBWriter<my_downstream_cb_sem_id, 0, 0, 0> dispatch_h_cb_writer{};

// Relay, potentially through the mux/dmux/tunneller path
// Code below sends 1 page worth of data except at the end of a cmd
// This means the downstream buffers are always page aligned, simplifies wrap handling
void relay_to_next_cb(uintptr_t data_ptr, uint64_t wlength) {
    // DPRINT("relay_to_next_cb: data_ptr {} dispatch_cb_reader.cb_fence {} wlength {}\n", data_ptr,
    // dispatch_cb_reader.cb_fence, wlength);

    // First page should be valid since it has the command
    ASSERT(data_ptr <= dispatch_cb_end - dispatch_cb_page_size);
    ASSERT(dispatch_cb_page_size <= dispatch_cb_reader.available_bytes(data_ptr));

    // regular write, inline writes, and atomic writes use different cmd bufs, so we can init state for each
    // TODO: Add support for stateful atomics. We can preserve state once cb_acquire_pages is changed to a free running
    // counter so we would only need to inc atomics downstream
    relay_client.init_write_state_only<my_noc_index, NCRISC_WR_CMD_BUF>(get_noc_addr_helper(downstream_noc_xy, 0));
    relay_client.init_inline_write_state_only<my_noc_index>(get_noc_addr_helper(downstream_noc_xy, 0));

    constexpr uint32_t max_batch_size = ~(dispatch_cb_page_size - 1);
    while (wlength != 0) {
        transfer_length_t length = take_transfer_length(wlength, max_batch_size);
        while (length > 0) {
            ASSERT(downstream_cb_end > downstream_cb_data_ptr);

            dispatch_h_cb_writer.acquire_pages(1);

            uint32_t xfer_size;
            if (length > dispatch_cb_page_size) {
                xfer_size = dispatch_cb_page_size;
            } else {
                xfer_size = length;
            }
            length -= xfer_size;

            // Get a page if needed
            if (xfer_size > dispatch_cb_reader.available_bytes(data_ptr)) {
                dispatch_cb_reader.get_cb_page_and_release_pages(data_ptr, [&](bool will_wrap) {
                    uint32_t orphan_size = dispatch_cb_reader.available_bytes(data_ptr);
                    if (orphan_size != 0) {
                        relay_client.write<my_noc_index, true, NCRISC_WR_CMD_BUF>(
                            data_ptr, get_noc_addr_helper(downstream_noc_xy, downstream_cb_data_ptr), orphan_size);
                        xfer_size -= orphan_size;
                        downstream_cb_data_ptr += orphan_size;
                        if (downstream_cb_data_ptr == downstream_cb_end) {
                            downstream_cb_data_ptr = downstream_cb_base;
                        }
                        if (!will_wrap) {
                            data_ptr += orphan_size;
                        }
                    }
                });
            }

            relay_client.write_atomic_inc_any_len<
                my_noc_index,
                downstream_noc_xy,
                downstream_cb_sem_id,
                true,
                NCRISC_WR_CMD_BUF>(
                data_ptr, get_noc_addr_helper(downstream_noc_xy, downstream_cb_data_ptr), xfer_size, 1);

            data_ptr += xfer_size;
            downstream_cb_data_ptr += xfer_size;
            if (downstream_cb_data_ptr == downstream_cb_end) {
                downstream_cb_data_ptr = downstream_cb_base;
            }
        }
    }

    // Move to next page
    downstream_cb_data_ptr = round_up_pow2(downstream_cb_data_ptr, dispatch_cb_page_size);
    if (downstream_cb_data_ptr == downstream_cb_end) {
        downstream_cb_data_ptr = downstream_cb_base;
    }

    cmd_ptr = data_ptr;
}

void process_write_host_d() {
    volatile tt_l1_ptr CQDispatchCmd* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmd*>(cmd_ptr);
    // Remember: host transfer command includes the command in the payload, don't add it here
    uint64_t length = load_aligned<uint64_t>(&cmd->write_linear_host.length);
    uintptr_t data_ptr = cmd_ptr;

    relay_to_next_cb(data_ptr, length);
}

void relay_write_h() {
    volatile tt_l1_ptr CQDispatchCmdLarge* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmdLarge*>(cmd_ptr);
    uint64_t length = sizeof(CQDispatchCmdLarge) + load_aligned<uint64_t>(&cmd->write_linear.length);
    uintptr_t data_ptr = cmd_ptr;

    relay_to_next_cb(data_ptr, length);
}

void process_exec_buf_end_d() { relay_to_next_cb(cmd_ptr, sizeof(CQDispatchCmd)); }

// Note that for non-paged writes, the number of writes per page is always 1
// This means each noc_write frees up a page
void process_write_linear(uint32_t num_mcast_dests) {
    volatile tt_l1_ptr CQDispatchCmdLarge* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmdLarge*>(cmd_ptr);
    bool multicast = num_mcast_dests > 0;
    if (not multicast) {
        num_mcast_dests = 1;
    }

    uint32_t dst_noc = load_aligned<uint32_t>(&cmd->write_linear.noc_xy_addr);
    uint32_t write_offset_index = cmd->write_linear.write_offset_index;
    uint64_t dst_addr = load_aligned<uint64_t>(&cmd->write_linear.addr) + write_offset[write_offset_index];
    uint64_t length = load_aligned<uint64_t>(&cmd->write_linear.length);
    uintptr_t data_ptr = cmd_ptr + sizeof(CQDispatchCmdLarge);
    // DPRINT("process_write_linear noc_xy:0x{:x} write_offset:{} dst_addr:0x{08x} length:{} data_ptr:0x{08x}\n",
    // dst_noc, write_offset_index, dst_addr, length, data_ptr);
    if (multicast) {
        cq_noc_async_wwrite_init_state<CQ_NOC_sNDl, true>(0, dst_noc, dst_addr, 0, noc_index, num_mcast_dests);
    } else {
        cq_noc_async_wwrite_init_state<CQ_NOC_sNDl, false>(0, dst_noc, dst_addr);
    }

    while (length != 0) {
        // Transfer size is min(remaining_length, data_available_in_cb)
#if defined(FABRIC_RELAY)
        uint32_t available_data = dispatch_cb_reader.available_bytes(data_ptr);
        bool hit_boundary = false;
        if (available_data == 0) {
            available_data = dispatch_cb_reader.get_cb_page_and_release_pages(
                data_ptr, [&](bool /*will_wrap*/) { hit_boundary = true; });
        }
        uint32_t xfer_size = length > available_data ? available_data : length;
        if (hit_boundary) {
            if (multicast) {
                cq_noc_async_wwrite_init_state<CQ_NOC_sNDl, true>(0, dst_noc, dst_addr, 0, noc_index, num_mcast_dests);
            } else {
                cq_noc_async_wwrite_init_state<CQ_NOC_sNDl, false>(0, dst_noc, dst_addr);
            }
        }
#else
        uint32_t available_data = dispatch_cb_reader.wait_for_available_data_and_release_old_pages(data_ptr);
        uint32_t xfer_size = length > available_data ? available_data : length;
#endif
        // This handler owns MID: wwrite_init_state programmed it from the same dst_addr, so reprogramming it
        // per burst is what keeps a destination that crosses 4GB from writing into the previous window.
        cq_noc_async_write_with_state_any_len<
            /*write_last_packet=*/true,
            /*update_counters=*/false,
            CQ_NOC_WAIT,
            NCRISC_WR_CMD_BUF,
            /*flush_last_transfer=*/false,
            CQ_NOC_SEND,
            /*set_ret_mid=*/true>(static_cast<uint32_t>(data_ptr), dst_addr, xfer_size, num_mcast_dests, noc_index);
        // Increment counters based on the number of packets that were written
        uint32_t num_noc_packets_written = div_up(xfer_size, NOC_MAX_BURST_SIZE);
        noc_increment_nonposted_writes_issued(noc_index, num_noc_packets_written);
        noc_increment_nonposted_writes_acked(noc_index, num_mcast_dests * num_noc_packets_written);
        length -= xfer_size;
        data_ptr += xfer_size;
        dst_addr += xfer_size;
    }

    // Clear the host address bits a pinned destination leaves in RET_ADDR_MID. On-chip writes sharing the
    // command buffer do not program MID, so they would inherit them.
    noc_async_write_clear_pcie_state(noc_index, NCRISC_WR_CMD_BUF);

    cmd_ptr = data_ptr;
}

void process_write() {
    volatile tt_l1_ptr CQDispatchCmdLarge* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmdLarge*>(cmd_ptr);
    uint32_t num_mcast_dests = cmd->write_linear.num_mcast_dests;
    process_write_linear(num_mcast_dests);
}

// Deliberately out of line. kernel_main inlines every command handler into one ~11 KB function, so this loop's
// register allocation and placement depend on everything else in it: a couple hundred bytes added anywhere -- a cold
// handler, a telemetry counter -- swings small-page write bandwidth by ~9% in either direction. Isolating the loop
// makes it independent of that. It is free here only because the bank walk below removes enough register pressure
// that the standalone function no longer spills; on its own the isolation cost ~5%.
template <bool is_dram>
__attribute__((noinline)) void process_write_paged() {
    volatile tt_l1_ptr CQDispatchCmd* cmd = reinterpret_cast<volatile tt_l1_ptr CQDispatchCmd*>(cmd_ptr);

    uint32_t page_id = load_aligned<uint16_t>(&cmd->write_paged.start_page);
    uint32_t base_addr = load_aligned<uint32_t>(&cmd->write_paged.base_addr);
    uint32_t page_size = load_aligned<uint32_t>(&cmd->write_paged.page_size);
    uint32_t pages = load_aligned<uint32_t>(&cmd->write_paged.pages);
    uintptr_t data_ptr = cmd_ptr + sizeof(CQDispatchCmd);
    uint32_t write_length = pages * page_size;
    [[maybe_unused]] auto addr_gen =
        TensorAccessor(tensor_accessor::make_interleaved_dspec<is_dram>(), base_addr, page_size);
    uint32_t dst_addr_offset = 0;  // Offset into page.

    // Interleaved pages round-robin the banks, so walking them in page order steps the bank index by one and only
    // advances the in-bank offset when it wraps. TensorAccessor::get_noc_addr instead recovers both from the page id
    // every page, at the cost of two magic-multiply divisions by the bank count.
    //
    // A page occupies a whole allocator-aligned slot in its bank, so the row stride is the page size rounded up to
    // that alignment, not the page size itself. The two differ only for a command whose page size is not already
    // aligned, which no buffer write generates -- EnqueueWriteBuffer sends the aligned page size -- but the command
    // permits, and test_dispatcher sends.
    constexpr uint32_t num_banks = is_dram ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    const uint32_t aligned_page_size =
        align_power_of_2(page_size, interleaved_addr_gen::get_allocator_alignment<is_dram>());
    uint32_t walk_row = interleaved_addr_gen::get_bank_offset_index<is_dram>(page_id);
    uint32_t walk_bank = interleaved_addr_gen::get_bank_index<is_dram>(page_id, walk_row);
    uint32_t walk_row_addr = base_addr + walk_row * aligned_page_size;

    // DPRINT("process_write_paged - pages: {} page_size: {} dispatch_cb_page_size: {}\n", pages, page_size,
    // dispatch_cb_page_size);

    // A page that fits in one packet and starts on a page boundary is written whole, and every such page in a row of
    // available data is the same length. Count them up front and write the run with the transfer length programmed
    // once, which also drops the availability check, both clamps and the partial-page branch from the inner loop.
    // Anything else -- a page larger than a packet, or a page split across the command buffer's data -- falls through
    // to the general path below.
    const bool single_packet_pages = page_size <= NOC_MAX_BURST_SIZE;
    cq_noc_async_write_init_state<CQ_NOC_sndl>(0, 0, 0);

    while (write_length != 0) {
        // Transfer size is min(remaining_length, data_available_in_cb)
        uint32_t available_data = dispatch_cb_reader.wait_for_available_data_and_release_old_pages(data_ptr);

        if (single_packet_pages && dst_addr_offset == 0 && available_data >= page_size) {
            uint32_t run = available_data < write_length ? available_data : write_length;
            BranchPredictionScope branch_prediction;
            noc_write_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_sndL, CQ_NOC_send, CQ_NOC_WAIT, false>(
                noc_index, 0, 0, page_size);
            do {
                uint64_t dst = noc_address_backend::bank_address<is_dram>(
                    walk_bank, walk_row_addr + interleaved_addr_gen::get_bank_offset<is_dram>(walk_bank), noc_index);
                ASSERT(dst == addr_gen.get_noc_addr(page_id, 0));
                cq_noc_async_write_with_state<CQ_NOC_SNDl, CQ_NOC_WAIT, CQ_NOC_SEND, NCRISC_WR_CMD_BUF, true>(
                    static_cast<uint32_t>(data_ptr), dst, page_size);
                page_id++;
                if (++walk_bank == num_banks) {
                    walk_bank = 0;
                    walk_row_addr += aligned_page_size;
                }
                data_ptr += page_size;
                write_length -= page_size;
                run -= page_size;
            } while (run >= page_size);
            continue;
        }

        uint32_t remaining_page_size = page_size - dst_addr_offset;
        uint32_t xfer_size = remaining_page_size > available_data ? available_data : remaining_page_size;
        // Cap the transfer size to the NOC packet size - use of One Packet NOC API (better performance
        // than writing a generic amount of data)
        xfer_size = xfer_size > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : xfer_size;
        uint64_t dst = noc_address_backend::bank_address<is_dram>(
            walk_bank,
            walk_row_addr + interleaved_addr_gen::get_bank_offset<is_dram>(walk_bank) + dst_addr_offset,
            noc_index);
        ASSERT(dst == addr_gen.get_noc_addr(page_id, dst_addr_offset));

        cq_noc_async_write_with_state<CQ_NOC_SNDL, CQ_NOC_WAIT, CQ_NOC_SEND, NCRISC_WR_CMD_BUF, true>(
            static_cast<uint32_t>(data_ptr), dst, xfer_size);
        // If paged write is not completed for a page (dispatch_cb_page_size < page_size) then add offset, otherwise
        // incr page_id.
        if (xfer_size < remaining_page_size) {
            // The above evaluates to: dst_addr_offset + xfer_size < page_size, but this saves a redundant calculation.
            dst_addr_offset += xfer_size;
        } else {
            page_id++;
            dst_addr_offset = 0;
            if (++walk_bank == num_banks) {
                walk_bank = 0;
                walk_row_addr += aligned_page_size;
            }
        }

        write_length -= xfer_size;
        data_ptr += xfer_size;
    }

    cmd_ptr = data_ptr;
}

// Rarely needed CB page handling for the packed-write handlers, out of line and cold. Inlined at every call site it
// spread the handlers' hot code over more of BRISC's 2 KiB, 2-way instruction cache, where hot blocks that land on the
// same set evict each other. Callers first add the writes they've issued to the NoC counters: moving to a new block
// releases the old one once those writes have been sent.

// Gets more pages. Returns the new data pointer, plus (high word) the bytes that were left at the end of a block the
// read pointer wrapped away from.
static __attribute__((noinline, cold)) uint64_t dispatch_cb_get_page(uintptr_t data_ptr) {
    uint32_t orphan_size = 0;
    dispatch_cb_reader.get_cb_page_and_release_pages(data_ptr, [&](bool will_wrap) {
        if (will_wrap) {
            orphan_size = dispatch_cb_reader.available_bytes(data_ptr);
        }
    });
    return (static_cast<uint64_t>(orphan_size) << 32) | data_ptr;
}

constexpr uintptr_t packed_write_sub_cmd_done = 0x80000000;  // L1 addresses never reach bit 31

// A packed write whose data runs past the available pages: gets more pages, first writing the part that is here if the
// next pages start a new block, and then the rest. Returns the new data pointer, with packed_write_sub_cmd_done set if
// it wrote the sub-cmd; otherwise the whole sub-cmd is now available and the caller writes it as usual.
template <bool mcast>
static __attribute__((noinline, cold)) uintptr_t write_packed_across_pages(
    uintptr_t data_ptr, uint64_t dst, uint32_t dst_addr, uint32_t xfer_size, uint32_t stride, uint32_t num_dests) {
    uint32_t orphan_size = 0;
    dispatch_cb_reader.get_cb_page_and_release_pages(data_ptr, [&](bool will_wrap) {
        orphan_size = dispatch_cb_reader.available_bytes(data_ptr);
        if (orphan_size != 0) {
            if constexpr (mcast) {
                noc_async_write_barrier();
            }
            cq_noc_async_write_with_state<CQ_NOC_SNdL>(static_cast<uint32_t>(data_ptr), dst, orphan_size, num_dests);
            noc_increment_nonposted_writes_issued(noc_index, 1);
            noc_increment_nonposted_writes_acked(noc_index, num_dests);
            if (!will_wrap) {
                data_ptr += orphan_size;
            }
        }
    });
    if (orphan_size == 0) {
        return data_ptr;
    }
    // Write the remainder of the transfer. All the remaining contents of the transfer is now available, since the
    // size of a single transfer is at most the CB page size. This write has a different destination address than the
    // default, so we restore the destination address to the start immediately afterwards to avoid the overhead in the
    // common case.
    if constexpr (mcast) {
        noc_async_write_barrier();
    }
    cq_noc_async_write_with_state<CQ_NOC_SnDL>(
        static_cast<uint32_t>(data_ptr), dst_addr + orphan_size, xfer_size - orphan_size, num_dests);
    cq_noc_async_write_with_state<CQ_NOC_snDL, CQ_NOC_WAIT, CQ_NOC_send>(0, dst, xfer_size, num_dests);
    noc_increment_nonposted_writes_issued(noc_index, 1);
    noc_increment_nonposted_writes_acked(noc_index, num_dests);
    return (data_ptr + stride - orphan_size) | packed_write_sub_cmd_done;
}

// Packed write command
// Layout looks like:
//   - CQDispatchCmd struct
//   - count CQDispatchWritePackedSubCmd structs (max 1020)
//   - pad to L1 alignment
//   - count data packets of size size, each L1 aligned
//
// Note that there are multiple size restrictions on this cmd:
//  - all sub_cmds fit in one page
//  - size fits in one page
//
// Since all subcmds all appear in the first page and given the size restrictions
// this command can't be too many pages.  All pages are released at the end
template <bool mcast, typename WritePackedSubCmd>
void process_write_packed(uint32_t flags, uint32_t* l1_cache) {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);

    uint32_t count = load_aligned<uint16_t>(&cmd->write_packed.count);
    ASSERT(count <= (mcast ? packed_write_max_multicast_sub_cmds : packed_write_max_unicast_sub_cmds));
    constexpr uint32_t sub_cmd_size = sizeof(WritePackedSubCmd);
    // Copying in a burst is about a 30% net gain vs reading one value per loop below
    careful_copy_from_l1_to_local_cache<l1_to_local_cache_copy_chunk, l1_cache_elements_rounded, true, true>(
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cmd_ptr + sizeof(CQDispatchCmd)),
        count * sub_cmd_size / sizeof(uint32_t),
        l1_cache);

    uint32_t xfer_size = load_aligned<uint16_t>(&cmd->write_packed.size);
    uint32_t write_offset_index = load_aligned<uint16_t>(&cmd->write_packed.write_offset_index);
    uint32_t dst_addr = load_aligned<uint32_t>(&cmd->write_packed.addr) + write_offset[write_offset_index];

    ASSERT(xfer_size <= dispatch_cb_page_size);

    uintptr_t data_ptr = cmd_ptr + sizeof(CQDispatchCmd) + count * sizeof(WritePackedSubCmd);
    data_ptr = round_up_pow2(data_ptr, L1_ALIGNMENT);
    uint32_t stride =
        (flags & CQ_DISPATCH_CMD_PACKED_WRITE_FLAG_NO_STRIDE) ? 0 : round_up_pow2(xfer_size, L1_ALIGNMENT);
    ASSERT(stride != 0 || data_ptr - cmd_ptr + xfer_size <= dispatch_cb_page_size);

    cq_noc_async_write_init_state<CQ_NOC_snDL, mcast>(0, dst_addr, xfer_size);

    // DPRINT("dispatch_write_packed: xfer_size {} stride {} data_ptr 0x{:08x} count {} dst_addr 0x{:08x}\n",
    // xfer_size, stride, data_ptr, count, dst_addr);
    uint32_t writes = 0;
    uint32_t mcasts = 0;
    auto wait_for_barrier = [&]() {
        if (!mcast) {
            return;
        }
        noc_increment_nonposted_writes_issued(noc_index, writes);
        noc_increment_nonposted_writes_acked(noc_index, mcasts);
        writes = 0;
        mcasts = 0;
        // Workaround mcast path reservation hangs by always waiting for a write
        // barrier before doing an mcast that isn't linked to a previous mcast.
#ifdef TRACE_WRITE_BARRIERS
        DeviceZoneScopedN("noc_async_write_barrier");
#endif
        noc_async_write_barrier();
    };
    WritePackedSubCmd* sub_cmd_ptr = (WritePackedSubCmd*)l1_cache;
    if constexpr (mcast) {
        while (count != 0) {
            uint32_t dst_noc = sub_cmd_ptr->noc_xy_addr;
            uint32_t num_dests = mcast ? ((CQDispatchWritePackedMulticastSubCmd*)sub_cmd_ptr)->num_mcast_dests : 1;
            sub_cmd_ptr++;
            uint64_t dst;
            if constexpr (mcast) {
                dst = cq_mcast_noc_addr(dst_noc, dst_addr);
            } else {
                dst = get_noc_addr_helper(dst_noc, dst_addr);
            }
            // Get a page if needed
            if (xfer_size > dispatch_cb_reader.available_bytes(data_ptr)) {
                noc_increment_nonposted_writes_issued(noc_index, writes);
                noc_increment_nonposted_writes_acked(noc_index, mcasts);
                writes = 0;
                mcasts = 0;
                data_ptr = write_packed_across_pages<mcast>(data_ptr, dst, dst_addr, xfer_size, stride, num_dests);
                if (data_ptr & packed_write_sub_cmd_done) {
                    data_ptr &= ~packed_write_sub_cmd_done;
                    count--;
                    continue;
                }
            }

            wait_for_barrier();
            cq_noc_async_write_with_state<CQ_NOC_SNdl>(static_cast<uint32_t>(data_ptr), dst, xfer_size, num_dests);
            writes++;
            mcasts += num_dests;

            count--;
            data_ptr += stride;
        }

    } else {
        // Unicast only: the same run loop for multicast measured 3-4% slower on the crta/cb/sem dispatch benchmarks.
        constexpr uint32_t num_dests = 1;
        WritePackedSubCmd* const sub_cmd_end = sub_cmd_ptr + count;
        auto write_sub_cmd = [&]() {
            uint64_t dst = get_noc_addr_helper(sub_cmd_ptr->noc_xy_addr, dst_addr);
            sub_cmd_ptr++;
            wait_for_barrier();
            cq_noc_async_write_with_state<CQ_NOC_SNdl>(static_cast<uint32_t>(data_ptr), dst, xfer_size, num_dests);
        };
        while (sub_cmd_ptr != sub_cmd_end) {
            // Sub-cmds whose data is already wholly available are written in a run that checks nothing but the command
            // buffer. Keeping that loop to two branches (the buffer wait and its own exit) is what makes it fast at any
            // placement: with the page-boundary check and a count test also inside it, BRISC's branch predictor aliased
            // them with the back edge at some code addresses, costing ~4-6 cycles per write depending on where
            // unrelated code changes happened to leave this loop.
            uint32_t available = dispatch_cb_reader.available_bytes(data_ptr);
            if (xfer_size <= available) {
                WritePackedSubCmd* run_start = sub_cmd_ptr;
                // Two branches an odd number of instructions apart: they can't share a predictor entry wherever the
                // loop lands, so it runs with prediction on.
                BranchPredictionScope branch_prediction;
                if (stride == 0) {
                    do {
                        write_sub_cmd();
                    } while (sub_cmd_ptr != sub_cmd_end);
                } else {
                    // The run ends at the last sub-cmd, or at the last one whose data ends within what is available.
                    uintptr_t last = data_ptr + (sub_cmd_end - sub_cmd_ptr - 1) * stride;
                    uintptr_t limit = data_ptr + (available - xfer_size);
                    if (last < limit) {
                        limit = last;
                    }
                    do {
                        write_sub_cmd();
                        data_ptr += stride;
                    } while (data_ptr <= limit);
                }
                writes += sub_cmd_ptr - run_start;
                mcasts += sub_cmd_ptr - run_start;
                continue;
            }

            // The next sub-cmd's data runs past the available pages.
            noc_increment_nonposted_writes_issued(noc_index, writes);
            noc_increment_nonposted_writes_acked(noc_index, mcasts);
            writes = 0;
            mcasts = 0;
            data_ptr = write_packed_across_pages<false>(
                data_ptr, get_noc_addr_helper(sub_cmd_ptr->noc_xy_addr, dst_addr), dst_addr, xfer_size, stride, 1);
            if (data_ptr & packed_write_sub_cmd_done) {
                data_ptr &= ~packed_write_sub_cmd_done;
                sub_cmd_ptr++;
            }
        }
    }
    noc_increment_nonposted_writes_issued(noc_index, writes);
    noc_increment_nonposted_writes_acked(noc_index, mcasts);

    cmd_ptr = data_ptr;
}

// This routine below can be implemented to either prefetch sub_cmds into local memory or leave them in L1
// Prefetching into local memory limits the number of sub_cmds (used as kernel writes) in one cmd
// Leaving in L1 limits the number of bytes of data in one cmd (whole command must fit in CB)
//
// The code below prefetches sub_scmds into local cache because:
//  - it is likely faster (not measured yet, but base based on write_packed)
//  - allows pages to be released as they are processed (since prefetcher won't overwrite the sub-cmds)
//  - can presently handle 36 subcmds, or 7 5-processor kernels
// Without prefetching:
//  - cmd size is limited to CB size which is 128K and may go to 192K
//  - w/ 4K kernel binaries, 192K is 9 5-processor kernels, 128K is 6
//  - utilizing the full space creates a full prefetcher stall as all memory is tied up
//  - so a better practical full size is 3-4 full sets of 4K kernel binaries
// May eventually want a separate implementation for tensix vs eth dispatch
void process_write_packed_large(uint32_t* l1_cache) {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);

    uint32_t count = load_aligned<uint16_t>(&cmd->write_packed_large.count);
    ASSERT(count <= CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_MAX_SUB_CMDS);
    uint32_t alignment = load_aligned<uint16_t>(&cmd->write_packed_large.alignment);
    uint32_t write_offset_index = load_aligned<uint16_t>(&cmd->write_packed_large.write_offset_index);
    uint32_t local_write_offset = write_offset[write_offset_index];
    uintptr_t data_ptr = cmd_ptr + sizeof(CQDispatchCmd) + count * sizeof(CQDispatchWritePackedLargeSubCmd);
    data_ptr = round_up_pow2(data_ptr, L1_ALIGNMENT);

    constexpr uint32_t sub_cmd_size = sizeof(CQDispatchWritePackedLargeSubCmd);
    careful_copy_from_l1_to_local_cache<l1_to_local_cache_copy_chunk, l1_cache_elements_rounded, true, true>(
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cmd_ptr + sizeof(CQDispatchCmd)),
        count * sub_cmd_size / sizeof(uint32_t),
        l1_cache);

    uint32_t writes = 0;
    // Acks for writes already counted as issued but not yet added to the acked counter.
    uint32_t mcasts = 0;
    CQDispatchWritePackedLargeSubCmd* sub_cmd_ptr = (CQDispatchWritePackedLargeSubCmd*)l1_cache;

    bool init_state = true;
    bool must_barrier = true;
    while (count != 0) {
        uint32_t dst_addr = sub_cmd_ptr->addr + local_write_offset;
        // CQDispatchWritePackedLargeSubCmd always stores length - 1, so add 1 to get the actual length
        // This avoids the need to handle the special case where 65536 bytes overflows to 0
        uint32_t length = sub_cmd_ptr->length_minus1 + 1;
        uint32_t num_dests = sub_cmd_ptr->num_mcast_dests;
        uint32_t pad_size = align_power_of_2(length, alignment) - length;
        uint32_t unlink = sub_cmd_ptr->flags & CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_FLAG_UNLINK;
        auto wait_for_barrier = [&]() {
            if (!must_barrier) {
                return;
            }
            noc_increment_nonposted_writes_issued(noc_index, writes);
            noc_increment_nonposted_writes_acked(noc_index, mcasts + num_dests * writes);
            mcasts = 0;
            writes = 0;
            // Workaround mcast path reservation hangs by always waiting for a write
            // barrier before doing an mcast that isn't linked to a previous mcast.
#ifdef TRACE_WRITE_BARRIERS
            DeviceZoneScopedN("noc_async_write_barrier");
#endif
            noc_async_write_barrier();
        };

        // Only re-init state after we have unlinked the last transaction
        // Otherwise we assume NOC coord hasn't changed
        // TODO: If we are able to send 0 length txn to unset link, we don't need a flag and can compare dst_noc to prev
        // to determine linking
        if (init_state) {
            uint32_t dst_noc = sub_cmd_ptr->noc_xy_addr;
            cq_noc_async_write_init_state<CQ_NOC_sNdl, true, true>(0, cq_mcast_noc_addr(dst_noc, dst_addr));
            must_barrier = true;
        }

        sub_cmd_ptr++;

        while (length != 0) {
            // More data needs to be written, but we've exhausted the CB. Acquire more pages.
            if (dispatch_cb_reader.available_bytes(data_ptr) == 0) {
                // Account for the writes issued so far before moving on, which may release this block.
                noc_increment_nonposted_writes_issued(noc_index, writes);
                mcasts += num_dests * writes;
                writes = 0;
                data_ptr = static_cast<uint32_t>(dispatch_cb_get_page(data_ptr));
            }
            // Transfer size is min(remaining_length, data_available_in_cb)
            uint32_t available_data = dispatch_cb_reader.available_bytes(data_ptr);
            uint32_t xfer_size;
            if (length > available_data) {
                xfer_size = available_data;
                wait_for_barrier();
                cq_noc_async_write_with_state_any_len(static_cast<uint32_t>(data_ptr), dst_addr, xfer_size, num_dests);
                must_barrier = false;
            } else {
                xfer_size = length;
                if (unlink) {
                    wait_for_barrier();
                    uint32_t rem_xfer_size = cq_noc_async_write_with_state_any_len<false>(
                        static_cast<uint32_t>(data_ptr), dst_addr, xfer_size, num_dests);
                    // Unset Link flag
                    cq_noc_async_write_init_state<CQ_NOC_sndl, true, false>(0, 0, 0, num_dests, noc_index);
                    uint32_t data_offset = xfer_size - rem_xfer_size;
                    cq_noc_async_write_with_state<CQ_NOC_SnDL, CQ_NOC_wait>(
                        static_cast<uint32_t>(data_ptr + data_offset),
                        dst_addr + data_offset,
                        rem_xfer_size,
                        num_dests);
                    // Later writes must barrier, but the `must_barrier = true` in the `if (init_state)` block above
                    // will see to that.
                } else {
                    wait_for_barrier();
                    cq_noc_async_write_with_state_any_len(
                        static_cast<uint32_t>(data_ptr), dst_addr, xfer_size, num_dests);
                    must_barrier = false;
                }
            }
            writes += div_up(xfer_size, NOC_MAX_BURST_SIZE);
            length -= xfer_size;
            data_ptr += xfer_size;
            dst_addr += xfer_size;
        }

        init_state = unlink;

        noc_increment_nonposted_writes_issued(noc_index, writes);
        mcasts += num_dests * writes;
        writes = 0;

        // Handle padded size and potential wrap
        if (pad_size > dispatch_cb_reader.available_bytes(data_ptr)) {
            uint64_t page = dispatch_cb_get_page(data_ptr);
            data_ptr = static_cast<uint32_t>(page);
            pad_size -= static_cast<uint32_t>(page >> 32);
        }
        data_ptr += pad_size;

        count--;
    }
    noc_increment_nonposted_writes_acked(noc_index, mcasts);

    cmd_ptr = data_ptr;
}

// Unicast variant of packed large write with uint32_t length and discard support
void process_write_packed_large_unicast(uint32_t* l1_cache) {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);

    uint32_t count = load_aligned<uint16_t>(&cmd->write_packed_large_unicast.count);
    ASSERT(count <= CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_MAX_SUB_CMDS);
    uint32_t alignment = load_aligned<uint16_t>(&cmd->write_packed_large_unicast.alignment);
    uint32_t write_offset_index = load_aligned<uint16_t>(&cmd->write_packed_large_unicast.write_offset_index);
    uint32_t local_write_offset = write_offset[write_offset_index];
    uintptr_t data_ptr = cmd_ptr + sizeof(CQDispatchCmd) + count * sizeof(CQDispatchWritePackedLargeUnicastSubCmd);
    data_ptr = round_up_pow2(data_ptr, L1_ALIGNMENT);

    constexpr uint32_t sub_cmd_size = sizeof(CQDispatchWritePackedLargeUnicastSubCmd);
    careful_copy_from_l1_to_local_cache<l1_to_local_cache_copy_chunk, l1_cache_elements_rounded, true, true>(
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cmd_ptr + sizeof(CQDispatchCmd)),
        count * sub_cmd_size / sizeof(uint32_t),
        l1_cache);

    CQDispatchWritePackedLargeUnicastSubCmd* sub_cmd_ptr = (CQDispatchWritePackedLargeUnicastSubCmd*)l1_cache;

    while (count != 0) {
        uint32_t dst_addr = sub_cmd_ptr->addr;
        uint32_t length = sub_cmd_ptr->length;
        uint32_t pad_size = align_power_of_2(length, alignment) - length;

        // Check if this is a discard transaction
        bool is_discard = (dst_addr == CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_ADDR_DISCARD);

        if (!is_discard) {
            // Normal unicast write
            dst_addr += local_write_offset;
            uint32_t dst_noc = sub_cmd_ptr->noc_xy_addr;

            while (length != 0) {
                // More data needs to be written, but we've exhausted the CB. Acquire more pages.
                uint32_t available_data = dispatch_cb_reader.wait_for_available_data_and_release_old_pages(data_ptr);

                // Transfer size is min(remaining_length, data_available_in_cb)
                uint32_t xfer_size = (length > available_data) ? available_data : length;

                noc_async_write(static_cast<uint32_t>(data_ptr), get_noc_addr_helper(dst_noc, dst_addr), xfer_size);

                length -= xfer_size;
                data_ptr += xfer_size;
                dst_addr += xfer_size;
            }
        } else {
            // Discard: skip data without issuing NOC write
            uint32_t remaining_length = length;
            while (remaining_length != 0) {
                uint32_t available_data = dispatch_cb_reader.wait_for_available_data_and_release_old_pages(data_ptr);

                uint32_t skip_size = (remaining_length > available_data) ? available_data : remaining_length;

                data_ptr += skip_size;
                remaining_length -= skip_size;
            }
        }

        // Handle padded size and potential wrap
        if (pad_size > dispatch_cb_reader.available_bytes(data_ptr)) {
            uint64_t page = dispatch_cb_get_page(data_ptr);
            data_ptr = static_cast<uint32_t>(page);
            pad_size -= static_cast<uint32_t>(page >> 32);
        }
        data_ptr += pad_size;

        sub_cmd_ptr++;
        count--;
    }

    cmd_ptr = data_ptr;
}

static uintptr_t process_debug_cmd(uintptr_t cmd_ptr) {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    return cmd_ptr + load_aligned<uint32_t>(&cmd->debug.stride);
}

FORCE_INLINE
uint32_t stream_wrap_ge(uint32_t a, uint32_t b) {
    constexpr uint32_t shift = 32 - MEM_WORD_ADDR_WIDTH;
    // Careful below: have to take the signed diff for 2s complement to handle the wrap
    // Below relies on taking the diff first then the compare to move the wrap
    // to 2^31 away
    int32_t diff = a - b;
    return (diff << shift) >= 0;
}

FORCE_INLINE void wait_worker_completion(uint32_t stream, uint32_t wait_count) {
#ifdef ARCH_QUASAR
    while (!wrap_ge(*worker_completion_sem_addr(stream, first_stream_used, completion_counter_offset), wait_count)) {
    }
#else
    while (!stream_wrap_ge(NOC_STREAM_READ_REG(stream, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX), wait_count)) {
    }
#endif
}

static void process_wait() {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    auto flags = cmd->wait.flags;

    uint32_t barrier = flags & CQ_DISPATCH_CMD_WAIT_FLAG_BARRIER;
    uint32_t notify_prefetch = flags & CQ_DISPATCH_CMD_WAIT_FLAG_NOTIFY_PREFETCH;
    uint32_t clear_stream = flags & CQ_DISPATCH_CMD_WAIT_FLAG_CLEAR_STREAM;
    uint32_t clear_memory = flags & CQ_DISPATCH_CMD_WAIT_FLAG_CLEAR_MEMORY;
    uint32_t wait_memory = flags & CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_MEMORY;
    uint32_t wait_stream = flags & CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_STREAM;
    uint32_t count = load_aligned<uint32_t>(&cmd->wait.count);
    uint32_t stream = load_aligned<uint16_t>(&cmd->wait.stream);

    if (barrier) {
        // DPRINT("dispatch barrier\n");
#ifdef TRACE_WRITE_BARRIERS
        DeviceZoneScopedN("noc_async_write_barrier");
#endif
        noc_async_write_barrier();
    }

    WAYPOINT("PWW");
    uint32_t heartbeat = 0;
    if (wait_memory) {
        uintptr_t addr = load_aligned<uint32_t>(&cmd->wait.addr);
        // Worker completion counter, incremented by workers with a NoC atomic.
        volatile tt_l1_ptr uint32_t* sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_uncached_addr(addr));
        // DPRINT("DISPATCH WAIT 0x{:08x} count {}\n", addr, count);
        do {
            invalidate_l1_cache();
            IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
        } while (!wrap_ge(*sem_addr, count));
    }
    if (wait_stream) {
        last_wait_count = count;
        last_wait_stream = stream;
#ifdef ARCH_QUASAR
        // The stream index names this CQ's L1 worker completion counter for the sub-device.
        volatile uint32_t* sem_addr = worker_completion_sem_addr(stream, first_stream_used, completion_counter_offset);
        while (!wrap_ge(*sem_addr, count));
#else
        volatile uint32_t* sem_addr = reinterpret_cast<volatile uint32_t*>(
            static_cast<uintptr_t>(STREAM_REG_ADDR(stream, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX)));
        do {
            IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
        } while (!stream_wrap_ge(*sem_addr, count));
#endif
    }
    WAYPOINT("PWD");

#ifdef ARCH_QUASAR
    if (clear_stream) {
        *worker_completion_sem_addr(stream, first_stream_used, completion_counter_offset) = 0;
    }
#else
    if (clear_stream) {
        // DEVICE_PRINT("DISPATCH WAIT CLEAR STREAM 0x{:08x} count {}\n", stream, count);
        static uint32_t local_worker_stream_reset_update = 0;
        volatile uint32_t* sem_addr = reinterpret_cast<volatile uint32_t*>(
            static_cast<uintptr_t>(STREAM_REG_ADDR(stream, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX)));
        uint32_t neg_sem_val = -(*sem_addr);
        NOC_STREAM_WRITE_REG(
            stream,
            STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE_REG_INDEX,
            neg_sem_val << REMOTE_DEST_BUF_WORDS_FREE_INC);
        if constexpr (telemetry_enabled) {
            dispatch_telemetry_control->worker_stream_reset_update = ++local_worker_stream_reset_update;
        }
    }
#endif
    if (clear_memory) {
        uintptr_t addr = load_aligned<uint32_t>(&cmd->wait.addr);
        // Same counter as above; a cached store here would race the workers' atomics.
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_uncached_addr(addr)) = 0;
    }
    if (notify_prefetch) {
#ifdef ARCH_QUASAR
        fd_semaphore<upstream_sync_sem, fd_upstream_sem_scope>().up(1);
#else
        noc_semaphore_inc(
            get_noc_addr_helper(upstream_noc_xy, get_semaphore<programmable_core_type>(upstream_sync_sem)),
            1,
            upstream_noc_index);
#endif
    }

    cmd_ptr += sizeof(CQDispatchCmd);
}

static void process_delay_cmd() {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    uint32_t count = load_aligned<uint32_t>(&cmd->delay.delay);
    for (volatile uint32_t i = 0; i < count; i++);
    cmd_ptr += sizeof(CQDispatchCmd);
}

FORCE_INLINE
void process_go_signal_mcast_cmd() {
#if defined(ARCH_QUASAR) && defined(FDS_SIGNALLING)
    // FDS go is issued by dispatch_s. A SEND_GO_SIGNAL here means the command was mis-routed to dispatch_d; abort
    // rather than NOC-multicast a second go.
    ASSERT(0);
#endif
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    uint32_t stream = load_aligned<uint32_t>(&cmd->mcast.wait_stream);
    // The go signal embedded in the command does not meet NOC alignment requirements, but cmd_ptr does
    // (the prefetcher writes it over the NOC), so the go signal is copied there. storage_offset lands that
    // copy anywhere in the 16-byte command, so every field must be read into a local before the first
    // store below, and none may be read from cmd after it.
    // NOC source addresses must be raw L1 byte offsets, so aligned_go_signal_storage stays at the cached
    // alias; CPU writes go through the uncached alias so the value lands in L1 SRAM directly, and the NOC
    // then reads the same physical location via the cached-form source address.
    static_assert(L1_ALIGNMENT <= sizeof(CQDispatchCmd), "go signal copy must land inside the command");
    volatile uint32_t tt_l1_ptr* aligned_go_signal_storage = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cmd_ptr);
    volatile uint32_t tt_l1_ptr* aligned_go_signal_storage_uncached =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(l1_uncached_addr(cmd_ptr));
    uint32_t go_signal_value = add_go_signal_done_target(
        load_aligned<uint32_t>(&cmd->mcast.go_signal), go_done_noc_x, go_done_noc_y, completion_counter_offset);
    uint32_t multicast_go_offset = cmd->mcast.multicast_go_offset;
    uint32_t go_ring_slot = cmd->mcast.go_ring_slot;
    uint32_t wait_count = load_aligned<uint32_t>(&cmd->mcast.wait_count);
    if (multicast_go_offset != CQ_DISPATCH_CMD_GO_NO_MULTICAST_OFFSET) {
        // Setup registers before waiting for workers so only the NOC_CMD_CTRL register needs to be touched after.
        uint32_t go_addr =
            mcast_go_signal_addr + mcast_go_ring_size * multicast_go_offset + sizeof(go_msg_t) * go_ring_slot;
        uint64_t dst_noc_addr_multicast = cq_mcast_noc_addr(worker_mcast_grid, go_addr);
        uint32_t num_dests = num_worker_cores_to_mcast;
        // Ensure the offset with respect to L1_ALIGNMENT is the same for the source and destination.
        uint32_t storage_offset = (go_addr % L1_ALIGNMENT) / sizeof(uint32_t);
        aligned_go_signal_storage_uncached[storage_offset] = go_signal_value;
#if defined(ARCH_QUASAR)
        // The NOC write below reads this word from L1, and on Quasar nothing orders a RoCC-issued NOC command after an
        // earlier store. Without the fence it can multicast the previous go signal, and the workers never start.
        asm volatile("fence" ::: "memory");
#endif

        cq_noc_async_write_init_state<CQ_NOC_SNDL, true>(
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&aligned_go_signal_storage[storage_offset])),
            dst_noc_addr_multicast,
            sizeof(uint32_t),
            num_dests,
            noc_index);
        noc_increment_nonposted_writes_acked(noc_index, num_dests);

        WAYPOINT("WCW");
        wait_worker_completion(stream, wait_count);
        WAYPOINT("WCD");
        cq_noc_async_write_with_state<CQ_NOC_sndl, CQ_NOC_wait>(0, 0, 0, num_dests);
        noc_increment_nonposted_writes_issued(noc_index, 1);
    } else {
        WAYPOINT("WCW");
        wait_worker_completion(stream, wait_count);
        WAYPOINT("WCD");
    }

    *aligned_go_signal_storage_uncached = go_signal_value;

    cmd_ptr += sizeof(CQDispatchCmd);
}

FORCE_INLINE
void process_notify_dispatch_s_go_signal_cmd() {
    // Update free running counter on dispatch_s, signalling that it's safe to send a go signal to workers
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    uint32_t wait = cmd->notify_dispatch_s_go_signal.wait;
    // write barrier to wait before sending the go signal
    if (wait) {
        // DPRINT("dispatch_s_notify barrier\n");
#ifdef TRACE_WRITE_BARRIERS
        DeviceZoneScopedN("noc_async_write_barrier");
#endif
        noc_async_write_barrier();
    }
    uint16_t index_bitmask = load_aligned<uint16_t>(&cmd->notify_dispatch_s_go_signal.index_bitmask);

    while (index_bitmask != 0) {
        uint32_t set_index = __builtin_ctz(index_bitmask);
        uintptr_t dispatch_s_sync_sem_addr = dispatch_s_sync_sem_base_addr + set_index * L1_ALIGNMENT;
        if constexpr (distributed_dispatcher) {
            static uint32_t num_go_signals_safe_to_send[max_num_worker_sems] = {0};
            uint64_t dispatch_s_notify_addr =
                get_noc_addr_helper(dispatch_s_noc_xy, static_cast<uint32_t>(dispatch_s_sync_sem_addr));
            num_go_signals_safe_to_send[set_index]++;
            noc_inline_dw_write(dispatch_s_notify_addr, num_go_signals_safe_to_send[set_index]);
        } else {
            // dispatch_s polls this word cached too; the NoC branch above would need the uncached view.
            volatile tt_l1_ptr uint32_t* notify_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dispatch_s_sync_sem_addr);
            *notify_ptr = (*notify_ptr) + 1;
        }
        // Unset the bit
        index_bitmask &= index_bitmask - 1;
    }
    cmd_ptr += sizeof(CQDispatchCmd);
}

FORCE_INLINE void process_set_write_offset() {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    // DPRINT("write offset: {} {} {} host id {}\n", cmd->set_write_offset.offset0,
    // cmd->set_write_offset.offset1,
    //              cmd->set_write_offset.offset2, cmd->set_write_offset.program_host_id);
    uint16_t program_host_id = load_aligned<uint16_t>(&cmd->set_write_offset.program_host_id);
    DeviceTimestampedData("runtime_host_id_dispatch", program_host_id);
    if constexpr (telemetry_enabled) {
        reinterpret_cast<volatile tt_l1_ptr tt::tt_metal::dispatch_telemetry_types::DispatchCoreTelemetry*>(
            dispatch_telemetry_base)
            ->program_count = ++program_counter;
    }
    if (rt_profiler_msg->realtime_profiler_core_noc_xy != 0 &&
        program_host_id != REALTIME_PROFILER_UNPROFILED_PROGRAM_HOST_ID) {
        while (!program_id_fifo_append(rt_profiler_msg, program_host_id)) {
            invalidate_l1_cache();
        }
    }
    uint32_t offset_count = cmd->set_write_offset.offset_count;

    ASSERT(offset_count <= std::size(write_offset));
    // These offsets fit the window process_cmd_d already invalidated, so unlike the other
    // variable-length payloads this one needs no invalidate of its own. Raising the max would.
    static_assert(
        sizeof(CQDispatchCmd) + sizeof(uint32_t) * CQ_DISPATCH_MAX_WRITE_OFFSETS <= sizeof(CQDispatchCmdLarge),
        "offsets are read past the header window process_cmd_d invalidates in the worst cmd_ptr alignment");
    volatile uint32_t tt_l1_ptr* cmd_write_offset =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cmd_ptr + sizeof(CQDispatchCmd));

    for (uint32_t i = 0; i < offset_count; i++) {
        write_offset[i] = cmd_write_offset[i];
    }
    cmd_ptr += sizeof(CQDispatchCmd) + sizeof(uint32_t) * offset_count;
}

// with_hot_commands = false leaves out the commands dispatch_loop_d handles itself, so each of their handlers has a
// single call site and stays inlined.
template <bool with_hot_commands = true>
static inline bool process_cmd_d(uintptr_t& cmd_ptr, uint32_t* l1_cache) {
    bool done = false;
re_run_command:
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Upstream relays this command by NoC write, which does not snoop, so the header must be dropped before
    // it is read cached. Sized to CQDispatchCmdLarge because the variant is unknown until cmd_id is read.
    // CPU reads past this window carry their own invalidate; payload handed to the NIU needs none.
    invalidate_l2_cache_range(cmd_ptr, sizeof(CQDispatchCmdLarge));
#endif
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    DeviceTimestampedData("process_cmd_d_dispatch", (uint32_t)cmd->base.cmd_id);
    // No handler may inherit PCIe routing left open by the previous command.
    ASSERT(noc_cmd_bufs_mid_clear(noc_index), DebugAssertNocMidNotClearedTripped);

    switch (cmd->base.cmd_id) {
        case CQ_DISPATCH_CMD_WRITE_LINEAR:
            if constexpr (!with_hot_commands) {
                break;
            }
            WAYPOINT("DWB");
            // DPRINT("cmd_write_linear\n");
            process_write();
            WAYPOINT("DWD");
            break;

        case CQ_DISPATCH_CMD_WRITE_LINEAR_H:
            // DPRINT("cmd_write_linear_h\n");
            if (is_h_variant) {
                process_write();
            } else {
                relay_write_h();
            }
            break;

        case CQ_DISPATCH_CMD_WRITE_LINEAR_H_HOST:
            // DPRINT("cmd_write_linear_h_host\n");
            if (is_h_variant) {
                process_write_host_h();
            } else {
                process_write_host_d();
            }
            break;

        case CQ_DISPATCH_CMD_WRITE_PAGED:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_write_paged is_dram: {}\n", cmd->write_paged.is_dram);
            if (cmd->write_paged.is_dram) {
                process_write_paged<true>();
            } else {
                process_write_paged<false>();
            }
            break;

        case CQ_DISPATCH_CMD_WRITE_PACKED: {
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_write_packed\n");
            uint32_t flags = cmd->write_packed.flags;
            // Must match unpacking code in tt_metal/impl/profiler/profiler.cpp.
            uint32_t data = ((flags & CQ_DISPATCH_CMD_PACKED_WRITE_FLAG_TYPE_MASK) >>
                             (CQ_DISPATCH_CMD_PACKED_WRITE_TYPE_SHIFT - 1)) |
                            bool(flags & CQ_DISPATCH_CMD_PACKED_WRITE_FLAG_MCAST);
            DeviceTimestampedData("packed_data_dispatch", data);
            if (flags & CQ_DISPATCH_CMD_PACKED_WRITE_FLAG_MCAST) {
                process_write_packed<true, CQDispatchWritePackedMulticastSubCmd>(flags, l1_cache);
            } else {
                {
                    process_write_packed<false, CQDispatchWritePackedUnicastSubCmd>(flags, l1_cache);
                }
            }
        } break;

        case CQ_DISPATCH_NOTIFY_SUBORDINATE_GO_SIGNAL:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_notify_dispatch_s_go_signal\n");
            process_notify_dispatch_s_go_signal_cmd();
            break;

        case CQ_DISPATCH_CMD_WRITE_PACKED_LARGE:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_write_packed_large\n");
            // Must match unpacking code in tt_metal/impl/profiler/profiler.cpp.
            DeviceTimestampedData("packed_large_data_dispatch", cmd->write_packed_large.type);
            process_write_packed_large(l1_cache);
            break;

        case CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_write_packed_large_unicast\n");
            DeviceTimestampedData("packed_large_unicast_data_dispatch", cmd->write_packed_large_unicast.type);
            process_write_packed_large_unicast(l1_cache);
            break;

        case CQ_DISPATCH_CMD_WAIT:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_wait\n");
            process_wait();
            break;

        case CQ_DISPATCH_CMD_SINK: DPRINT("cmd_sink\n"); break;

        case CQ_DISPATCH_CMD_DEBUG:
            DPRINT("cmd_debug\n");
            cmd_ptr = process_debug_cmd(cmd_ptr);
            goto re_run_command;
            break;

        case CQ_DISPATCH_CMD_DELAY:
            DPRINT("cmd_delay\n");
            process_delay_cmd();
            break;

        case CQ_DISPATCH_CMD_EXEC_BUF_END:
            // DPRINT("cmd_exec_buf_end\n");
            if (is_h_variant) {
                process_exec_buf_end_h();
            } else {
                process_exec_buf_end_d();
            }
            break;

        case CQ_DISPATCH_CMD_SEND_GO_SIGNAL:
            if constexpr (!with_hot_commands) {
                break;
            }
            // DPRINT("cmd_send_go_signal\n");
            process_go_signal_mcast_cmd();
            break;

        case CQ_DISPATCH_SET_NUM_WORKER_SEMS:
            // DPRINT("cmd_set_num_worker_sems\n");
            // This command is only used by dispatch_s
            ASSERT(0);
            cmd_ptr += sizeof(CQDispatchCmd);
            break;

        case CQ_DISPATCH_SET_SUB_DEVICE_WORKER_COUNTS:
            // DPRINT("cmd_set_sub_device_worker_counts\n");
            ASSERT(!dispatch_s_enabled);
            cmd_ptr += set_sub_device_worker_counts<telemetry_enabled>(
                (cmd_ptr),
                workers_per_sub_device,
                &dispatch_telemetry_control->sub_device_worker_counts_update,
                dispatch_telemetry_base);
            break;

        case CQ_DISPATCH_CMD_SET_WRITE_OFFSET:
            if constexpr (with_hot_commands) {
                process_set_write_offset();
            }
            break;

        case CQ_DISPATCH_CMD_TERMINATE:
            // DPRINT("dispatch terminate\n");
            if (is_d_variant && !is_h_variant) {
                relay_to_next_cb(cmd_ptr, sizeof(CQDispatchCmd));
            }
            cmd_ptr += sizeof(CQDispatchCmd);
            done = true;
            break;

        default:
            DPRINT(
                "dispatcher_d invalid command: {} {} {} {} xx\n",
                cmd_ptr,
                dispatch_cb_reader.available_bytes(cmd_ptr),
                dispatch_cb_base,
                dispatch_cb_end);
            DPRINT(
                "0x{:08x}\n0x{:08x}\n0x{:08x}\n0x{:08x}\n",
                *(uint32_t*)cmd_ptr,
                *((uint32_t*)cmd_ptr + 1),
                *((uint32_t*)cmd_ptr + 2),
                *((uint32_t*)cmd_ptr + 3));
            WAYPOINT("!CMD");
            ASSERT(0);
    }

    // Every handler that opened PCIe routing must have closed it before the next command reuses the buffer.
    ASSERT(noc_cmd_bufs_mid_clear(noc_index), DebugAssertNocMidNotClearedTripped);
    return done;
}

static inline bool process_cmd_h(uintptr_t& cmd_ptr) {
    bool done = false;
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // As in process_cmd_d: upstream relays this command by NoC write, which does not snoop.
    invalidate_l2_cache_range(cmd_ptr, sizeof(CQDispatchCmdLarge));
#endif

    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);

    DeviceTimestampedData("process_cmd_h_dispatch", (uint32_t)cmd->base.cmd_id);
    // No handler may inherit PCIe routing left open by the previous command.
    ASSERT(noc_cmd_bufs_mid_clear(noc_index), DebugAssertNocMidNotClearedTripped);

    switch (cmd->base.cmd_id) {
        case CQ_DISPATCH_CMD_WRITE_LINEAR_H:
            // DPRINT("dispatch_h write_linear_h\n");
            process_write();
            break;

        case CQ_DISPATCH_CMD_WRITE_LINEAR_H_HOST:
            // DPRINT("dispatch_h linear_h_host\n");
            process_write_host_h();
            break;

        case CQ_DISPATCH_CMD_EXEC_BUF_END:
            // DPRINT("dispatch_h exec_buf_end\n");
            process_exec_buf_end_h();
            break;
        case CQ_DISPATCH_CMD_TERMINATE:
            // DPRINT("dispatch_h terminate\n");
            cmd_ptr += sizeof(CQDispatchCmd);
            done = true;
            break;

        default:
            DPRINT(
                "dispatcher_h invalid command: {} {} {} {} xx\n",
                cmd_ptr,
                dispatch_cb_reader.available_bytes(cmd_ptr),
                dispatch_cb_base,
                dispatch_cb_end);
            DPRINT(
                "0x{:08x}\n0x{:08x}\n0x{:08x}\n0x{:08x}\n",
                *(uint32_t*)cmd_ptr,
                *((uint32_t*)cmd_ptr + 1),
                *((uint32_t*)cmd_ptr + 2),
                *((uint32_t*)cmd_ptr + 3));
            WAYPOINT("!CMD");
            ASSERT(0);
    }

    // Every handler that opened PCIe routing must have closed it before the next command reuses the buffer.
    ASSERT(noc_cmd_bufs_mid_clear(noc_index), DebugAssertNocMidNotClearedTripped);
    return done;
}

#ifndef ARCH_QUASAR
struct NocCounterSnapshot {
    uint32_t reads_num_issued;
    uint32_t nonposted_writes_num_issued;
    uint32_t nonposted_writes_acked;
    uint32_t nonposted_atomics_acked;
    uint32_t posted_writes_num_issued;
};

#if defined(DISPATCH_BRANCH_PREDICTION_CONTROL) && !defined(PROFILE_KERNEL) && !defined(WATCHER_ENABLED)
#define DISPATCH_THREADED 1
// Slow path of the threaded dispatch below: out of line so each handler's tail stays short.
static __attribute__((noinline, cold)) void dispatch_wait_for_data() {
    dispatch_cb_reader.wait_for_available_data_and_release_old_pages<DispatchTelemetryBlockGuard>(cmd_ptr);
}

// Rare commands for dispatch_loop_d, out of line so they don't sit between its hot handlers in the instruction cache.
static __attribute__((noinline, cold)) bool dispatch_cold_command(uint32_t* l1_cache) {
    return process_cmd_d<false>(cmd_ptr, l1_cache);
}

// Command loop of the d variant, threaded: every hot handler ends by fetching the next command and jumping straight to
// its handler. A switch inside a loop costs three taken branches per command (the jump-table jump, the jump from each
// case to the shared loop tail and the back edge); this costs one. With the branch predictor off (see
// set_branch_prediction), each taken branch is 2 cycles. The jump table is mutable so it lives in local memory, a
// 2-cycle load instead of an L1 one. Rare commands go through process_cmd_d unchanged.
static __attribute__((noinline)) void dispatch_loop_d(uint32_t* l1_cache) {
    // Offsets from a label rather than label addresses: the kernel is relocated when it is loaded, which code can
    // absorb but data can't.
    static int32_t dispatch_table[] = {
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_ILLEGAL
        static_cast<int32_t>(static_cast<char*>(&&write_linear) - static_cast<char*>(&&cold)),         // CQ_DISPATCH_CMD_WRITE_LINEAR
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_WRITE_LINEAR_H
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_WRITE_LINEAR_H_HOST
        static_cast<int32_t>(static_cast<char*>(&&write_paged) - static_cast<char*>(&&cold)),          // CQ_DISPATCH_CMD_WRITE_PAGED
        static_cast<int32_t>(static_cast<char*>(&&write_packed) - static_cast<char*>(&&cold)),         // CQ_DISPATCH_CMD_WRITE_PACKED
        static_cast<int32_t>(static_cast<char*>(&&packed_large) - static_cast<char*>(&&cold)),         // CQ_DISPATCH_CMD_WRITE_PACKED_LARGE
        static_cast<int32_t>(static_cast<char*>(&&wait) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_WAIT
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_SINK
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_DEBUG
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_DELAY
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_EXEC_BUF_END
        static_cast<int32_t>(static_cast<char*>(&&set_write_offset) - static_cast<char*>(&&cold)),     // CQ_DISPATCH_CMD_SET_WRITE_OFFSET
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_CMD_TERMINATE
        static_cast<int32_t>(static_cast<char*>(&&go_signal) - static_cast<char*>(&&cold)),            // CQ_DISPATCH_CMD_SEND_GO_SIGNAL
        static_cast<int32_t>(static_cast<char*>(&&notify_go_signal) - static_cast<char*>(&&cold)),     // CQ_DISPATCH_NOTIFY_SUBORDINATE_GO_SIGNAL
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_SET_NUM_WORKER_SEMS
        static_cast<int32_t>(static_cast<char*>(&&packed_large_ucast) - static_cast<char*>(&&cold)),   // CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST
        static_cast<int32_t>(static_cast<char*>(&&cold) - static_cast<char*>(&&cold)),                 // CQ_DISPATCH_SET_SUB_DEVICE_WORKER_COUNTS
    };
    static_assert(CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST == 17 && CQ_DISPATCH_SET_SUB_DEVICE_WORKER_COUNTS == 18);
    constexpr uint32_t dispatch_table_size = sizeof(dispatch_table) / sizeof(dispatch_table[0]);
    uint32_t dispatch_progress = 0;

#define DISPATCH_FETCH()                                                                              \
    do {                                                                                              \
        if (dispatch_cb_reader.available_bytes(cmd_ptr) == 0) [[unlikely]] {                          \
            dispatch_wait_for_data();                                                                 \
        }                                                                                             \
        uint32_t next_cmd_id = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr)->base.cmd_id; \
        /* A distinct operand per use keeps GCC from merging the handler tails into one. */        \
        asm volatile("" : : "i"(__LINE__));                                                           \
        goto* (static_cast<char*>(&&cold) + dispatch_table[next_cmd_id < dispatch_table_size ? next_cmd_id : 0]); \
    } while (0)
#define DISPATCH_NEXT()                                                 \
    do {                                                                \
        *get_dispatch_progress_ptr() = ++dispatch_progress;             \
        cmd_ptr = round_up_pow2(cmd_ptr, dispatch_cb_page_size);        \
        DISPATCH_FETCH();                                               \
    } while (0)

    DISPATCH_FETCH();

write_linear:
    process_write();
    DISPATCH_NEXT();

write_paged:
    if (reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr)->write_paged.is_dram) {
        process_write_paged<true>();
    } else {
        process_write_paged<false>();
    }
    DISPATCH_NEXT();

write_packed: {
    uint32_t flags = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr)->write_packed.flags;
    if (flags & CQ_DISPATCH_CMD_PACKED_WRITE_FLAG_MCAST) {
        process_write_packed<true, CQDispatchWritePackedMulticastSubCmd>(flags, l1_cache);
    } else {
        process_write_packed<false, CQDispatchWritePackedUnicastSubCmd>(flags, l1_cache);
    }
}
    DISPATCH_NEXT();

packed_large:
    process_write_packed_large(l1_cache);
    DISPATCH_NEXT();

packed_large_ucast:
    process_write_packed_large_unicast(l1_cache);
    DISPATCH_NEXT();

wait:
    process_wait();
    DISPATCH_NEXT();

go_signal:
    process_go_signal_mcast_cmd();
    DISPATCH_NEXT();

notify_go_signal:
    process_notify_dispatch_s_go_signal_cmd();
    DISPATCH_NEXT();

set_write_offset:
    process_set_write_offset();
    DISPATCH_NEXT();

cold:
    if (dispatch_cold_command(l1_cache)) {
        *get_dispatch_progress_ptr() = ++dispatch_progress;
        cmd_ptr = round_up_pow2(cmd_ptr, dispatch_cb_page_size);
        return;
    }
    DISPATCH_NEXT();
#undef DISPATCH_NEXT
#undef DISPATCH_FETCH
}
#endif

template <uint32_t noc_index>
FORCE_INLINE NocCounterSnapshot snapshot_dispatch_d_noc_counters() {
    return {
        .reads_num_issued = noc_reads_num_issued[noc_index],
        .nonposted_writes_num_issued = noc_nonposted_writes_num_issued[noc_index],
        .nonposted_writes_acked = noc_nonposted_writes_acked[noc_index],
        .nonposted_atomics_acked = noc_nonposted_atomics_acked[noc_index],
        .posted_writes_num_issued = noc_posted_writes_num_issued[noc_index]
    };
}

// dispatch_d writes to the NOC1 core, but dispatch_s holds dedicated noc status on it. L1 noc counters
// are leveraged along with a shutdown semaphore to transfer dispatch_d's write count to dispatch_s.
FORCE_INLINE
void publish_dispatch_d_noc_count(const NocCounterSnapshot& snapshot) {
    if constexpr (!publish_noc_count) {
        DPRINT("publish_dispatch_d_noc_count is only supported when dispatch_s runs on the same core");
        ASSERT(0);
        return;
    }

    const uint32_t reads_delta = noc_reads_num_issued[upstream_noc_index] - snapshot.reads_num_issued;
    const uint32_t nonposted_writes_delta =
        noc_nonposted_writes_num_issued[upstream_noc_index] - snapshot.nonposted_writes_num_issued;
    const uint32_t nonposted_writes_acked_delta =
        noc_nonposted_writes_acked[upstream_noc_index] - snapshot.nonposted_writes_acked;
    const uint32_t nonposted_atomics_acked_delta =
        noc_nonposted_atomics_acked[upstream_noc_index] - snapshot.nonposted_atomics_acked;
    const uint32_t posted_writes_delta =
        noc_posted_writes_num_issued[upstream_noc_index] - snapshot.posted_writes_num_issued;

    // Leverage noc counters to store deltas so that dispatch_s can read them directly.
    set_noc_counter_val<proc_type, NocBarrierType::READS_NUM_ISSUED>(upstream_noc_index, reads_delta);
    set_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(
        upstream_noc_index, nonposted_writes_delta);
    set_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(
        upstream_noc_index, nonposted_writes_acked_delta);
    set_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_ATOMICS_ACKED>(
        upstream_noc_index, nonposted_atomics_acked_delta);
    set_noc_counter_val<proc_type, NocBarrierType::POSTED_WRITES_NUM_ISSUED>(
        upstream_noc_index, posted_writes_delta);

    Semaphore<programmable_core_type>(dispatch_d_shutdown_sem_id).set(1);
}
#endif

void kernel_main() {
#if defined(NOC_ATT_ENABLED)
    noc_v3_cq_state_reset();
#endif
    set_l1_data_cache<true>();
#if defined(FABRIC_RELAY)
    DPRINT("dispatch_{}{}: start (fabric relay. 2d = {})\n", is_h_variant, is_d_variant, is_2d_fabric);
#else
    DPRINT("dispatch_{}{}: start\n", is_h_variant, is_d_variant);
#endif
    // Get runtime args
    my_dev_id = get_arg_val<uint32_t>(OFFSETOF_MY_DEV_ID);
    to_dev_id = get_arg_val<uint32_t>(OFFSETOF_TO_DEV_ID);
    router_direction = get_arg_val<uint32_t>(OFFSETOF_ROUTER_DIRECTION);

    // Initialize local state of any additional nocs used instead of the default
#ifndef ARCH_QUASAR
    static_assert(my_noc_index != upstream_noc_index);
#endif
    if constexpr (my_noc_index != upstream_noc_index) {
        noc_local_state_init(upstream_noc_index);
    }

#ifndef ARCH_QUASAR
    [[maybe_unused]] NocCounterSnapshot dispatch_d_noc_counter_start = {};
    if constexpr (publish_noc_count) {
        dispatch_d_noc_counter_start = snapshot_dispatch_d_noc_counters<upstream_noc_index>();
    }
#endif

    for (size_t i = 0; i < max_num_worker_sems; i++) {
        const uint32_t index = i + first_stream_used;
#ifdef ARCH_QUASAR
        *worker_completion_sem_addr(index, first_stream_used, completion_counter_offset) = 0;
#else
        NOC_STREAM_WRITE_REG(
            index,
            STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE_REG_INDEX,
            -NOC_STREAM_READ_REG(index, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX)
                << REMOTE_DEST_BUF_WORDS_FREE_INC);
#endif
    }

    alignas(uintptr_t) uint32_t l1_cache[l1_cache_elements_rounded];

    // Reset RT profiler mailbox fields on every dispatch core startup.
    // L1 is not guaranteed to be zero-initialized, and stale values here can
    // incorrectly enable RT profiler paths when host-side RT setup is skipped.
    rt_profiler_msg->realtime_profiler_core_noc_xy = 0;
    rt_profiler_msg->realtime_profiler_remote_wr_idx_addr = 0;
    rt_profiler_msg->realtime_profiler_state = REALTIME_PROFILER_STATE_IDLE;

    dispatch_cb_reader.init();
    cmd_ptr = dispatch_cb_base;
    write_offset[0] = 0;
    write_offset[1] = 0;
    write_offset[2] = 0;

    {
        uint32_t completion_queue_wr_ptr_and_toggle = *get_cq_completion_write_ptr();
        cq_write_interface.completion_fifo_wr_ptr = completion_queue_wr_ptr_and_toggle & 0x7fffffff;
        cq_write_interface.completion_fifo_wr_toggle = completion_queue_wr_ptr_and_toggle >> 31;
    }
    // Initialize the relay client for split dispatch
    if constexpr (!(is_h_variant && is_d_variant)) {
#if defined(FABRIC_RELAY)
        relay_client.init<
            my_noc_index,
            fabric_mux_x,
            fabric_mux_y,
            worker_credits_stream_id,
            fabric_mux_channel_base_address,
            fabric_mux_connection_handshake_address,
            fabric_mux_connection_info_address,
            fabric_mux_buffer_index_address,
            fabric_worker_flow_control_sem,
            fabric_worker_teardown_sem,
            fabric_worker_buffer_index_sem,
            fabric_mux_status_address,
            my_fabric_sync_status_addr,
            to_mesh_id,
            ew_dim,
            fabric_header_rb_base,
            num_hops,
            NCRISC_WR_CMD_BUF>(get_noc_addr_helper(downstream_noc_xy, 0), my_dev_id, to_dev_id, router_direction);
#endif
    }
    bool done = false;
    uint32_t heartbeat = 0;
    uint32_t dispatch_progress = 0;  // Track number of commands processed for tracking dispatch progress updates

    // Initialize progress counter in L1 memory
    *get_dispatch_progress_ptr() = dispatch_progress;

#if defined(DISPATCH_BRANCH_PREDICTION_CONTROL)
    volatile tt_reg_ptr uint32_t* bp_cfg = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(TENSIX_CFG_BASE);
    const uint32_t bp_cfg_saved = bp_cfg[DISABLE_RISC_BP_Disable_main_ADDR32];
    branch_prediction_cfg = bp_cfg_saved & ~DISABLE_RISC_BP_Disable_main_MASK;
    set_branch_prediction(false);
#endif
#if defined(DISPATCH_THREADED)
    constexpr bool threaded_d = is_d_variant;
    if constexpr (threaded_d) {
        dispatch_loop_d(l1_cache);
    }
#else
    constexpr bool threaded_d = false;
#endif
    while (!threaded_d && !done) {
        dispatch_cb_reader.wait_for_available_data_and_release_old_pages<DispatchTelemetryBlockGuard>(cmd_ptr);

        DeviceZoneScopedN("CQ-DISPATCH");
#if defined(COMPILE_FOR_IDLE_ERISC)
        RISC_POST_HEARTBEAT(heartbeat);
        if (early_exit()) {
            noc_async_full_barrier();
            noc_clear_packet_tags(my_noc_index);
            set_l1_data_cache<false>();
            return;
        }
#endif

        done = is_d_variant ? process_cmd_d(cmd_ptr, l1_cache) : process_cmd_h(cmd_ptr);

        // Increment dispatch progress counter and write to L1 memory
        dispatch_progress++;
        *get_dispatch_progress_ptr() = dispatch_progress;

        // Move to next page
        cmd_ptr = round_up_pow2(cmd_ptr, dispatch_cb_page_size);
    }

    dispatch_cb_reader.release_all_pages(cmd_ptr);

    noc_async_write_barrier();

    // Confirm expected number of pages, spinning here is a leak
    dispatch_cb_reader.wait_all_pages();

    noc_async_full_barrier();

#ifndef ARCH_QUASAR
    if constexpr (publish_noc_count) {
        publish_dispatch_d_noc_count(dispatch_d_noc_counter_start);
    }
#endif

    if (is_h_variant && !is_d_variant) {
        relay_client.template teardown<upstream_noc_index, upstream_noc_xy, upstream_dispatch_cb_sem_id>();
    }
    noc_async_full_barrier();
    noc_clear_packet_tags(my_noc_index);
    // DPRINT("dispatch_{}{}: out\n", is_h_variant, is_d_variant);
    set_l1_data_cache<false>();
#if defined(DISPATCH_BRANCH_PREDICTION_CONTROL)
    bp_cfg[DISABLE_RISC_BP_Disable_main_ADDR32] = bp_cfg_saved;
#endif
}
