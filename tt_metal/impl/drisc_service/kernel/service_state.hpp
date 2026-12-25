// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// State the service kernel shares across its files: clients, their carve cursors, batch windows and turns. Part of
// drisc_service.cpp's translation unit.

#include <cstddef>
#include <cstdint>

#include "hostdev/drisc_service/abi.hpp"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "transaction.hpp"

// Each in-flight transaction uses its ring index as its NIU transaction ID. Control-page publishes and stream credits
// share the last ID (PUBLISH_TRID), and batch window pulls the ones between, so none aliases a transaction's completion
// counter.
constexpr uint32_t PULL_TRIDS_MASK = ((1u << PUBLISH_TRID) - 1) & ~((1u << MAX_INFLIGHT_TRANSACTIONS) - 1);
static_assert(__builtin_popcount(PULL_TRIDS_MASK) == abi::PULL_TRIDS);

// The host writes this block in our L1; the kernel writes only the header and the acks.
volatile abi::L1CommandBlock* const command_block =
    reinterpret_cast<volatile abi::L1CommandBlock*>(abi::L1CommandBlockLayout::base_addr);

// Copy one command out of L1 the host or the NOC writes (queue entry or batch
// slot). A volatile struct doesn't bind to the implicit copy ctor, so go field
// by field (scalar reads).
abi::KernelCommand read_command(const volatile abi::KernelCommand& entry) {
    abi::KernelCommand cmd;
    cmd.src_addr = entry.src_addr;
    cmd.dst_addr = entry.dst_addr;
    cmd.size = entry.size;
    cmd.src_noc_xy_addr = entry.src_noc_xy_addr;
    cmd.dst_noc_xy_addr = entry.dst_noc_xy_addr;
    return cmd;
}

Transaction transactions[MAX_INFLIGHT_TRANSACTIONS];
alignas(16) uint16_t krow_scatter_xy[MAX_INFLIGHT_TRANSACTIONS][abi::STREAM_MAX_RECV];

// The seat's bank, from the header the host wrote before boot.
uint64_t bank_size;
uint16_t bank_noc_xy_addr[abi::BANK_ENDPOINTS];
// True when NIU0 is in stream mode (always true on the NoC1-endpoint-tile seat and on the free-tile seat).
bool niu0_stream_enabled;

// The GDDR DMA engine can read `bytes` at `src`: inside the seat's bank, in 16 B units. SeatClient::validate() mirrors
// this.
bool dma_readable(const abi::NocEndpoint& src, uint32_t bytes) {
    if ((bytes & (abi::LOCAL_SIZE_ALIGN - 1)) != 0 || bytes > bank_size || src.local_addr > bank_size - bytes) {
        return false;
    }
    for (const uint16_t xy : bank_noc_xy_addr) {
        if (src.noc_xy_addr == xy) {
            return true;
        }
    }
    return false;
}

// The kernel's view of one client slot. ATTACHED: carve its commands and
// publish its done_count. DETACHING: the client left; stop carving, issue none
// of its NoC writes not yet started, and free the slot once none is in flight.
enum SlotState : uint8_t {
    SLOT_IDLE,
    SLOT_ATTACHED,
    SLOT_DETACHING,
};

// Carve cursor: the client's command being chopped into transactions — a queue command, or one entry of a CMD_BATCH's
// list. A command occupies the cursor until its last transaction is emitted; a CMD_BATCH occupies its queue entry until
// its list's last transaction is emitted.
enum CarveState : uint8_t {
    CARVE_IDLE,         // no command; the next one comes from the client's queue
    CARVE_SINGLE,       // cmd is a queue command
    CARVE_BATCH_ENTRY,  // cmd is an entry of the batch list
    CARVE_BATCH_NEXT,   // between entries; the next one may still be on its way into the window
    CARVE_STREAM_NEXT,  // CMD_STREAM: scan receiver ACK credits in L1 for next ready transfer
};

// Single-point turn accounting contract: every accept_* helper returns what happened and updates `turn` by
// emitted bytes only; accept_transactions() is the sole owner of `turn_bytes`.
enum AcceptOutcome : uint8_t {
    ACCEPT_STALL_PIPE = 0,    // ring full / dma_cap / bounce_arena full / NIU busy
    ACCEPT_STALL_CREDIT = 1,  // receiver credit / control wait / batch pull stall
    ACCEPT_TURN_END = 2,      // shared turn byte budget reached
    ACCEPT_CMD_DONE = 3,      // command finished (carve.state == CARVE_IDLE)
};

struct CarveCursor {
    abi::KernelCommand cmd{};
    uint32_t off = 0;  // bytes of cmd emitted so far
    abi::NocEndpoint batch_list{};
    CarveState state = CARVE_IDLE;
    uint8_t pull_trid = 0;       // TRID of the next half's pull in flight; 0 = none
    uint16_t batch_count = 0;    // entries in the list
    uint16_t batch_next = 0;     // next entry to load into cmd
    uint16_t halves_landed = 0;  // window halves of the list pulled into L1
};

struct alignas(128) Client {
    abi::NocEndpoint control_page{};
    uint32_t gen = 0;
    uint32_t accepted = 0;   // commands fully carved
    uint32_t completed = 0;  // commands retired
    uint32_t inflight = 0;   // transactions not yet retired
    SlotState state = SLOT_IDLE;
    uint8_t mpfe_weight[abi::MPFE_NUM_PORTS] = {};
    uint8_t noc0_write_vc_plus_1 = 0;  // abi::DevicePacing's
    uint32_t attach_seq = 0;           // attach order, for the seat's MPFE weights
    CarveCursor carve;
    uint32_t holds_acked = 0;
    uint32_t retired_bytes = 0;
    uint32_t discarded = 0;  // DevicePacing::discard, once done
};
static_assert(sizeof(Client) == 128, "Client must be power-of-two sized for shift indexing");
static_assert(abi::MAX_CLIENTS <= 32, "retire_transactions tracks clients in a 32-bit mask");
static_assert(is_power_of_2(abi::MAX_CLIENTS));
static_assert(abi::LIST_MAX_COMMANDS <= UINT16_MAX, "CarveCursor counts list entries in 16 bits");
Client clients[abi::MAX_CLIENTS];
uint32_t attaches = 0;

// Batch window pull TRIDs not in use, one bit per TRID.
uint32_t free_pull_trids = PULL_TRIDS_MASK;

// Writes issued as of the last publish; scratch may be reused once that many have left L1. Set after noc_boot:
// the NIU's sent counter survives RISC reset, so 0 is not a safe start.
uint32_t scratch_watermark;
// Writes the client's counts and the heartbeat to its control page. Relies on acked host writes being visible
// before this one.
__attribute__((noinline, optimize("Os"))) void publish_control_page(const Client& client) {
    while (!noc_nonposted_writes_sent_since(noc_index, scratch_watermark));
    static_assert(l1::SCRATCH + abi::CONTROL_PAGE_WORDS * sizeof(uint32_t) <= l1::stream_sent_scratch_addr());
    volatile uint32_t* scratch = reinterpret_cast<volatile uint32_t*>(l1::SCRATCH);
    scratch[0] = client.completed;
    scratch[1] = command_block->header.heartbeat;
    scratch[2] = client.holds_acked;
    scratch[3] = client.retired_bytes;
    // L1 and the NoC registers are separate memory regions, so the stores could land after the NIU reads them. The
    // read-back returns once they are in L1, and the fence holds the NoC write until it has.
    (void)scratch[abi::CONTROL_PAGE_WORDS - 1];
    asm volatile("fence" ::: "memory");
    while (!noc_try_write_packet_with_trid(
        l1::SCRATCH,
        client.control_page.at_offset(offsetof(abi::ControlPage, done_count)),
        abi::CONTROL_PAGE_WORDS * sizeof(uint32_t),
        PUBLISH_TRID));
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
}
// Wall clock at the last heartbeat publish to every attached client.
uint64_t heartbeat_published_at;
// A bit per client slot in SLOT_ATTACHED, active (non-idle) slots, and the round-robin start of the next pick.
uint32_t attached_mask;
uint32_t active_mask;
uint32_t paced_mask;  // attached slots that Tensix cores pace
uint32_t next_slot;
// The picked client keeps the seat until it has carved CHUNK_SIZE bytes or has nothing to carve, so a run of small
// commands is picked once per chunk, like one large command. While another client is attached, a piece is cut to what
// is left of the turn, rounded down to DRAM_ALIGNMENT so pieces stay aligned: every turn carves CHUNK_SIZE to within
// one alignment unit, and clients share the seat equally by bytes whatever their command sizes. A client alone takes
// whole chunks.
// turn_bytes = CHUNK_SIZE: no client holds the seat.
uint32_t turn_slot;
uint32_t turn_bytes = abi::CHUNK_SIZE;

constexpr uint32_t ALL_SLOTS_MASK = (1u << abi::MAX_CLIENTS) - 1;

// DMA requests issued and not yet retired, per stream.
struct DmaInFlight {
    uint32_t reads = 0;
    uint32_t writes = 0;
    bool read_started = false;
};

uint32_t window_entry_addr(uint32_t slot, uint32_t entry) {
    const uint32_t e = entry & (2 * l1::WINDOW_HALF_COMMANDS - 1);
    return l1::BATCH_WINDOWS_START + ((slot << 8) + (slot << 7)) + ((e << 4) + (e << 3));
}

// Frees a landed window pull; false while in flight.
__attribute__((noinline, optimize("Os"))) bool retire_pull(CarveCursor& carve) {
    if (carve.pull_trid != 0) {
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, carve.pull_trid)) {
            return false;
        }
        free_pull_trids |= 1u << carve.pull_trid;
        carve.pull_trid = 0;
        ++carve.halves_landed;
    }
    return true;
}

// Retires the cursor's window pull once it lands, then pulls the list's next half once the window half it lands in has
// been fully loaded. At most one pull per client is in flight.
__attribute__((noinline, optimize("Os"))) void pump_window(CarveCursor& carve, uint32_t slot) {
    if (!retire_pull(carve)) {
        return;
    }
    const uint32_t first = carve.halves_landed * l1::WINDOW_HALF_COMMANDS;
    if (first >= carve.batch_count || first > carve.batch_next + l1::WINDOW_HALF_COMMANDS || free_pull_trids == 0) {
        return;
    }
    const uint32_t entries =
        carve.batch_count - first < l1::WINDOW_HALF_COMMANDS ? carve.batch_count - first : l1::WINDOW_HALF_COMMANDS;
    carve.pull_trid = __builtin_ctz(free_pull_trids);
    free_pull_trids &= free_pull_trids - 1;
    noc_async_read_with_trid(
        window_entry_addr(slot, first),
        carve.batch_list.at_offset((first << 4) + (first << 3)),
        (entries << 4) + (entries << 3),
        carve.pull_trid);
}
