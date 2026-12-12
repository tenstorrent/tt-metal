// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRISC service kernel: copies data between NOC endpoints and within its GDDR bank on host request.

#include <cstddef>
#include <cstdint>

#include "bounce_arena.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "internal/crt1.h"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "transaction.hpp"

// Each in-flight transaction uses its ring index as its NIU transaction ID. Control-page publishes get the last ID, and
// batch window pulls share the ones between, so none aliases a transaction's completion counter.
constexpr uint32_t PUBLISH_TRID = NOC_MAX_TRANSACTION_ID;
constexpr uint32_t PULL_TRIDS_MASK = ((1u << PUBLISH_TRID) - 1) & ~((1u << MAX_INFLIGHT_TRANSACTIONS) - 1);
static_assert(__builtin_popcount(PULL_TRIDS_MASK) == abi::PULL_TRIDS);

// Read by the host out of the ELF before boot (abi::BUILD_BLOCK_SECTION).
__attribute__((section(".drisc_service_build"), used)) const abi::KernelBuildBlock build_block = {
    .magic = abi::BUILD_BLOCK_MAGIC,
    .abi_version = abi::ABI_VERSION,
};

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

// The seat's bank, from the header the host wrote before boot.
uint64_t bank_size;
uint16_t bank_noc_xy_addr[abi::BANK_ENDPOINTS];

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
};

struct CarveCursor {
    abi::KernelCommand cmd{};
    uint32_t off = 0;  // bytes of cmd emitted so far
    abi::NocEndpoint batch_list{};
    CarveState state = CARVE_IDLE;
    uint8_t batch_count = 0;    // entries in the list
    uint8_t batch_next = 0;     // next entry to load into cmd
    uint8_t halves_landed = 0;  // window halves of the list pulled into L1
    uint8_t pull_trid = 0;      // TRID of the next half's pull in flight; 0 = none
};

struct Client {
    abi::NocEndpoint control_page{};
    uint32_t gen = 0;
    uint32_t accepted = 0;   // commands fully carved
    uint32_t completed = 0;  // commands retired
    uint32_t inflight = 0;   // transactions not yet retired
    SlotState state = SLOT_IDLE;
    CarveCursor carve;
};
static_assert(abi::MAX_CLIENTS <= 32, "retire_transactions tracks clients in a 32-bit mask");
static_assert(is_power_of_2(abi::MAX_CLIENTS));
static_assert(abi::BATCH_MAX_COMMANDS <= 255, "CarveCursor counts list entries in a byte");
Client clients[abi::MAX_CLIENTS];

// Batch window pull TRIDs not in use, one bit per TRID.
uint32_t free_pull_trids = PULL_TRIDS_MASK;

// Writes issued as of the last publish; scratch may be reused once that many have left L1. Set after noc_boot:
// the NIU's sent counter survives RISC reset, so 0 is not a safe start.
uint32_t scratch_watermark;
// Writes the client's done_count and the heartbeat to its control page. Relies on acked host writes being visible
// before this one.
void publish_control_page(const Client& client) {
    while (!noc_nonposted_writes_sent_since(noc_index, scratch_watermark));
    volatile uint32_t* scratch = reinterpret_cast<volatile uint32_t*>(l1::SCRATCH);
    scratch[0] = client.completed;
    scratch[1] = command_block->header.heartbeat;
    // L1 and the NoC registers are separate memory regions, so the stores could land after the NIU reads them. The
    // read-back returns once they are in L1, and the fence holds the NoC write until it has.
    (void)scratch[1];
    asm volatile("fence" ::: "memory");
    while (!noc_try_write_packet_with_trid(
        l1::SCRATCH,
        client.control_page.at_offset(offsetof(abi::ControlPage, done_count)),
        2 * sizeof(uint32_t),
        PUBLISH_TRID));
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
}
// Wall clock at the last heartbeat publish to every attached client.
uint64_t heartbeat_published_at;
// A bit per client slot in SLOT_ATTACHED, and the round-robin start of the next pick.
uint32_t attached_mask;
uint32_t next_slot;
constexpr uint32_t ALL_SLOTS_MASK = (1u << abi::MAX_CLIENTS) - 1;

// DMA requests issued and not yet retired, per stream.
struct DmaInFlight {
    uint32_t reads = 0;
    uint32_t writes = 0;
};

uint32_t window_entry_addr(uint32_t slot, uint32_t entry) {
    return l1::BATCH_WINDOWS_START + slot * l1::WINDOW_SIZE +
           (entry & (2 * l1::WINDOW_HALF_COMMANDS - 1)) * sizeof(abi::KernelCommand);
}

// Retires the cursor's window pull once it lands, then pulls the list's next half once the window half it lands in has
// been fully loaded. At most one pull per client is in flight.
FORCE_INLINE void pump_window(CarveCursor& carve, uint32_t slot) {
    if (carve.pull_trid != 0) {
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, carve.pull_trid)) {
            return;
        }
        free_pull_trids |= 1u << carve.pull_trid;
        carve.pull_trid = 0;
        ++carve.halves_landed;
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
        carve.batch_list.at_offset(first * sizeof(abi::KernelCommand)),
        entries * sizeof(abi::KernelCommand),
        carve.pull_trid);
}

// True once the client's cursor holds a command with bytes left to emit. Loads the client's next queue command or
// batch entry into the cursor, and keeps its batch window pulled ahead.
FORCE_INLINE bool carve_ready(uint32_t slot) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    if (carve.state == CARVE_IDLE) {
        if (command_block->slots[slot].doorbell == client.accepted) {
            return false;
        }
        carve.cmd =
            read_command(command_block->slots[slot].command_queue[client.accepted & (abi::CLIENT_QUEUE_CAPACITY - 1)]);
        carve.off = 0;
        if (abi::command_kind(carve.cmd) != abi::CMD_BATCH) {
            carve.state = CARVE_SINGLE;
            return true;
        }
        carve.batch_list = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr};
        carve.batch_count = carve.cmd.size / sizeof(abi::KernelCommand);
        carve.batch_next = 0;
        carve.halves_landed = 0;
        carve.state = CARVE_BATCH_NEXT;
    }
    if (carve.state != CARVE_BATCH_NEXT) {
        return true;
    }
    if ((carve.batch_next & (l1::WINDOW_HALF_COMMANDS - 1)) == 0) {
        pump_window(carve, slot);
    }
    if (carve.batch_next >= carve.halves_landed * l1::WINDOW_HALF_COMMANDS) {
        return false;
    }
    carve.cmd =
        read_command(*reinterpret_cast<const volatile abi::KernelCommand*>(window_entry_addr(slot, carve.batch_next)));
    ++carve.batch_next;
    carve.off = 0;
    carve.state = CARVE_BATCH_ENTRY;
    return true;
}

// Round-robin over the attached clients: the first from next_slot whose cursor has bytes to emit. Turns average
// CHUNK_SIZE bytes (see turn_bytes), so clients share the seat equally by bytes.
FORCE_INLINE bool pick_client(uint32_t& slot) {
    const uint32_t start = next_slot;
    const uint32_t mask = attached_mask;
    uint32_t pending = (mask >> start | mask << (abi::MAX_CLIENTS - start)) & ALL_SLOTS_MASK;
    for (; pending != 0; pending &= pending - 1) {
        slot = (start + __builtin_ctz(pending)) & (abi::MAX_CLIENTS - 1);
        if (carve_ready(slot)) {
            return true;
        }
    }
    return false;
}

// The picked client keeps the seat until it has carved CHUNK_SIZE bytes or has nothing to carve, so a run of small
// commands is picked once per chunk, like one large command. While another client is attached, a piece is cut to what
// is left of the turn, rounded down to DRAM_ALIGNMENT so pieces stay aligned: every turn carves CHUNK_SIZE to within
// one alignment unit, and clients share the seat equally by bytes whatever their command sizes. A client alone takes
// whole chunks.
// turn_bytes = CHUNK_SIZE: no client holds the seat.
uint32_t turn_slot;
uint32_t turn_bytes = abi::CHUNK_SIZE;

// Fill the freshly claimed transaction and start its read leg. trid == ring index.
FORCE_INLINE void start_transaction(
    Transaction& t,
    uint32_t trid,
    uint32_t slot,
    uint32_t payload_bytes,
    const BounceArena::Allocation& extent,
    DmaInFlight& dma) {
    const CarveCursor& carve = clients[slot].carve;
    t.src = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr}.at_offset(carve.off);
    t.dst = abi::NocEndpoint{carve.cmd.dst_addr, carve.cmd.dst_noc_xy_addr}.at_offset(carve.off);
    t.l1_addr = extent.addr;
    t.payload_bytes = payload_bytes;
    t.alloc_bytes = extent.alloc_bytes;
    // Last of the queue command: a single command's last transaction, or the
    // last transaction of a batch list's last command.
    t.last_of_cmd = carve.off + payload_bytes == carve.cmd.size &&
                    (carve.state == CARVE_SINGLE || carve.batch_next == carve.batch_count);
    t.client_slot = static_cast<uint8_t>(slot);
    const bool local = abi::command_kind(carve.cmd) == abi::CMD_LOCAL;
    t.dma_read_pending = local || dma_readable(t.src, payload_bytes);
    t.dma_write = local;
    if (t.dma_read_pending) {
        experimental::dma_async_read(dma_read_stream, t.src.local_addr, t.l1_addr, payload_bytes);
        ++dma.reads;
    } else {
        noc_async_read_with_trid(t.l1_addr, t.src, payload_bytes, trid);
    }
}

// Accept: carve client commands into transactions and start their read legs,
// until the transaction ring or the arena says stop. Never waits on
// completion — a full pipe just means the next tick retries.
FORCE_INLINE void accept_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    while (!txn_ring.full()) {
        if (turn_bytes >= abi::CHUNK_SIZE) {
            uint32_t picked;
            if (!pick_client(picked)) {
                return;
            }
            turn_slot = picked;
            turn_bytes = 0;
            next_slot = (picked + 1) & (abi::MAX_CLIENTS - 1);
        }
        const uint32_t slot = turn_slot;
        Client& client = clients[slot];
        CarveCursor& carve = client.carve;
        const bool shared = (attached_mask & ~(1u << slot)) != 0;
        uint32_t turn = turn_bytes;
        bool ready;
        while ((ready = carve_ready(slot))) {
            const uint32_t remaining = carve.cmd.size - carve.off;
            const uint32_t limit = shared ? (abi::CHUNK_SIZE - turn) & ~(DRAM_ALIGNMENT - 1) : abi::CHUNK_SIZE;
            if (limit == 0) {
                turn = abi::CHUNK_SIZE;
                break;
            }
            const uint32_t payload_bytes = remaining > limit ? limit : remaining;
            BounceArena::Allocation extent;
            if (!bounce_arena.try_alloc(payload_bytes, extent)) {
                turn_bytes = turn;
                return;
            }
            const uint32_t trid = txn_ring.claim_trid();
            Transaction& t = transactions[trid];
            start_transaction(t, trid, slot, payload_bytes, extent, dma);
            ++client.inflight;
            turn += payload_bytes;
            carve.off += payload_bytes;
            if (carve.off == carve.cmd.size) {
                carve.state = t.last_of_cmd ? CARVE_IDLE : CARVE_BATCH_NEXT;
            }
            if (t.last_of_cmd) {
                ++client.accepted;
            }
            if (turn >= abi::CHUNK_SIZE || txn_ring.full()) {
                break;
            }
        }
        // A client with nothing to carve ends its turn and owes nothing.
        if (!ready) {
            turn_bytes = abi::CHUNK_SIZE;
            continue;
        }
        turn_bytes = turn;
    }
}

// Retires writing transactions in ring order up to the first whose writes have not acked. Returns a bit per client
// slot whose done_count changed.
FORCE_INLINE uint32_t retire_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    uint32_t done_changed = 0;
    while (txn_ring.has_writing()) {
        const uint32_t trid = txn_ring.oldest_writing_trid();
        if (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid)) {
            break;
        }
        const Transaction& t = transactions[trid];
        // A DMA stream completes in order, so the oldest of its requests is done
        // once fewer than all of them are outstanding.
        if (t.dma_write) {
            if (experimental::dma_get_writes_outstanding(dma_write_stream) >= dma.writes) {
                break;
            }
            --dma.writes;
        }
        bounce_arena.free(t.alloc_bytes);
        Client& client = clients[t.client_slot];
        --client.inflight;
        if (t.last_of_cmd) {
            ++client.completed;
            done_changed |= 1u << t.client_slot;
        }
        txn_ring.retire();
    }
    return done_changed;
}

// Issues writes for reading transactions in ring order up to the first whose read has not landed, then publishes the
// done_count of each client in done_changed. A done_count is published after its retired writes acked, so a visible
// done_count implies visible data. A detaching client's NoC writes are dropped: its host memory may already be
// unpinned.
FORCE_INLINE void issue_writes(TransactionRing& txn_ring, DmaInFlight& dma, uint32_t done_changed) {
    while (txn_ring.has_reading()) {
        const uint32_t trid = txn_ring.oldest_reading_trid();
        Transaction& t = transactions[trid];
        if (t.dma_read_pending) {
            if (experimental::dma_get_reads_outstanding(dma_read_stream) >= dma.reads) {
                break;
            }
            --dma.reads;
            t.dma_read_pending = false;
        }
        // Once its first write packet is out, the TRID counts the write, not the
        // read.
        if (txn_ring.write_issued_bytes() == 0 && !ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
            break;
        }
        if (t.dma_write) {
            experimental::dma_async_write<false>(dma_write_stream, t.l1_addr, t.dst.local_addr, t.payload_bytes);
            ++dma.writes;
            txn_ring.mark_write_issued();
            continue;
        }
        if (txn_ring.write_issued_bytes() == 0 && clients[t.client_slot].state == SLOT_DETACHING) {
            txn_ring.mark_write_issued();
            continue;
        }
        while (txn_ring.write_issued_bytes() < t.payload_bytes) {
            const uint32_t done = txn_ring.write_issued_bytes();
            const uint32_t n =
                noc_try_write_packet_with_trid(t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done, trid);
            if (n == 0) {
                break;
            }
            txn_ring.add_write_issued_bytes(n);
        }
        if (txn_ring.write_issued_bytes() < t.payload_bytes) {
            break;
        }
        txn_ring.mark_write_issued();
    }
    for (uint32_t s = 0; done_changed != 0; s++, done_changed >>= 1) {
        const Client& client = clients[s];
        if ((done_changed & 1) == 0 || client.state != SLOT_ATTACHED) {
            continue;
        }
        publish_control_page(client);
    }
}

// Attach slot s if its request is an ATTACH the kernel has not answered yet, from a client that has not left.
// The host zeroed the doorbell and filled the control page before writing the
// request.
bool try_attach(uint32_t s) {
    volatile abi::ClientSlot& slot = command_block->slots[s];
    const uint32_t request = slot.request;
    const uint32_t gen = abi::slot_word_gen(request);
    if (abi::slot_word_type(request) != abi::SLOT_ATTACH || gen == abi::slot_word_gen(slot.ack) ||
        slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, gen)) {
        return false;
    }
    Client& client = clients[s];
    client.gen = gen;
    client.accepted = 0;
    client.completed = 0;
    client.control_page.local_addr = slot.control_page.local_addr;
    client.control_page.noc_xy_addr = slot.control_page.noc_xy_addr;
    client.state = SLOT_ATTACHED;
    attached_mask |= 1u << s;
    slot.ack = request;
    return true;
}

// One pass over the client slots: attach, notice exits, free drained slots.
// False once no client is left and none is attaching: the kernel stops.
bool scan_slots() {
    command_block->header.heartbeat = command_block->header.heartbeat + 1;
    command_block->header.free_pull_trid_count = __builtin_popcount(free_pull_trids);
    const uint64_t now = get_timestamp();
    const bool publish_heartbeat = now - heartbeat_published_at >= abi::CONTROL_PAGE_HEARTBEAT_TICKS;
    if (publish_heartbeat) {
        heartbeat_published_at = now;
    }
    bool any_client = false;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        Client& client = clients[s];
        volatile abi::ClientSlot& slot = command_block->slots[s];
        if (client.state == SLOT_ATTACHED && slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, client.gen)) {
            client.state = SLOT_DETACHING;
            attached_mask &= ~(1u << s);
            if (s == turn_slot) {
                turn_bytes = abi::CHUNK_SIZE;
            }
            // Drop the rest of the command being carved for it; a window pull
            // in flight must land before its window and TRID are reused.
            CarveCursor& carve = client.carve;
            if (carve.pull_trid != 0) {
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, carve.pull_trid));
                free_pull_trids |= 1u << carve.pull_trid;
                carve.pull_trid = 0;
            }
            carve.state = CARVE_IDLE;
        }
        if (client.state == SLOT_DETACHING && client.inflight == 0) {
            // FREED lets the host unpin the client's pages, so a control-page publish still in flight lands first.
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
            client.state = SLOT_IDLE;
            slot.ack = abi::slot_word(abi::SLOT_FREED, client.gen);
        }
        if (client.state == SLOT_IDLE) {
            try_attach(s);
        }
        if (publish_heartbeat && client.state == SLOT_ATTACHED) {
            publish_control_page(client);
        }
        any_client |= client.state != SLOT_IDLE;
    }
    if (any_client) {
        return true;
    }
    // A client may be attaching right now: it saw RUNNING and wrote its
    // request after the pass above. Announce STOPPING and look once more, so it
    // is served without a relaunch. Correctness does not rest on this look: a
    // client launches only on STOPPED, and on STOPPING waits for ack or STOPPED.
    command_block->header.state = abi::SERVICE_STOPPING;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        any_client |= try_attach(s);
    }
    if (any_client) {
        command_block->header.state = abi::SERVICE_RUNNING;
    }
    return any_client;
}

// Credit-paced DRAM->L1 stream job (1 job per call per DRISC seat).
// O(1) 4-cursor bounce-ring pipeline (wr_ack <= wr_iss <= dma_land <= dma_iss):
//   - Weight writes on TRIDs 0..n_slots-1 (n_slots <= 8), dynamic VC optional
//   - Async GRANT reads on TRIDs 8..8+n_rx-1 (16B-strided STREAM_GRANT_SCRATCH)
//   - Ordered DATA counter writes on TRIDs 12..12+n_rx-1 (16B-strided STREAM_DATA_SCRATCH)
uint8_t own_mpfe_port_id = 0;
uint8_t ordinary_mpfe_port_id = 0;
uint32_t stream_doorbell_seen = 0;

void run_stream_job(bool dual_stream) {
    struct Pipe {
        uint32_t n_rx, per_e, blk_bytes, chunk_bytes, ring_blocks, n_loads;
        uint32_t w_base, ring_base, grant_sem_addr, data_sem_addr;
        bool stream_ring;
        uint32_t total_per_rx, total_items;
        uint32_t rx_dram_base[abi::STREAM_MAX_RECEIVERS];
        uint16_t rx_xy[abi::STREAM_MAX_RECEIVERS];
        uint64_t rx_data_noc[abi::STREAM_MAX_RECEIVERS];
        uint16_t loads[abi::STREAM_MAX_LOADS];
        uint32_t grant[abi::STREAM_MAX_RECEIVERS];
        bool grant_poll[abi::STREAM_MAX_RECEIVERS];
        uint32_t grant_slot_base;
        uint32_t sub_cnt, sub_bytes;
        uint32_t dma_iss, dma_r, dma_c, dma_l, dma_ce, dma_chunk_base, dma_sub;
        uint32_t wr_iss, wr_ack, wr_r, wr_c, wr_l, wr_ce, wr_off, wr_ring_slot, wr_reg_base, wr_sub;
        uint32_t ack_r, ack_sub;

        bool init(uint32_t call_addr, uint32_t recv_addr, uint32_t gbase, uint32_t& out_cap, uint32_t& out_flags) {
            const volatile abi::StreamCallCommon* c =
                reinterpret_cast<const volatile abi::StreamCallCommon*>(call_addr);
            const volatile abi::StreamSeatReceivers* rv =
                reinterpret_cast<const volatile abi::StreamSeatReceivers*>(recv_addr);
            n_rx = rv->n_receivers;
            per_e = c->per_e;
            blk_bytes = c->blk_bytes;
            chunk_bytes = c->chunk_bytes;
            ring_blocks = c->ring_blocks;
            n_loads = c->n_loads;
            out_cap = c->dma_cap;
            out_flags = c->flags;
            stream_ring = (c->flags & abi::STREAM_FLAG_STREAM_RING) != 0;
            w_base = c->w_base;
            ring_base = c->ring_base;
            grant_sem_addr = c->grant_sem_addr;
            data_sem_addr = c->data_sem_addr;
            grant_slot_base = gbase;
            if (n_rx == 0 || n_rx > abi::STREAM_MAX_RECEIVERS || n_loads == 0 || n_loads > abi::STREAM_MAX_LOADS ||
                per_e == 0 || blk_bytes == 0) {
                total_items = 0;
                return false;
            }
            sub_cnt = (blk_bytes > 24576u && (blk_bytes % 128u) == 0u) ? 2u : 1u;
            sub_bytes = blk_bytes / sub_cnt;
            dma_iss = dma_r = dma_c = dma_l = dma_ce = dma_sub = 0;
            wr_iss = wr_ack = wr_r = wr_c = wr_l = wr_ce = wr_off = wr_ring_slot = wr_sub = 0;
            ack_r = ack_sub = 0;
            for (uint32_t r = 0; r < n_rx; ++r) {
                rx_dram_base[r] = w_base + rv->rx_off[r];
                rx_xy[r] = rv->recv_xy[r];
                rx_data_noc[r] = (static_cast<uint64_t>(rx_xy[r]) << NOC_ADDR_COORD_SHIFT) | data_sem_addr;
                grant[r] = 0;
                grant_poll[r] = false;
            }
            for (uint32_t l = 0; l < n_loads; ++l) {
                loads[l] = c->loads[l];
            }
            total_per_rx = n_loads * per_e;
            total_items = total_per_rx * n_rx * sub_cnt;
            dma_chunk_base = (loads[0] & 0xFFu) * per_e * chunk_bytes;
            wr_reg_base = ((loads[0] >> 8) & 0xFFu) * per_e;
            return true;
        }
    };

    volatile uint32_t* grant_buf = reinterpret_cast<volatile uint32_t*>(l1::STREAM_GRANT_SCRATCH);
    auto start_grant = [&](Pipe& p, uint32_t r) {
        const uint32_t gslot = p.grant_slot_base + r;
        noc_async_read_with_trid(
            l1::STREAM_GRANT_SCRATCH + gslot * 16u,
            abi::NocEndpoint{p.grant_sem_addr, p.rx_xy[r]},
            sizeof(uint32_t),
            8u + gslot);
        p.grant_poll[r] = true;
    };
    auto harvest_grants = [&](Pipe& p) {
        for (uint32_t r = 0; r < p.n_rx; ++r) {
            const uint32_t gslot = p.grant_slot_base + r;
            if (p.grant_poll[r] && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 8u + gslot)) {
                p.grant[r] = grant_buf[gslot * 4u];
                p.grant_poll[r] = false;
            }
        }
    };

    Pipe pipes[2];
    uint32_t cap0 = 0, flags0 = 0, cap1 = 0, flags1 = 0;
    const bool ok0 = pipes[0].init(l1::STREAM_CALL_ADDR, l1::STREAM_RECV_ADDR, 0u, cap0, flags0);
    const bool ok1 =
        dual_stream && pipes[1].init(l1::STREAM_CALL2_ADDR, l1::STREAM_RECV2_ADDR, pipes[0].n_rx, cap1, flags1);
    if (!ok0 && !ok1) {
        return;
    }
    const uint32_t n_pipes = ok1 ? 2u : 1u;
    const uint32_t max_blk = ok1 && pipes[1].sub_bytes > pipes[0].sub_bytes ? pipes[1].sub_bytes : pipes[0].sub_bytes;
    uint32_t n_slots = l1::BOUNCE_BUFFER_SIZE / max_blk;
    if (n_slots > 8u) {
        n_slots = 8u;
    }
    uint32_t dma_cap = cap0;
    if (dma_cap == 0 || dma_cap > n_slots) {
        dma_cap = n_slots;
    }
    const bool dyn_vc = (flags0 & abi::STREAM_FLAG_DYN_VC) != 0;

    experimental::dma_set_burst_size(255);
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID)) {
    }
    if (dyn_vc) {
        noc_set_write_vc_mode(true);
    }
    // MPFE weights (research knob MOE_DRISC_MPFE): own seat port, and the ordinary NOC0 endpoint port from the NOC0
    // seat.
    const volatile abi::StreamCallCommon* mpfe_c =
        reinterpret_cast<const volatile abi::StreamCallCommon*>(l1::STREAM_CALL_ADDR);
    const bool set_mpfe = (flags0 & abi::STREAM_FLAG_SET_MPFE) != 0 && own_mpfe_port_id >= 1 && own_mpfe_port_id <= 3;
    const bool set_ord = set_mpfe && noc_index == 0 && ordinary_mpfe_port_id >= 1 && ordinary_mpfe_port_id <= 3;
    if (set_mpfe) {
        gddr_mc_write_mpfe_weight(own_mpfe_port_id, mpfe_c->mpfe_own & 0x7u);
    }
    if (set_ord) {
        gddr_mc_write_mpfe_weight(ordinary_mpfe_port_id, mpfe_c->mpfe_ord & 0x7u);
    }

    uint32_t slot_l1[8];
    uint8_t slot_pipe[8];
    for (uint32_t s = 0; s < n_slots; ++s) {
        slot_l1[s] = l1::BOUNCE_BUFFER_START + s * max_blk;
    }
    for (uint32_t pi = 0; pi < n_pipes; ++pi) {
        for (uint32_t r = 0; r < pipes[pi].n_rx; ++r) {
            start_grant(pipes[pi], r);
        }
    }

    const uint32_t total_all = pipes[0].total_items + (ok1 ? pipes[1].total_items : 0u);
    uint32_t dma_iss_all = 0, dma_land_all = 0, wr_iss_all = 0, wr_ack_all = 0;
    uint32_t dma_s = 0, wr_s = 0, ack_s = 0;
    uint32_t rr_pipe = 0, rr_burst = 0;

    while (wr_ack_all < total_all) {
        // 1. Issue GDDR DMAs ONLY when receiver grant is ALREADY available (zero HoL blocking!)
        //    and batch 16 blocks per pipe to keep GDDR6 row buffers hot!
        while (dma_iss_all < total_all && (dma_iss_all - dma_land_all) < dma_cap &&
               (dma_iss_all - wr_ack_all) < n_slots) {
            uint32_t pick = n_pipes;
            if (n_pipes == 1u) {
                pick = 0u;
            } else {
                const bool ready0 =
                    pipes[0].dma_iss < pipes[0].total_items && (pipes[0].dma_c < pipes[0].grant[pipes[0].dma_r]);
                const bool ready1 =
                    pipes[1].dma_iss < pipes[1].total_items && (pipes[1].dma_c < pipes[1].grant[pipes[1].dma_r]);
                if (ready0 && ready1) {
                    pick = rr_pipe;
                    if (++rr_burst >= 16u) {
                        rr_burst = 0;
                        rr_pipe ^= 1u;
                    }
                } else if (ready0) {
                    pick = 0u;
                    rr_pipe = 0u;
                    rr_burst = 0;
                } else if (ready1) {
                    pick = 1u;
                    rr_pipe = 1u;
                    rr_burst = 0;
                } else {
                    break;
                }
            }
            Pipe& p = pipes[pick];
            const uint64_t src_dram =
                static_cast<uint64_t>(p.rx_dram_base[p.dma_r]) + p.dma_chunk_base + p.dma_sub * p.sub_bytes;
            experimental::dma_async_read<false>(dma_read_stream, src_dram, slot_l1[dma_s], p.sub_bytes);
            slot_pipe[dma_s] = static_cast<uint8_t>(pick);
            ++p.dma_iss;
            ++dma_iss_all;
            if (++dma_s == n_slots) {
                dma_s = 0;
            }
            if (++p.dma_sub == p.sub_cnt) {
                p.dma_sub = 0;
                if (++p.dma_r == p.n_rx) {
                    p.dma_r = 0;
                    ++p.dma_c;
                    if (++p.dma_ce == p.per_e) {
                        p.dma_ce = 0;
                        if (++p.dma_l < p.n_loads) {
                            p.dma_chunk_base = (p.loads[p.dma_l] & 0xFFu) * p.per_e * p.chunk_bytes;
                        }
                    } else {
                        p.dma_chunk_base += p.chunk_bytes;
                    }
                }
            }
        }

        // 2. Retire completed GDDR DMAs.
        if (dma_land_all < dma_iss_all) {
            dma_land_all = dma_iss_all - experimental::dma_get_reads_outstanding(dma_read_stream);
        }

        // 3. Issue NoC weight writes for landed slots.
        while (wr_iss_all < dma_land_all) {
            Pipe& p = pipes[slot_pipe[wr_s]];
            if (p.wr_c >= p.grant[p.wr_r]) {
                harvest_grants(p);
                if (p.wr_c >= p.grant[p.wr_r]) {
                    if (!p.grant_poll[p.wr_r]) {
                        start_grant(p, p.wr_r);
                    }
                    break;
                }
            }
            const uint32_t ring_slot = p.stream_ring ? p.wr_ring_slot : (p.wr_reg_base + p.wr_ce);
            const abi::NocEndpoint dst{p.ring_base + ring_slot * p.blk_bytes + p.wr_sub * p.sub_bytes, p.rx_xy[p.wr_r]};
            while (p.wr_off < p.sub_bytes) {
                const uint32_t n = noc_try_write_packet_with_trid(
                    slot_l1[wr_s] + p.wr_off, dst.at_offset(p.wr_off), p.sub_bytes - p.wr_off, wr_s);
                if (n == 0) {
                    break;
                }
                p.wr_off += n;
            }
            if (p.wr_off < p.sub_bytes) {
                break;
            }
            p.wr_off = 0;
            if (p.wr_sub == 0 && !p.grant_poll[p.wr_r] && p.grant[p.wr_r] < p.total_per_rx &&
                p.grant[p.wr_r] <= p.wr_c + 12u) {
                start_grant(p, p.wr_r);
            }
            ++p.wr_iss;
            ++wr_iss_all;
            if (++wr_s == n_slots) {
                wr_s = 0;
            }
            if (++p.wr_sub == p.sub_cnt) {
                p.wr_sub = 0;
                if (++p.wr_r == p.n_rx) {
                    p.wr_r = 0;
                    ++p.wr_c;
                    if (++p.wr_ring_slot == p.ring_blocks) {
                        p.wr_ring_slot = 0;
                    }
                    if (++p.wr_ce == p.per_e) {
                        p.wr_ce = 0;
                        if (++p.wr_l < p.n_loads) {
                            p.wr_reg_base = ((p.loads[p.wr_l] >> 8) & 0xFFu) * p.per_e;
                        }
                    }
                }
            }
        }

        // 4. Retire oldest in-flight weight writes and bump DATA semaphore via atomic inc.
        while (wr_ack_all < wr_iss_all && ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, ack_s)) {
            Pipe& p = pipes[slot_pipe[ack_s]];
            ++p.wr_ack;
            ++wr_ack_all;
            if (++ack_s == n_slots) {
                ack_s = 0;
            }
            if (++p.ack_sub == p.sub_cnt) {
                p.ack_sub = 0;
                noc_fast_atomic_increment<DM_DEDICATED_NOC, true>(
                    noc_index, write_at_cmd_buf, p.rx_data_noc[p.ack_r], NOC_UNICAST_WRITE_VC, 1u, 31u, false);
                if (++p.ack_r == p.n_rx) {
                    p.ack_r = 0;
                }
            }
        }

        // 5. Harvest proactive grant polls on both pipes.
        for (uint32_t pi = 0; pi < n_pipes; ++pi) {
            harvest_grants(pipes[pi]);
            if (pipes[pi].dma_iss < pipes[pi].total_items) {
                const uint32_t r = pipes[pi].dma_r;
                if (!pipes[pi].grant_poll[r] && pipes[pi].grant[r] < pipes[pi].total_per_rx &&
                    pipes[pi].grant[r] <= pipes[pi].dma_c + 12u) {
                    start_grant(pipes[pi], r);
                }
            }
        }
    }

    for (uint32_t pi = 0; pi < n_pipes; ++pi) {
        for (uint32_t r = 0; r < pipes[pi].n_rx; ++r) {
            if (pipes[pi].grant_poll[r]) {
                const uint32_t gslot = pipes[pi].grant_slot_base + r;
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 8u + gslot)) {
                }
            }
        }
    }
    while (!ncrisc_noc_nonposted_atomics_flushed(noc_index)) {
    }
    if (dyn_vc) {
        noc_set_write_vc_mode(false);
    }
    if (set_mpfe) {
        gddr_mc_write_mpfe_weight(own_mpfe_port_id, 0u);
    }
    if (set_ord) {
        gddr_mc_write_mpfe_weight(ordinary_mpfe_port_id, 0u);
    }
    experimental::dma_restore_default_transfer_attrs();
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
}

int main() {
    do_crt1(reinterpret_cast<uint32_t tt_l1_ptr*>(MEM_DRISC_INIT_LOCAL_L1_BASE_SCRATCH));
    noc_boot(command_block->header.noc2axi_niu_mask);
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
    dma_boot();
    bank_size = command_block->header.bank_size;
    for (uint32_t i = 0; i < abi::BANK_ENDPOINTS; i++) {
        bank_noc_xy_addr[i] = command_block->header.bank_noc_xy_addr[i];
    }
    own_mpfe_port_id = command_block->header.own_mpfe_port;
    ordinary_mpfe_port_id = command_block->header.ordinary_mpfe_port;
    stream_doorbell_seen = *reinterpret_cast<const volatile uint32_t*>(l1::STREAM_DOORBELL_ADDR);
    command_block->header.build.magic = build_block.magic;
    command_block->header.build.abi_version = build_block.abi_version;
    command_block->header.state = abi::SERVICE_RUNNING;

    TransactionRing txn_ring;
    BounceArena bounce_arena(l1::BOUNCE_BUFFER_START, l1::BOUNCE_BUFFER_SIZE);
    DmaInFlight dma;

    // main loop: retire -> accept -> issue writes, one non-blocking pass per tick. Ticks
    // never wait on NOC completion, so slot scans keep running through
    // sustained load. The first tick scans, attaching the launching client.
    for (uint32_t spins = 0;; ++spins) {
        if ((spins & (abi::SLOT_SCAN_TICK_INTERVAL - 1)) == 0 && !scan_slots()) {
            break;
        }
        const uint32_t bell = *reinterpret_cast<const volatile uint32_t*>(l1::STREAM_DOORBELL_ADDR);
        if (bell != stream_doorbell_seen) {
            const uint32_t delta = bell - stream_doorbell_seen;
            stream_doorbell_seen = bell;
            run_stream_job(delta >= 2u);
            continue;
        }
        const uint32_t done_changed = retire_transactions(txn_ring, bounce_arena, dma);
        accept_transactions(txn_ring, bounce_arena, dma);
        issue_writes(txn_ring, dma, done_changed);
    }

    // No client is left, so every transaction retired and every carve is idle.
    // The last done_count publish must land before STOPPED tells the host it may reset the core.
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
    command_block->header.state = abi::SERVICE_STOPPED;
    return 0;
}
