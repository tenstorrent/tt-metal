// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host RDMA service: carries host-posted writes from L1 or DRAM over the fabric.
//
// Each open channel is one host queue feeding one router channel. The loop visits only the channels that have work
// (ChannelRing below): an open channel without requests costs its share of one look at the host's counts, whatever
// their number. A visit runs two stages for its channel, at most one packet each:
//   Send:  the channel's oldest started packet goes to the router once its source read has landed, within the router's
//          credits. A request's last packet also publishes `consumed`: every read of the request has landed, so its
//          queue entry and its sources are free. The completion counters, not `consumed`, report that the data has
//          arrived.
//   Start: a read starts into a staging slot, for the next packet of the request being split (ChannelStream) or for the
//          first packet of the next queued request (decode_and_launch_first).
//
// Slots: a packet holds a staging slot from its read until its write has left L1. The slots are shared by every
// channel, each on its own transaction ID (slot + 1). Sent slots queue in the order they were sent, and Start takes the
// oldest once the NoC reports its write has left; every slot starts in that queue. A slot keeps its header between
// packets: a packet writes only its command fields, and copies in a route only when the slot last carried another
// (RouteCache).
//
// Credits: `credit_limit` is `sent` plus the router's free slots at the last refresh. Send may reach it, and Start may
// run `prestage` reads past it, more when fewer channels share the slots. Writes to the routers are posted: nothing
// waits for an acknowledgement, and a router sees each packet's credit after its data (one core, one VC).
//
// NoC: a status register takes about 7 cycles to load, and loads that overlap share them, so each stage loads its
// slot's status and its command buffers' together. The slot decides whether the stage runs. A busy command buffer is
// waited for: a channel that gave up its turn instead would leave the port idle until its next visit. The transport
// confirms a command was accepted only before polling its transaction ID, and adds the NoC software counters in
// batches.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Blackhole with a dedicated NoC (the DRAM core, or a Tensix BRISC): reads and sends do not touch the NoC software
// counters, and sync_noc_counters adds both before every barrier.
#if defined(ARCH_BLACKHOLE) && NOC_MODE == 0
#define HOST_RDMA_DEDICATED_NOC
#endif

namespace tt::tt_fabric::host_rdma::device {

namespace abi = service_abi;
using Header = PACKET_HEADER_TYPE;

#ifdef COMPILE_FOR_DRISC
constexpr ProgrammableCoreType SERVICE_CORE_TYPE = ProgrammableCoreType::DRAM;
#else
constexpr ProgrammableCoreType SERVICE_CORE_TYPE = ProgrammableCoreType::TENSIX;
#endif

constexpr uint32_t HEADER_BYTES = sizeof(Header);
static_assert(HEADER_BYTES % abi::NOC_ALIGNMENT == 0);
// Puts each packet's payload at the DRAM read alignment in its slot, which a NoC read out of DRAM needs.
constexpr uint32_t HEADER_PAD =
    (NOC_DRAM_READ_ALIGNMENT_BYTES - HEADER_BYTES % NOC_DRAM_READ_ALIGNMENT_BYTES) % NOC_DRAM_READ_ALIGNMENT_BYTES;

constexpr uint32_t UNTRACKED_TRID = 0;
constexpr uint32_t MAX_SLOTS = abi::WINDOW;
// The most packets one channel may have started and not yet sent: the length of its ring of started slots.
constexpr uint32_t LEAD = MAX_SLOTS / 2;
static_assert(MAX_SLOTS > 0 && MAX_SLOTS <= NOC_MAX_TRANSACTION_ID, "Each staging slot needs its own nonzero TRID");
static_assert((MAX_SLOTS & (MAX_SLOTS - 1)) == 0 && (LEAD & (LEAD - 1)) == 0, "Rings index with a mask");

constexpr uint8_t SLOT_MASK = 0x0Fu;  // a started-slot entry: the slot, and LAST_BIT on a request's last packet
constexpr uint8_t LAST_BIT = 0x80u;
static_assert(MAX_SLOTS - 1 <= SLOT_MASK && (SLOT_MASK & LAST_BIT) == 0);
constexpr uint8_t NO_SLOT = 0xFFu;
constexpr uint32_t PASSES_PER_ROUND = 64;
constexpr uint16_t NO_ROUTE_CHIP = 0xFFFFu;

constexpr uint8_t READ_BUF = read_cmd_buf;
constexpr uint8_t DATA_BUF = write_reg_cmd_buf;
constexpr uint8_t SYNC_BUF = write_at_cmd_buf;
#if defined(HOST_RDMA_DEDICATED_NOC)
static_assert(READ_BUF != DATA_BUF && READ_BUF != SYNC_BUF && DATA_BUF != SYNC_BUF);
constexpr bool BATCH_NOC_COUNTERS = true;
#else
constexpr bool BATCH_NOC_COUNTERS = false;
#endif

using Sender = WorkerToFabricEdmSenderBase<false, 0, 0, DATA_BUF, SYNC_BUF>;

// ---------------------------------------------------------------- NoC Status
using DeliveryAddress = Header::HeaderNocAddr;

// The NIU's per-transaction-ID counters, indexed by staging slot (transaction ID slot + 1).
struct SlotStatus {
    static constexpr uint32_t OUTGOING = NIU_MST_WRITE_REQS_OUTGOING_ID(1) - NIU_MST_REQS_OUTSTANDING_ID(1);
    const volatile uint32_t* outstanding;  // NIU_MST_REQS_OUTSTANDING_ID(1) on this core's NoC

    explicit SlotStatus(uint8_t noc) :
        outstanding(reinterpret_cast<const volatile uint32_t*>(
            (noc << NOC_INSTANCE_OFFSET_BIT) + NOC_STATUS(NIU_MST_REQS_OUTSTANDING_ID(1)))) {}

    // Requests on the ID awaiting a response: only the slot's read, since its writes are posted.
    FORCE_INLINE bool read_landed(uint8_t slot) const { return outstanding[slot] == 0; }
    // Writes on the ID the NIU has not yet sent: 0 once the slot's data has left L1.
    FORCE_INLINE bool write_left(uint8_t slot) const { return outstanding[OUTGOING + slot] == 0; }
};

// Blackhole BabyRISCV can reorder a later TRID status load ahead of command-issue stores.
// Confirm the NIU accepted the newest command on `cmd_buf` before polling its TRID.
FORCE_INLINE void confirm_cmd_buf_accepted(uint8_t cmd_buf, uint8_t noc) {
    asm volatile("fence" ::: "memory");
    while (!noc_cmd_buf_ready(noc, cmd_buf)) {
    }
    asm volatile("fence" ::: "memory");
}

// Copies words `W...` of an L1 object written by another agent (the host, or a poster core) into the same words of
// `out`: independent whole-word loads the core can overlap, instead of a narrow load waited on wherever each field is
// used. The words are counted from the start of the whole object, so the reads share one base address.
template <uint32_t... W, typename T>
FORCE_INLINE void read_words(T& out, const volatile T& from) {
    static_assert(((W < sizeof(T) / sizeof(uint32_t)) && ...));
    const volatile uint32_t* words = reinterpret_cast<const volatile uint32_t*>(&from);
    const uint32_t values[] = {words[W]...};
    uint32_t i = 0;
    ((__builtin_memcpy(reinterpret_cast<char*>(&out) + W * sizeof(uint32_t), &values[i++], sizeof(uint32_t))), ...);
}

// A queued request's two parts, each read as whole words: the source part (words 0-2) before the source read, the
// target part (words 3-6) while it is in flight.
static_assert(offsetof(abi::Request, source) == 0 && sizeof(abi::Source) == 3 * sizeof(uint32_t));
static_assert(offsetof(abi::Request, target) == 3 * sizeof(uint32_t) && sizeof(abi::Target) == 4 * sizeof(uint32_t));
FORCE_INLINE void read_source(abi::Request& out, const volatile abi::Request& queued) {
    read_words<0, 1, 2>(out, queued);
}
FORCE_INLINE void read_target(abi::Request& out, const volatile abi::Request& queued) {
    read_words<3, 4, 5, 6>(out, queued);
}
// The host encodes the cores of a request.
static_assert(abi::noc_core(1, 2) == NOC_XY_ENCODING(1, 2) && abi::NOC_CORE_BITS == 2 * NOC_ADDR_NODE_ID_BITS);

// ---------------------------------------------------------------- Shared Staging Pool
struct Slot {
    uint32_t hdr_addr;
    uint16_t route_chip;
    uint16_t wire_bytes;

    FORCE_INLINE volatile tt_l1_ptr Header* header() const {
        return reinterpret_cast<volatile tt_l1_ptr Header*>(hdr_addr);
    }
    FORCE_INLINE uint32_t payload_addr() const { return hdr_addr + HEADER_BYTES; }
};
static_assert(sizeof(Slot) == 8);

// A slot is owned by a channel (reading, or read and waiting to be sent) or released: queued in `released`, oldest
// first, from its send until a Start takes it again once its write has left L1. Every send goes out on one command
// buffer, so the oldest leaves first. All slots start released, with nothing to write.
struct StagingPool {
    Slot slots[MAX_SLOTS];
    uint32_t count;  // slots in all
    uint32_t head;   // the oldest released slot
    uint32_t tail;   // slots released so far
    uint8_t released[MAX_SLOTS];

    static FORCE_INLINE uint32_t trid(uint8_t slot) { return uint32_t(slot) + 1; }
    FORCE_INLINE void release(uint32_t& tail, uint8_t slot) { released[tail++ & (MAX_SLOTS - 1)] = slot; }
    FORCE_INLINE uint8_t oldest_released(uint32_t head) const { return released[head & (MAX_SLOTS - 1)]; }

    // `count` slots of `stride` bytes from `base`, as the host sized them to the core's L1.
    void init(uint32_t base, uint32_t stride, uint32_t count) {
        ASSERT(count > 0 && count <= MAX_SLOTS);
        for (uint32_t i = 0; i < count; ++i) {
            Slot& sl = slots[i];
            sl.hdr_addr = base + i * stride + HEADER_PAD;
            sl.route_chip = NO_ROUTE_CHIP;
            sl.wire_bytes = 0;
            PreparedUnicastMap::init_header(sl.header());
            released[i] = static_cast<uint8_t>(i);
        }
        this->count = count;
        head = 0;
        tail = count;
    }
};

// ---------------------------------------------------------------- Per-Channel State
// The rest of a multi-packet request after its first packet (decode_and_launch_first), which Start splits into packets.
// `remaining != 0` is the single source of truth for whether one is in progress; single-packet writes never use it.
struct ChannelStream {
    // Only `remaining` advances. Unsigned subtraction from the fixed exclusive ends gives each packet's
    // addresses, even when an end is exactly 2^32. Every packet but the last carries the channel's max_payload.
    uint32_t src_end_lo;
    uint32_t dst_end_lo;
    uint32_t remaining;
    uint32_t src_core;
    uint32_t dst_high;
    uint32_t dst_node;
    DeliveryAddress counter;
    uint16_t route_chip;
    uint8_t increment;  // added to the counter when the last packet lands; 0: none

    FORCE_INLINE bool active() const { return remaining != 0; }
};

// Everything one channel needs: packet cursors, its host queue, the request being split, and the
// embedded WorkerToFabricEdmSender owning all router state. One object, so the loop holds one pointer.
struct Channel {
    uint32_t sent;
    uint32_t started;
    uint8_t started_slots[LEAD];  // packets started, not yet sent: (slot & SLOT_MASK) | (is_last ? LAST_BIT : 0)
    volatile tt_l1_ptr abi::Channel* abi_ch;
    const volatile tt_l1_ptr uint8_t* posted;  // the channel's byte in Header::posted
    uint32_t cached_produced;                  // requests posted, as last observed
    uint32_t loaded;                           // requests whose first read has started
    uint32_t consumed;                         // requests whose last packet has been sent
    uint32_t max_payload;
    uint32_t credit_limit;       // `sent` may advance to here: sent + free router slots at the last refresh
    uint32_t published_started;  // `started` and `sent` as last added to the NoC software counters
    uint32_t published_sent;
    Channel* next;  // the channel visited after this one; stale while this one rests
    ChannelStream stream;
    Sender connection;  // the router channel this host queue feeds

    // The host's count of posted requests, as it stood when `count` (its low byte) was read.
    FORCE_INLINE void see_posted(uint32_t count) { cached_produced = loaded + static_cast<uint8_t>(count - loaded); }

    // Re-read the host's count only once every known request has been taken.
    FORCE_INLINE bool has_queued_request() {
        if (loaded == cached_produced) {
            invalidate_l1_cache();
            see_posted(*posted);
        }
        return loaded != cached_produced;
    }

    FORCE_INLINE uint8_t entry_at(uint32_t cursor) const { return started_slots[cursor & (LEAD - 1)]; }
    FORCE_INLINE void set_entry(uint32_t cursor, uint8_t entry) { started_slots[cursor & (LEAD - 1)] = entry; }
};
// Channels (8 x 192 B) and the route cache (3,200 B) leave the rest of the 8 KB private memory to the stack.
static_assert(sizeof(Channel) <= 192);

// ---------------------------------------------------------------- Globals (DRISC/BRISC Private RAM)
volatile tt_l1_ptr abi::Layout* layout;
const tt_l1_ptr routing_l1_info_t* routing_table;
uint16_t my_mesh_id;  // routing_table->my_mesh_id, kept here: the table is fixed for the service's life

Channel channels[abi::MAX_CHANNELS]{};

StagingPool staging{};

uint8_t open_channels[abi::MAX_CHANNELS];
uint32_t num_open;
uint32_t prestage;  // reads each channel's Start may run ahead of its router credits; set in ChannelRing
uint32_t open_mask;
uint32_t rounds;

// ---------------------------------------------------------------- Which Channel Next
// A channel has work while the count of its posted requests, which the host writes, differs from the count of its
// consumed ones. That one test covers a request still queued, one being split and packets not yet sent, because a
// request is consumed when its last packet is sent.
//
// The channels with work form a ring and are visited in turn. The other open channels rest: they are not visited, but
// every few visits the loop looks at the counts of all channels at once, which share two words, for a resting channel
// whose count is not the one it rested at. A request the ring missed for any reason would so be found by the next look.
//
// Resting channels with a new request are newcomers. Those one look finds are visited at once, ahead of the ring: one
// on its own for up to two packets, several for one packet each. Then they enter the ring a visit or two further on,
// where their turn comes when their first reads have about landed, instead of a whole lap later. Their wait so hardly
// depends on how many channels are busy. A channel found drained leaves the ring, unless it is the only one in it: the
// ring is never empty while a channel is open.
//
// A visit only notes what it found (`moving`). The ring changes in one place, update(), between two visits.
struct ChannelRing {
    // One byte per channel, laid out as Header::posted and compared a word at a time.
    union Lanes {
        uint32_t words[2];
        uint8_t bytes[abi::MAX_CHANNELS];
    };
    static_assert(sizeof(Lanes) == abi::MAX_CHANNELS);

    // A look costs about 30 cycles and a visit that sends a packet 150 to 200: fewer visits between two looks find a
    // new request sooner and slow the busy channels more.
    static constexpr uint32_t VISITS_PER_LOOK = 4;

    Channel* current;          // the channel the next round starts with
    Channel* resume;           // while newcomers are visited: where the ring goes on; else null
    Channel* moving;           // the last of the newcomers being visited, or a channel found drained, or null
    uint32_t size;             // channels in the ring, and the newcomers
    uint32_t visits_per_look;  // visits until the next look
    Lanes ignored;             // 0 for a resting channel, 0xFF for any other
    Lanes rested_at;           // the count a resting channel rested at, 0xFF for any other

    // Not 0 in the bytes of the resting channels whose count, in `counts`, has moved.
    FORCE_INLINE uint32_t moved(uint32_t word, uint32_t counts) const {
        return (counts | ignored.words[word]) ^ rested_at.words[word];
    }

    // When no channel rests there is nothing to look for, and the look only ends the inner loop.
    void set_visits_per_look() { visits_per_look = (size == num_open) ? PASSES_PER_ROUND : VISITS_PER_LOOK; }

    // Reads past the credits hold their slots for as long as the router gives none, so together they must leave a slot
    // for the other channels. A channel alone in the ring takes `slots - sharers`, and each one that joins, up to
    // `sharers` in all, takes one more: slots - 1 at most. With no other channel open there is nobody to starve.
    void set_prestage() {
        const uint32_t slots = staging.count;
        const uint32_t sharers = (slots - 1 < LEAD) ? slots - 1 : LEAD;
        if (num_open == 1) {
            prestage = LEAD;
        } else if (size > sharers) {
            prestage = 0;
        } else {
            prestage = (size == 1) ? slots - sharers : 1;
        }
    }

    // Puts every open channel in the ring. Those without work leave it on their first visit.
    void rebuild() {
        for (uint32_t i = 0; i < num_open; ++i) {
            channels[open_channels[i]].next = &channels[open_channels[(i + 1 == num_open) ? 0 : i + 1]];
        }
        current = &channels[open_channels[0]];
        resume = nullptr;
        moving = nullptr;
        size = num_open;
        for (uint32_t word = 0; word < 2; ++word) {
            ignored.words[word] = ~0u;
            rested_at.words[word] = ~0u;
        }
        set_visits_per_look();
        set_prestage();
    }

    // Adds the channels whose count moved, of the four in one word, to the ring of newcomers behind `last` (null: none
    // yet). Returns the new last one.
    FORCE_INLINE Channel* add_newcomers(uint32_t word, uint32_t counts, uint32_t lanes, Channel* last) {
        for (Channel* four = &channels[word * sizeof(uint32_t)]; lanes != 0;) {
            const uint32_t shift = __builtin_ctz(lanes) & ~7u;
            const uint32_t lane = 0xFFu << shift;
            lanes &= ~lane;
            ignored.words[word] |= lane;
            rested_at.words[word] |= lane;
            Channel* const ch = &four[shift / 8];
            ch->see_posted(counts >> shift);
            ch->next = ch;
            if (last != nullptr) {
                ch->next = last->next;
                last->next = ch;
            }
            last = ch;
            ++size;
        }
        return last;
    }

    // Puts the newcomers, visited by now, into the ring after its next channel, or after the next two if the visits
    // were only one: a read takes about three visits to land.
    FORCE_INLINE void enter(Channel* last) {
        Channel* const first = last->next;
        const bool one_visit = first == last && last->started - last->sent < 2;
        Channel* const before = one_visit ? resume->next : resume;
        last->next = before->next;
        before->next = first;
    }

    FORCE_INLINE void leave(Channel* ch) {
        Channel* before = ch->next;
        while (before->next != ch) {
            before = before->next;
        }
        before->next = ch->next;
        const uint32_t c = ch - channels;
        ignored.bytes[c] = 0;
        rested_at.bytes[c] = static_cast<uint8_t>(ch->consumed);
        --size;
    }

    // Called when a look finds a moved count or visits left a note: moves channels, and returns the one to visit now.
    // `next` is the one whose turn it is, and the other arguments are the look's: the counts and moved() of both words.
    [[gnu::noinline]] Channel* update(
        Channel* next, uint32_t counts0, uint32_t counts1, uint32_t moved0, uint32_t moved1) {
        if (resume != nullptr) {
            enter(moving);
            next = resume;
            resume = nullptr;
        } else if (moving != nullptr && moving->consumed == moving->cached_produced) {
            leave(moving);  // else its last visit found a new request
        }
        moving = nullptr;
        if ((moved0 | moved1) != 0) {
            const uint32_t others = size;
            resume = next;
            moving = add_newcomers(1, counts1, moved1, add_newcomers(0, counts0, moved0, nullptr));
            visits_per_look = (size - others == 1) ? 2 : size - others;
            set_prestage();
            return moving->next;
        }
        set_visits_per_look();
        set_prestage();
        return next;
    }
};

ChannelRing ring{};

// ---------------------------------------------------------------- Platform NoC Transport
// Owns the source reads, the sends to the routers, and the polls that tell when a slot's read has landed and its write
// has left, with their lazy confirmation.
// All router slot, credit, and doorbell protocol state lives inside WorkerToFabricEdmSender.
struct NocTransport {
    uint8_t unconfirmed_read_slot;
    uint8_t unconfirmed_write_slot;

    void forget_commands() {
        unconfirmed_read_slot = NO_SLOT;
        unconfirmed_write_slot = NO_SLOT;
    }

    [[gnu::noinline]] void setup_cmd_bufs() {
        forget_commands();
        noc_async_read_set_trid(UNTRACKED_TRID);
        // The open channels share the send command buffers: set up on one of them, then aimed by each send.
        if (num_open != 0) {
            Channel& first = channels[open_channels[0]];
            first.connection.setup_stateful_send_cmd_bufs</*posted=*/true>(noc_index);
        }
    }

    // Adds the reads and sends each channel counted since the last call to the NoC software counters, which the
    // barriers compare with the hardware's. Every barrier (open, close, shutdown) calls it first; the counts wrap with
    // the counters, so an exact delta needs no more frequent call.
    [[gnu::noinline]] void sync_noc_counters() {
#if defined(HOST_RDMA_DEDICATED_NOC)
        uint32_t reads = 0;
        uint32_t writes = 0;
        for (uint32_t i = 0; i < num_open; ++i) {
            Channel& ch = channels[open_channels[i]];
            reads += ch.started - ch.published_started;
            writes += ch.sent - ch.published_sent;
            ch.published_started = ch.started;
            ch.published_sent = ch.sent;
        }
        if (reads != 0) {
            noc_reads_num_issued[noc_index] += reads;
        }
        // A send is a posted write for the packet and a non-posted write for the credit.
        noc_posted_writes_num_issued[noc_index] += writes;
        noc_increment_nonposted_writes_issued(noc_index, writes);
        noc_increment_nonposted_writes_acked(noc_index, writes);
#endif
    }

    void prepare_handshake() {
        sync_noc_counters();
        forget_commands();
        noc_async_read_set_trid(UNTRACKED_TRID);
        ncrisc_noc_set_transaction_id(noc_index, DATA_BUF, UNTRACKED_TRID);
    }

    // The caller saw READ_BUF ready (ready_to_start).
    FORCE_INLINE uint32_t
    issue_read(const Slot& sl, uint8_t slot_idx, uint32_t src_core, uint32_t src_lo, uint32_t bytes) {
        const uint32_t hdr_addr = sl.hdr_addr;
#if defined(HOST_RDMA_DEDICATED_NOC)
        noc_cmd_buf_set_targ_addr_coordinate(noc_index, READ_BUF, src_core);
        ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(noc_index, READ_BUF, StagingPool::trid(slot_idx));
        // As noc_async_read_with_state, without its split into bursts: a packet fits one. noc_reads_num_issued is added
        // by sync_noc_counters before the next barrier.
        ASSERT(bytes <= NOC_MAX_BURST_SIZE);
        DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_STATE(noc_index, src_lo, hdr_addr + HEADER_BYTES, bytes);
        ncrisc_noc_read_with_state<noc_mode, /*inc_num_issued=*/false, /*one_packet=*/false, /*skip_cmdbuf_chk=*/true>(
            noc_index, READ_BUF, src_lo, hdr_addr + HEADER_BYTES, bytes);
#else
        noc_async_read_set_trid(StagingPool::trid(slot_idx));
        noc_async_read_one_packet((uint64_t(src_core) << NOC_ADDR_COORD_SHIFT) | src_lo, sl.payload_addr(), bytes);
#endif
        unconfirmed_read_slot = slot_idx;
        return hdr_addr;
    }

    // `bufs`: from the poll_read_landed that found the slot's read landed.
    FORCE_INLINE void issue_send(Channel& ch, const Slot& sl, uint8_t slot_idx, Sender::SendCmdBufsStatus bufs) {
        ch.connection.retarget_and_send_current_slot</*posted=*/true, /*update_counter=*/!BATCH_NOC_COUNTERS>(
            sl.hdr_addr, sl.wire_bytes, StagingPool::trid(slot_idx), bufs, noc_index);
        unconfirmed_write_slot = slot_idx;
    }

    // Send: whether the slot's read has landed, and in `bufs` whether the send command buffers were ready.
    FORCE_INLINE bool poll_read_landed(uint8_t slot, const SlotStatus& status, Sender::SendCmdBufsStatus& bufs) {
        if (slot == unconfirmed_read_slot) {
            confirm_cmd_buf_accepted(READ_BUF, noc_index);
            unconfirmed_read_slot = NO_SLOT;
        }
        const bool landed = status.read_landed(slot);
        bufs = {
            .data_ready = noc_cmd_buf_ready(noc_index, DATA_BUF),
            .credit_ready = noc_cmd_buf_ready(noc_index, SYNC_BUF)};
        return landed;
    }

    // Start: whether the slot's write has left L1. If so, READ_BUF is ready on return.
    FORCE_INLINE bool ready_to_start(uint8_t slot, const SlotStatus& status) {
        if (slot == unconfirmed_write_slot) {
            confirm_cmd_buf_accepted(DATA_BUF, noc_index);
            unconfirmed_write_slot = NO_SLOT;
        }
        const bool left = status.write_left(slot);
        bool buf_ready = noc_cmd_buf_ready(noc_index, READ_BUF);
        if (!left) {
            return false;
        }
        while (!buf_ready) {
            buf_ready = noc_cmd_buf_ready(noc_index, READ_BUF);
        }
        return true;
    }
};

NocTransport transport{};

// ---------------------------------------------------------------- Route Cache
// One prepared route map per chip the packets' maps carry them to: the destination, or this mesh's exit chip toward
// another mesh. A slot remembers the chip whose map its header holds and copies another one in only when the next
// packet's differs; the final node is written per packet. A map is built out of line, when
// its chip is first needed.
struct RouteCache {
    static constexpr uint32_t ENTRIES = 32;  // a 32-chip mesh without aliasing

    struct Route {
        uint16_t chip;  // NO_ROUTE_CHIP: empty
        PreparedUnicastMap map;
    };

    uint32_t active_words;
    Route entries[ENTRIES];

    void init(const tt_l1_ptr routing_l1_info_t* table) {
        active_words = PreparedUnicastMap::active_words(table);
        for (uint32_t i = 0; i < ENTRIES; ++i) {
            entries[i].chip = NO_ROUTE_CHIP;
        }
    }

    [[gnu::noinline, gnu::cold]] void build(Route& route, uint16_t chip) {
        route.map.prepare(chip, routing_table);
        route.chip = chip;
    }

    FORCE_INLINE void install_route(Slot& sl, uint16_t chip) {
        if (sl.route_chip == chip) {
            return;
        }
        Route& route = entries[chip & (ENTRIES - 1)];
        if (route.chip != chip) {
            build(route, chip);
        }
        route.map.install(sl.header(), active_words);
        sl.route_chip = chip;
    }
};
static_assert(sizeof(RouteCache) <= 3200, "RouteCache exceeds the DRISC's private memory budget");

RouteCache routes{};

// The packet's NoC command: a write, which also adds `increment` to `counter` once it has landed unless that is 0.
FORCE_INLINE void write_command(
    volatile tt_l1_ptr Header* hdr,
    DeliveryAddress dst,
    DeliveryAddress counter,
    uint32_t increment,
    uint32_t payload) {
    if (increment != 0) {
        hdr->to_noc_fused_unicast_write_atomic_inc(
            dst, counter, increment, /*flush=*/true, static_cast<uint16_t>(payload));
    } else {
        hdr->to_noc_unicast_write(dst, static_cast<uint16_t>(payload));
    }
}

// ---------------------------------------------------------------- Start: a Request's First Packet
// Decodes the next queued request (the caller saw one, and took `slot`) in two halves: the source part launches the
// first packet's read and records what it decides, then the target part writes the header and route while the read is
// in flight. A single-packet request bypasses ChannelStream completely.
FORCE_INLINE void decode_and_launch_first(Channel& ch, uint8_t slot, uint32_t started) {
    ChannelStream& st = ch.stream;
    const uint32_t loaded = ch.loaded;
    const volatile abi::Request& queued = ch.abi_ch->queue[loaded & (abi::QUEUE_DEPTH - 1)];
    ch.loaded = loaded + 1;

    abi::Request d{};
    read_source(d, queued);
    const abi::Source& src = d.source;
    ASSERT(src.size && src.size % abi::NOC_ALIGNMENT == 0);
    const uint32_t step = ch.max_payload;
    const bool single_pkt = (src.size <= step);
    const uint32_t payload = single_pkt ? src.size : step;
    ASSERT((HEADER_BYTES + payload) % abi::NOC_ALIGNMENT == 0);

    Slot& sl = staging.slots[slot];
    const uint32_t hdr_addr = transport.issue_read(sl, slot, src.core, src.addr, payload);
    // What the source part decides is recorded right after the read: the packet's slot entry and, for a multi-packet
    // write, the stream's source half.
    sl.wire_bytes = static_cast<uint16_t>(HEADER_BYTES + payload);
    ch.set_entry(started, single_pkt ? static_cast<uint8_t>(slot | LAST_BIT) : slot);
    if (!single_pkt) {
        st.src_end_lo = src.addr + src.size;
        st.src_core = src.core;
        st.remaining = src.size - step;
    }

    read_target(d, queued);
    const abi::Target& target = d.target;
    // The chip the maps carry the packet to, as fabric_set_unicast_route picks it, with this mesh's id from private RAM
    // rather than the routing table in L1.
    const uint32_t mesh = target.node >> 16;
    const uint16_t route_chip = (mesh < MAX_NUM_MESHES && my_mesh_id != mesh) ? routing_table->exit_node_table[mesh]
                                                                              : static_cast<uint16_t>(target.node);
    const auto dst = DeliveryAddress::from_core(target.core, target.addr);
    const auto counter = DeliveryAddress::from_core(target.counter_core, target.counter_addr);

    auto* hdr = reinterpret_cast<volatile tt_l1_ptr Header*>(hdr_addr);
    hdr->dst_start_node_id = target.node;
    if (single_pkt) {
        write_command(hdr, dst, counter, target.increment, payload);
    } else {
        hdr->to_noc_unicast_write(dst, static_cast<uint16_t>(payload));

        st.dst_end_lo = dst.lo + src.size;
        st.dst_high = dst.hi;
        st.dst_node = target.node;
        st.route_chip = route_chip;
        st.increment = static_cast<uint8_t>(target.increment);
        st.counter = counter;
    }

    routes.install_route(sl, route_chip);
}

// ---------------------------------------------------------------- Start: the Rest of a Request
// Starts the next packet of the channel's stream: issues its read first, then writes its header while the read is in
// flight.
FORCE_INLINE void launch_stream_packet(Channel& ch, uint8_t slot, uint32_t started) {
    ChannelStream& st = ch.stream;
    const uint32_t rem = st.remaining;
    const uint32_t step = ch.max_payload;
    const uint32_t payload = (rem <= step) ? rem : step;
    ASSERT((HEADER_BYTES + payload) % abi::NOC_ALIGNMENT == 0);

    Slot& sl = staging.slots[slot];
    const uint32_t hdr_addr = transport.issue_read(sl, slot, st.src_core, st.src_end_lo - rem, payload);

    const uint32_t rem_after = rem - payload;
    st.remaining = rem_after;

    auto* hdr = reinterpret_cast<volatile tt_l1_ptr Header*>(hdr_addr);
    const DeliveryAddress dst{st.dst_end_lo - rem, st.dst_high};
    hdr->dst_start_node_id = st.dst_node;
    if (rem_after == 0) {
        write_command(hdr, dst, st.counter, st.increment, payload);
        ch.set_entry(started, static_cast<uint8_t>(slot | LAST_BIT));
    } else {
        hdr->to_noc_unicast_write(dst, static_cast<uint16_t>(payload));
        ch.set_entry(started, slot);
    }
    sl.wire_bytes = static_cast<uint16_t>(HEADER_BYTES + payload);

    routes.install_route(sl, st.route_chip);
}

// ---------------------------------------------------------------- Send -> Start, Channel by Channel
// Takes the oldest released slot, from any channel, once the NoC reports its write has left L1; false if there is
// none or its write is still leaving.
FORCE_INLINE bool take_oldest_released(uint32_t& head, uint32_t tail, const SlotStatus& status, uint8_t& slot) {
    if (head == tail) {
        return false;
    }
    slot = staging.oldest_released(head);
    if (!transport.ready_to_start(slot, status)) {
        return false;
    }
    ++head;
    return true;
}

// Visits the channels with work in turn, Send -> Start for each, and looks at the host's counts in between. Slots go
// back to the pool only when a Start needs one, so a slot freed by any channel goes to whichever channel next has work.
[[gnu::noinline]] void run_round(uint32_t n) {
    const SlotStatus status(noc_index);
    uint32_t released_head = staging.head;
    uint32_t released_tail = staging.tail;
    Channel* ch = ring.current;
    uint32_t sent = ch->sent;
    uint32_t started = ch->started;
    uint32_t credit_limit = ch->credit_limit;
    uint32_t in_ring = ring.size;
    uint32_t prestage = device::prestage;
    // At most LEAD packets are started and not yet sent.
    const auto start_has_room = [&] { return started - sent < LEAD; };
    // Signed: when prestage shrinks because another channel joined the ring, `started` can already be past the limit.
    const auto credits_allow_start = [&] { return static_cast<int32_t>(credit_limit + prestage - started) > 0; };
    const auto store_cursors = [&] {
        ch->sent = sent;
        ch->started = started;
        ch->credit_limit = credit_limit;
    };
    const auto load_cursors = [&] {
        sent = ch->sent;
        started = ch->started;
        credit_limit = ch->credit_limit;
    };

    for (int32_t left = n * PASSES_PER_ROUND; left > 0;) {
        for (uint32_t visits = ring.visits_per_look; visits != 0; --visits) {
            // Re-read the credits only when they block Send, or a Start this visit.
            if (sent == credit_limit || !credits_allow_start()) {
                credit_limit = sent + ch->connection.get_num_free_write_slots();
            }

            // 1. Send the oldest packet whose read has landed. A request's last packet publishes `consumed`.
            if (sent == started) {
                // Drained: note it, and end the visits before the next look.
                if (in_ring != 1 && !ch->stream.active() && ch->loaded == ch->cached_produced) {
                    ring.moving = ch;
                    visits = 1;
                }
            } else if (sent != credit_limit) {
                const uint8_t entry = ch->entry_at(sent);
                const uint8_t slot = entry & SLOT_MASK;
                Sender::SendCmdBufsStatus bufs;
                if (transport.poll_read_landed(slot, status, bufs)) {
                    transport.issue_send(*ch, staging.slots[slot], slot, bufs);
                    staging.release(released_tail, slot);
                    ++sent;
                    if (entry & LAST_BIT) {
                        const uint32_t cons = ch->consumed + 1;
                        ch->consumed = cons;
                        ch->abi_ch->consumed = cons;
                    }
                }
            }

            // 2. Start the next packet of the request being split, or else of the next queued request, in the oldest
            // sent slot, taken back once its write has left.
            if (start_has_room() && credits_allow_start()) {
                const bool streaming = ch->stream.active();
                if (streaming || ch->has_queued_request()) {
                    uint8_t slot;
                    if (take_oldest_released(released_head, released_tail, status, slot)) {
                        if (streaming) {
                            launch_stream_packet(*ch, slot, started);
                        } else {
                            decode_and_launch_first(*ch, slot, started);
                            // A newcomer on its own with nothing more to start gives up its second visit.
                            if (in_ring != 1 && ch->next == ch && !ch->stream.active() &&
                                ch->loaded == ch->cached_produced) {
                                visits = 1;
                            }
                        }
                        ++started;
                    }
                }
            }

            if (in_ring != 1) {  // alone in the ring, a channel keeps its cursors in registers
                store_cursors();
                ch = ch->next;
                load_cursors();
            }
        }

        // 3. Look at every channel's count at once, for a resting channel with a new request.
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* posted =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(&layout->header.posted[0]);
        const uint32_t counts0 = posted[0];
        const uint32_t counts1 = posted[1];
        left -= ring.visits_per_look;
        const uint32_t moved0 = ring.moved(0, counts0);
        const uint32_t moved1 = ring.moved(1, counts1);
        if ((moved0 | moved1 | reinterpret_cast<uint32_t>(ring.moving)) != 0) {
            store_cursors();
            ch = ring.update(ch, counts0, counts1, moved0, moved1);
            load_cursors();
            in_ring = ring.size;
            prestage = device::prestage;
        }
    }

    store_cursors();
    ring.current = ch;
    staging.head = released_head;
    staging.tail = released_tail;
}

// ---------------------------------------------------------------- Cold Membership & Lifecycle
[[gnu::noinline]] void rebuild_channels() {
    num_open = 0;
    for (uint32_t c = 0; c < abi::MAX_CHANNELS; ++c) {
        if ((open_mask >> c) & 1u) {
            open_channels[num_open++] = static_cast<uint8_t>(c);
        }
    }
    ring.rebuild();
}

[[gnu::noinline]] void open_channel(uint32_t c) {
    auto& ctl_abi = layout->channels[c];
    transport.prepare_handshake();

    const uint32_t capacity = layout->header.staging_stride - HEADER_PAD - HEADER_BYTES;
    const uint32_t consumed = ctl_abi.consumed;
    Channel& ch = channels[c];
    ch = Channel{};
    ch.abi_ch = &ctl_abi;
    ch.posted = &layout->header.posted[c];
    ch.loaded = consumed;
    ch.consumed = consumed;
    ch.max_payload = (ctl_abi.max_payload < capacity) ? ctl_abi.max_payload : capacity;  // as the host caps it

    Sender& conn = ch.connection;
    conn.init<SERVICE_CORE_TYPE>(
        /*connected_to_persistent_fabric=*/true,
        static_cast<uint8_t>(ctl_abi.router_x),
        static_cast<uint8_t>(ctl_abi.router_y),
        ctl_abi.slots_base,
        static_cast<uint8_t>(ctl_abi.num_slots),
        ctl_abi.connection_semaphore_addr,
        ctl_abi.connection_info_addr,
        static_cast<uint16_t>(ctl_abi.slot_bytes),
        ctl_abi.producer_cursor_addr,
        &ctl_abi.credits,
        &ctl_abi.teardown,
        reinterpret_cast<uint32_t>(&ctl_abi.cursor_scratch[0]),
        ctl_abi.free_slots_stream,
        StreamId{0xFFFFFFFFu},
        DATA_BUF,
        SYNC_BUF);
    conn.open();

    ch.cached_produced = consumed;

    open_mask |= (1u << c);
    rebuild_channels();
    transport.setup_cmd_bufs();
}

[[gnu::noinline]] void close_channel(uint32_t c) {
    Channel& ch = channels[c];
    if (ch.sent != ch.started || ch.stream.active()) {
        return;
    }
    // Every write has left L1 before the router sees the teardown request, as when the service shuts down.
    transport.prepare_handshake();
    noc_async_full_barrier();
    ch.connection.close();

    open_mask &= ~(1u << c);
    rebuild_channels();
    transport.setup_cmd_bufs();
}

[[gnu::noinline]] bool end_round() {
    invalidate_l1_cache();
    layout->header.heartbeat = ++rounds;
    if (layout->header.terminate != 0) {
        return true;
    }
    // Open or close the channels whose bit the host changed.
    const uint32_t active = layout->header.active_channels;
    for (uint32_t c = 0, changed = active ^ open_mask; changed != 0; ++c, changed >>= 1) {
        if ((changed & 1u) == 0) {
            continue;
        }
        if ((active >> c) & 1u) {
            open_channel(c);
        } else {
            close_channel(c);
        }
    }
    return false;
}

[[gnu::noinline]] void shutdown() {
    // As close_channel: every write has left L1 before a router sees the teardown request.
    transport.prepare_handshake();
    noc_async_full_barrier();
    for (uint32_t i = 0; i < num_open; ++i) {
        channels[open_channels[i]].connection.close();
    }
}

[[gnu::noinline]] void run() {
    while (true) {
        const uint32_t n = num_open;
        if (n != 0) {
            run_round(n);
        }
        if (end_round()) {
            break;
        }
    }
}

}  // namespace tt::tt_fabric::host_rdma::device

void kernel_main() {
    using namespace tt::tt_fabric::host_rdma::device;
    layout = reinterpret_cast<volatile tt_l1_ptr abi::Layout*>(get_arg_val<uint32_t>(0));
    auto& header = layout->header;
    staging.init(header.staging_addr, header.staging_stride, header.staging_slots);

#ifdef COMPILE_FOR_DRISC
    noc_async_read_set_trid(UNTRACKED_TRID);
    noc_async_read(
        get_noc_addr(header.routing_table_src_x, header.routing_table_src_y, MEM_TENSIX_ROUTING_TABLE_BASE),
        header.routing_table_addr,
        sizeof(tt::tt_fabric::routing_l1_info_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    routing_table = reinterpret_cast<const tt_l1_ptr routing_l1_info_t*>(header.routing_table_addr);
#else
    routing_table = reinterpret_cast<const tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
#endif
    routes.init(routing_table);
    my_mesh_id = routing_table->my_mesh_id;
    transport.setup_cmd_bufs();
    run();
    shutdown();
}
