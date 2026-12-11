// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Test host_rdma service (fabric_domains_perf exp 13; measurement only, never ships). Same ABI and behaviour as the
// library service (tt_metal/fabric/impl/kernels/host_rdma_service.cpp), so the host, the posters and the cross-domain
// encode cannot tell them apart; its loop is the one exp 13 measured fastest on one RISC (64 KiB requests: 31 GB/s
// against the library's 15, 8 KB packets, P150x8).
//
// The loop (DATA and L1 modes). The staging slots form a ring of groups of TEST_SERVICE_GROUP slots, tracked by three
// counts that only grow (as mux v2 tracks its transaction-ID ring): groups filled, sent and retired. Each pass:
// - retire: while a sent group's posted writes have left L1 (one transaction-ID poll), its slots are free and the
//   requests whose last packet it carried are published as consumed;
// - send: the oldest filled group whose reads landed (one transaction-ID poll) goes to the router back to back, as
//   posted writes under one write transaction ID, with router slots taken from a cached count;
// - fill: while a group is free, it is filled from one channel: per packet the header (see below) and the read of its
//   payload into the staging slot, all under the group's read transaction ID.
// Only the newest transfer on a command buffer can still be untaken (every later issue waits for the buffer), so a
// group's ID is polled only after checking that its newest transfer was taken.
// Headers: each staging slot keeps its header and a record of what it holds. Per packet only the NoC address is
// written; command type and size only when the slot's differ; the completion fields once per request; the route only
// when the slot's route differs: copied as the route's 13 header words from local memory when the request spans more
// than one packet (the words are read back once per route), computed otherwise. Per request: the source, destination
// and completion NoC addresses and a route id are computed once; the request is copied without zero-filling.
// The completion increment asks the receiver to flush the writes first only when it goes to another core than the data
// (the receiver's NoC keeps order to one core).
//
// Modes (TEST_SERVICE_MODE): 0 DATA (payload read from its source; the production shape), 1 L1 (no per-packet read;
// staging holds stale bytes), 2 REPLAY (the first request's header written to each router slot once, then credits
// only: no payload moves; the host_rdma channel's own ceiling; valid for one-packet requests to one place),
// 3 READONLY (as DATA, but only each request's completion goes to the router, as a payload-free atomic increment:
// the rate one core reads its sources at, with the loop around it).
// Measurement switches: TEST_SERVICE_FLUSH (1 default: the library's rule; 0 never; 2 always, the library before the
// fix), TEST_SERVICE_ROUTE_EACH_REQUEST (every request counts as a new route: a different destination per request on
// an unchanged path), TEST_SERVICE_PMC_EV3/_EV4 (mcycle, minstret and two Blackhole event counters from packet
// PMC_FIRST to PMC_LAST), TEST_SERVICE_ICOUNT (per-step minstret (1) or mcycle (2) totals). The counters are written at
// exit (header pad; the per-step totals at the start of the staging area), pad[8] = 1 last.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_flow_control_helpers.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_stream_regs.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"

namespace abi = tt::tt_fabric::host_rdma::service_abi;

#ifndef TEST_SERVICE_MODE
#define TEST_SERVICE_MODE 0
#endif
#ifndef TEST_SERVICE_GROUP
#define TEST_SERVICE_GROUP 2
#endif
#ifndef TEST_SERVICE_FLUSH
#define TEST_SERVICE_FLUSH 1
#endif
#ifndef TEST_SERVICE_ROUTE_EACH_REQUEST
#define TEST_SERVICE_ROUTE_EACH_REQUEST 0
#endif
#ifndef TEST_SERVICE_PMC_EV3
#define TEST_SERVICE_PMC_EV3 0
#endif
#ifndef TEST_SERVICE_PMC_EV4
#define TEST_SERVICE_PMC_EV4 0
#endif
#ifndef TEST_SERVICE_ICOUNT
#define TEST_SERVICE_ICOUNT 0
#endif

namespace {

constexpr uint32_t MODE_DATA = 0;
constexpr uint32_t MODE_L1 = 1;
constexpr uint32_t MODE_REPLAY = 2;
constexpr uint32_t MODE_READONLY = 3;
constexpr uint32_t MODE = TEST_SERVICE_MODE;
static_assert(MODE == MODE_DATA || MODE == MODE_L1 || MODE == MODE_REPLAY || MODE == MODE_READONLY);
constexpr bool READS = MODE == MODE_DATA || MODE == MODE_READONLY;

constexpr bool ROUTE_EACH_REQUEST = TEST_SERVICE_ROUTE_EACH_REQUEST != 0;
// Router data writes are posted and a group is retired once its writes left L1 (mux v2's pattern); REPLAY's
// credit-only path stays non-posted.
constexpr bool POSTED = MODE != MODE_REPLAY;
constexpr bool PMC = TEST_SERVICE_PMC_EV3 != 0 || TEST_SERVICE_PMC_EV4 != 0;
constexpr uint32_t PMC_FIRST = 1000;
constexpr uint32_t PMC_LAST = 51000;
constexpr uint32_t ICOUNT = TEST_SERVICE_ICOUNT;

constexpr uint32_t HEADER_BYTES = sizeof(PACKET_HEADER_TYPE);
static_assert(HEADER_BYTES % abi::NOC_ALIGNMENT == 0);
// Puts each packet's payload on a PAYLOAD_ALIGNMENT boundary of its staging slot.
constexpr uint32_t HEADER_PAD =
    (abi::PAYLOAD_ALIGNMENT - HEADER_BYTES % abi::PAYLOAD_ALIGNMENT) % abi::PAYLOAD_ALIGNMENT;

#ifdef COMPILE_FOR_DRISC
constexpr ProgrammableCoreType SERVICE_CORE_TYPE = ProgrammableCoreType::DRAM;
#else
constexpr ProgrammableCoreType SERVICE_CORE_TYPE = ProgrammableCoreType::TENSIX;
#endif

// ---- Counters -------------------------------------------------------------------------------------------------------

template <uint32_t CSR>
FORCE_INLINE uint32_t read_csr() {
    uint32_t value;
    asm volatile("csrr %0, %1" : "=r"(value) : "i"(CSR) : "memory");
    return value;
}

// PMC window: mcycle, minstret, event 3, event 4 at its two edges, and the packet counts there.
uint32_t pmc_begin[4];
uint32_t pmc_end[4];
uint32_t pmc_begin_packets = 0;
uint32_t pmc_end_packets = 0;
FORCE_INLINE void pmc_snapshot(uint32_t* out) {
    out[0] = read_csr<0xB00>();  // mcycle
    out[1] = read_csr<0xB02>();  // minstret
    out[2] = read_csr<0xB03>();  // mhpmcounter3
    out[3] = read_csr<0xB04>();  // mhpmcounter4
}

// Per-step totals (TEST_SERVICE_ICOUNT). S_CAL is an empty step: the counter reads' own cost.
enum Step : uint32_t { S_PASS, S_RETIRE, S_FILL, S_REQ, S_HEADER, S_READ, S_SEND, S_SLOT, S_WRITE, S_CAL, NUM_STEPS };
uint32_t step_total[NUM_STEPS];
uint32_t step_calls[NUM_STEPS];
FORCE_INLINE uint32_t step_counter_now() {
    if constexpr (ICOUNT == 1) {
        return read_csr<0xB02>();
    } else if constexpr (ICOUNT == 2) {
        return read_csr<0xB00>();
    } else {
        return 0;
    }
}
struct StepScope {
    Step step;
    uint32_t start;
    FORCE_INLINE explicit StepScope(Step s) : step(s), start(step_counter_now()) {}
    FORCE_INLINE ~StepScope() {
        if constexpr (ICOUNT != 0) {
            step_total[step] += step_counter_now() - start;
            step_calls[step]++;
        }
    }
};

uint32_t packets_started = 0;
uint32_t slot_waits = 0;      // packets that found the router's slots full
uint32_t wait_cycles = 0;     // their wait, from the first full check to the slot
uint32_t route_computes = 0;  // routes computed into a header
uint32_t route_copies = 0;    // routes copied into a header as route words
uint32_t first_start = 0;
uint32_t last_retire = 0;
uint32_t starve_cycles = 0;  // no request to start, counted up to the next packet (so not the idle tail)
uint32_t starve_start = 0;
bool starving = false;

// Packets started: the span's start, the starvation it ends, the PMC window edges.
FORCE_INLINE void count_packets(uint32_t n) {
    if (packets_started == 0) {
        first_start = get_timestamp_32b();
    }
    if (starving) {
        starving = false;
        starve_cycles += get_timestamp_32b() - starve_start;
    }
    const uint32_t before = packets_started;
    packets_started += n;
    if constexpr (PMC) {
        if (before < PMC_FIRST && packets_started >= PMC_FIRST) {
            pmc_snapshot(pmc_begin);
            pmc_begin_packets = packets_started;
        } else if (before < PMC_LAST && packets_started >= PMC_LAST) {
            pmc_snapshot(pmc_end);
            pmc_end_packets = packets_started;
        }
    }
}

// ---- Channels, requests -------------------------------------------------------------------------------------------

// What a packet's route depends on: its destination, and for a write out of the domain, the exit.
struct RouteKey {
    uint16_t dst_dev_id;
    uint16_t dst_mesh_id;
    uint16_t exit_dev_id;
    uint16_t exit_mesh_id;
    uint8_t route;
    uint8_t out_cable;
    bool operator==(const RouteKey& o) const {
        return dst_dev_id == o.dst_dev_id && dst_mesh_id == o.dst_mesh_id && exit_dev_id == o.exit_dev_id &&
               exit_mesh_id == o.exit_mesh_id && route == o.route && out_cable == o.out_cable;
    }
};

// The request a channel is turning into packets, and what is computed once for it.
struct RequestState {
    abi::Request req;
    RouteKey key;
    // NoC addresses as the receiving router uses them (dst, completion) or as this core reads (src).
    uint64_t src_noc_base;
    uint64_t dst_noc_base;
    uint64_t completion_noc;
    uint32_t route_id;  // changes when the route does
    uint32_t seq;       // the request's sequence number
    uint32_t offset;    // bytes already put into packets
    bool flush;
    bool multi_packet;  // spans more than one packet
    bool open;          // has bytes left to put into packets
};

// An open channel: its router connection, the host queue's counts and its current request.
struct ChannelState {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    uint32_t loaded;         // requests taken from the queue
    uint32_t consumed;       // requests acknowledged, as published to the host
    uint32_t produced_seen;  // the host's produced count when last read
    uint32_t max_payload;    // the channel entry's, read once
    uint32_t free_slots;     // router slots known free and not yet taken
    uint32_t replay_headers_written;
    uint32_t wait_start;  // instruments: the current router-slot wait
    bool waiting;
    RequestState cur;
};

volatile tt_l1_ptr abi::Header* header;
volatile tt_l1_ptr abi::Channel* channels;
#ifdef COMPILE_FOR_DRISC
const tt_l1_ptr tt::tt_fabric::routing_l1_info_t* routing_table;
#endif
// Kernels run no static constructors: each state is constructed in open_channel().
alignas(ChannelState) uint8_t state_storage[sizeof(ChannelState) * abi::MAX_CHANNELS];
bool initialized[abi::MAX_CHANNELS];
FORCE_INLINE ChannelState& state(uint32_t c) { return reinterpret_cast<ChannelState*>(state_storage)[c]; }
uint8_t active[abi::MAX_CHANNELS];  // open channels, in entry order
uint32_t num_active = 0;
uint32_t next_active = 0;
uint32_t next_route_id = 0;
uint32_t next_req_seq = 0;

constexpr uint32_t NO_CHANNEL = abi::MAX_CHANNELS;
uint32_t stateful_cmd_bufs_channel = NO_CHANNEL;
FORCE_INLINE void forget_stateful_cmd_bufs() { stateful_cmd_bufs_channel = NO_CHANNEL; }
FORCE_INLINE void use_stateful_cmd_bufs(uint32_t c) {
    if (stateful_cmd_bufs_channel != c) {
        state(c).conn.setup_stateful_send_cmd_bufs<POSTED>(noc_index);
        stateful_cmd_bufs_channel = c;
    }
}

constexpr uint32_t NO_PACKET_TRID = 0;
FORCE_INLINE StreamId unused_stream() { return StreamId{std::numeric_limits<uint32_t>::max()}; }

// Whether the NoC has taken the last request issued on `cmd_buf` (a transaction ID poll is valid after that).
// Blackhole's BabyRISCV can perform a later load before the stores that issued a NoC request.
FORCE_INLINE bool noc_took_request(uint32_t cmd_buf, uint8_t noc = noc_index) {
    asm volatile("fence" ::: "memory");
    const bool taken = noc_cmd_buf_ready(noc, cmd_buf);
    asm volatile("fence" ::: "memory");
    return taken;
}

FORCE_INLINE abi::Endpoint load_endpoint(const volatile abi::Endpoint& e) {
    abi::Endpoint out;
    out.addr = e.addr;
    out.x = e.x;
    out.y = e.y;
    return out;
}

// The request's fields this service uses (no zero-fill of the 64 B copy first).
FORCE_INLINE abi::Request load_request(const volatile abi::Request& r) {
    abi::Request q;
    q.src = load_endpoint(r.src);
    q.dst = load_endpoint(r.dst);
    q.completion = load_endpoint(r.completion);
    q.size = r.size;
    q.completion_inc = r.completion_inc;
    q.dst_dev_id = r.dst_dev_id;
    q.dst_mesh_id = r.dst_mesh_id;
    q.route = r.route;
    if (q.route != abi::ROUTE_IN_DOMAIN) {  // the exit only for a write into another domain
        q.out_cable = r.out_cable;
        q.exit_dev_id = r.exit_dev_id;
        q.exit_mesh_id = r.exit_mesh_id;
    } else {
        q.out_cable = 0;
        q.exit_dev_id = 0;
        q.exit_mesh_id = 0;
    }
    return q;
}

FORCE_INLINE RouteKey key_of(const abi::Request& r) {
    return RouteKey{r.dst_dev_id, r.dst_mesh_id, r.exit_dev_id, r.exit_mesh_id, r.route, r.out_cable};
}

// A NoC address as the receiving router uses it (what the header's to_noc_* setters store).
FORCE_INLINE uint64_t edm_noc_addr(uint32_t x, uint32_t y, uint32_t addr) {
    const auto components = get_noc_address_components(get_noc_addr(x, y, addr));
    return safe_get_noc_addr(
        components.first.x, components.first.y, components.second, tt::tt_fabric::edm_to_local_chip_noc);
}

// The receiver delivers a write's packets and its increment on one NoC VC, which keeps order to one core
// (router_local_delivery.hpp): it needs to flush the writes first only when the increment goes to another core.
FORCE_INLINE bool flush_for(const abi::Request& r) {
    return TEST_SERVICE_FLUSH == 2 ||
           (TEST_SERVICE_FLUSH == 1 && (r.completion.x != r.dst.x || r.completion.y != r.dst.y));
}

// The next request of channel c into s.cur, with its per-request values. False when the channel has none.
FORCE_INLINE bool load_next_request(uint32_t c, ChannelState& s) {
    StepScope scope(S_REQ);
    if (s.loaded == s.produced_seen) {
        invalidate_l1_cache();  // the pass does not fence: see the host's latest produced count
        s.produced_seen = channels[c].produced;
        if (s.loaded == s.produced_seen) {
            if (!starving && packets_started != 0) {
                starving = true;
                starve_start = get_timestamp_32b();
            }
            return false;
        }
    }
    RequestState& r = s.cur;
    r.req = load_request(channels[c].queue[s.loaded & (abi::QUEUE_DEPTH - 1)]);
    const RouteKey previous = r.key;
    r.key = key_of(r.req);
    if (ROUTE_EACH_REQUEST || r.route_id == 0 || !(previous == r.key)) {
        r.route_id = ++next_route_id;
    }
    r.seq = ++next_req_seq;
    r.src_noc_base = get_noc_addr(r.req.src.x, r.req.src.y, r.req.src.addr);
    r.dst_noc_base = edm_noc_addr(r.req.dst.x, r.req.dst.y, r.req.dst.addr);
    if (r.req.completion_inc != 0) {
        r.completion_noc = edm_noc_addr(r.req.completion.x, r.req.completion.y, r.req.completion.addr);
        r.flush = flush_for(r.req);
    }
    r.offset = 0;
    r.multi_packet = r.req.size > s.max_payload;
    r.open = true;
    s.loaded++;
    return true;
}

// Takes one router slot for a packet. False (and the wait recorded) when the router has none free.
FORCE_INLINE bool take_router_slot(ChannelState& s) {
    if (s.free_slots == 0) {
        s.free_slots = s.conn.get_num_free_write_slots();
        if (s.free_slots == 0) {
            if (!s.waiting) {
                s.waiting = true;
                s.wait_start = get_timestamp_32b();
                slot_waits++;
            }
            return false;
        }
    }
    if (s.waiting) {
        s.waiting = false;
        wait_cycles += get_timestamp_32b() - s.wait_start;
    }
    s.free_slots--;
    return true;
}

// ---- Headers --------------------------------------------------------------------------------------------------------

FORCE_INLINE void set_unicast_route(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t dev_id, uint16_t mesh_id) {
#ifdef COMPILE_FOR_DRISC
    fabric_set_unicast_route(hdr, dev_id, mesh_id, routing_table);
#else
    fabric_set_unicast_route(hdr, dev_id, mesh_id);
#endif
}

// As the library service's set_route: into another domain as
// tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp sends.
FORCE_INLINE void set_route(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, const abi::Request& r) {
    const bool in_domain = r.route == abi::ROUTE_IN_DOMAIN;
    if (r.route != abi::ROUTE_ON_CABLE) {
        set_unicast_route(hdr, in_domain ? r.dst_dev_id : r.exit_dev_id, in_domain ? r.dst_mesh_id : r.exit_mesh_id);
    }
    if (in_domain) {
        return;
    }
    if (r.route == abi::ROUTE_ON_CABLE) {
        for (uint32_t b = 0; b < sizeof(hdr->route_buffer); b++) {
            hdr->route_buffer[b] = 0;
        }
        hdr->routing_fields.value = 0;
        hdr->mcast_params_64 = 0;
    } else if (r.route == abi::ROUTE_TO_EXIT_CHIP) {
        for (uint32_t b = 0; b < sizeof(hdr->route_buffer); b++) {
            if (hdr->route_buffer[b] & Routing2DCodec::ACTION_LOCAL_DELIVER) {
                hdr->route_buffer[b] = r.out_cable;
            }
        }
    } else {
        hdr->inter_domain_exit.mesh_id = r.exit_mesh_id;
        hdr->inter_domain_exit.chip_id = static_cast<uint8_t>(r.exit_dev_id);
        hdr->inter_domain_exit.action = r.out_cable;
    }
    hdr->dst_start_mesh_id = r.dst_mesh_id;
    hdr->dst_start_chip_id = r.dst_dev_id;
}

// The route's header words: from the routing/exit field to the end of the multicast params, one run that holds all
// fabric_set_unicast_route and set_route write.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
constexpr uint32_t ROUTE_RUN_BEGIN = offsetof(PACKET_HEADER_TYPE, routing_fields);
constexpr uint32_t ROUTE_RUN_END = offsetof(PACKET_HEADER_TYPE, mcast_params_64) + sizeof(uint64_t);
static_assert(
    offsetof(PACKET_HEADER_TYPE, route_buffer) > ROUTE_RUN_BEGIN &&
        offsetof(PACKET_HEADER_TYPE, dst_start_node_id) > offsetof(PACKET_HEADER_TYPE, route_buffer) &&
        offsetof(PACKET_HEADER_TYPE, mcast_params_64) > offsetof(PACKET_HEADER_TYPE, dst_start_node_id),
    "the route fields form one run in this order");
#pragma GCC diagnostic pop
static_assert(ROUTE_RUN_BEGIN % sizeof(uint32_t) == 0 && ROUTE_RUN_END % sizeof(uint32_t) == 0);
constexpr uint32_t ROUTE_RUN_WORDS = (ROUTE_RUN_END - ROUTE_RUN_BEGIN) / sizeof(uint32_t);
uint32_t route_words[ROUTE_RUN_WORDS];
uint32_t route_words_id = 0;  // the route id they hold (0: none)

template <size_t... I>
FORCE_INLINE void copy_route_words_to(volatile tt_l1_ptr uint32_t* dst, std::index_sequence<I...>) {
    ((dst[I] = route_words[I]), ...);
}
template <size_t... I>
FORCE_INLINE void read_route_words_from(volatile tt_l1_ptr uint32_t* src, std::index_sequence<I...>) {
    ((route_words[I] = src[I]), ...);
}

// A staging slot: its header's address and what the header holds.
struct SlotState {
    uint32_t staging;    // header address in L1
    uint32_t route_id;   // the route it holds (0: none)
    uint32_t kind;       // payload size | fused bit
    uint32_t fused_req;  // the request whose completion fields it holds
    uint32_t bytes;      // header and payload bytes of its packet
};
SlotState slot_state[abi::WINDOW];

// The header of r's packet at r.offset in `slot`.
constexpr uint32_t KIND_ATOMIC = 0x40000000u;  // READONLY: a payload-free completion increment

FORCE_INLINE void form_header(SlotState& slot, const RequestState& r, uint32_t payload, bool last) {
    StepScope scope(S_HEADER);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot.staging);
    if constexpr (MODE == MODE_READONLY) {
        if (!(last && r.req.completion_inc != 0)) {
            slot.bytes = 0;  // not sent
            return;
        }
    }
    if (slot.route_id != r.route_id) {
        auto* run = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging + ROUTE_RUN_BEGIN);
        if (route_words_id == r.route_id) {
            copy_route_words_to(run, std::make_index_sequence<ROUTE_RUN_WORDS>{});
            route_copies++;
        } else {
            set_route(hdr, r.req);
            route_computes++;
            if (r.multi_packet) {  // other slots will want this route: keep its words
                read_route_words_from(run, std::make_index_sequence<ROUTE_RUN_WORDS>{});
                route_words_id = r.route_id;
            }
        }
        slot.route_id = r.route_id;
    }
    if constexpr (MODE == MODE_READONLY) {
        if (slot.kind != KIND_ATOMIC || slot.fused_req != r.seq) {
            hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                get_noc_addr(r.req.completion.x, r.req.completion.y, r.req.completion.addr),
                r.req.completion_inc,
                /*flush=*/false});
            slot.kind = KIND_ATOMIC;
            slot.fused_req = r.seq;
        }
        slot.bytes = HEADER_BYTES;
        return;
    }
    const bool fused = last && r.req.completion_inc != 0;
    // Both command layouts start with the write's NoC address.
    hdr->command_fields.unicast_write.noc_address = r.dst_noc_base + r.offset;
    const uint32_t kind = payload | (fused ? 0x80000000u : 0u);
    if (slot.kind != kind) {
        hdr->noc_send_type = fused ? tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC : tt::tt_fabric::NOC_UNICAST_WRITE;
        hdr->payload_size_bytes = payload;
        slot.kind = kind;
        slot.bytes = align(HEADER_BYTES + payload, abi::NOC_ALIGNMENT);
    }
    if (fused && slot.fused_req != r.seq) {
        hdr->command_fields.unicast_seminc_fused.semaphore_noc_address = r.completion_noc;
        hdr->command_fields.unicast_seminc_fused.val = r.req.completion_inc;
        hdr->command_fields.unicast_seminc_fused.flush = r.flush;
        slot.fused_req = r.seq;
    }
}

// ---- The loop -------------------------------------------------------------------------------------------------------

// NUM_GROUPS groups of GROUP_SLOTS staging slots, used as a ring and tracked by counts that only grow:
// retired <= sent <= filled <= retired + NUM_GROUPS. Count n is group n % NUM_GROUPS; each group has its own read and
// write transaction ID.
constexpr uint32_t GROUP_SLOTS = TEST_SERVICE_GROUP;
static_assert(abi::WINDOW % GROUP_SLOTS == 0, "the staging slots split into whole groups");
constexpr uint32_t NUM_GROUPS = abi::WINDOW / GROUP_SLOTS;
static_assert((NUM_GROUPS & (NUM_GROUPS - 1)) == 0, "the ring index is a mask");
static_assert(2 * NUM_GROUPS + 1 <= 15, "a read and a write transaction ID per group");
struct Group {
    uint8_t channel;
    uint8_t packets;
    uint8_t requests_done;  // requests whose last packet is in this group
};
Group groups[NUM_GROUPS];
uint32_t filled = 0;          // groups whose packets were formed and reads issued
uint32_t sent = 0;            // groups written to the router
uint32_t retired = 0;         // groups whose writes were acknowledged
uint32_t newest_written = 0;  // 1 + the newest group with writes (READONLY groups can have none); 0: none
FORCE_INLINE uint32_t group_of(uint32_t n) { return n & (NUM_GROUPS - 1); }
FORCE_INLINE uint32_t read_trid(uint32_t n) { return 1 + group_of(n); }
FORCE_INLINE uint32_t write_trid(uint32_t n) { return 1 + NUM_GROUPS + group_of(n); }
FORCE_INLINE SlotState* slots_of(uint32_t n) { return &slot_state[group_of(n) * GROUP_SLOTS]; }

FORCE_INLINE uint32_t next_channel() {
    if (num_active == 1) {
        return active[0];
    }
    const uint32_t c = active[next_active];
    next_active = next_active + 1 == num_active ? 0 : next_active + 1;
    return c;
}

// Fills group `filled` from the next channel with work: per packet its header and the read of its payload. False when
// no channel has any.
bool fill_group() {
    StepScope scope(S_FILL);
    for (uint32_t tried = 0; tried < num_active; tried++) {
        const uint32_t c = next_channel();
        ChannelState& s = state(c);
        if (!s.cur.open && !load_next_request(c, s)) {
            continue;
        }
        if constexpr (READS) {
            noc_async_read_set_trid(read_trid(filled));
        }
        SlotState* const slots = slots_of(filled);
        uint32_t packets = 0;
        uint32_t requests_done = 0;
        do {
            RequestState& r = s.cur;
            const uint32_t remaining = r.req.size - r.offset;
            const uint32_t payload = remaining < s.max_payload ? remaining : s.max_payload;
            const bool last = payload == remaining;
            form_header(slots[packets], r, payload, last);
            if constexpr (READS) {
                StepScope read_scope(S_READ);
                noc_async_read_one_packet(r.src_noc_base + r.offset, slots[packets].staging + HEADER_BYTES, payload);
            }
            r.offset += payload;
            packets++;
            if (last) {
                r.open = false;
                requests_done++;
            }
        } while (packets < GROUP_SLOTS && (s.cur.open || load_next_request(c, s)));
        groups[group_of(filled)] =
            Group{static_cast<uint8_t>(c), static_cast<uint8_t>(packets), static_cast<uint8_t>(requests_done)};
        filled++;
        count_packets(packets);
        return true;
    }
    return false;
}

// Group n's reads landed (its newest read is the newest on the read command buffer when n is the last filled).
FORCE_INLINE bool reads_landed(uint32_t n) {
    if constexpr (!READS) {
        return true;
    }
    if (n + 1 == filled && !noc_took_request(read_cmd_buf)) {
        return false;
    }
    return ncrisc_noc_read_with_transaction_id_flushed(noc_index, read_trid(n));
}

// Writes group n's packets to its channel's router.
void send_group(uint32_t n) {
    StepScope scope(S_SEND);
    const Group& grp = groups[group_of(n)];
    ChannelState& s = state(grp.channel);
    use_stateful_cmd_bufs(grp.channel);
    const SlotState* const slots = slots_of(n);
    bool any = false;
    for (uint32_t i = 0; i < grp.packets; i++) {
        const SlotState& slot = slots[i];
        if constexpr (MODE == MODE_READONLY) {
            if (slot.bytes == 0) {
                continue;  // read only: not sent
            }
        }
        {
            StepScope slot_scope(S_SLOT);
            while (!take_router_slot(s)) {
            }
        }
        StepScope write_scope(S_WRITE);
        s.conn.send_current_slot_stateful_non_blocking_from_address_with_trid<POSTED>(
            slot.staging, slot.bytes, write_trid(n), noc_index);
        any = true;
    }
    if (any) {
        newest_written = n + 1;
    }
}

// Group n's writes were acknowledged.
FORCE_INLINE bool writes_done(uint32_t n) {
    if (n + 1 == newest_written &&
        !noc_took_request(state(groups[group_of(n)].channel).conn.get_stateful_send_data_noc_cmd_buf())) {
        return false;
    }
    if constexpr (POSTED) {
        // Its data left L1 (the outgoing count drops when the NoC has read it): the staging slots are free.
        return ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, write_trid(n));
    } else {
        return ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, write_trid(n));
    }
}

void window_pass() {
    {
        StepScope retire_scope(S_RETIRE);
        while (retired != sent && writes_done(retired)) {
            const Group& grp = groups[group_of(retired)];
            if (grp.requests_done != 0) {
                ChannelState& s = state(grp.channel);
                s.consumed += grp.requests_done;
                channels[grp.channel].consumed = s.consumed;
            }
            last_retire = get_timestamp_32b();
            retired++;
        }
    }
    // One group per pass: sending every landed group back to back spins on full router slots instead of filling
    // (exp 13, +11%).
    if (sent != filled && reads_landed(sent)) {
        send_group(sent);
        sent++;
    }
    while (filled - retired < NUM_GROUPS && fill_group()) {
    }
}

// REPLAY: one packet per request. The first request's header goes to each router slot once (from staging slot 0);
// after that a packet is a credit to the router, which sends the slot's header again.
void replay_packets_of(uint32_t c) {
    ChannelState& s = state(c);
    bool any = false;
    while (true) {
        if (!load_next_request(c, s)) {
            break;
        }
        ASSERT(!s.cur.multi_packet);
        if (!take_router_slot(s)) {
            // Not sent: give the request back.
            s.loaded--;
            s.cur.open = false;
            break;
        }
        use_stateful_cmd_bufs(c);
        if (s.replay_headers_written < s.conn.num_buffers_per_channel) {
            if (s.replay_headers_written == 0) {
                form_header(slot_state[0], s.cur, s.cur.req.size, /*last=*/true);
            }
            s.conn.send_current_slot_stateful_non_blocking_from_address(slot_state[0].staging, HEADER_BYTES, noc_index);
            s.replay_headers_written++;
        } else {
            tt::tt_fabric::fabric_detail::update_credits_and_slots</*STATEFUL_NOC=*/true>(&s.conn);
        }
        s.cur.open = false;
        s.consumed++;
        any = true;
        count_packets(1);
    }
    if (any) {
        last_retire = get_timestamp_32b();
        channels[c].consumed = s.consumed;
    }
}

void replay_pass() {
    for (uint32_t i = 0; i < num_active; i++) {
        replay_packets_of(active[i]);
    }
}

void open_channel(uint32_t c) {
    volatile abi::Channel& ch = channels[c];
    ChannelState& s = *new (&state(c)) ChannelState{};
    s.loaded = ch.consumed;
    s.consumed = ch.consumed;
    s.max_payload = ch.max_payload;
    s.produced_seen = ch.consumed;
    s.conn.init<SERVICE_CORE_TYPE>(
        /*connected_to_persistent_fabric=*/true,
        static_cast<uint8_t>(ch.router_x),
        static_cast<uint8_t>(ch.router_y),
        ch.slots_base,
        static_cast<uint8_t>(ch.num_slots),
        ch.connection_semaphore_addr,
        ch.connection_info_addr,
        static_cast<uint16_t>(ch.slot_bytes),
        ch.producer_cursor_addr,
        &ch.credits,
        &ch.teardown,
        reinterpret_cast<uint32_t>(&ch.cursor_scratch[0]),
        ch.free_slots_stream,
        unused_stream());
    noc_async_read_set_trid(NO_PACKET_TRID);
    s.conn.open();
    forget_stateful_cmd_bufs();
}

void close_channel(uint32_t c) {
    if constexpr (POSTED) {
        noc_async_posted_writes_flushed(noc_index);  // posted packets ahead of the teardown
    }
    state(c).conn.close();
    forget_stateful_cmd_bufs();
}

void open_or_close_channels_by_active_flag() {
    num_active = 0;
    for (uint32_t c = 0; c < abi::MAX_CHANNELS; c++) {
        const bool is_active = channels[c].active != 0;
        if (is_active && !initialized[c]) {
            open_channel(c);
        } else if (!is_active && initialized[c]) {
            close_channel(c);
        }
        initialized[c] = is_active;
        if (is_active) {
            active[num_active++] = static_cast<uint8_t>(c);
        }
    }
    if (next_active >= num_active) {
        next_active = 0;
    }
}

}  // namespace

void kernel_main() {
    header = reinterpret_cast<volatile tt_l1_ptr abi::Header*>(get_arg_val<uint32_t>(0));
    channels =
        reinterpret_cast<volatile tt_l1_ptr abi::Channel*>(reinterpret_cast<uint32_t>(header) + sizeof(abi::Header));
    for (uint32_t c = 0; c < abi::MAX_CHANNELS; c++) {
        initialized[c] = false;
    }
    for (uint32_t i = 0; i < abi::WINDOW; i++) {
        // The staging layout does not change while the service runs: read it once.
        slot_state[i] = SlotState{header->staging_addr + i * header->staging_stride + HEADER_PAD, 0, 0xFFFFFFFFu, 0, 0};
    }
#ifdef COMPILE_FOR_DRISC
    // The control plane gives every Tensix core this chip's routing table, and a DRAM core none.
    noc_async_read(
        get_noc_addr(header->routing_table_src_x, header->routing_table_src_y, MEM_TENSIX_ROUTING_TABLE_BASE),
        header->routing_table_addr,
        sizeof(tt::tt_fabric::routing_l1_info_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    routing_table = reinterpret_cast<const tt_l1_ptr tt::tt_fabric::routing_l1_info_t*>(header->routing_table_addr);
#endif
    if constexpr (PMC) {
        asm volatile("csrw 0x323, %0" ::"r"(static_cast<uint32_t>(TEST_SERVICE_PMC_EV3)));
        asm volatile("csrw 0x324, %0" ::"r"(static_cast<uint32_t>(TEST_SERVICE_PMC_EV4)));
    }

    uint32_t pass = 0;
    while (true) {
        // The host's words (terminate, active flags) every 64 passes, behind a fence; `produced` is read behind its
        // own fence; router credits and transaction IDs are registers.
        if ((pass++ & 63) == 0) {
            invalidate_l1_cache();
            if (header->terminate != 0) {
                break;
            }
            header->heartbeat = pass;
            open_or_close_channels_by_active_flag();
        }
        {
            StepScope calibration(S_CAL);  // an empty step: the counter reads' own cost
        }
        if constexpr (MODE == MODE_REPLAY) {
            replay_pass();
        } else {
            StepScope pass_scope(S_PASS);
            window_pass();
        }
    }
    if constexpr (POSTED) {
        noc_async_posted_writes_flushed(noc_index);
    }
    noc_async_full_barrier();
    for (uint32_t c = 0; c < abi::MAX_CHANNELS; c++) {
        if (initialized[c]) {
            close_channel(c);
        }
    }
    if constexpr (PMC) {
        header->pad[0] = pmc_end_packets > pmc_begin_packets ? pmc_end_packets - pmc_begin_packets : 0;
        header->pad[1] = pmc_end[0] - pmc_begin[0];
        header->pad[2] = pmc_end[1] - pmc_begin[1];
        header->pad[3] = pmc_end[2] - pmc_begin[2];
        header->pad[4] = pmc_end[3] - pmc_begin[3];
        header->pad[5] = TEST_SERVICE_PMC_EV3;
        header->pad[6] = TEST_SERVICE_PMC_EV4;
        header->pad[7] = packets_started;
    } else {
        header->pad[0] = MODE;
        header->pad[1] = packets_started;
        header->pad[2] = slot_waits;
        header->pad[3] = wait_cycles;
        header->pad[4] = last_retire - first_start;
        header->pad[5] = route_computes;
        header->pad[6] = starve_cycles;
        header->pad[7] = route_copies;
    }
    if constexpr (ICOUNT != 0) {
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header->staging_addr);
        out[0] = 0x1C0F0000 | ICOUNT;
        out[1] = packets_started;
        for (uint32_t i = 0; i < NUM_STEPS; i++) {
            out[2 + 2 * i] = step_total[i];
            out[3 + 2 * i] = step_calls[i];
        }
    }
    asm volatile("fence" ::: "memory");
    header->pad[8] = 1;
}
