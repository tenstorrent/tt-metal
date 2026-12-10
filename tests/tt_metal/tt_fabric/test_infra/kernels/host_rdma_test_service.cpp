// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Test host_rdma service (fabric_domains_perf exp 13, measurement only; never ships). Same ABI and behaviour as the
// library service (tt_metal/fabric/impl/kernels/host_rdma_service.cpp): the host, the posters and the cross-domain
// encode cannot tell them apart. Its loop is rebuilt from the test infra's benchmark sender
// (tt_fabric_test_sender.cpp send_stream_benchmark, tt_fabric_test_kernels_utils.hpp send_packets_stateful):
// - a round robin over open channels only (one channel per service is the intended use);
// - router slots counted down and checked again only when used up (one cache invalidate and L1 read per batch);
// - a channel's `produced` read again only when every request seen so far is loaded;
// - each staging slot keeps the route it last carried; the route is written only when a packet's destination or
//   exit differs. The NoC address, size and command are written for every packet, as a real migration's are.
// Modes (TEST_SERVICE_MODE):
// - DATA (0): payload read from its source into staging, then written to the router. The production shape.
// - L1 (1): no per-packet read (staging holds stale bytes); header and payload still written to the router.
// - REPLAY (2): the benchmark sender's path: the first request's header written to each router slot once, then credits
//   only (update_credits_and_slots). No payload moves. The host_rdma channel's own ceiling; valid only when every
//   request is one packet to the same place (the scheduled benchmark flows).
// TEST_SERVICE_DELAY (cycles, default 0): a busy wait per packet started, to check whether a run is service bound.
// TEST_SERVICE_FLUSH: 1 (default, the library's) flushes before an increment to another core, 0 never, 2 always.
// At exit the counters go to the header's pad words: mode, packets, router-slot waits, their cycles, cycles from the
// first packet started to the last retired, route writes, starved cycles, window-full passes; pad[8] = 1 last (the
// host waits for it).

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
#ifndef TEST_SERVICE_DELAY
#define TEST_SERVICE_DELAY 0
#endif
// TEST_SERVICE_OPT (bit mask, default 0; exp 13):
// - 1 deferred write check: no spin after a router write until the NoC takes it; retire checks that only for the
//   write it is about to poll, and only if it is the newest (every older one was taken: the next issue on the same
//   command buffer waited for it).
// - 2 deferred read check: the same for reads; send checks it only before polling the newest read.
// - 4 lean header: the request's NoC addresses converted once per request; per packet only the command type, the
//   NoC address and the size (the fields to_noc_unicast_write / to_noc_fused_unicast_write_atomic_inc write).
// - 16 changed-fields header (implies 4's per-request conversion): each staging slot keeps a local copy of the
//   command fields it holds and writes only those that differ; the NoC address is written every packet, as a real
//   migration's changes (the benchmark posts the same request again, which would otherwise skip it).
// - 32 local layout fields: the staging slots' addresses and each channel's max payload read once into local memory
//   (they do not change while the service runs) instead of from the volatile layout in L1 on every packet; the pass
//   top invalidates the L1 cache, so each such read is an L1 access.
// - 64 batched loop (DATA, L1; the DeepSeek V3 B1 CCL senders' shape): the staging slots form a ring of groups of
//   TEST_SERVICE_GROUP slots; a group is filled from one channel (headers, then its reads under one read transaction
//   ID), sent back to back once its reads landed (one write transaction ID, cached router slots), and retired with
//   one write-ID poll, when its finished requests count as consumed. Groups ahead are filled while earlier ones send.
// - 128 trimmed fill (with 64 and 32; implies 4's per-request conversion): per request the source and destination NoC
//   addresses and a route id are computed once; a group's packets are formed in a tight loop over locals; the header
//   writes only the NoC address per packet, its command type and size only when the slot's differ, the completion
//   fields once per request, the route only when the route id changes; packets are counted once per group.
// - 256 slim group step (with 224): one per-slot record (staging address, route id, slot kind, completion request,
//   packet bytes) instead of five tables, so the packet loop walks one pointer; the request is loaded without first
//   zero-filling a 64 B local; with one open channel the group skips the round robin.
// - 512 lean router write (with 480): the adapter's send_current_slot_stateful_lean_with_trid (measurement-only
//   addition, ISSUES.md #9): the group's write ID set on its first packet only, no second ready poll, no per-packet
//   software write counters (added once per group here).
// - 1024 route each request (measurement; with 480): every request counts as a new route, which emulates a different
//   destination per request (KV pages on different chips) on the same path, so deliveries stay valid.
// - 2048 route copy (with 480): a request's route is computed once, into the first slot that needs it; another slot
//   that needs the same route copies that slot's header (96 B) instead of computing it again. Route copies are
//   reported in the window_fulls word of the batched loop (it has no window-full passes).
// - 4096 route template in local memory (with 480; replaces 2048's source): after a slot's route is computed, its
//   header is read back once into a local-memory template; other slots needing that route copy the template (local
//   loads, 2 cycles) instead of another slot's header in L1 (≥ 8 cycles a load after the invalidate).
// - 8192 route words (with 480): the route's header words (routing/exit field, route buffer, destination node,
//   multicast params: what fabric_set_unicast_route and set_route write, one contiguous run) are read back once per
//   route into local memory and copied unrolled into a slot whose route differs; the slot's command fields are left
//   as they are.
// - 8 non-blocking send (implies 1): a router write is issued only when the write command buffer is free; while the
//   previous 8 KB streams out the loop goes on with retires, headers and reads instead of waiting for the buffer.
#ifndef TEST_SERVICE_OPT
#define TEST_SERVICE_OPT 0
#endif
// TEST_SERVICE_PROFILE (default 0): per-step cycle counters over busy passes (a packet in flight at the pass's start,
// or one started), in place of the usual counters at exit: packets, busy, retire, send, start, and inside start the
// header (form), the read issue and the request load + router-slot check. Measurement only; the timer reads cost
// cycles.
#ifndef TEST_SERVICE_PROFILE
#define TEST_SERVICE_PROFILE 0
#endif
// TEST_SERVICE_PMC_EV3 / _EV4 (Blackhole mhpmevent selects, tt-llk riscv_pmc_blackhole.h; either non-zero turns the
// window on): mcycle, minstret and the two event counters from packet PMC_FIRST to packet PMC_LAST started, written at
// exit in place of the usual counters (packets, cycles, instructions, event 3, event 4). Two compares per packet.
// TEST_SERVICE_ICOUNT (default 0): per-step counters in the batched loop, read around each step: 1 instructions
// retired (minstret, exact but for the reads themselves: see the S_CAL step), 2 cycles (mcycle; the reads serialize).
// Written at exit to the start of the staging area: magic, packets, then each step's total and calls.
#ifndef TEST_SERVICE_ICOUNT
#define TEST_SERVICE_ICOUNT 0
#endif
#ifndef TEST_SERVICE_GROUP
#define TEST_SERVICE_GROUP 2
#endif
#ifndef TEST_SERVICE_PMC_EV3
#define TEST_SERVICE_PMC_EV3 0
#endif
#ifndef TEST_SERVICE_PMC_EV4
#define TEST_SERVICE_PMC_EV4 0
#endif
// When the receiver flushes the writes before a completion increment: 1 (the library's) when the increment goes to
// another core than the data, 0 never, 2 always (the library before the fix).
#ifndef TEST_SERVICE_FLUSH
#define TEST_SERVICE_FLUSH 1
#endif

namespace {

constexpr uint32_t MODE_DATA = 0;
constexpr uint32_t MODE_L1 = 1;
constexpr uint32_t MODE_REPLAY = 2;
constexpr uint32_t MODE = TEST_SERVICE_MODE;
static_assert(MODE == MODE_DATA || MODE == MODE_L1 || MODE == MODE_REPLAY);
constexpr uint32_t DELAY_CYCLES = TEST_SERVICE_DELAY;
constexpr bool PROFILE = TEST_SERVICE_PROFILE != 0;
constexpr bool PMC = TEST_SERVICE_PMC_EV3 != 0 || TEST_SERVICE_PMC_EV4 != 0;
constexpr uint32_t PMC_FIRST = 1000;
constexpr uint32_t PMC_LAST = 51000;
constexpr bool NONBLOCKING_SEND = (TEST_SERVICE_OPT & 8) != 0;
constexpr bool DEFER_WRITE_CHECK = (TEST_SERVICE_OPT & 1) != 0 || NONBLOCKING_SEND;
constexpr bool DEFER_READ_CHECK = (TEST_SERVICE_OPT & 2) != 0;
constexpr bool CHANGED_FIELDS_HEADER = (TEST_SERVICE_OPT & 16) != 0;
constexpr bool LOCAL_LAYOUT_FIELDS = (TEST_SERVICE_OPT & 32) != 0;
constexpr bool BATCH_LOOP = (TEST_SERVICE_OPT & 64) != 0;
constexpr bool TRIM_FILL = (TEST_SERVICE_OPT & 128) != 0;
constexpr bool SLIM_GROUP = (TEST_SERVICE_OPT & 256) != 0;
constexpr bool LEAN_WRITE = (TEST_SERVICE_OPT & 512) != 0;
constexpr bool ROUTE_EACH_REQUEST = (TEST_SERVICE_OPT & 1024) != 0;
constexpr bool ROUTE_COPY = (TEST_SERVICE_OPT & 2048) != 0;
constexpr bool ROUTE_TEMPLATE = (TEST_SERVICE_OPT & 4096) != 0;
constexpr bool ROUTE_WORDS = (TEST_SERVICE_OPT & 8192) != 0;
static_assert((ROUTE_COPY ? 1 : 0) + (ROUTE_TEMPLATE ? 1 : 0) + (ROUTE_WORDS ? 1 : 0) <= 1, "one route copy source");
static_assert(
    !(ROUTE_EACH_REQUEST || ROUTE_COPY || (TEST_SERVICE_OPT & 4096) || (TEST_SERVICE_OPT & 8192)) || SLIM_GROUP,
    "route switches are part of the slim group step");
static_assert(!LEAN_WRITE || SLIM_GROUP, "the lean router write is part of the slim group step");
static_assert(
    !LEAN_WRITE || NOC_MODE == DM_DEDICATED_NOC, "the lean write's counter fix-up uses the dedicated-NoC counters");
static_assert(!SLIM_GROUP || TRIM_FILL, "the slim group step is part of the trimmed fill");
static_assert(!TRIM_FILL || (BATCH_LOOP && LOCAL_LAYOUT_FIELDS), "the trimmed fill is part of the batched loop");
constexpr bool LEAN_HEADER = (TEST_SERVICE_OPT & 4) != 0 || CHANGED_FIELDS_HEADER || (TEST_SERVICE_OPT & 128) != 0;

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

struct ChannelState {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    uint32_t loaded;
    uint32_t consumed;
    uint32_t produced_seen;
    uint32_t packets_reading;
    // Router slots known free and not yet taken by a started packet.
    uint32_t free_slots;
    uint32_t bytes_packetized;
    uint32_t replay_headers_written;
    uint32_t wait_start;
    uint32_t max_payload;  // local copy of the channel entry's (local layout fields)
    bool packetizing;
    bool waiting;
    abi::Request req;
    RouteKey key;
    // Lean header: the request's destination and completion as the receiving router addresses them, and its flush.
    uint64_t dst_noc_base;
    uint64_t completion_noc;
    bool flush;
    // Trimmed fill: the request's source NoC address, its route id (changes when the route does) and sequence number.
    uint64_t src_noc_base;
    uint32_t route_id;
    uint32_t req_seq;
    uint32_t route_slot;  // route copy: the slot whose header got this route computed (WINDOW: none)
};

struct Packet {
    uint32_t header_and_payload_bytes;
    uint8_t channel;
    bool last_of_request;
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
// Open channels, in entry order.
uint8_t active[abi::MAX_CHANNELS];
uint32_t num_active = 0;
uint32_t next_active = 0;

constexpr uint32_t NO_CHANNEL = abi::MAX_CHANNELS;
uint32_t stateful_cmd_bufs_channel = NO_CHANNEL;
FORCE_INLINE void forget_stateful_cmd_bufs() { stateful_cmd_bufs_channel = NO_CHANNEL; }
FORCE_INLINE void use_stateful_cmd_bufs(uint32_t c) {
    if (stateful_cmd_bufs_channel != c) {
        state(c).conn.setup_stateful_send_cmd_bufs(noc_index);
        stateful_cmd_bufs_channel = c;
    }
}

constexpr uint32_t NO_PACKET_TRID = 0;
FORCE_INLINE StreamId unused_stream() { return StreamId{std::numeric_limits<uint32_t>::max()}; }

Packet window[abi::WINDOW];
// The route each staging slot's header carries; valid once the slot has carried a packet.
RouteKey slot_route[abi::WINDOW];
bool slot_route_valid[abi::WINDOW];
// Trimmed fill: what each staging slot's header holds.
uint32_t next_route_id = 0;
uint32_t next_req_seq = 0;
uint32_t slot_route_id[abi::WINDOW];
uint32_t slot_kind[abi::WINDOW];       // payload size | fused bit
uint32_t slot_fused_req[abi::WINDOW];  // the request whose completion fields the header holds
uint32_t head = 0;
uint32_t in_flight = 0;
uint32_t writes_issued = 0;

// Counters (written to the header's pad at exit).
uint32_t packets_started = 0;
uint32_t slot_waits = 0;
uint32_t wait_cycles = 0;
uint32_t route_writes = 0;
uint32_t route_copies = 0;
// Passes that stopped because the window was full while the channel still had work (window bound, not router bound).
uint32_t window_fulls = 0;
// Cycles with no request to start, counted only up to the next packet started (so the idle tail after the last request
// is not counted): a run with many of them was limited by its poster, not by the service or the router.
uint32_t starve_cycles = 0;
uint32_t starve_start = 0;
bool starving = false;
uint32_t first_start = 0;
uint32_t last_retire = 0;

// Profile: this pass's sub-step cycles, and the totals over busy passes.
uint32_t pass_form = 0;
uint32_t pass_read = 0;
uint32_t pass_slot = 0;
uint32_t prof_busy = 0;
uint32_t prof_retire = 0;
uint32_t prof_send = 0;
uint32_t prof_start = 0;
// Busy passes in which nothing was retired, written or started: waiting, not work.
uint32_t prof_idle = 0;
uint32_t retired_total = 0;
uint32_t prof_form = 0;
uint32_t prof_read = 0;
uint32_t prof_slot = 0;
FORCE_INLINE uint32_t prof_now() {
    if constexpr (PROFILE) {
        return get_timestamp_32b();
    } else {
        return 0;
    }
}

// PMC window snapshots: cycles, instructions retired, event 3, event 4.
uint32_t pmc_begin[4];
uint32_t pmc_end[4];
uint32_t pmc_begin_packets = 0;
uint32_t pmc_end_packets = 0;
template <uint32_t CSR>
FORCE_INLINE uint32_t read_pmc_csr() {
    uint32_t value;
    asm volatile("csrr %0, %1" : "=r"(value) : "i"(CSR) : "memory");
    return value;
}
FORCE_INLINE void pmc_snapshot(uint32_t* out) {
    out[0] = read_pmc_csr<0xB00>();  // mcycle
    out[1] = read_pmc_csr<0xB02>();  // minstret
    out[2] = read_pmc_csr<0xB03>();  // mhpmcounter3
    out[3] = read_pmc_csr<0xB04>();  // mhpmcounter4
}

// Per-step counters (TEST_SERVICE_ICOUNT).
constexpr uint32_t ICOUNT = TEST_SERVICE_ICOUNT;
enum Step : uint32_t { S_PASS, S_RETIRE, S_FILL, S_REQ, S_HEADER, S_READ, S_SEND, S_SLOT, S_WRITE, S_CAL, NUM_STEPS };
uint32_t step_total[NUM_STEPS];
uint32_t step_calls[NUM_STEPS];
FORCE_INLINE uint32_t step_counter_now() {
    if constexpr (ICOUNT == 1) {
        return read_pmc_csr<0xB02>();  // minstret
    } else if constexpr (ICOUNT == 2) {
        return read_pmc_csr<0xB00>();  // mcycle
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

FORCE_INLINE uint32_t trid_of(uint32_t index) { return index + 1; }
// Local layout fields: each staging slot's address, read once at start.
uint32_t staging_addr_local[abi::WINDOW];
FORCE_INLINE uint32_t staging_of(uint32_t index) {
    if constexpr (LOCAL_LAYOUT_FIELDS) {
        return staging_addr_local[index];
    }
    return header->staging_addr + index * header->staging_stride + HEADER_PAD;
}

// Blackhole's BabyRISCV can perform a later load before the stores that issued a NoC request, so a poll of the
// request's transaction ID could otherwise see nothing outstanding.
FORCE_INLINE void wait_until_noc_took_request(uint32_t cmd_buf) {
    asm volatile("fence" ::: "memory");
    while (!noc_cmd_buf_ready(noc_index, cmd_buf)) {
    }
    asm volatile("fence" ::: "memory");
}

// Deferred checks: the newest router write and the newest read, which the NoC may not have taken yet.
bool newest_write_untaken = false;
uint32_t newest_write_index = 0;
uint32_t newest_write_cmd_buf = 0;
bool newest_read_untaken = false;
uint32_t newest_read_index = 0;

// Whether the NoC has taken the last request issued on `cmd_buf` (a transaction ID poll is valid after that).
FORCE_INLINE bool noc_took_request(uint32_t cmd_buf) {
    asm volatile("fence" ::: "memory");
    const bool taken = noc_cmd_buf_ready(noc_index, cmd_buf);
    asm volatile("fence" ::: "memory");
    return taken;
}

FORCE_INLINE void busy_wait(uint32_t cycles) {
    const uint32_t start = get_timestamp_32b();
    while (get_timestamp_32b() - start < cycles) {
    }
}

FORCE_INLINE abi::Endpoint load_endpoint(const volatile abi::Endpoint& e) {
    abi::Endpoint out;
    out.addr = e.addr;
    out.x = e.x;
    out.y = e.y;
    return out;
}

FORCE_INLINE abi::Request load_request(const volatile abi::Request& r) {
    abi::Request q;
    if constexpr (!SLIM_GROUP) {
        q = abi::Request{};
    }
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
    } else if constexpr (SLIM_GROUP) {
        q.out_cable = 0;
        q.exit_dev_id = 0;
        q.exit_mesh_id = 0;
    }
    return q;
}

FORCE_INLINE RouteKey key_of(const abi::Request& r) {
    return RouteKey{r.dst_dev_id, r.dst_mesh_id, r.exit_dev_id, r.exit_mesh_id, r.route, r.out_cable};
}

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

// The header of the packet in staging slot `index`: the route only when it differs from the slot's last one.
// Changed-fields header: what each staging slot's header holds (besides its route and NoC address).
struct HeaderCopy {
    bool valid;
    bool fused_valid;
    uint8_t send_type;
    uint16_t payload;
    uint64_t semaphore_noc;
    uint32_t val;
    bool flush;
};
HeaderCopy header_copy[abi::WINDOW];

// A NoC address as the receiving router uses it (what the header's to_noc_* setters store).
FORCE_INLINE uint64_t edm_noc_addr(uint32_t x, uint32_t y, uint32_t addr) {
    const auto components = get_noc_address_components(get_noc_addr(x, y, addr));
    return safe_get_noc_addr(
        components.first.x, components.first.y, components.second, tt::tt_fabric::edm_to_local_chip_noc);
}

FORCE_INLINE bool flush_for(const abi::Request& r) {
    return TEST_SERVICE_FLUSH == 2 ||
           (TEST_SERVICE_FLUSH == 1 && (r.completion.x != r.dst.x || r.completion.y != r.dst.y));
}

FORCE_INLINE void form_header(uint32_t index, const ChannelState& s, uint32_t payload, bool last) {
    StepScope scope(S_HEADER);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(staging_of(index));
    if (!slot_route_valid[index] || !(slot_route[index] == s.key)) {
        set_route(hdr, s.req);
        slot_route[index] = s.key;
        slot_route_valid[index] = true;
        route_writes++;
    }
    if constexpr (CHANGED_FIELDS_HEADER) {
        const bool fused = last && s.req.completion_inc != 0;
        const uint8_t send_type =
            fused ? tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC : tt::tt_fabric::NOC_UNICAST_WRITE;
        HeaderCopy& h = header_copy[index];
        // Both command layouts start with the write's NoC address.
        hdr->command_fields.unicast_write.noc_address = s.dst_noc_base + s.bytes_packetized;
        if (!h.valid || h.send_type != send_type) {
            hdr->noc_send_type = static_cast<tt::tt_fabric::NocSendType>(send_type);
            h.send_type = send_type;
        }
        if (!h.valid || h.payload != payload) {
            hdr->payload_size_bytes = payload;
            h.payload = static_cast<uint16_t>(payload);
        }
        if (fused) {
            if (!h.fused_valid || h.semaphore_noc != s.completion_noc) {
                hdr->command_fields.unicast_seminc_fused.semaphore_noc_address = s.completion_noc;
                h.semaphore_noc = s.completion_noc;
            }
            if (!h.fused_valid || h.val != s.req.completion_inc) {
                hdr->command_fields.unicast_seminc_fused.val = s.req.completion_inc;
                h.val = s.req.completion_inc;
            }
            if (!h.fused_valid || h.flush != s.flush) {
                hdr->command_fields.unicast_seminc_fused.flush = s.flush;
                h.flush = s.flush;
            }
            h.fused_valid = true;
        }
        h.valid = true;
        return;
    }
    if constexpr (LEAN_HEADER) {
        const uint64_t dst = s.dst_noc_base + s.bytes_packetized;
        if (last && s.req.completion_inc != 0) {
            hdr->noc_send_type = tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC;
            hdr->command_fields.unicast_seminc_fused.noc_address = dst;
            hdr->command_fields.unicast_seminc_fused.semaphore_noc_address = s.completion_noc;
            hdr->command_fields.unicast_seminc_fused.val = s.req.completion_inc;
            hdr->command_fields.unicast_seminc_fused.flush = s.flush;
        } else {
            hdr->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
            hdr->command_fields.unicast_write.noc_address = dst;
        }
        hdr->payload_size_bytes = payload;
        return;
    }
    const uint64_t dst = get_noc_addr(s.req.dst.x, s.req.dst.y, s.req.dst.addr + s.bytes_packetized);
    if (last && s.req.completion_inc != 0) {
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                dst,
                get_noc_addr(s.req.completion.x, s.req.completion.y, s.req.completion.addr),
                s.req.completion_inc,
                flush_for(s.req)},
            payload);
    } else {
        hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, payload);
    }
}

FORCE_INLINE void publish_consumed() {
    for (uint32_t i = 0; i < num_active; i++) {
        const uint32_t c = active[i];
        channels[c].consumed = state(c).consumed;
    }
}

void retire_acked_packets() {
    bool any = false;
    while (writes_issued != 0) {
        if constexpr (DEFER_WRITE_CHECK) {
            if (newest_write_untaken && head == newest_write_index) {
                if (!noc_took_request(newest_write_cmd_buf)) {
                    break;
                }
                newest_write_untaken = false;
            }
        }
        if (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid_of(head))) {
            break;
        }
        const Packet& p = window[head];
        if (p.last_of_request) {
            state(p.channel).consumed++;
        }
        head = tt::tt_fabric::wrap_increment<abi::WINDOW>(head);
        retired_total++;
        in_flight--;
        writes_issued--;
        any = true;
    }
    if (any) {
        last_retire = get_timestamp_32b();
        publish_consumed();
    }
}

void send_packets_whose_reads_landed() {
    while (writes_issued != in_flight) {
        const uint32_t index = tt::tt_fabric::wrap_increment_n<abi::WINDOW>(head, writes_issued);
        if constexpr (MODE == MODE_DATA) {
            if constexpr (DEFER_READ_CHECK) {
                if (newest_read_untaken && index == newest_read_index) {
                    if (!noc_took_request(read_cmd_buf)) {
                        return;
                    }
                    newest_read_untaken = false;
                }
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid_of(index))) {
                return;
            }
        }
        const Packet& p = window[index];
        ChannelState& s = state(p.channel);
        use_stateful_cmd_bufs(p.channel);
        if constexpr (NONBLOCKING_SEND) {
            // The previous write still streams out of L1: come back next pass rather than wait for the buffer.
            if (!noc_took_request(s.conn.get_stateful_send_data_noc_cmd_buf())) {
                return;
            }
        }
        s.conn.send_current_slot_stateful_non_blocking_from_address_with_trid(
            staging_of(index), p.header_and_payload_bytes, trid_of(index), noc_index);
        if constexpr (DEFER_WRITE_CHECK) {
            newest_write_untaken = true;
            newest_write_index = index;
            newest_write_cmd_buf = s.conn.get_stateful_send_data_noc_cmd_buf();
        } else {
            wait_until_noc_took_request(s.conn.get_stateful_send_data_noc_cmd_buf());
        }
        s.packets_reading--;
        writes_issued++;
    }
}

// The next request of channel c into s.req. False when the channel has none.
FORCE_INLINE bool load_next_request(uint32_t c, ChannelState& s) {
    StepScope scope(S_REQ);
    if (s.loaded == s.produced_seen) {
        s.produced_seen = channels[c].produced;
        if (s.loaded == s.produced_seen) {
            if (!starving && packets_started != 0) {
                starving = true;
                starve_start = get_timestamp_32b();
            }
            return false;
        }
    }
    s.req = load_request(channels[c].queue[s.loaded & (abi::QUEUE_DEPTH - 1)]);
    if constexpr (TRIM_FILL) {
        const RouteKey previous = s.key;
        s.key = key_of(s.req);
        if (ROUTE_EACH_REQUEST || s.route_id == 0 || !(previous == s.key)) {
            s.route_id = ++next_route_id;
            s.route_slot = abi::WINDOW;
        }
        s.req_seq = ++next_req_seq;
        s.src_noc_base = get_noc_addr(s.req.src.x, s.req.src.y, s.req.src.addr);
    } else {
        s.key = key_of(s.req);
    }
    if constexpr (LEAN_HEADER) {
        s.dst_noc_base = edm_noc_addr(s.req.dst.x, s.req.dst.y, s.req.dst.addr);
        if (s.req.completion_inc != 0) {
            s.completion_noc = edm_noc_addr(s.req.completion.x, s.req.completion.y, s.req.completion.addr);
            s.flush = flush_for(s.req);
        }
    }
    s.loaded++;
    s.bytes_packetized = 0;
    s.packetizing = true;
    return true;
}

// Takes one router slot for a packet. False (and the wait recorded) when the router has none free.
FORCE_INLINE bool take_router_slot(ChannelState& s) {
    if (s.free_slots == 0) {
        const uint32_t free = s.conn.get_num_free_write_slots();
        s.free_slots = free > s.packets_reading ? free - s.packets_reading : 0;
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

FORCE_INLINE void count_start() {
    if (packets_started++ == 0) {
        first_start = get_timestamp_32b();
    }
    if constexpr (PMC) {
        if (packets_started == PMC_FIRST) {
            pmc_snapshot(pmc_begin);
            pmc_begin_packets = packets_started;
        } else if (packets_started == PMC_LAST) {
            pmc_snapshot(pmc_end);
            pmc_end_packets = packets_started;
        }
    }
    if (starving) {
        starving = false;
        starve_cycles += get_timestamp_32b() - starve_start;
    }
    if constexpr (DELAY_CYCLES != 0) {
        busy_wait(DELAY_CYCLES);
    }
}

// DATA and L1: packets of channel c into the window until it is full, the channel is empty or the router is full.
void start_packets_of(uint32_t c) {
    volatile abi::Channel& ch = channels[c];
    ChannelState& s = state(c);
    while (in_flight != abi::WINDOW) {
        const uint32_t t_slot = prof_now();
        if (!s.packetizing && !load_next_request(c, s)) {
            pass_slot += prof_now() - t_slot;
            return;
        }
        if (!take_router_slot(s)) {
            pass_slot += prof_now() - t_slot;
            return;
        }
        const uint32_t t_form = prof_now();
        pass_slot += t_form - t_slot;
        const uint32_t remaining = s.req.size - s.bytes_packetized;
        uint32_t max_payload;
        if constexpr (LOCAL_LAYOUT_FIELDS) {
            max_payload = s.max_payload;
        } else {
            max_payload = ch.max_payload;
        }
        const uint32_t payload = remaining < max_payload ? remaining : max_payload;
        const bool last = payload == remaining;
        const uint32_t index = tt::tt_fabric::wrap_increment_n<abi::WINDOW>(head, in_flight);

        form_header(index, s, payload, last);
        const uint32_t t_read = prof_now();
        pass_form += t_read - t_form;
        if constexpr (MODE == MODE_DATA) {
            noc_async_read_set_trid(trid_of(index));
            noc_async_read_one_packet(
                get_noc_addr(s.req.src.x, s.req.src.y, s.req.src.addr + s.bytes_packetized),
                staging_of(index) + HEADER_BYTES,
                payload);
            if constexpr (DEFER_READ_CHECK) {
                newest_read_untaken = true;
                newest_read_index = index;
            } else {
                wait_until_noc_took_request(read_cmd_buf);
            }
        }
        pass_read += prof_now() - t_read;

        Packet& p = window[index];
        p.channel = static_cast<uint8_t>(c);
        p.last_of_request = last;
        p.header_and_payload_bytes = align(HEADER_BYTES + payload, abi::NOC_ALIGNMENT);
        s.packets_reading++;
        in_flight++;
        s.bytes_packetized += payload;
        s.packetizing = !last;
        count_start();
    }
    if (s.packetizing || s.loaded != s.produced_seen) {
        window_fulls++;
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
        ASSERT(s.req.size <= channels[c].max_payload);
        if (!take_router_slot(s)) {
            // Not sent: give the request back.
            s.loaded--;
            s.packetizing = false;
            break;
        }
        use_stateful_cmd_bufs(c);
        if (s.replay_headers_written < s.conn.num_buffers_per_channel) {
            if (s.replay_headers_written == 0) {
                form_header(0, s, s.req.size, /*last=*/true);
            }
            s.conn.send_current_slot_stateful_non_blocking_from_address(staging_of(0), HEADER_BYTES, noc_index);
            s.replay_headers_written++;
        } else {
            tt::tt_fabric::fabric_detail::update_credits_and_slots</*STATEFUL_NOC=*/true>(&s.conn);
        }
        s.packetizing = false;
        s.consumed++;
        any = true;
        count_start();
    }
    if (any) {
        last_retire = get_timestamp_32b();
        channels[c].consumed = s.consumed;
    }
}

void start_packets_round_robin() {
    for (uint32_t i = 0; i < num_active; i++) {
        const uint32_t c = active[next_active];
        next_active = next_active + 1 == num_active ? 0 : next_active + 1;
        if constexpr (MODE == MODE_REPLAY) {
            replay_packets_of(c);
        } else {
            if (in_flight == abi::WINDOW) {
                return;
            }
            start_packets_of(c);
        }
    }
}

// ---- Batched loop (TEST_SERVICE_OPT bit 64) ----
constexpr uint32_t GROUP_SLOTS = TEST_SERVICE_GROUP;
static_assert(abi::WINDOW % GROUP_SLOTS == 0, "the staging slots split into whole groups");
constexpr uint32_t NUM_GROUPS = abi::WINDOW / GROUP_SLOTS;
static_assert(2 * NUM_GROUPS + 1 <= 15, "a read and a write transaction ID per group");
constexpr uint8_t GROUP_FREE = 0;
constexpr uint8_t GROUP_READING = 1;
constexpr uint8_t GROUP_WRITING = 2;
struct Group {
    uint8_t state;
    uint8_t channel;
    uint8_t count;
    uint8_t requests_done;  // requests whose last packet is in this group
};
Group groups[NUM_GROUPS];
uint32_t fill_group = 0;                   // next group to fill
uint32_t send_group = 0;                   // next group to send
uint32_t retire_group = 0;                 // oldest group being written
uint32_t newest_read_group = NUM_GROUPS;   // the group whose reads were issued last (NUM_GROUPS: none)
uint32_t newest_write_group = NUM_GROUPS;  // the group whose writes were issued last
FORCE_INLINE uint32_t read_trid_of_group(uint32_t g) { return 1 + g; }
FORCE_INLINE uint32_t write_trid_of_group(uint32_t g) { return 1 + NUM_GROUPS + g; }
FORCE_INLINE uint32_t next_group(uint32_t g) { return g + 1 == NUM_GROUPS ? 0 : g + 1; }

// Fills group g from the next channel with work: headers, then reads (DATA). False when no channel has work.
bool fill_group_from_next_channel(uint32_t g) {
    StepScope scope(S_FILL);
    for (uint32_t tried = 0; tried < num_active; tried++) {
        const uint32_t c = active[next_active];
        next_active = next_active + 1 == num_active ? 0 : next_active + 1;
        ChannelState& s = state(c);
        if (!s.packetizing && !load_next_request(c, s)) {
            continue;
        }
        Group& grp = groups[g];
        grp.channel = static_cast<uint8_t>(c);
        grp.count = 0;
        grp.requests_done = 0;
        if constexpr (MODE == MODE_DATA) {
            noc_async_read_set_trid(read_trid_of_group(g));
        }
        uint32_t max_payload;
        if constexpr (LOCAL_LAYOUT_FIELDS) {
            max_payload = s.max_payload;
        } else {
            max_payload = channels[c].max_payload;
        }
        while (grp.count < GROUP_SLOTS) {
            if (!s.packetizing && !load_next_request(c, s)) {
                break;
            }
            const uint32_t index = g * GROUP_SLOTS + grp.count;
            const uint32_t remaining = s.req.size - s.bytes_packetized;
            const uint32_t payload = remaining < max_payload ? remaining : max_payload;
            const bool last = payload == remaining;
            form_header(index, s, payload, last);
            if constexpr (MODE == MODE_DATA) {
                StepScope read_scope(S_READ);
                noc_async_read_one_packet(
                    get_noc_addr(s.req.src.x, s.req.src.y, s.req.src.addr + s.bytes_packetized),
                    staging_of(index) + HEADER_BYTES,
                    payload);
            }
            window[index].header_and_payload_bytes = align(HEADER_BYTES + payload, abi::NOC_ALIGNMENT);
            s.bytes_packetized += payload;
            s.packetizing = !last;
            grp.requests_done += last ? 1 : 0;
            grp.count++;
            count_start();
        }
        grp.state = GROUP_READING;
        newest_read_group = g;
        return true;
    }
    return false;
}

// Trimmed fill: the header of a packet at offset `off` of s's request.
FORCE_INLINE void trim_header(uint32_t index, const ChannelState& s, uint32_t off, uint32_t payload, bool last) {
    StepScope scope(S_HEADER);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(staging_of(index));
    if (slot_route_id[index] != s.route_id) {
        set_route(hdr, s.req);
        slot_route_id[index] = s.route_id;
        route_writes++;
    }
    const bool fused = last && s.req.completion_inc != 0;
    // Both command layouts start with the write's NoC address.
    hdr->command_fields.unicast_write.noc_address = s.dst_noc_base + off;
    const uint32_t kind = payload | (fused ? 0x80000000u : 0u);
    if (slot_kind[index] != kind) {
        hdr->noc_send_type = fused ? tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC : tt::tt_fabric::NOC_UNICAST_WRITE;
        hdr->payload_size_bytes = payload;
        slot_kind[index] = kind;
    }
    if (fused && slot_fused_req[index] != s.req_seq) {
        hdr->command_fields.unicast_seminc_fused.semaphore_noc_address = s.completion_noc;
        hdr->command_fields.unicast_seminc_fused.val = s.req.completion_inc;
        hdr->command_fields.unicast_seminc_fused.flush = s.flush;
        slot_fused_req[index] = s.req_seq;
    }
}

// Packets counted once per group (and the PMC window edges at group granularity, with the exact packet counts).
FORCE_INLINE void count_group(uint32_t n) {
    if (packets_started == 0) {
        first_start = get_timestamp_32b();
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

bool fill_group_trimmed(uint32_t g) {
    StepScope scope(S_FILL);
    for (uint32_t tried = 0; tried < num_active; tried++) {
        const uint32_t c = active[next_active];
        next_active = next_active + 1 == num_active ? 0 : next_active + 1;
        ChannelState& s = state(c);
        if (!s.packetizing && !load_next_request(c, s)) {
            continue;
        }
        if constexpr (MODE == MODE_DATA) {
            noc_async_read_set_trid(read_trid_of_group(g));
        }
        const uint32_t max_payload = s.max_payload;
        uint32_t index = g * GROUP_SLOTS;
        const uint32_t end = index + GROUP_SLOTS;
        uint32_t done = 0;
        while (index != end) {
            if (!s.packetizing && !load_next_request(c, s)) {
                break;
            }
            const uint32_t size = s.req.size;
            uint32_t off = s.bytes_packetized;
            bool last = false;
            while (index != end) {
                const uint32_t remaining = size - off;
                const uint32_t payload = remaining < max_payload ? remaining : max_payload;
                last = payload == remaining;
                trim_header(index, s, off, payload, last);
                if constexpr (MODE == MODE_DATA) {
                    StepScope read_scope(S_READ);
                    noc_async_read_one_packet(s.src_noc_base + off, staging_of(index) + HEADER_BYTES, payload);
                }
                window[index].header_and_payload_bytes = align(HEADER_BYTES + payload, abi::NOC_ALIGNMENT);
                off += payload;
                index++;
                if (last) {
                    break;
                }
            }
            s.bytes_packetized = off;
            s.packetizing = !last;
            done += last ? 1 : 0;
        }
        Group& grp = groups[g];
        grp.channel = static_cast<uint8_t>(c);
        grp.count = static_cast<uint8_t>(index - g * GROUP_SLOTS);
        grp.requests_done = static_cast<uint8_t>(done);
        grp.state = GROUP_READING;
        newest_read_group = g;
        count_group(grp.count);
        return true;
    }
    return false;
}

// Slim group step: everything the packet loop needs about a staging slot, in one record.
struct SlotState {
    uint32_t staging;    // header address in L1
    uint32_t route_id;   // the route its header holds (0: none)
    uint32_t kind;       // payload size | fused bit of the header it holds
    uint32_t fused_req;  // the request whose completion fields it holds
    uint32_t bytes;      // header and payload bytes of its packet
};
SlotState slot_state[abi::WINDOW];
// Route template (bit 4096): the header right after its route was computed, with what its command fields held then.
uint32_t route_template[HEADER_BYTES / sizeof(uint32_t)];
uint32_t route_template_id = 0;  // the route id it holds (0: none)
uint32_t route_template_kind;
uint32_t route_template_fused_req;
uint32_t route_template_bytes;

// Route words (bit 8192): the header's route run, from the routing/exit field to the end of the multicast params.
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

FORCE_INLINE void slim_header(SlotState& slot, ChannelState& s, uint32_t off, uint32_t payload, bool last) {
    StepScope scope(S_HEADER);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot.staging);
    if (slot.route_id != s.route_id) {
        bool copied = false;
        if constexpr (ROUTE_WORDS) {
            if (route_words_id == s.route_id) {
                copy_route_words_to(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging + ROUTE_RUN_BEGIN),
                    std::make_index_sequence<ROUTE_RUN_WORDS>{});
                route_copies++;
                copied = true;
            }
        }
        if constexpr (ROUTE_TEMPLATE) {
            if (route_template_id == s.route_id) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging);
                for (uint32_t w = 0; w < HEADER_BYTES / sizeof(uint32_t); w++) {
                    dst[w] = route_template[w];
                }
                slot.kind = route_template_kind;
                slot.fused_req = route_template_fused_req;
                slot.bytes = route_template_bytes;
                route_copies++;
                copied = true;
            }
        }
        if constexpr (ROUTE_COPY) {
            if (s.route_slot < abi::WINDOW && slot_state[s.route_slot].route_id == s.route_id) {
                // The whole header of the slot that holds this route; the fields below are then rewritten as usual.
                const SlotState& from = slot_state[s.route_slot];
                auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from.staging);
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging);
                for (uint32_t w = 0; w < HEADER_BYTES / sizeof(uint32_t); w++) {
                    dst[w] = src[w];
                }
                slot.kind = from.kind;
                slot.fused_req = from.fused_req;
                slot.bytes = from.bytes;
                route_copies++;
                copied = true;
            }
        }
        if (!copied) {
            set_route(hdr, s.req);
            route_writes++;
            if constexpr (ROUTE_WORDS) {
                read_route_words_from(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging + ROUTE_RUN_BEGIN),
                    std::make_index_sequence<ROUTE_RUN_WORDS>{});
                route_words_id = s.route_id;
            }
            if constexpr (ROUTE_TEMPLATE) {
                // read back once per route: later slots copy it from local memory
                auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot.staging);
                for (uint32_t w = 0; w < HEADER_BYTES / sizeof(uint32_t); w++) {
                    route_template[w] = src[w];
                }
                route_template_id = s.route_id;
                route_template_kind = slot.kind;
                route_template_fused_req = slot.fused_req;
                route_template_bytes = slot.bytes;
            }
            if constexpr (ROUTE_COPY) {
                s.route_slot = static_cast<uint32_t>(&slot - slot_state);
            }
        }
        slot.route_id = s.route_id;
    }
    const bool fused = last && s.req.completion_inc != 0;
    hdr->command_fields.unicast_write.noc_address = s.dst_noc_base + off;
    const uint32_t kind = payload | (fused ? 0x80000000u : 0u);
    if (slot.kind != kind) {
        hdr->noc_send_type = fused ? tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC : tt::tt_fabric::NOC_UNICAST_WRITE;
        hdr->payload_size_bytes = payload;
        slot.kind = kind;
        slot.bytes = align(HEADER_BYTES + payload, abi::NOC_ALIGNMENT);
    }
    if (fused && slot.fused_req != s.req_seq) {
        hdr->command_fields.unicast_seminc_fused.semaphore_noc_address = s.completion_noc;
        hdr->command_fields.unicast_seminc_fused.val = s.req.completion_inc;
        hdr->command_fields.unicast_seminc_fused.flush = s.flush;
        slot.fused_req = s.req_seq;
    }
}

bool fill_group_slim(uint32_t g) {
    StepScope scope(S_FILL);
    for (uint32_t tried = 0; tried < num_active; tried++) {
        uint32_t c;
        if (num_active == 1) {
            c = active[0];
        } else {
            c = active[next_active];
            next_active = next_active + 1 == num_active ? 0 : next_active + 1;
        }
        ChannelState& s = state(c);
        if (!s.packetizing && !load_next_request(c, s)) {
            continue;
        }
        if constexpr (MODE == MODE_DATA) {
            noc_async_read_set_trid(read_trid_of_group(g));
        }
        const uint32_t max_payload = s.max_payload;
        SlotState* slot = &slot_state[g * GROUP_SLOTS];
        SlotState* const end = slot + GROUP_SLOTS;
        uint32_t done = 0;
        while (slot != end) {
            if (!s.packetizing && !load_next_request(c, s)) {
                break;
            }
            const uint32_t size = s.req.size;
            uint32_t off = s.bytes_packetized;
            bool last = false;
            while (slot != end) {
                const uint32_t remaining = size - off;
                const uint32_t payload = remaining < max_payload ? remaining : max_payload;
                last = payload == remaining;
                slim_header(*slot, s, off, payload, last);
                if constexpr (MODE == MODE_DATA) {
                    StepScope read_scope(S_READ);
                    noc_async_read_one_packet(s.src_noc_base + off, slot->staging + HEADER_BYTES, payload);
                }
                off += payload;
                slot++;
                if (last) {
                    break;
                }
            }
            s.bytes_packetized = off;
            s.packetizing = !last;
            done += last ? 1 : 0;
        }
        Group& grp = groups[g];
        grp.channel = static_cast<uint8_t>(c);
        grp.count = static_cast<uint8_t>(slot - &slot_state[g * GROUP_SLOTS]);
        grp.requests_done = static_cast<uint8_t>(done);
        grp.state = GROUP_READING;
        newest_read_group = g;
        count_group(grp.count);
        return true;
    }
    return false;
}

FORCE_INLINE bool group_reads_landed(uint32_t g) {
    if constexpr (MODE != MODE_DATA) {
        return true;
    }
    // Only the newest read can still be untaken: every later issue waited for the command buffer.
    if (newest_read_group == g && !noc_took_request(read_cmd_buf)) {
        return false;
    }
    return ncrisc_noc_read_with_transaction_id_flushed(noc_index, read_trid_of_group(g));
}

void send_group_packets(uint32_t g) {
    StepScope scope(S_SEND);
    Group& grp = groups[g];
    ChannelState& s = state(grp.channel);
    use_stateful_cmd_bufs(grp.channel);
    for (uint32_t i = 0; i < grp.count; i++) {
        const uint32_t index = g * GROUP_SLOTS + i;
        {
            StepScope slot_scope(S_SLOT);
            while (!take_router_slot(s)) {
            }
        }
        StepScope write_scope(S_WRITE);
        if constexpr (LEAN_WRITE) {
            if (i == 0) {
                s.conn.send_current_slot_stateful_lean_with_trid<true>(
                    slot_state[index].staging, slot_state[index].bytes, write_trid_of_group(g), noc_index);
            } else {
                s.conn.send_current_slot_stateful_lean_with_trid<false>(
                    slot_state[index].staging, slot_state[index].bytes, write_trid_of_group(g), noc_index);
            }
        } else if constexpr (SLIM_GROUP) {
            s.conn.send_current_slot_stateful_non_blocking_from_address_with_trid(
                slot_state[index].staging, slot_state[index].bytes, write_trid_of_group(g), noc_index);
        } else {
            s.conn.send_current_slot_stateful_non_blocking_from_address_with_trid(
                staging_of(index), window[index].header_and_payload_bytes, write_trid_of_group(g), noc_index);
        }
    }
    if constexpr (LEAN_WRITE) {
        // the data writes' software counters, once per group
        noc_nonposted_writes_num_issued[noc_index] += grp.count;
        noc_nonposted_writes_acked[noc_index] += grp.count;
    }
    grp.state = GROUP_WRITING;
    newest_write_group = g;
    newest_write_cmd_buf = s.conn.get_stateful_send_data_noc_cmd_buf();
}

FORCE_INLINE bool group_writes_done(uint32_t g) {
    if (newest_write_group == g && !noc_took_request(newest_write_cmd_buf)) {
        return false;
    }
    return ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, write_trid_of_group(g));
}

void batched_pass() {
    // Retire written groups, oldest first: their staging slots are free and their requests done.
    {
        StepScope retire_scope(S_RETIRE);
        while (groups[retire_group].state == GROUP_WRITING && group_writes_done(retire_group)) {
            Group& grp = groups[retire_group];
            ChannelState& s = state(grp.channel);
            s.consumed += grp.requests_done;
            channels[grp.channel].consumed = s.consumed;
            retired_total += grp.count;
            last_retire = get_timestamp_32b();
            grp.state = GROUP_FREE;
            retire_group = next_group(retire_group);
        }
    }
    // Send the oldest group whose reads landed.
    if (groups[send_group].state == GROUP_READING && group_reads_landed(send_group)) {
        send_group_packets(send_group);
        send_group = next_group(send_group);
    }
    // Fill free groups ahead.
    while (groups[fill_group].state == GROUP_FREE && (SLIM_GROUP  ? fill_group_slim(fill_group)
                                                      : TRIM_FILL ? fill_group_trimmed(fill_group)
                                                                  : fill_group_from_next_channel(fill_group))) {
        fill_group = next_group(fill_group);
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
    for (uint32_t g = 0; g < NUM_GROUPS; g++) {
        groups[g].state = GROUP_FREE;
    }
    for (uint32_t i = 0; i < abi::WINDOW; i++) {
        staging_addr_local[i] = header->staging_addr + i * header->staging_stride + HEADER_PAD;
        slot_route_valid[i] = false;
        slot_route_id[i] = 0;
        slot_kind[i] = 0xFFFFFFFFu;
        slot_fused_req[i] = 0;
        slot_state[i] = SlotState{staging_addr_local[i], 0, 0xFFFFFFFFu, 0, 0};
        header_copy[i].valid = false;
        header_copy[i].fused_valid = false;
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
        invalidate_l1_cache();
        if ((pass++ & 63) == 0) {
            header->heartbeat = pass;
            open_or_close_channels_by_active_flag();
        }
        const uint32_t t0 = prof_now();
        const uint32_t in_flight_at_start = in_flight;
        const uint32_t started_before = packets_started;
        const uint32_t retired_before = retired_total;
        const uint32_t written_before = writes_issued + retired_total;
        pass_form = pass_read = pass_slot = 0;
        if constexpr (MODE != MODE_REPLAY && !BATCH_LOOP) {
            retire_acked_packets();
        }
        const uint32_t t1 = prof_now();
        if constexpr (MODE != MODE_REPLAY && !BATCH_LOOP) {
            send_packets_whose_reads_landed();
        }
        const uint32_t t2 = prof_now();
        if constexpr (MODE != MODE_REPLAY && BATCH_LOOP) {
            {
                StepScope calibration(S_CAL);  // an empty step: the counter reads' own cost
            }
            StepScope pass_scope(S_PASS);
            batched_pass();
        } else {
            start_packets_round_robin();
        }
        if constexpr (PROFILE) {
            const uint32_t t3 = prof_now();
            if (in_flight_at_start != 0 || packets_started != started_before) {
                prof_busy += t3 - t0;
                prof_retire += t1 - t0;
                prof_send += t2 - t1;
                prof_start += t3 - t2;
                prof_form += pass_form;
                prof_read += pass_read;
                prof_slot += pass_slot;
                if (packets_started == started_before && retired_total == retired_before &&
                    writes_issued + retired_total == written_before) {
                    prof_idle += t3 - t0;
                }
            }
        }
        if (header->terminate != 0) {
            break;
        }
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
    } else if constexpr (PROFILE) {
        header->pad[0] = packets_started;
        header->pad[1] = prof_busy;
        header->pad[2] = prof_retire;
        header->pad[3] = prof_send;
        header->pad[4] = prof_idle;  // start = busy - retire - send
        header->pad[5] = prof_form;
        header->pad[6] = prof_read;
        header->pad[7] = prof_slot;
    } else {
        header->pad[0] = MODE;
        header->pad[1] = packets_started;
        header->pad[2] = slot_waits;
        header->pad[3] = wait_cycles;
        header->pad[4] = last_retire - first_start;
        header->pad[5] = route_writes;
        header->pad[6] = starve_cycles;
        header->pad[7] = BATCH_LOOP ? route_copies : window_fulls;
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
