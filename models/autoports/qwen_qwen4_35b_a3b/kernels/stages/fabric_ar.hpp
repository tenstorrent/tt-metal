// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk stage "fabric_ar": in-program all-reduce (sum) of a [B, 2048] bf16 partial over the 1x4 mesh (TP=4), from inside
// one program per chip. Host side and the full contract: tt/mk/fabric_ar.py.
//
// Data: the partial is packed per column tile t (64 tiles of 32 columns): its VALID rows only, V bytes per tile
// (B <= 16: face-0 rows then face-1 rows, 2 * 32 * B bytes; B > 16: the whole tile, 2048 B). Lane h (L lanes) owns
// column tiles [h * 64 / L, (h + 1) * 64 / L): PT = 64 * V / L / 2048 "pages" of 2048 B (bf16 pseudo-tiles: the
// reduction is elementwise, so the packed bytes are added as if they were tiles).
//
// Lane core (one per lane, the same logical core on every chip; dedicated to this stage):
//   land = [4 sources][NBUF][PT pages] (persistent, the same L1 address on every chip) + res [PT pages] right after.
//   Source slot q holds chip q's partial; this chip's own partial is written by the PRODUCERS into slot p (its mesh
//   column). BRISC multicasts slot p over the fabric to the same address on every peer (ring: 2 hops east + 1 hop
//   west; line: east to the end + west to the end) as fused write + atomic-inc packets (per-source counter ARR + p on
//   the receiver). NCRISC turns counters into CB pushes, TRISC sums the 4 slots in the FIXED order
//   ((s0 + s1) + (s2 + s3)) with fp32 DST accumulation and packs bf16 into res -- the same order on every chip, so
//   every replica is bitwise identical. NCRISC then pushes the result (byte ranges of res) into the CONSUMERS' L1
//   and increments their semaphore.
// Synchronisation: every counter is a MONOTONIC word of a persistent L1 buffer (zeroed once by the host, never reset:
// increments that land while the receiver is still in its previous launch / trace replay are never lost). Iteration
// g (1, 2, ...; persistent GEN words) uses slot parity (g - 1) % NBUF. Before writing iteration g into the peers,
// BRISC waits until every peer has finished iteration g - NBUF (BARRIER: one credit per peer per iteration, sent
// after the peer's result is out). The credit of a launch's LAST iteration is sent at the start of the NEXT launch
// (CREDIT_NEXT, GLM stage 14: the landing addresses are reserved again by then).
//
// Producer hand-off: each producer core writes the packed rows of its tiles into slot p of the lane(s) (parity of
// its own persistent GEN word), noc_async_write_barrier, +1 OWN_READY on every lane it wrote to (`produce`).
// Consumer hand-off: the lane NCRISC writes [off, off + len) of res to (x, y, dst) for each consumer of the
// iteration's consumer group (unicast, or one multicast to a rectangle of consumers), barrier, then +1 on the
// consumer's semaphore (unicast) or SET it to g (multicast); see lane_recv.
// CONTRACT: a consumer must be done with result g (and its dst) before any producer signals iteration g + 1 (true
// for a residual chain: the next partial depends on the result).
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#endif
#if defined(COMPILE_FOR_BRISC)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/compat/pin_compute.hpp"
#endif

namespace qmk::far {

constexpr uint32_t WORD = 16;  // one counter per 16 B
constexpr uint32_t NSRC = 4;   // chips (sources)
constexpr uint32_t TB = 2048;  // page (bf16 pseudo-tile)
// lane core sync words
constexpr uint32_t OWN_READY = 0;  // producers -> lane, n_prod per iteration
constexpr uint32_t ARR = 1;        // ARR + q: signalling packets landed from source q (NSIG per iteration)
constexpr uint32_t BARRIER = 5;    // credits: one per peer per finished iteration
constexpr uint32_t RES_DONE = 6;   // NCRISC -> BRISC: = g once result g is out
constexpr uint32_t GEN_B = 7, GEN_N = 8, GEN_T = 9;
constexpr uint32_t SETVAL = 10;   // NCRISC: source word of the consumers' multicast semaphore set
constexpr uint32_t PROBE_B = 16;  // BRISC marks 16..23
constexpr uint32_t PROBE_N = 24;  // NCRISC marks 24..31
constexpr uint32_t LANE_SYNC_WORDS = 32;
// producer / consumer core words (standalone; a megakernel may place them anywhere persistent)
constexpr uint32_t P_GEN = 0;     // producer iteration counter
constexpr uint32_t P_RESULT = 1;  // consumer semaphore (monotonic, standalone)
constexpr uint32_t P_PROBE = 8;   // 8..15
constexpr uint32_t PROD_SYNC_WORDS = 16;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
inline volatile tt_l1_ptr uint32_t* word(uint32_t base, uint32_t idx) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + idx * WORD);
}
inline void wait_ge(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    WAYPOINT("FARW");
    do {
        invalidate_l1_cache();
    } while (static_cast<int32_t>(*p - v) < 0);
    WAYPOINT("FARD");
}
inline void mark(uint32_t base, uint32_t idx) { *word(base, idx) = static_cast<uint32_t>(get_timestamp()); }

// ---------------------------------------------------------------- producer (any data-movement RISC)
// C: BROWS (valid rows, or 32 = whole tiles), LANES, NBUF. Writes `ntiles` column tiles (tile layout, bf16, 2048 B
// each, contiguous at src) starting at global column tile t0. p = this chip's mesh column. lane_xy: LANES x (x, y).
struct ProduceArgs {
    uint32_t gen_addr;  // persistent per-core word (P_GEN)
    uint32_t src;
    uint32_t ntiles;
    uint32_t t0;
    uint32_t land;       // lane landing base (same on every lane core)
    uint32_t lane_sync;  // lane sync words (same on every lane core)
    uint32_t p;
    const uint32_t* lane_xy;
};
template <class C>
inline void produce(const ProduceArgs& a) {
    constexpr uint32_t CH = 32 * C::BROWS;
    constexpr uint32_t V = C::BROWS >= 32 ? TB : 2 * CH;
    constexpr uint32_t TPL = 64 / C::LANES;
    constexpr uint32_t PT = TPL * V / TB;
    volatile tt_l1_ptr uint32_t* gen = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a.gen_addr);
    const uint32_t g = *gen + 1;
    const uint32_t slot = a.land + (a.p * C::NBUF + (g - 1) % C::NBUF) * PT * TB;
    uint32_t touched = 0;
    for (uint32_t j = 0; j < a.ntiles; j++) {
        const uint32_t t = a.t0 + j;
        const uint32_t h = t / TPL;
        touched |= 1u << h;
        const uint64_t dst = get_noc_addr(a.lane_xy[2 * h], a.lane_xy[2 * h + 1], slot + (t % TPL) * V);
        const uint32_t src = a.src + j * TB;
        if constexpr (C::BROWS >= 32) {
            noc_async_write(src, dst, TB);
        } else {
            noc_async_write(src, dst, CH);
            noc_async_write(src + 512, dst + CH, CH);
        }
    }
    noc_async_write_barrier();
    for (uint32_t h = 0; h < C::LANES; h++) {
        if (touched & (1u << h)) {
            noc_semaphore_inc(get_noc_addr(a.lane_xy[2 * h], a.lane_xy[2 * h + 1], a.lane_sync + OWN_READY * WORD), 1);
        }
    }
    noc_async_atomic_barrier();
    *gen = g;
}

// consumer: wait until the semaphore word at `addr` reached `v` (monotonic use) -- or use noc_semaphore_wait + reset
// on a program semaphore (megakernel; the lane only increments)
inline void wait_result(uint32_t addr, uint32_t v) { wait_ge(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), v); }

// packed rows (V bytes per tile, as pushed by the lane) -> tile layout (valid rows only; padding rows untouched),
// local NoC copies
template <uint32_t BROWS>
inline void unpack_rows(uint32_t packed, uint32_t dst_tiles, uint32_t ntiles) {
    constexpr uint32_t CH = 32 * BROWS;
    for (uint32_t j = 0; j < ntiles; j++) {
        if constexpr (BROWS >= 32) {
            noc_async_write(packed + j * TB, get_noc_addr(dst_tiles + j * TB), TB);
        } else {
            noc_async_write(packed + j * 2 * CH, get_noc_addr(dst_tiles + j * TB), CH);
            noc_async_write(packed + j * 2 * CH + CH, get_noc_addr(dst_tiles + j * TB + 512), CH);
        }
    }
    noc_async_write_barrier();
}
#endif

// ---------------------------------------------------------------- lane BRISC: fabric sender
// C: PT, PKT_T, NBUF, GRP, CREDIT_NEXT. Runtime args at `a`: sync, land, p, then per direction (east, west):
// rng (multicast hops, 0 = no connection), anchor (2D: first-hop chip id), mesh id, eth direction (2D: 0 E, 1 W);
// lane_x, lane_y, n_prod, iters, probe_it, then the fabric connection args east (if rng) then west (if rng).
// The packet header type follows the fabric (1D: LowLatencyPacketHeader, 2D torus: HybridMeshPacketHeader).
#if defined(COMPILE_FOR_BRISC)
template <class H>
inline void set_mcast_route(volatile tt_l1_ptr H* h, uint32_t rng, uint32_t anchor, uint32_t mesh_id, uint32_t dir) {
    if constexpr (std::is_same_v<H, tt::tt_fabric::HybridMeshPacketHeader>) {
        uint16_t e[4] = {0, 0, 0, 0};
        e[dir & 3] = rng;
        fabric_set_mcast_route(h, anchor, mesh_id, e[0], e[1], e[2], e[3]);
    } else {
        h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(rng)});
    }
}

template <class C>
void lane_send(size_t a) {
    using namespace tt::tt_fabric;
    using Hdr = PACKET_HEADER_TYPE;
    constexpr uint32_t NPKT = (C::PT + C::PKT_T - 1) / C::PKT_T;
    constexpr uint32_t NHDR = 2;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t land = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    uint32_t rng[2], route[2][3];
    for (uint32_t d = 0; d < 2; d++) {
        rng[d] = get_arg_val<uint32_t>(a++);
        for (uint32_t k = 0; k < 3; k++) {
            route[d][k] = get_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t lx = get_arg_val<uint32_t>(a++);
    const uint32_t ly = get_arg_val<uint32_t>(a++);
    const uint32_t n_prod = get_arg_val<uint32_t>(a++);
    const uint32_t iters = get_arg_val<uint32_t>(a++);
    const uint32_t probe_it = get_arg_val<uint32_t>(a++);
    struct Dir {
        WorkerToFabricEdmSender conn;
        volatile tt_l1_ptr Hdr* data[NHDR];
        volatile tt_l1_ptr Hdr* flag;
        uint32_t next;
    };
    Dir dirs[2];
    const uint64_t t_start = get_timestamp();
    for (uint32_t d = 0; d < 2; d++) {
        if (rng[d]) {
            dirs[d].conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        }
    }
    for (uint32_t d = 0; d < 2; d++) {
        if (rng[d]) {
            dirs[d].conn.open();
            for (uint32_t k = 0; k < NHDR; k++) {
                dirs[d].data[k] = PacketHeaderPool::allocate_header();
                set_mcast_route(dirs[d].data[k], rng[d], route[d][0], route[d][1], route[d][2]);
            }
            dirs[d].flag = PacketHeaderPool::allocate_header();
            set_mcast_route(dirs[d].flag, rng[d], route[d][0], route[d][1], route[d][2]);
            dirs[d].flag->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(lx, ly, sync + BARRIER * WORD, 0), 1});
            dirs[d].next = 0;
        }
    }
    const uint32_t peers = NSRC - 1;
    auto send_credit = [&]() {
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                dirs[d].conn.wait_for_empty_write_slot();
                dirs[d].conn.send_payload_flush_non_blocking_from_address((uint32_t)dirs[d].flag, sizeof(Hdr));
            }
        }
    };
    volatile tt_l1_ptr uint32_t* gen = word(sync, GEN_B);
    uint32_t g = *gen;
    if (C::CREDIT_NEXT && g > 0) {
        send_credit();  // the previous launch's last credit
    }
    for (uint32_t it = 0; it < iters; it++) {
        g++;
        if (g > C::NBUF) {
            wait_ge(word(sync, BARRIER), (g - C::NBUF) * peers);
        }
        wait_ge(word(sync, OWN_READY), g * n_prod);
        if (it == probe_it) {
            mark(sync, PROBE_B + 1);
        }
        const uint32_t src = land + (p * C::NBUF + (g - 1) % C::NBUF) * C::PT * TB;
        const uint64_t cnt = safe_get_noc_addr(lx, ly, sync + (ARR + p) * WORD, 0);
        for (uint32_t i = 0; i < NPKT; i++) {
            const uint32_t off = i * C::PKT_T * TB;
            const uint32_t len = (i + 1 < NPKT ? C::PKT_T : C::PT - i * C::PKT_T) * TB;
            const bool sig = (i + 1) % C::GRP == 0 || i + 1 == NPKT;
            for (uint32_t d = 0; d < 2; d++) {
                if (!rng[d]) {
                    continue;
                }
                Dir& D = dirs[d];
                if (D.next == NHDR) {
                    noc_async_writes_flushed();
                    D.next = 0;
                }
                volatile tt_l1_ptr Hdr* h = D.data[D.next++];
                const uint64_t dst = safe_get_noc_addr(lx, ly, src + off, 0);
                if (sig) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, true}, len);
                } else {
                    h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, len);
                }
                D.conn.wait_for_empty_write_slot();
                D.conn.send_payload_without_header_non_blocking_from_address(src + off, len);
                D.conn.send_payload_flush_non_blocking_from_address((uint32_t)h, sizeof(Hdr));
            }
        }
        noc_async_writes_flushed();
        for (uint32_t d = 0; d < 2; d++) {
            dirs[d].next = 0;
        }
        if (it == probe_it) {
            mark(sync, PROBE_B + 2);
        }
        wait_ge(word(sync, RES_DONE), g);
        if (it == probe_it) {
            mark(sync, PROBE_B + 3);
        }
        if (!C::CREDIT_NEXT || it + 1 < iters) {
            send_credit();
            noc_async_writes_flushed();
        }
    }
    *gen = g;
    *word(sync, PROBE_B + 0) = static_cast<uint32_t>(t_start);
    mark(sync, PROBE_B + 4);
    for (uint32_t d = 0; d < 2; d++) {
        if (rng[d]) {
            while (dirs[d].conn.get_num_free_write_slots() != dirs[d].conn.num_buffers_per_channel) {
            }
            dirs[d].conn.close();
        }
    }
    noc_async_full_barrier();
}
#endif

// ---------------------------------------------------------------- lane NCRISC: arrivals -> CB pushes, result push
// C: PT, PKT_T, NBUF, GRP, CB_LAND (CB_LAND + q = source slot q), CB_RES. Runtime args at `a`: sync, res, p, n_prod,
// iters, probe_it, n_groups, then per group: sem (< 16: program semaphore id, else L1 address), n_cons,
// n_cons x 8 words (see the consumer group below). Iteration it uses group it % n_groups.
#if defined(COMPILE_FOR_NCRISC)
template <class C>
void lane_recv(size_t a) {
    constexpr uint32_t NPKT = (C::PT + C::PKT_T - 1) / C::PKT_T;
    constexpr uint32_t NSIG = (NPKT + C::GRP - 1) / C::GRP;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t res = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t n_prod = get_arg_val<uint32_t>(a++);
    const uint32_t iters = get_arg_val<uint32_t>(a++);
    const uint32_t probe_it = get_arg_val<uint32_t>(a++);
    const uint32_t n_groups = get_arg_val<uint32_t>(a++);
    volatile tt_l1_ptr uint32_t* gen = word(sync, GEN_N);
    uint32_t g = *gen;
    // align the landing CBs' write pointers with slot parity (g % NBUF) of the first iteration of this launch
    if (const uint32_t skew = g % C::NBUF; skew) {
        for (uint32_t q = 0; q < NSRC; q++) {
            cb_reserve_back(C::CB_LAND + q, skew * C::PT);
            cb_push_back(C::CB_LAND + q, skew * C::PT);
        }
    }
    size_t grp = a;
    uint32_t gi = 0;
    for (uint32_t it = 0; it < iters; it++) {
        g++;
        wait_ge(word(sync, OWN_READY), g * n_prod);
        if (it == probe_it) {
            mark(sync, PROBE_N + 0);
        }
        cb_reserve_back(C::CB_LAND + p, C::PT);
        cb_push_back(C::CB_LAND + p, C::PT);
        for (uint32_t j = 0; j < NSIG; j++) {
            const uint32_t t0 = j * C::GRP * C::PKT_T;
            const uint32_t t1 = (j + 1) * C::GRP * C::PKT_T < C::PT ? (j + 1) * C::GRP * C::PKT_T : C::PT;
            for (uint32_t q = 0; q < NSRC; q++) {
                if (q != p) {
                    wait_ge(word(sync, ARR + q), (g - 1) * NSIG + j + 1);
                    cb_reserve_back(C::CB_LAND + q, t1 - t0);
                    cb_push_back(C::CB_LAND + q, t1 - t0);
                }
            }
        }
        if (it == probe_it) {
            mark(sync, PROBE_N + 1);
        }
        cb_wait_front(C::CB_RES, C::PT);
        if (it == probe_it) {
            mark(sync, PROBE_N + 2);
        }
        // consumer group: entries of 8 words [x0, y0, x1, y1, n, dst, off, len]
        //   n == 0: unicast res[off, off + len) -> (x0, y0):dst (len 0: no data), then +1 on its semaphore;
        //   n  > 0: multicast res[off, off + len) to the n cores of the rectangle (x0, y0)-(x1, y1) (NoC coords as
        //           for NOC0; swapped here for NOC1), then SET their semaphore to g (the global iteration, never 0):
        //           consumers wait for nonzero / >= g and reset it themselves (program semaphore) or not (monotonic).
        if (gi == 0) {
            grp = a;
        }
        const uint32_t sem = get_arg_val<uint32_t>(grp);
        const uint32_t n_cons = get_arg_val<uint32_t>(grp + 1);
        const uint32_t sem_addr = sem < 16 ? get_semaphore(sem) : sem;
        auto mc = [&](size_t e, uint32_t addr) {
            uint32_t x0 = get_arg_val<uint32_t>(e), y0 = get_arg_val<uint32_t>(e + 1);
            uint32_t x1 = get_arg_val<uint32_t>(e + 2), y1 = get_arg_val<uint32_t>(e + 3);
            if (noc_index == 1) {
                const uint32_t tx = x0, ty = y0;
                x0 = x1, y0 = y1, x1 = tx, y1 = ty;
            }
            return get_noc_multicast_addr(x0, y0, x1, y1, addr);
        };
        // multicast entries: data (linked) then the semaphore SET along the same path -- ordered, no barrier;
        // unicast entries: data, one write barrier, then the increments
        *word(sync, SETVAL) = g;
        bool any_uni = false;
        size_t c = grp + 2;
        for (uint32_t k = 0; k < n_cons; k++, c += 8) {
            const uint32_t n = get_arg_val<uint32_t>(c + 4);
            const uint32_t dst = get_arg_val<uint32_t>(c + 5);
            const uint32_t src = res + get_arg_val<uint32_t>(c + 6);
            const uint32_t len = get_arg_val<uint32_t>(c + 7);
            if (n == 0) {
                any_uni = true;
                if (len) {
                    noc_async_write(
                        src, get_noc_addr(get_arg_val<uint32_t>(c), get_arg_val<uint32_t>(c + 1), dst), len);
                }
            } else {
                if (len) {
                    noc_async_write_multicast(src, mc(c, dst), len, n, true /*linked*/);
                }
                noc_semaphore_set_multicast(sync + SETVAL * WORD, mc(c, sem_addr), n);
            }
        }
        if (any_uni) {
            noc_async_write_barrier();
            c = grp + 2;
            for (uint32_t k = 0; k < n_cons; k++, c += 8) {
                if (get_arg_val<uint32_t>(c + 4) == 0) {
                    noc_semaphore_inc(
                        get_noc_addr(get_arg_val<uint32_t>(c), get_arg_val<uint32_t>(c + 1), sem_addr), 1);
                }
            }
        }
        grp = c;
        gi = gi + 1 == n_groups ? 0 : gi + 1;
        cb_pop_front(C::CB_RES, C::PT);
        noc_async_atomic_barrier();
        noc_async_write_barrier();  // the SETVAL multicast read its source word
        if (it == probe_it) {
            mark(sync, PROBE_N + 3);
        }
        *word(sync, RES_DONE) = g;
    }
    *gen = g;
}
#endif

// ---------------------------------------------------------------- lane TRISC: fixed-order reduction
// C: PT, NBUF, CB_LAND, CB_RES, RED (2 default: one-pass SFPU sum; 0: 3 SFPU binary adds; 1: inexact FPU pairs).
// Runtime args at `a`: sync, iters, p. Exact fp32: the 4 bf16 slots are copied into fp32
// DST (exact) and summed by the SFPU in fp32 as ((s0 + s1) + (s2 + s3)), rounded to bf16 (RNE), packed. (The FPU
// eltwise add rounds its sum below fp32 precision: ~2.5% of outputs 1 bf16 ulp off torch's fp32 sum, measured
// 2026-12-04.)
#if defined(COMPILE_FOR_TRISC)
#if defined(TRISC_MATH)
namespace sfpu {
// one SFPU pass over DST slots 0..3 (fp32): slot 0 <- bf16_rne((s0 + s1) + (s2 + s3)), fp32 adds
template <int ITERATIONS>
inline void sum4_rne(const uint32_t, const uint32_t, const uint32_t) {
    constexpr uint32_t T = 32;  // one tile in DST in sfpi rows
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat s01 = sfpi::dst_reg[0];
        s01 = s01 + sfpi::dst_reg[T];
        sfpi::vFloat s23 = sfpi::dst_reg[2 * T];
        s23 = s23 + sfpi::dst_reg[3 * T];
        sfpi::dst_reg[0] = ::float32_to_bf16_rne(s01 + s23);
        sfpi::dst_reg++;
    }
}
}  // namespace sfpu
#endif

template <class C>
void lane_reduce(size_t a) {
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t iters = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    volatile tt_l1_ptr uint32_t* gen = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + GEN_T * WORD);
    const uint32_t g0 = *gen;
    if (const uint32_t skew = g0 % C::NBUF; skew) {
        for (uint32_t q = 0; q < NSRC; q++) {
            cb_wait_front(C::CB_LAND + q, skew * C::PT);
            cb_pop_front(C::CB_LAND + q, skew * C::PT);
        }
    }
    for (uint32_t it = 0; it < iters; it++) {
        if constexpr (C::RED == 2) {
            // 4 exact copies into fp32 DST (own pair first: it arrives first), ONE SFPU pass ((s0 + s1) + (s2 + s3))
            // with RNE to bf16
            for (uint32_t t = 0; t < C::PT; t++) {
                tile_regs_acquire();
                copy_init(C::CB_LAND);
                for (uint32_t k = 0; k < 2; k++) {
                    const uint32_t pr = k == 0 ? p / 2 : 1 - p / 2;
                    for (uint32_t q = 2 * pr; q < 2 * pr + 2; q++) {
                        cb_wait_front(C::CB_LAND + q, t + 1);
                        copy_tile(C::CB_LAND + q, t, q);
                    }
                }
                add_binary_tile_init();
                MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::sum4_rne<8>, 0, 1, 0, VectorMode::RC)));
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(C::CB_RES, 1);
                pack_tile(0, C::CB_RES);
                cb_push_back(C::CB_RES, 1);
                tile_regs_release();
            }
        } else if constexpr (C::RED == 0) {
            // SFPU only: 4 exact copies into fp32 DST, 3 SFPU fp32 adds (~0.5 us per page)
            for (uint32_t t = 0; t < C::PT; t++) {
                tile_regs_acquire();
                // the pair holding this chip's own slot (p / 2) arrives first (own + a 1-hop neighbour): sum it
                // while the other pair is in flight; the result is ((s0 + s1) + (s2 + s3)) either way
                for (uint32_t k = 0; k < 2; k++) {
                    const uint32_t pr = k == 0 ? p / 2 : 1 - p / 2;
                    copy_init(C::CB_LAND);
                    for (uint32_t q = 2 * pr; q < 2 * pr + 2; q++) {
                        cb_wait_front(C::CB_LAND + q, t + 1);
                        copy_tile(C::CB_LAND + q, t, q);
                    }
                    add_binary_tile_init();
                    add_binary_tile(2 * pr, 2 * pr + 1, 2 * pr);
                }
                // last add rounds to bf16 with round-to-nearest-even in the SFPU (torch's fp32 -> bf16 cast); the
                // packer then packs an exact bf16 value (its own fp32 -> bf16 rounding is half-away-from-zero)
                add_binary_tile<ckernel::DstRoundingMode::NearestEven, false>(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(C::CB_RES, 1);
                pack_tile(0, C::CB_RES);
                cb_push_back(C::CB_RES, 1);
                tile_regs_release();
            }
        } else {
            // RED 1 (NOT exact, diagnostics only: the FPU eltwise add rounds its sum below fp32, ~2.4% of outputs
            // 1 bf16 ulp off, measured 2026-12-04): FPU pair sums s0 + s1 and s2 + s3, then one SFPU fp32 add (RNE);
            // 2 pages per DST acquire (4 fp32 slots: page j -> pair 0 in slot 2j, pair 1 in slot 2j + 1)
            for (uint32_t t0 = 0; t0 < C::PT; t0 += 2) {
                const uint32_t n = C::PT - t0 < 2 ? C::PT - t0 : 2;
                tile_regs_acquire();
                for (uint32_t k = 0; k < 2; k++) {
                    const uint32_t pr = k == 0 ? p / 2 : 1 - p / 2;  // own pair first (arrives first)
                    cb_wait_front(C::CB_LAND + 2 * pr, t0 + n);
                    cb_wait_front(C::CB_LAND + 2 * pr + 1, t0 + n);
                    add_init(C::CB_LAND + 2 * pr, C::CB_LAND + 2 * pr + 1, false);
                    for (uint32_t j = 0; j < n; j++) {
                        add_tiles(C::CB_LAND + 2 * pr, C::CB_LAND + 2 * pr + 1, t0 + j, t0 + j, 2 * j + pr);
                    }
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < n; j++) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven, false>(2 * j, 2 * j + 1, 2 * j);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(C::CB_RES, n);
                for (uint32_t j = 0; j < n; j++) {
                    pack_tile(2 * j, C::CB_RES);
                }
                cb_push_back(C::CB_RES, n);
                tile_regs_release();
            }
        }
        for (uint32_t q = 0; q < NSRC; q++) {
            cb_pop_front(C::CB_LAND + q, C::PT);
        }
    }
    PACK((*gen = g0 + iters));
}
#endif

}  // namespace qmk::far
