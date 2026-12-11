// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk stage "fabric_ar", builder mode (host side tt/mk/far_stage.py). Inlined by the builder AFTER
// stages/fabric_ar.hpp (its words, wait_ge, set_mcast_route, the SFPU sum) and kernels/mk/qmk_common.hpp.
#pragma once
#include <new>

namespace qmk::far {

// =====================================================================================================================
// BUILDER MODE: the stage inside an MkBuilder program (tt/mk/fabric_ar.py FabricAllReduceStage; doc/MK_DESIGN.md).
// One call per all-reduce, any number of all-reduces per program; C::FIRST / C::LAST mark the first / last all-reduce
// of the launch on these lanes. Functions: far_send (lane BRISC), far_recv (lane NCRISC), far_reduce (lane TRISC);
// the producer side (matvec readers) is stages/far_mv.hpp.
// Buffers: PROGRAM CBs on the lane cores only (the one L1 tensor is the 512-B persistent sync block per lane):
//   CB_OWN   this chip's packed partial, PT pages (written by the producers),
//   CB_L<q>  source q's pages, NBUF slots of QP pages (CB_L<p> is unused on chip p),
//   CB_RED   the reduced pages (QP),
//   CB_RES   RS schedule: the other chips' reduced segments (PT pages, segment s at s * QP pages).
// Every chip runs the same program, so each CB has the same L1 address on every chip: a sender addresses a peer's CB
// with its own CB's address.
// Landing safety (a peer must never write into our L1 while we still run another program): a peer writes into our CBs
// for iteration g only after our credit for iteration g - NBUF; the credit of iteration g is sent after result g is
// out, except for the last NBUF all-reduces of a launch (C::DEFER): their credits are sent at the start of the NEXT
// launch of any program with this stage (persistent CRED word), when that launch's CBs exist. Schedules (C::SCHED):
//   0 mcast: every chip multicasts its whole partial (lane h: its TPL = 64 / L column tiles, PT pages) to every peer
//            (torus: 2 hops east + 1 west); every chip reduces all of it. Best for small B (one fabric round).
//   1 rs:    reduce-scatter + all-gather. Segment s = column tiles [16 s, 16 s + 16); lane h holds QT = 16 / L tiles of
//            each segment (QP pages), the partial is stored segment-major. Round 1: chip p sends segment q of its
//            partial to chip q only (q = p + 1 east, p - 1 west, p + 2 a 2-hop east multicast into CB_X<p>);
//            chip p sums segment p (4x less SFPU work than mcast); round 2: chip p multicasts its reduced segment to
//            every peer's CB_RES. Two fabric rounds, less link traffic, 1/4 of the reduction.
// Result: the full packed [64 tiles x V] result lands at `dst` on every consumer core (tile n at n * V), then +1 per
// lane on the consumer's program semaphore CSEM (cumulative target: the builder's sem_add, L per all-reduce).
// CONTRACT (as in the standalone stage): the consumers are done with result g, and the producers start partial g + 1,
// only after result g exists (true for the residual chain). CB_OWN is single-buffered on that basis.
// =====================================================================================================================
constexpr uint32_t CRED = 11;  // BRISC: iterations credited to the peers so far (persistent)
constexpr uint32_t SENT = 12;  // BRISC -> NCRISC: = g once every packet of iteration g has left this core
// C::SKIP all-reduces (the QSA split's exchanges, tt/mk/qxg.py; always the program's leading all-reduces): one
// producer adds 1 (run) or 2 (skip) to the lanes' program semaphore XSKIP_SEM every launch. Skip: none of them moves
// data or advances a generation counter (every chip skips the same: the decision is a function of the positions);
// the BRISC adds the producers' NPROD to OWN_SEM per skipped all-reduce (later all-reduces' cumulative targets), the
// NCRISC of the first one bumps its launch counter XLC and tags XSK = XLC << 1 | skip; each TRISC thread bumps its own
// counter XT0 + thread the same way (one per launch of a program with C::SKIP all-reduces: lockstep with XLC) and
// waits for its tag (never a previous launch's, whatever other all-reduces ran in between)
constexpr uint32_t XSK = 13, XLC = 14, XT0 = 15;  // XT0..XT0 + 2: unpack / math / pack
constexpr uint32_t AR2 = 24;   // AR2 + q (24..27): RS round-2 signalling packets landed from source q
constexpr uint32_t ARX = 28;   // ARX + q (28..31): RS round-1 2-hop packets landed from source q (CB_X<q>)
// receiver bookkeeping: word w + CONSUMED (w = an arrival counter) = the increments of w already consumed. Arrival
// targets are relative to it, NOT derived from the iteration number: programs with different schedules / batch sizes
// (different signals per iteration, or none on a counter) share these lanes.
constexpr uint32_t CONSUMED = 32;
constexpr uint32_t MK_SYNC_WORDS = 64;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_TRISC)
template <class C>
struct MkCbs {
    static constexpr uint32_t L[4] = {C::CB_L0, C::CB_L1, C::CB_L2, C::CB_L3};
    static constexpr uint32_t X[4] = {C::CB_X0, C::CB_X1, C::CB_X2, C::CB_X3};
    // round-1 landing of source q on chip p: RS sends the p + 2 segment as a 2-hop east multicast into CB_X<p> (the
    // chip in between gets a copy it ignores: same link bytes, no routing-table unicast); everything else -> CB_L<q>
    static constexpr bool two_hop(uint32_t q, uint32_t p) { return C::SCHED == 1 && q == ((p + 2) & 3); }
    static constexpr uint32_t cb(uint32_t q, uint32_t p) { return two_hop(q, p) ? X[q] : L[q]; }
    static constexpr uint32_t cnt(uint32_t q, uint32_t p) { return (two_hop(q, p) ? ARX : ARR) + q; }
};
#endif

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size;
}
#endif

#if defined(COMPILE_FOR_BRISC)
struct MkTarget {
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h[2];
    uint32_t next;
    uint32_t dir;
};
// the connections live across calls (static storage without a dynamic initialiser: raw bytes, constructed in FIRST)
alignas(tt::tt_fabric::WorkerToFabricEdmSender) inline uint8_t
    g_mk_conn_raw[2][sizeof(tt::tt_fabric::WorkerToFabricEdmSender)];
FORCE_INLINE tt::tt_fabric::WorkerToFabricEdmSender& mk_conn(uint32_t d) {
    return *reinterpret_cast<tt::tt_fabric::WorkerToFabricEdmSender*>(g_mk_conn_raw[d]);
}
inline MkTarget g_mk_t[3];  // mcast: 0 east, 1 west (their ranges); rs: 0 east 1 hop, 1 west 1 hop, 2 east 2 hops
inline volatile tt_l1_ptr PACKET_HEADER_TYPE* g_mk_flag[2];

// C: SCHED, QP, PT, NBUF, PKT_T, GRP, CB_OWN, CB_L0..3, CB_RED, CB_RES, OWN_SEM, OWN_TARGET, FIRST, LAST, DEFER, RT.
// runtime args at RT: sync, p, east (rng, anchor, mesh id, dir), west (rng, anchor, mesh id, dir), lane noc x, y,
// fabric dev id of chip p + 2, then (FIRST) the fabric connection args east (if rng) then west (if rng)
template <class C>
FORCE_INLINE void far_send_impl() {
    using namespace tt::tt_fabric;
    using Hdr = PACKET_HEADER_TYPE;
    constexpr uint32_t NPKT = (C::QP + C::PKT_T - 1) / C::PKT_T;
    size_t a = C::RT;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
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
    a++;  // (unused)
    const uint64_t barrier_addr = safe_get_noc_addr(lx, ly, sync + BARRIER * WORD, 0);
    auto send_credit = [&](uint32_t n) {
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                g_mk_flag[d]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{barrier_addr, n});
                mk_conn(d).wait_for_empty_write_slot();
                mk_conn(d).send_payload_flush_non_blocking_from_address((uint32_t)g_mk_flag[d], sizeof(Hdr));
            }
        }
        noc_async_writes_flushed();
    };
    if constexpr (C::FIRST) {
        PacketHeaderPool::reset();
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                new (g_mk_conn_raw[d])
                    WorkerToFabricEdmSender(WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a));
            }
        }
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                mk_conn(d).open();
            }
        }
        auto mk = [&](MkTarget& t, uint32_t d, uint32_t r) {
            t.dir = d;
            t.next = 0;
            for (uint32_t k = 0; k < 2; k++) {
                t.h[k] = PacketHeaderPool::allocate_header();
                set_mcast_route(t.h[k], r, route[d][0], route[d][1], route[d][2]);
            }
        };
        if constexpr (C::SCHED == 0) {
            for (uint32_t d = 0; d < 2; d++) {
                if (rng[d]) {
                    mk(g_mk_t[d], d, rng[d]);
                }
            }
        } else {
            mk(g_mk_t[0], 0, 1);  // 1 hop east
            mk(g_mk_t[1], 1, 1);  // 1 hop west (also round 2 west)
            mk(g_mk_t[2], 0, 2);  // 2 hops east (also round 2 east)
        }
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                g_mk_flag[d] = PacketHeaderPool::allocate_header();
                set_mcast_route(g_mk_flag[d], rng[d], route[d][0], route[d][1], route[d][2]);
            }
        }
        // the previous launch's deferred credits
        const uint32_t owed = *word(sync, GEN_B) - *word(sync, CRED);
        if (owed) {
            send_credit(owed);
            *word(sync, CRED) = *word(sync, GEN_B);
        }
    }
    if constexpr (C::SKIP) {
        volatile tt_l1_ptr uint32_t* xs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::XSKIP_SEM));
        while (*xs == 0) {
            invalidate_l1_cache();
        }
        if (*xs == 2) {
            noc_semaphore_inc(get_noc_addr(get_semaphore(C::OWN_SEM)), C::NPROD);
            noc_async_atomic_barrier();
            if constexpr (C::LAST) {  // (a launch whose all-reduces are all skipped still closes what FIRST opened)
                for (uint32_t d = 0; d < 2; d++) {
                    if (rng[d]) {
                        while (mk_conn(d).get_num_free_write_slots() != mk_conn(d).num_buffers_per_channel) {
                        }
                        mk_conn(d).close();
                    }
                }
                noc_async_full_barrier();
            }
            qmk::mark(C::MARK);
            return;
        }
    }
    // one stream of QP pages from src to (peer) dst, over the targets tg[0..n): fused write + inc of cnt every GRP
    // packets (and on the last)
    // wait_red: round 2, packet i leaves once the reduction pushed its pages (CB_RED)
    auto stream = [&](uint32_t n,
                      const uint32_t* tg,
                      const uint32_t* src,
                      const uint32_t* dst,
                      const uint64_t* cnt,
                      bool wait_red = false) {
        for (uint32_t i = 0; i < NPKT; i++) {
            if (wait_red) {
                cb_wait_front(C::CB_RED, (i + 1) * C::PKT_T < C::QP ? (i + 1) * C::PKT_T : C::QP);
            }
            const uint32_t off = i * C::PKT_T * C::PB;
            const uint32_t len = (i + 1 < NPKT ? C::PKT_T : C::QP - i * C::PKT_T) * C::PB;
            const bool sig = (i + 1) % C::GRP == 0 || i + 1 == NPKT;
            for (uint32_t k = 0; k < n; k++) {
                MkTarget& T = g_mk_t[tg[k]];
                if (T.next == 2) {
                    noc_async_writes_flushed();
                    for (uint32_t j = 0; j < 3; j++) {
                        g_mk_t[j].next = 0;
                    }
                }
                volatile tt_l1_ptr Hdr* h = T.h[T.next++];
                const uint64_t d64 = safe_get_noc_addr(lx, ly, dst[k] + off, 0);
                if (sig) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{d64, cnt[k], 1, true}, len);
                } else {
                    h->to_noc_unicast_write(NocUnicastCommandHeader{d64}, len);
                }
                WorkerToFabricEdmSender& cn = mk_conn(T.dir);
                cn.wait_for_empty_write_slot();
                cn.send_payload_without_header_non_blocking_from_address(src[k] + off, len);
                cn.send_payload_flush_non_blocking_from_address((uint32_t)h, sizeof(Hdr));
            }
        }
        noc_async_writes_flushed();
        for (uint32_t j = 0; j < 3; j++) {
            g_mk_t[j].next = 0;
        }
    };

    volatile tt_l1_ptr uint32_t* gen = word(sync, GEN_B);
    const uint32_t g = *gen + 1;
    if (g > C::NBUF) {
        wait_ge(word(sync, BARRIER), (g - C::NBUF) * (NSRC - 1));
    }
    qmk::sem_wait_ge(C::OWN_SEM, C::OWN_TARGET);
    qmk::mark(110);  // profiling (probe builds): the partial is in CB_OWN
    const uint32_t own = cb_base(C::CB_OWN);
    const uint32_t par = ((g - 1) % C::NBUF) * C::QP * C::PB;
    const uint32_t land = cb_base(MkCbs<C>::L[p]) + par;
    const uint64_t cnt = safe_get_noc_addr(lx, ly, sync + (ARR + p) * WORD, 0);
    if constexpr (C::SCHED == 0) {
        uint32_t tg[2], src[2], n = 0;
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                tg[n] = d;
                src[n++] = own;
            }
        }
        const uint32_t dst[2] = {land, land};
        const uint64_t cn[2] = {cnt, cnt};
        stream(n, tg, src, dst, cn);
    } else {
        const uint32_t tg[3] = {0, 1, 2};
        const uint32_t src[3] = {
            own + ((p + 1) & 3) * C::QP * C::PB,
            own + ((p + 3) & 3) * C::QP * C::PB,
            own + ((p + 2) & 3) * C::QP * C::PB};
        const uint32_t dst[3] = {land, land, cb_base(MkCbs<C>::X[p]) + par};
        const uint64_t cn[3] = {cnt, cnt, safe_get_noc_addr(lx, ly, sync + (ARX + p) * WORD, 0)};
        stream(3, tg, src, dst, cn);
        qmk::mark(111);
        // round 2: the reduced segment to every peer (2 hops east + 1 west), packet by packet as it is reduced
        qmk::mark(112);
        const uint32_t tg2[2] = {2, 1};
        const uint32_t red = get_read_ptr(C::CB_RED);
        const uint32_t src2[2] = {red, red};
        const uint32_t res = cb_base(C::CB_RES) + p * C::QP * C::PB;
        const uint32_t dst2[2] = {res, res};
        const uint64_t c2 = safe_get_noc_addr(lx, ly, sync + (AR2 + p) * WORD, 0);
        const uint64_t cn2[2] = {c2, c2};
        stream(2, tg2, src2, dst2, cn2, true);
    }
    qmk::mark(113);
    *word(sync, SENT) = g;
    wait_ge(word(sync, RES_DONE), g);
    if constexpr (!C::DEFER) {
        send_credit(1);
        *word(sync, CRED) = g;
    }
    *gen = g;
    if constexpr (C::LAST) {
        for (uint32_t d = 0; d < 2; d++) {
            if (rng[d]) {
                while (mk_conn(d).get_num_free_write_slots() != mk_conn(d).num_buffers_per_channel) {
                }
                mk_conn(d).close();
            }
        }
        noc_async_full_barrier();
    }
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// C: SCHED, QP, PT, G (segments: 1 mcast, 4 rs), S (tiles per segment), QT (tiles per lane per segment), V, NBUF,
// PKT_T, GRP, CB_OWN, CB_L0..3, CB_RED, CB_RES, OWN_SEM, OWN_TARGET, CSEM, ADDR_SEM, NRECT, FIRST, RT.
// runtime args at RT: sync, p, h (lane index), NRECT x (x0, y0, x1, y1, cores) (the producers' rectangles, NoC0
// order), n_cons, n_cons x (x0, y0, x1, y1, n, dst) (n == 0: unicast to (x0, y0); n > 0: multicast to the rectangle;
// n bit 16: data only (no semaphore inc), bit 17: semaphore only (no data)). PB: CB page bytes (TB; fp32 mode 4096),
// RESB: result bytes per lane and segment (QP PB, or less when the last page is padding)
// SLICE_T > 0 (ArOut.slice_t): unicast consumer k (its index in the entries) gets only the result tiles
// [k SLICE_T, (k + 1) SLICE_T), still at dst + n V (bf16 only; every consumer still gets the semaphore)
template <class C>
FORCE_INLINE void far_recv_impl() {
    constexpr uint32_t NPKT = (C::QP + C::PKT_T - 1) / C::PKT_T;
    constexpr uint32_t NSIG = (NPKT + C::GRP - 1) / C::GRP;
    size_t a = C::RT;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t h = get_arg_val<uint32_t>(a++);
    const size_t rects = a;
    a += 5 * C::NRECT;
    auto mc = [&](size_t e, uint32_t addr) {
        uint32_t x0 = get_arg_val<uint32_t>(e), y0 = get_arg_val<uint32_t>(e + 1);
        uint32_t x1 = get_arg_val<uint32_t>(e + 2), y1 = get_arg_val<uint32_t>(e + 3);
        return qmk::mcast_addr(x0, y0, x1, y1, addr);
    };
    volatile tt_l1_ptr uint32_t* gen = word(sync, GEN_N);
    const uint32_t g = *gen + 1;
    if constexpr (C::FIRST) {
        // landing CBs: write pointers to slot parity (g - 1) % NBUF (CB pointers start at the base every launch)
        if (const uint32_t skew = (g - 1) % C::NBUF; skew) {
            for (uint32_t q = 0; q < NSRC; q++) {
                if (q != p) {
                    cb_reserve_back(MkCbs<C>::cb(q, p), skew * C::QP);
                    cb_push_back(MkCbs<C>::cb(q, p), skew * C::QP);
                }
            }
        }
    }
    if constexpr (C::PUB) {  // the first FarMatvec all-reduce, or core producers (their own ADDR_SEM: each of theirs)
        // publish CB_OWN's address to the producers (their ADDR_SEM, a program semaphore: set once per launch)
        *word(sync, SETVAL) = cb_base(C::CB_OWN);
        for (uint32_t r = 0; r < C::NRECT; r++) {
            noc_semaphore_set_multicast(
                sync + SETVAL * WORD,
                mc(rects + 5 * r, get_semaphore(C::ADDR_SEM)),
                get_arg_val<uint32_t>(rects + 5 * r + 4));
        }
    }
    if constexpr (C::SKIP) {
        volatile tt_l1_ptr uint32_t* xs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::XSKIP_SEM));
        while (*xs == 0) {
            invalidate_l1_cache();
        }
        const uint32_t skip = *xs == 2 ? 1 : 0;
        if constexpr (C::FIRST) {
            const uint32_t lc = *word(sync, XLC) + 1;
            *word(sync, XLC) = lc;
            *word(sync, XSK) = (lc << 1) | skip;
        }
        if (skip) {
            if constexpr (C::PUB) {
                noc_async_write_barrier();  // the ADDR_SEM multicast read its source word
            }
            qmk::mark(C::MARK);
            return;
        }
    }
    qmk::sem_wait_ge(C::OWN_SEM, C::OWN_TARGET);
    cb_reserve_back(C::CB_OWN, C::PT);
    cb_push_back(C::CB_OWN, C::PT);
    qmk::mark(114);
    for (uint32_t j = 0; j < NSIG; j++) {
        const uint32_t t0 = j * C::GRP * C::PKT_T;
        const uint32_t t1 = (j + 1) * C::GRP * C::PKT_T < C::QP ? (j + 1) * C::GRP * C::PKT_T : C::QP;
        for (uint32_t q = 0; q < NSRC; q++) {
            if (q != p) {
                const uint32_t w = MkCbs<C>::cnt(q, p);
                wait_ge(word(sync, w), *word(sync, w + CONSUMED) + j + 1);
                cb_reserve_back(MkCbs<C>::cb(q, p), t1 - t0);
                cb_push_back(MkCbs<C>::cb(q, p), t1 - t0);
            }
        }
    }
    for (uint32_t q = 0; q < NSRC; q++) {
        if (q != p) {
            *word(sync, MkCbs<C>::cnt(q, p) + CONSUMED) += NSIG;
        }
    }
    qmk::mark(115);  // round-1 arrivals in
    cb_wait_front(C::CB_RED, C::QP);
    qmk::mark(116);  // reduced
    const uint32_t red = get_read_ptr(C::CB_RED);
    const uint32_t res = cb_base(C::CB_RES);
    const uint32_t n_cons = get_arg_val<uint32_t>(a++);
    const uint32_t sem_addr = get_semaphore(C::CSEM);
    const size_t c0 = a;
    // segment s of the result (at src) -> every data consumer. Segments go out as they become available: the own
    // reduced segment first, then each peer's as its round-2 packets land
    auto deliver = [&](uint32_t s, uint32_t src) {
        uint32_t k_lo = 0;
        if constexpr (C::SLICE_T > 0 && C::SLICE_IDX) {
            // ArOut.slice_t consumers are entries 0 .. NSL - 1 in tile order: only the ones whose tiles intersect this
            // lane's segment tiles [t0, t0 + QT) (B 16 in the layer: 32 glue cores x 4 segments of a full entry scan
            // took ~5.3 us per segment)
            constexpr uint32_t NSL = C::G * C::S / C::SLICE_T;
            const uint32_t t0 = s * C::S + h * C::QT;
            const uint32_t k1 = (t0 + C::QT + C::SLICE_T - 1) / C::SLICE_T;
            for (uint32_t k = t0 / C::SLICE_T; k < k1 && k < NSL; k++) {
                const size_t e = c0 + 6 * k;
                const uint32_t dst = get_arg_val<uint32_t>(e + 5);
                const uint32_t k0t = k * C::SLICE_T;
                const uint32_t lo = t0 > k0t ? t0 : k0t;
                const uint32_t hi = t0 + C::QT < k0t + C::SLICE_T ? t0 + C::QT : k0t + C::SLICE_T;
                noc_async_write(
                    src + (lo - t0) * C::V,
                    get_noc_addr(get_arg_val<uint32_t>(e), get_arg_val<uint32_t>(e + 1), dst + lo * C::V),
                    (hi - lo) * C::V);
            }
            k_lo = NSL;  // the remaining entries (ArOut.rects multicasts) take the general path
        }
        size_t e = c0 + 6 * k_lo;
        for (uint32_t k = k_lo; k < n_cons; k++, e += 6) {
            const uint32_t nw = get_arg_val<uint32_t>(e + 4);
            const uint32_t n = nw & 0xFFFFu;
            const uint32_t dst = get_arg_val<uint32_t>(e + 5);
            if (nw & (1u << 17)) {  // a semaphore-only consumer
                continue;
            }
            const uint32_t d = dst + (s * C::S + h * C::QT) * C::V;
            if constexpr (C::SLICE_T > 0) {
                if (n == 0) {  // this lane's segment tiles [t0, t0 + QT) within consumer k's [k T, k T + T)
                    const uint32_t t0 = s * C::S + h * C::QT, k0 = k * C::SLICE_T, k1 = k0 + C::SLICE_T;
                    const uint32_t lo = t0 > k0 ? t0 : k0;
                    const uint32_t hi = t0 + C::QT < k1 ? t0 + C::QT : k1;
                    if (lo < hi) {
                        noc_async_write(
                            src + (lo - t0) * C::V,
                            get_noc_addr(get_arg_val<uint32_t>(e), get_arg_val<uint32_t>(e + 1), dst + lo * C::V),
                            (hi - lo) * C::V);
                    }
                    continue;
                }
            }
            if (n == 0) {
                noc_async_write(src, get_noc_addr(get_arg_val<uint32_t>(e), get_arg_val<uint32_t>(e + 1), d), C::RESB);
            } else {
                noc_async_write_multicast(src, mc(e, d), C::RESB, n);
            }
        }
    };
    if constexpr (C::SCHED == 0) {
        deliver(0, red);
    } else {
        deliver(p, red);
        qmk::mark(120);  // own segment issued
        uint32_t mk = 121;
        for (uint32_t q = 0; q < NSRC; q++) {
            if (q != p) {
                wait_ge(word(sync, AR2 + q), *word(sync, AR2 + q + CONSUMED) + NSIG);
                qmk::mark(mk++);  // 121..123: peer segment k's round-2 packets in
                *word(sync, AR2 + q + CONSUMED) += NSIG;
                deliver(q, res + q * C::QP * C::PB);
            }
        }
    }
    qmk::mark(117);  // round-2 arrivals in, every segment issued
    noc_async_write_barrier();
    qmk::mark(118);  // result delivered
    a = c0;
    for (uint32_t k = 0; k < n_cons; k++, a += 6) {
        const uint32_t nw = get_arg_val<uint32_t>(a + 4);
        const uint32_t n = nw & 0xFFFFu;
        if (nw & (1u << 16)) {  // a data-only consumer
            continue;
        }
        if (n == 0) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), sem_addr), 1);
        } else {
            noc_semaphore_inc_multicast(mc(a, sem_addr), 1, n);
        }
    }
    noc_async_atomic_barrier();
    qmk::mark(119);                // consumers signalled
    wait_ge(word(sync, SENT), g);  // round 2 read CB_RED; CB_OWN left this core
    cb_pop_front(C::CB_RED, C::QP);
    if constexpr (C::PUB) {
        noc_async_write_barrier();  // the ADDR_SEM multicast read its source word
    }
    *word(sync, RES_DONE) = g;
    *gen = g;
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_TRISC)
#if defined(TRISC_MATH)
namespace sfpu {
// the fp32 mode (C::F32): slot 0 <- (s0 + s1) + (s2 + s3), fp32 adds, no rounding (packed to an fp32 CB)
template <int ITERATIONS>
inline void sum4_f32(const uint32_t, const uint32_t, const uint32_t) {
    constexpr uint32_t T = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat s01 = sfpi::dst_reg[0];
        s01 = s01 + sfpi::dst_reg[T];
        sfpi::vFloat s23 = sfpi::dst_reg[2 * T];
        s23 = s23 + sfpi::dst_reg[3 * T];
        sfpi::dst_reg[0] = s01 + s23;
        sfpi::dst_reg++;
    }
}
// the integer mode (C::F32 == 2, far_stage dtype "i32"): slot 0 <- s0 + s1 + s2 + s3 as uint32 (mod 2^32; exact, so
// every chip gets the same bits whatever the order). The words are bias-encoded normal fp32 patterns (far_stage
// I32_BIAS), so the unpack-to-DST / pack paths move them untouched; only the SFPU registers hold the raw sums.
template <int ITERATIONS>
inline void sum4_i32(const uint32_t, const uint32_t, const uint32_t) {
    constexpr uint32_t T = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt a = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[0]));
        a = a + sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[T]));
        a = a + sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[2 * T]));
        a = a + sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[3 * T]));
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(a);
        sfpi::dst_reg++;
    }
}
// slot 0 <- bf16_rne((s0 + s1) + (s2 + s3)) as fabric_ar.hpp's sum4_rne, with the RNE constants (1, 0x7fff, the
// mask) loaded once into local registers rather than per row. (Not the programmable constant registers: other stages'
// SFPU inits in the same fused program own those.)
template <int ITERATIONS>
inline void sum4_rne_p(const uint32_t, const uint32_t, const uint32_t) {
    constexpr uint32_t T = 32;
    const sfpi::vUInt one = 1, half = 0x7fff, hi = 0xFFFF0000U;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat s01 = sfpi::dst_reg[0];
        s01 = s01 + sfpi::dst_reg[T];
        sfpi::vFloat s23 = sfpi::dst_reg[2 * T];
        s23 = s23 + sfpi::dst_reg[3 * T];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(s01 + s23);
        sfpi::vUInt lsb = (bits >> 16) & one;
        bits = bits + half + lsb;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits & hi);
        sfpi::dst_reg++;
    }
}
}  // namespace sfpu
#endif
// C: SCHED, QP, PT, NBUF, CB_OWN, CB_L0..3, CB_RED, FIRST, F32, RT. runtime args at RT: sync, p
inline uint32_t g_xsk_expect;  // (C::SKIP, per TRISC thread) this launch's XSK tag
template <class C>
FORCE_INLINE void far_reduce_impl() {
    const uint32_t sync = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t p = get_arg_val<uint32_t>(C::RT + 1);
    volatile tt_l1_ptr uint32_t* gen = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + GEN_T * WORD);
    const uint32_t g0 = *gen;
    if constexpr (C::FIRST) {
        if (const uint32_t skew = g0 % C::NBUF; skew) {
            for (uint32_t q = 0; q < NSRC; q++) {
                if (q != p) {
                    cb_wait_front(MkCbs<C>::cb(q, p), skew * C::QP);
                    cb_pop_front(MkCbs<C>::cb(q, p), skew * C::QP);
                }
            }
        }
    }
    if constexpr (C::SKIP) {
        if constexpr (C::FIRST) {
            uint32_t wi = XT0;
            UNPACK((wi = XT0));
            MATH((wi = XT0 + 1));
            PACK((wi = XT0 + 2));
            volatile tt_l1_ptr uint32_t* xt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + wi * WORD);
            g_xsk_expect = *xt + 1;
            *xt = g_xsk_expect;
        }
        volatile tt_l1_ptr uint32_t* xsk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + XSK * WORD);
        while ((*xsk >> 1) != g_xsk_expect) {
            asm volatile("fence" ::: "memory");
        }
        if (*xsk & 1) {
            qmk::mark(C::MARK);
            return;
        }
    }
    const uint32_t own0 = C::SCHED == 0 ? 0 : p * C::QP;
    reconfig_data_format_srca(C::CB_OWN);
    pack_reconfig_data_format(C::CB_RED);
    cb_wait_front(C::CB_OWN, C::PT);
    copy_init(C::CB_OWN);  // once: every source CB has CB_OWN's format and tile shape
    add_binary_tile_init();
    for (uint32_t t = 0; t < C::QP; t++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t pr = k == 0 ? p / 2 : 1 - p / 2;  // the pair holding this chip's own slot first
            for (uint32_t q = 2 * pr; q < 2 * pr + 2; q++) {
                if (q == p) {
                    copy_tile(C::CB_OWN, own0 + t, q);
                } else {
                    cb_wait_front(MkCbs<C>::cb(q, p), t + 1);
                    copy_tile(MkCbs<C>::cb(q, p), t, q);
                }
            }
        }
        if constexpr (C::F32 == 2) {
            MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::sum4_i32<8>, 0, 1, 0, VectorMode::RC)));
        } else if constexpr (C::F32) {
            MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::sum4_f32<8>, 0, 1, 0, VectorMode::RC)));
        } else {
            MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::sum4_rne_p<8>, 0, 1, 0, VectorMode::RC)));
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(C::CB_RED, 1);
        pack_tile(0, C::CB_RED);
        cb_push_back(C::CB_RED, 1);
        tile_regs_release();
    }
    for (uint32_t q = 0; q < NSRC; q++) {
        if (q != p) {
            cb_pop_front(MkCbs<C>::cb(q, p), C::QP);
        }
    }
    cb_pop_front(C::CB_OWN, C::PT);
    PACK((*gen = g0 + 1));
    qmk::mark(C::MARK);
}
#endif

}  // namespace qmk::far

// the builder calls stage functions unqualified
#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void far_send() {
    qmk::far::far_send_impl<C>();
}
#endif
#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void far_recv() {
    qmk::far::far_recv_impl<C>();
}
#endif
#if defined(COMPILE_FOR_TRISC)
template <class C>
FORCE_INLINE void far_reduce() {
    qmk::far::far_reduce_impl<C>();
}
#endif
