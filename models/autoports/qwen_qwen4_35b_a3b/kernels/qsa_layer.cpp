// SPDX-License-Identifier: Apache-2.0
// Fused QSA decode layer, attention half (one program per chip, 110 cores):
//   HC mix (64 HC cores + 8 leaders + hub 109) -> x gathered at the hub, one multicast -> projection (cores 0..81,
//   2 N tiles each of q+gate | k | v | iq | ik, fp32 out) -> attention cores 66..108 (43 cores; G = 43 / B per user)
//   pull their user's rows (heads in rows), q/iq/k norm + RoPE, cache writes by the tail-page owner, indexer scan of
//   the owned pages, distributed exact top-512 (radix select with the group leader), flash-decode over the selected
//   tokens, group max exchange, partials folded at the leader, * sigmoid(gate), rows to the hub -> one multicast to
//   the HC cores -> out-proj (HC core j: column tile j) -> 2-chip all-reduce -> HC combine -> hyper state out.
// CB placement is per role; remote CB addresses = base (cb_ts) + host-computed offsets (LayoutAlloc).
#include "hc_mix.hpp"
#include "qsa.hpp"
#ifndef QSA_TAILLATE
#define QSA_TAILLATE 1  // tail core: scan before its cache rmw (DM); compressed key before the scores (TRISC)
#endif
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

using namespace q4;
using namespace q4::qsa;

struct Role {
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool leader = NCT("is_leader") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
    static constexpr bool proj = NCT("is_proj") == 1;
    static constexpr bool att = NCT("is_att") == 1;
    static constexpr bool red = NCT("is_red") == 1;  // HC-mix down reducer (attention cores 99..107, idle in the mix)
};
constexpr uint32_t RED0 = 99;

// shared
constexpr uint32_t cb_ts = NCT("cb_ts"), cb_xf = NCT("cb_xf"), cb_of = NCT("cb_of");
// HC mix
constexpr uint32_t cb_x = NCT("cb_x"), cb_hcst = NCT("cb_hcst"), cb_nw = NCT("cb_nw"), cb_wd = NCT("cb_wd"),
                   cb_wu = NCT("cb_wu"), cb_sq = NCT("cb_sq"), cb_ss = NCT("cb_ss"), cb_ssr = NCT("cb_ssr"),
                   cb_ssl = NCT("cb_ssl"), cb_r = NCT("cb_r"), cb_xn = NCT("cb_xn"), cb_dp = NCT("cb_dp"),
                   cb_h = NCT("cb_h"), cb_inj = NCT("cb_inj"), cb_g = NCT("cb_g"), cb_bin = NCT("cb_bin"),
                   cb_hs = NCT("cb_hs"), cb_tmp = NCT("cb_tmp");
// down reducers (docs/HC_MIX.md): 64 fp32 partials in, h tile (or the 4 inject tiles) out; rcs = HC const tiles
// (reducer 8 only); the reducers' 1-tile fp32 scratch is the attention scratch cb_w1 (free during the mix)
constexpr uint32_t cb_rdp = NCT("cb_rdp"), cb_rh = NCT("cb_rh"), cb_rcs = NCT("cb_rcs");
// out-proj, all-reduce, combine
constexpr uint32_t cb_wo = NCT("cb_wo"), cb_yp = NCT("cb_yp"), cb_rr = NCT("cb_rr"), cb_ys = NCT("cb_ys"),
                   cb_xe = NCT("cb_xe"), cb_hn = NCT("cb_hn"), cb_gg = NCT("cb_gg");
// projection
constexpr uint32_t cb_wp = NCT("cb_wp"), cb_po = NCT("cb_po");
// attention
// gq FIFO holds (in push order) q raw 8 | iq raw 4 | k raw 8 (tail owner) | gate 8 (leader), fp32
// w1: fp32 scratch (score relu tile, S, fold temp); w2: fp32 scratch (norm r, 1/L); dm: DM-only scratch
constexpr uint32_t cb_qc = NCT("cb_qc"), cb_anw = NCT("cb_anw"), cb_cs = NCT("cb_cs"), cb_ctl = NCT("cb_ctl"),
                   cb_dm = NCT("cb_dm"), cb_gq = NCT("cb_gq"), cb_raw4 = NCT("cb_raw4"), cb_kn = NCT("cb_kn"),
                   cb_ct = NCT("cb_ct"), cb_cn = NCT("cb_cn"), cb_asq = NCT("cb_asq"), cb_w2 = NCT("cb_w2"),
                   cb_atmp = NCT("cb_atmp"), cb_q = NCT("cb_q"), cb_iq = NCT("cb_iq"), cb_c = NCT("cb_c"),
                   cb_w1 = NCT("cb_w1"), cb_sc = NCT("cb_sc"), cb_k = NCT("cb_k"), cb_b = NCT("cb_b"),
                   cb_v = NCT("cb_v"), cb_p = NCT("cb_p"), cb_al = NCT("cb_al"), cb_m = NCT("cb_m"), cb_l = NCT("cb_l"),
                   cb_o = NCT("cb_o"), cb_mloc = NCT("cb_mloc"), cb_M = NCT("cb_M"), cb_ob = NCT("cb_ob"),
                   cb_xo = NCT("cb_xo"), cb_out = NCT("cb_out");
#define DMA(n) (get_write_ptr(cb_dm) + NCT("doff_" n))
#define DMOFF(n) (NCT("off_dm") + NCT("doff_" n))
// leader-only mailboxes live behind the fold tiles in cb_xo
#define XOA(n) (get_write_ptr(cb_xo) + NCT("xoff_" n))
#define XOOFF(n) (NCT("off_xo") + NCT("xoff_" n))

constexpr uint32_t SEM_SS = NCT("sem_ss"), SEM_DP = NCT("sem_dp"), SEM_R = NCT("sem_r"), SEM_H = NCT("sem_h"),
                   SEM_XF = NCT("sem_xf"), SEM_OF = NCT("sem_of"), SEM_G = NCT("sem_g"), SEM_XG = NCT("sem_xg"),
                   SEM_WR = NCT("sem_wr"), SEM_GO = NCT("sem_go"), SEM_PJ = NCT("sem_pj"), SEM_OF2 = NCT("sem_of2"),
                   SEM_PR = NCT("sem_pr"), SEM_LD = NCT("sem_ld"), SEM_CR = NCT("sem_cr");

constexpr uint32_t NPROJ = 56;  // projection cores 0..55: N tiles n = core + 56 i (3 on cores 0..51, 2 on 52..55)
constexpr uint32_t ATT0 = 66;   // first attention core
constexpr uint32_t NATT = 43;   // attention cores 66..108
// QSA_AOFF: the users' groups start at attention core QSA_AOFF (the spare cores first; qsa_layer.att_off: keeps the
// leaders, and with them the fold buffer, off the HC-mix reducer cores 99..107)
#ifndef QSA_AOFF
#define QSA_AOFF 0
#endif
constexpr uint32_t ATTG0 = ATT0 + QSA_AOFF;  // first core of user 0's group
FORCE_INLINE constexpr uint32_t proj_nt(uint32_t i) { return i < 164 - 2 * NPROJ ? 3 : 2; }

// common args (DM)
enum : uint32_t {
    A_HIN = 0,
    A_CST,
    A_HNW,
    A_HWD,
    A_WP,
    A_WO,
    A_HOUT,
    A_DBGX,
    A_DBGO,
    A_TS,
    A_B,
    A_RB,
    A_GSEM,
    A_POS,
    A_PT,
    A_KC,
    A_VC,
    A_CC,
    A_RAW,
    A_ROPE,
    A_QC,
    A_NW,
    A_G,
    A_PTW,
    A_DBGS,
    A_DBGT,
    A_DBGSW,
    A_HCR = 27,    // HC rect noc x0 y0 x1 y1, n (cores 0..65)
    A_XFR = 32,    // XF rect (cores 0..65)
    A_HUB = 37,    // hub noc x y
    A_ATR = 39,    // attention rect (cores 66..109, includes the hub)
    A_ALLR = 44,   // whole grid rect
    A_CT = 49,     // 109 x (x | y << 16): noc coordinates of cores 0..108
    A_DBGA = 158,  // debug: L1 dump of attention-core CBs (0 = off)
    A_ADV = 159,   // 1: hub advances pos[u] (u < B) after all attention cores have read it (last QSA layer)
    A_ACT = 160,   // active-slot mask ([1, 32] int32 ROW_MAJOR, one 128 B page; 0 = no mask, all slots active)
    A_RES = 161,   // resident HC blob (gdn_layer.res_args): own tag, successor tag (0: none), successor blob address
    A_DBGM = 164,  // debug: selected-block mask per (user, block) (int32, row stride A_DBGSW; 0 = off; QSA_STREAM)
    A_END = 165,
};
#define CA(i) get_common_arg_val<uint32_t>(i)
#if defined(DM)
FORCE_INLINE uint32_t core_x(uint32_t i) { return CA(A_CT + i) & 0xFFFF; }
FORCE_INLINE uint32_t core_y(uint32_t i) { return CA(A_CT + i) >> 16; }
#endif

#if defined(DM)
// every NOC transaction of this RISC done (both NOCs in dynamic mode) before the program ends (moe_layer.cpp)
FORCE_INLINE void q4_exit_barrier() {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        noc_async_full_barrier(0);
        noc_async_full_barrier(1);
    } else {
        noc_async_full_barrier();
    }
}
FORCE_INLINE uint32_t base() { return get_write_ptr(cb_ts); }
FORCE_INLINE uint32_t raddr(uint32_t off) { return base() + off; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* p32(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE volatile tt_l1_ptr uint16_t* p16(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a); }

FORCE_INLINE void read_blob(uint32_t base_addr, uint32_t cb, uint32_t slot0, uint32_t p0, uint32_t n) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = base_addr, .page_size = tsz, .data_format = get_dataformat(cb)};
    noc_async_read(g.get_noc_addr(p0), get_write_ptr(cb) + slot0 * tsz, n * tsz);
}

FORCE_INLINE void send_to(uint32_t src, uint32_t nbytes, uint32_t x, uint32_t y, uint32_t dst, uint32_t sem) {
    noc_async_write(src, get_noc_addr(x, y, dst), nbytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
}

// fp32 tiles: write only rows 0..B-1 (rounded up to 8) of each tile: faces 0,1 (rows 0..15), faces 2,3 if B > 16.
// Rows >= B of the destination keep stale values; every consumer is row-local, so they only reach unused rows.
FORCE_INLINE void write_rows_f32(
    uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t ntiles, uint32_t B, uint8_t noc = noc_index) {
    const uint32_t r8 = (B + 7) & ~7u;
    const uint32_t ra = r8 < 16 ? r8 : 16, rb = r8 > 16 ? r8 - 16 : 0;
    for (uint32_t t = 0; t < ntiles; t++) {
        const uint32_t o = t * 4096;
        noc_async_write(src + o, get_noc_addr(x, y, dst + o, noc), ra * 64, noc);
        noc_async_write(src + o + 1024, get_noc_addr(x, y, dst + o + 1024, noc), ra * 64, noc);
        if (rb) {
            noc_async_write(src + o + 2048, get_noc_addr(x, y, dst + o + 2048, noc), rb * 64, noc);
            noc_async_write(src + o + 3072, get_noc_addr(x, y, dst + o + 3072, noc), rb * 64, noc);
        }
    }
}
FORCE_INLINE void send_rows(
    uint32_t src, uint32_t ntiles, uint32_t x, uint32_t y, uint32_t dst, uint32_t sem, uint32_t B) {
    write_rows_f32(src, x, y, dst, ntiles, B);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
}

// ---- packed 2-chip all-reduce at B <= 16 (copy of allreduce.hpp ar::*_packed with the core table A_CT):
// only rows 0..r8-1 of each bf16 partial are live, g = 2048 / piece tiles share one 2 KB fabric packet, sent to the
// group's first HC core (carrier), which forwards the other pieces to its neighbours' rb slots.
FORCE_INLINE uint32_t pk_rows(uint32_t B) { return (B + 7) & ~7u; }
FORCE_INLINE uint32_t pk_group(uint32_t B) { return B > 16 ? 1 : 32 / pk_rows(B); }
FORCE_INLINE uint32_t pk_piece(uint32_t B) { return B > 16 ? 2048 : 64 * pk_rows(B); }
FORCE_INLINE void hc_push_packed(
    uint32_t src, uint32_t B, uint32_t j, uint32_t ar_x, uint32_t ar_y, uint32_t gg, uint32_t sem_g) {
    const uint32_t piece = pk_piece(B);
    const uint64_t dst = get_noc_addr(ar_x, ar_y, gg + j * piece);
    if (B > 16) {
        noc_async_write(src, dst, 2048);
    } else {
        noc_async_write(src, dst, piece / 2);
        noc_async_write(src + 512, dst + piece / 2, piece / 2);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(ar_x, ar_y, sem_g), 1);
}
FORCE_INLINE void fabric_send_packed(
    uint32_t B, uint32_t link, uint32_t gg, uint32_t rb, uint32_t gsem, size_t arg_idx) {
    arg_idx += 2;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    conn.open();
    auto rid = PacketHeaderPool::allocate_header_n(1);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
    fabric_set_unicast_route<false>(hdr, 1);
    const uint32_t g = pk_group(B), n = 64 / g;
    for (uint32_t p = link * n / 2; p < (link + 1) * n / 2; p++) {
        const uint32_t c = p * g;
        const uint32_t x = core_x(c), y = core_y(c);
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(x, y, rb), get_noc_addr(x, y, gsem), 1, false},
            2048);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(gg + p * 2048, 2048);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
    conn.close();
    noc_async_full_barrier();
}
FORCE_INLINE void hc_recv_packed(uint32_t dst, uint32_t B, uint32_t j, uint32_t rb, uint32_t gsem) {
    volatile tt_l1_ptr uint32_t* gs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
    noc_semaphore_wait_min(gs, 1);
    noc_semaphore_inc(get_noc_addr(gsem), 0xFFFFFFFFu);
    noc_async_atomic_barrier();
    if (B > 16) {
        noc_async_read(get_noc_addr(rb), dst, 2048);
        noc_async_read_barrier();
        return;
    }
    const uint32_t g = pk_group(B), piece = pk_piece(B);
    if (j % g == 0) {
        for (uint32_t k = 1; k < g; k++) {
            noc_async_write(rb + k * piece, get_noc_addr(core_x(j + k), core_y(j + k), rb), piece);
        }
        noc_async_write_barrier();
        for (uint32_t k = 1; k < g; k++) {
            noc_semaphore_inc(get_noc_addr(core_x(j + k), core_y(j + k), gsem), 1);
        }
        noc_async_atomic_barrier();
    }
    for (uint32_t o = 0; o < 2048; o += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + o, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(rb), dst, piece / 2);
    noc_async_read(get_noc_addr(rb + piece / 2), dst + 512, piece / 2);
    noc_async_read_barrier();
}

FORCE_INLINE void fabric_send_tiles(uint32_t t0, uint32_t t1, size_t arg_idx) {
    arg_idx += 2;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    conn.open();
    auto rid = PacketHeaderPool::allocate_header_n(1);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
    fabric_set_unicast_route<false>(hdr, 1);
    const uint32_t tsz = get_tile_size(cb_gg);
    const uint32_t src0 = get_read_ptr(cb_gg);
    const uint32_t rb = CA(A_RB), gsem = CA(A_GSEM);
    for (uint32_t j = t0; j < t1; j++) {
        const uint32_t x = core_x(j), y = core_y(j);
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(x, y, rb), get_noc_addr(x, y, gsem), 1, false},
            tsz);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src0 + j * tsz, tsz);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
    conn.close();
    noc_async_full_barrier();
}

// ------------------------------------------------------------------------------------------- attention context
struct Att {
    uint32_t a, u, j, G, B, valid, pos, nb, npg, tp, tail, sparse, comp, leader, nown, npairs, nt, lead_a, idle;
};

// active mask page -> l1 `ml` (all ones without a mask)
FORCE_INLINE void read_mask(uint32_t ml) {
    if (CA(A_ACT)) {
        const InterleavedAddrGen<true> ga{.bank_base_address = CA(A_ACT), .page_size = 128};
        noc_async_read(ga.get_noc_addr(0), ml, 128);
    } else {
        for (uint32_t u = 0; u < 32; u++) {
            p32(ml)[u] = 1;
        }
    }
}
// pos page (int32 [32]) at l1 `pl`, mask page at `pl + 256`. An inactive slot (u < B, mask 0) is handled as an absent
// user (no cache writes, no attention); c.idle marks it, so that its leader core still reports to the hub.
FORCE_INLINE Att att_ctx(uint32_t idx, uint32_t pl) {
    Att c;
    c.a = idx - ATTG0;  // cores before ATTG0 wrap to a huge index: u >= B, not valid
    c.G = CA(A_G);
    c.B = CA(A_B);
    c.u = c.a / c.G;
    c.j = c.a % c.G;
    invalidate_l1_cache();
    c.idle = c.u < c.B && p32(pl + 256)[c.u] == 0;
    c.valid = c.u < c.B && !c.idle;
    c.lead_a = c.u * c.G + c.G - 1;
    c.leader = c.valid && c.j == c.G - 1;
    c.nt = (c.G + 3) / 4;
    if (!c.valid) {
        c.pos = c.nb = c.npg = c.tp = c.tail = c.sparse = c.comp = c.nown = c.npairs = 0;
        return c;
    }
    invalidate_l1_cache();
    c.pos = p32(pl)[c.u];
    c.nb = (c.pos + 1) / 4;
    c.npg = c.pos / 64 + 1;
    c.tp = c.pos / 64;
    c.tail = (c.tp % c.G) == c.j;
    c.sparse = c.nb > TOPK;
    c.comp = c.tail && (c.pos & 3) == 3;
    c.nown = c.npg > c.j ? (c.npg - c.j + c.G - 1) / c.G : 0;
    c.npairs = c.sparse ? (c.nown + 1) / 2 : 0;
    return c;
}

#ifndef QSA_GRP_MCAST
#define QSA_GRP_MCAST 1
#endif
#ifndef QSA_TAILLATE
#define QSA_TAILLATE 1
#endif
#ifndef QSA_LDMSEL
#define QSA_LDMSEL 0
#endif
#ifndef QSA_GSEL_HIST
#define QSA_GSEL_HIST 0
#endif
#ifndef QSA_LDM
#define QSA_LDM 1
#endif
#ifndef QSA_TIECAP
#define QSA_TIECAP 1
#endif
#ifndef QSA_LSEL
#define QSA_LSEL 1
#endif
#ifndef QSA_GSEL
#define QSA_GSEL 1
#endif
#ifndef QSA_SGSEL
#define QSA_SGSEL 1
#endif
FORCE_INLINE uint32_t att_x(uint32_t a) { return core_x(ATTG0 + a); }
FORCE_INLINE uint32_t att_y(uint32_t a) { return core_y(ATTG0 + a); }

// k-th largest (1-based) of a[0..n-1] (reorders a): iterative quickselect, Hoare partition, median-of-3 pivot
FORCE_INLINE uint32_t qsa_kth_largest(uint32_t* a, uint32_t n, uint32_t k) {
    int32_t lo = 0, hi = (int32_t)n - 1;
    const int32_t t = (int32_t)k - 1;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        uint32_t x = a[lo], y = a[mid], z = a[hi];
        const uint32_t pv = x > y ? (y > z ? y : (x > z ? z : x)) : (x > z ? x : (y > z ? z : y));
        int32_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] > pv) {
                i++;
            }
            while (a[j] < pv) {
                j--;
            }
            if (i <= j) {
                const uint32_t tmp = a[i];
                a[i] = a[j];
                a[j] = tmp;
                i++;
                j--;
            }
        }
        if (t <= j) {
            hi = j;
        } else if (t >= i) {
            lo = i;
        } else {
            return a[t];
        }
    }
    return a[t];
}

// k-th largest (1-based, 1 <= k <= n) of a[0..n-1] for arrays in local data memory (reorders a): MSD radix passes of
// 128 bins over the min-normalised key range (h: 128 words), compacting the deciding bin in place, quickselect for
// the last <= 64 keys. gt / eq: keys of a greater than / equal to the result.
FORCE_INLINE uint32_t qsa_select_ldm(uint32_t* a, uint32_t n, uint32_t k, uint32_t* h, uint32_t& gt, uint32_t& eq) {
    uint32_t lo = 0xFFFFFFFFu, hi = 0;
    for (uint32_t i = 0; i < n; i++) {
        lo = a[i] < lo ? a[i] : lo;
        hi = a[i] > hi ? a[i] : hi;
    }
    gt = 0;
    eq = 0;
    while (n > 64 && hi > lo) {
        uint32_t sh = 0;
        while (((hi - lo) >> sh) >= 128) {
            sh++;
        }
        for (uint32_t b = 0; b < 128; b++) {
            h[b] = 0;
        }
        for (uint32_t i = 0; i < n; i++) {
            h[(a[i] - lo) >> sh]++;
        }
        uint32_t cum = 0, b = 127;
        while (cum + h[b] < k) {  // the bins sum to n >= k
            cum += h[b];
            b--;
        }
        k -= cum;
        gt += cum;
        uint32_t m = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (((a[i] - lo) >> sh) == b) {
                a[m++] = a[i];
            }
        }
        n = m;
        const uint32_t nlo = lo + (b << sh), top = nlo + ((1u << sh) - 1);
        hi = top < hi ? top : hi;
        lo = nlo;
    }
    const uint32_t T = hi == lo ? lo : qsa_kth_largest(a, n, k);
    for (uint32_t i = 0; i < n; i++) {
        gt += a[i] > T ? 1 : 0;
        eq += a[i] == T ? 1 : 0;
    }
    return T;
}

// QSA_FRSEL: k-th largest (1-based, 1 <= k <= n) of a[0..n-1] in local data memory, exact, same result and gt / eq
// as qsa_select_ldm (reorders a). Sample bracket (Floyd-Rivest style): 128 strided samples (h: 128 words), the two
// sample order statistics bracketing the expected rank of k (+- 3 sigma + 3), one counting pass; if the k-th key is
// in the bracket, the bracket's keys are compacted in place and quickselected, else qsa_select_ldm on the intact a.
// miss: set when the bracket missed (profiling).
FORCE_INLINE uint32_t
qsa_select_fr(uint32_t* a, uint32_t n, uint32_t k, uint32_t* h, uint32_t& gt, uint32_t& eq, bool& miss) {
    constexpr uint32_t S = 128;
    miss = false;
    if (n <= 2 * S) {
        return qsa_select_ldm(a, n, k, h, gt, eq);
    }
    for (uint32_t i = 0; i < S; i++) {
        h[i] = a[(i * n) / S + (n / S) / 2];
    }
    // expected sample rank of the k-th key: r = k S / n; sigma^2 = S p (1 - p), p = k / n
    const uint32_t r = (k * S + n / 2) / n;
    const uint32_t v = (S * k / n) * (n - k) / n;  // ~ sigma^2 (integer)
    uint32_t sd = 0;
    while ((sd + 1) * (sd + 1) <= v) {
        sd++;
    }
    const uint32_t d = 3 * sd + 3;
    const uint32_t rh = r > d ? r - d : 1;      // rank of the larger pivot (1-based)
    const uint32_t rl = r + d < S ? r + d : S;  // rank of the smaller pivot
    const uint32_t PH = rh <= 1 ? 0xFFFFFFFFu : qsa_kth_largest(h, S, rh);
    const uint32_t PL = rl >= S ? 0u : qsa_kth_largest(h, S, rl);
    uint32_t cg = 0, cm = 0;
    {
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const uint32_t v0 = a[i], v1 = a[i + 1], v2 = a[i + 2], v3 = a[i + 3];
            cg += (v0 > PH) + (v1 > PH) + (v2 > PH) + (v3 > PH);
            cm += (v0 >= PL && v0 <= PH) + (v1 >= PL && v1 <= PH) + (v2 >= PL && v2 <= PH) + (v3 >= PL && v3 <= PH);
        }
        for (; i < n; i++) {
            cg += a[i] > PH;
            cm += a[i] >= PL && a[i] <= PH;
        }
    }
    if (!(cg < k && k <= cg + cm)) {
        miss = true;
        return qsa_select_ldm(a, n, k, h, gt, eq);
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t x = a[i];
        if (x >= PL && x <= PH) {
            a[m++] = x;
        }
    }
    const uint32_t kk = k - cg;
    const uint32_t T = qsa_kth_largest(a, m, kk);
    gt = cg;
    eq = 0;
    for (uint32_t i = 0; i < m; i++) {
        gt += a[i] > T ? 1 : 0;
        eq += a[i] == T ? 1 : 0;
    }
    return T;
}

// leader -> all cores of its group (attention indices a0 .. a0 + n - 1, the leader last): `bytes` from local `src`
// to `dst` on each, then +1 on semaphore `sem`. Whole grid rows of the group (not the leader's row) by one multicast
// rect, the rest by unicast (QSA_GRP_MCAST=0: all unicast). B=1: 33 cores by multicast + 10 unicast instead of 43.
FORCE_INLINE void grp_send(uint32_t src, uint32_t bytes, uint32_t dst, uint32_t sem, uint32_t a0, uint32_t n) {
    const uint32_t i0 = ATTG0 + a0, i1 = i0 + n;
    uint32_t r0 = (i0 + 10) / 11 * 11, r1 = (i1 - 1) / 11 * 11;  // rect rows [r0, r1) exclude the leader's row
    const bool mc = QSA_GRP_MCAST && r1 >= r0 + 22;
    if (!mc) {
        r0 = r1 = i1;
    }
    if (mc) {
        noc_async_write_multicast(
            src, mc_addr(core_x(r0), core_y(r0), core_x(r1 - 1), core_y(r1 - 1), dst), bytes, r1 - r0);
    }
    for (uint32_t i = i0; i < i1; i++) {
        if (i < r0 || i >= r1) {
            noc_async_write(src, get_noc_addr(core_x(i), core_y(i), dst), bytes);
        }
    }
    noc_async_write_barrier();
    if (mc) {
        noc_semaphore_inc_multicast(mc_addr(core_x(r0), core_y(r0), core_x(r1 - 1), core_y(r1 - 1), sem), 1, r1 - r0);
    }
    for (uint32_t i = i0; i < i1; i++) {
        if (i < r0 || i >= r1) {
            noc_semaphore_inc(get_noc_addr(core_x(i), core_y(i), sem), 1);
        }
    }
    noc_async_atomic_barrier();
}

// row u of projection tile n (fp32, on proj core n % NPROJ) -> row r of the local fp32 tile at `dst`
FORCE_INLINE void pull_row(uint32_t n, uint32_t u, uint32_t dst, uint32_t r) {
    const uint32_t pc = n % NPROJ, slot = n / NPROJ;
    const uint32_t src = raddr(NCT("off_po")) + slot * 4096 + qsa::row_off32(u);
    const uint64_t s = get_noc_addr(core_x(pc), core_y(pc), src);
    const uint32_t d = dst + qsa::row_off32(r);
    noc_async_read(s, d, 64);
    noc_async_read(s + 1024, d + 1024, 64);
}

// NCRISC <-> BRISC flags: program semaphores (reset at launch); data words in cb_flag
constexpr uint32_t SEM_FPT = NCT("sem_fpt"), SEM_FTAIL = NCT("sem_ftail"), SEM_FSEL = NCT("sem_fsel");
constexpr uint32_t SEM_SUB = NCT("sem_sub");
constexpr uint32_t RS = 8;  // radix two-level merge: sub-group size
enum : uint32_t { F_T = 0, F_ALL = 1, F_ROUNDS = 2, F_NL = 3 };
#ifndef QSA_PLIST
#define QSA_PLIST 1
#endif
// QSA_STREAM: scores stream into a fixed per-core candidate buffer (SCAP keys + their indices) instead of an
// nown * 16 key array (the attention cores' L1 grew with the page-table width: B=32 failed check_l1 at 262144).
// Whenever the buffer fills, it is compacted to the core's exact top TOPK (keys > the TOPK-th largest, then the
// earliest keys equal to it, in index order): a superset of every key the group selection keeps from this core
// (it keeps at most TOPK, ties by core / block order), so T, the tie quotas and the selected set are unchanged.
#ifndef QSA_STREAM
#define QSA_STREAM 0
#endif
constexpr uint32_t SCAP = 8192;  // window entries: keys (fp32 bits) + uint16 indices (nown * 16 <= 65536)
static_assert(
    !QSA_STREAM || (QSA_TIECAP && QSA_LDM),
    "QSA_STREAM keeps exactly TOPK per core (tie cap) and compacts in local memory");
FORCE_INLINE void flag_set(uint32_t id) {
    noc_semaphore_inc(get_noc_addr(get_semaphore(id)), 1);
    noc_async_atomic_barrier();
}
FORCE_INLINE void flag_wait(uint32_t id) {
    wait_sem(get_semaphore(id), 1);
    invalidate_l1_cache();
}

// chunk plan: full tile-rows (8 complete selected blocks) first, then the remaining selected blocks 8 per chunk
// (the tail block of the current group last). emit_full(page, tr), emit_blk(page, tr, i, slot, nvalid),
// end_part(nslots) after each partial chunk.
// QSA_PLIST: with a list of the selected key indices (k * 16 + i, ascending; nl entries at `list`, from the local
// select's candidates), the plan walks the list instead of testing all nown * 16 keys (B=32 32K: 8192 keys per pass,
// the dry run alone 167 us, r69). Same chunks in the same order.
struct Plan {
    const Att& c;
    uint32_t all, T, keys, pt;
    uint32_t list = 0, nl = 0;
    bool lm = false;  // list mode (QSA_STREAM): the list is the selection even when empty
    FORCE_INLINE bool sel(uint32_t k, uint32_t i, uint32_t b) const {
        if (b >= c.nb) {
            return false;
        }
        if (all) {
            return true;
        }
        const uint32_t key = p32(keys)[k * 16 + i];
        return key != INVALID_KEY && key >= T;
    }
    FORCE_INLINE bool full(uint32_t k, uint32_t p, uint32_t tr) const {
        for (uint32_t i = 0; i < 8; i++) {
            if (!sel(k, tr * 8 + i, p * 16 + tr * 8 + i)) {
                return false;
            }
        }
        return true;
    }
    // tail block: tokens 4 nb .. pos (incomplete group) on the tail owner
    FORCE_INLINE uint32_t tail_valid() const { return (c.tail && c.pos + 1 > 4 * c.nb) ? c.pos + 1 - 4 * c.nb : 0; }
    template <typename FF, typename FB, typename FE>
    FORCE_INLINE uint32_t run(FF emit_full, FB emit_blk, FE end_part) const {
        uint32_t nch = 0;
        uint32_t slot = 0;
        const bool use_list = nl || lm;
        if (use_list) {
            const uint32_t* const L = reinterpret_cast<const uint32_t*>(list);
            for (uint32_t e = 0; e < nl;) {  // groups of one tile row (k, tr) = index >> 3
                const uint32_t g = L[e] >> 3;
                uint32_t f = e + 1;
                while (f < nl && (L[f] >> 3) == g) {
                    f++;
                }
                if (f - e == 8) {
                    emit_full(c.j + (g >> 1) * c.G, g & 1);
                    nch++;
                }
                e = f;
            }
            for (uint32_t e = 0; e < nl;) {
                const uint32_t g = L[e] >> 3;
                uint32_t f = e + 1;
                while (f < nl && (L[f] >> 3) == g) {
                    f++;
                }
                if (f - e != 8) {
                    const uint32_t p = c.j + (g >> 1) * c.G;
                    for (uint32_t q = e; q < f; q++) {
                        emit_blk(p, g & 1, L[q] & 7, slot, 4);
                        if (++slot == 8) {
                            end_part(8);
                            nch++;
                            slot = 0;
                        }
                    }
                }
                e = f;
            }
        }
        for (uint32_t k = 0; k < (use_list ? 0u : c.nown); k++) {
            const uint32_t p = c.j + k * c.G;
            for (uint32_t tr = 0; tr < 2; tr++) {
                if (full(k, p, tr)) {
                    emit_full(p, tr);
                    nch++;
                }
            }
        }
        for (uint32_t k = 0; k < (use_list ? 0u : c.nown); k++) {
            const uint32_t p = c.j + k * c.G;
            for (uint32_t tr = 0; tr < 2; tr++) {
                if (full(k, p, tr)) {
                    continue;
                }
                for (uint32_t i = 0; i < 8; i++) {
                    if (sel(k, tr * 8 + i, p * 16 + tr * 8 + i)) {
                        emit_blk(p, tr, i, slot, 4);
                        if (++slot == 8) {
                            end_part(8);
                            nch++;
                            slot = 0;
                        }
                    }
                }
            }
        }
        const uint32_t tv = tail_valid();
        if (tv) {
            const uint32_t b = c.nb;  // block index of the tail group
            emit_blk(c.tp, (b % 16) / 8, b % 8, slot, tv);
            if (++slot == 8) {
                end_part(8);
                nch++;
                slot = 0;
            }
        }
        if (slot || nch == 0) {
            end_part(slot);
            nch++;
        }
        return nch;
    }
};

// QSA_KVPROF (profiling only): cycles of the K (NCRISC) / V (BRISC) chunk loop by part, written to timestamp slots
// 200..204 of the RISC's tile: 0 CB reserve waits, 1 read barriers, 2 per-block emit (read issue + bias), 3 chunk end
// (flush, zero fill, bias tile, push), 4 whole loop
#ifndef QSA_KVPROF
#define QSA_KVPROF 0
#endif
struct KvProf {
    uint64_t t[5] = {0, 0, 0, 0, 0};
    uint64_t m = 0;
    FORCE_INLINE void beg() {
        if constexpr (QSA_KVPROF) {
            m = get_timestamp();
        }
    }
    FORCE_INLINE void end(uint32_t i) {
        if constexpr (QSA_KVPROF) {
            t[i] += get_timestamp() - m;
        }
    }
    template <uint32_t cb_ts>
    FORCE_INLINE void write() const {
        if constexpr (QSA_KVPROF) {
#if defined(COMPILE_FOR_NCRISC)
            constexpr uint32_t half = 0;
#else
            constexpr uint32_t half = 1;
#endif
            for (uint32_t i = 0; i < 5; i++) {
                reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts) + half * 2048)[200 + i] = t[i];
            }
        }
    }
};

// chunk gather from a paged K or V cache (TILE [nblk, 1, 64, 256] bf16): full tile-row or one 4-token block
#ifndef QSA_KV_SPLIT
#define QSA_KV_SPLIT 0
#endif
#ifndef QSA_XREAD2K
#define QSA_XREAD2K 0
#endif
// QSA_KVSTATE: K/V block-run reads with the NOC read state set once per tile (fewer command-buffer writes per read)
#ifndef QSA_KVSTATE
#define QSA_KVSTATE 0
#endif
// QSA_WOLATE: HC cores read the out-proj weights after the projection weights are in (the barrier no longer waits
// for wo; GDN measured -11 us at B=1)
#ifndef QSA_FRSEL
#define QSA_FRSEL 1
#endif
// QSA_FRSEL_G: the same select on the gather-select leader (default off, r88 slower)
#ifndef QSA_FRSEL_G
#define QSA_FRSEL_G 0
#endif
#ifndef QSA_WOLATE
#define QSA_WOLATE 1
#endif
// QSA_HUBZLATE: the hub zeroes its of gather buffer after sending GO instead of before
#ifndef QSA_HUBZLATE
#define QSA_HUBZLATE 1
#endif
FORCE_INLINE void gather_full(uint32_t cache, uint32_t pg, uint32_t tr, uint32_t dst) {
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = cache, .page_size = 2048, .data_format = DataFormat::Float16_b};
    for (uint32_t d = 0; d < 8; d++) {
        noc_async_read(g.get_noc_addr(pg * 16 + tr * 8 + d), dst + d * 2048, 2048);
    }
}
// nv < 4 (tail block): only the nv valid token rows are read; the rows past the decoded position are zeroed (the
// cache page holds whatever its previous owner left there: possibly NaN / Inf, which a 0 weight does not cancel)
FORCE_INLINE void gather_blk(
    uint32_t cache, uint32_t pg, uint32_t tr, uint32_t i, uint32_t slot, uint32_t dst, uint32_t nv = 4) {
#if QSA_XNOREAD
    return;  // bound experiment (wrong results): chunk loop without the K/V row reads
#endif
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = cache, .page_size = 2048, .data_format = DataFormat::Float16_b};
#if !QSA_TAILZERO
    nv = 4;  // experiment switch (QSA_TAILZERO=0): old behaviour, the whole 4-token block is read
#endif
    const uint32_t so = qsa::row_off16(4 * i), dofs = qsa::row_off16(4 * slot);
    const uint32_t nb = nv * 32;
    for (uint32_t d = 0; d < 8; d++) {
        // QSA_KV_SPLIT: odd dim tiles on the other NOC (row reads are latency x outstanding-bound per NOC)
        const uint8_t nc = (QSA_KV_SPLIT && (d & 1)) ? 1 - noc_index : noc_index;
        const uint64_t s = g.get_noc_addr(pg * 16 + tr * 8 + d, 0, nc);
#if QSA_XREAD2K  // bound experiment (wrong results): one 2 KB read per block (a token-contiguous layout's read),
        // from tile (i + pg) % 8 of the block's tile row so that the blocks spread over the banks as such a layout's
        if (d == (i + pg) % 8) {
            noc_async_read(s, dst + dofs, 2048, nc);
        }
        continue;
#endif
#if QSA_XREAD640  // bound experiment (wrong results): one 640 B read per tile instead of two 128 B reads
        noc_async_read(s + (so & 511), dst + d * 2048, 640, nc);
        continue;
#endif
        noc_async_read(s + so, dst + d * 2048 + dofs, nb, nc);
        noc_async_read(s + so + 512, dst + d * 2048 + dofs + 512, nb, nc);
        if (nv < 4) {
            qsa::zero_l1(dst + d * 2048 + dofs + nb, 128 - nb);
            qsa::zero_l1(dst + d * 2048 + dofs + 512 + nb, 128 - nb);
        }
    }
}
FORCE_INLINE void kv_barrier() {
    noc_async_read_barrier(noc_index);
    if (QSA_KV_SPLIT) {
        noc_async_read_barrier(1 - noc_index);
    }
}
// QSA_COAL: consecutive selected 4-token blocks of one tile row that land in consecutive chunk slots are read as one
// run (up to 4 blocks = 16 rows of one face per read) instead of one 128 B read per block and face half: the K/V row
// reads are bound by the chip-wide DRAM request rate (about 3 ns per request), not by bytes.
#ifndef QSA_COAL
#define QSA_COAL 1
#endif
struct RunGather {
    uint32_t cache = 0, pg = 0, tr = 0, i0 = 0, s0 = 0, n = 0, dst = 0;
    bool on = false;
    FORCE_INLINE void flush() {
        if (!on) {
            return;
        }
        on = false;
#if QSA_XNOREAD
        return;  // bound experiment (wrong results), as gather_blk
#endif
        const InterleavedAddrGenFast<true> g{
            .bank_base_address = cache, .page_size = 2048, .data_format = DataFormat::Float16_b};
        const uint32_t so = qsa::row_off16(4 * i0), dofs = qsa::row_off16(4 * s0), nb = n * 128;
#if QSA_XREAD2K  // bound experiment (wrong results): one 2 KB read per block, as gather_blk
        for (uint32_t b = 0; b < n; b++) {
            const uint64_t a = g.get_noc_addr(pg * 16 + tr * 8 + (i0 + b + pg) % 8);
            noc_async_read(a, dst + qsa::row_off16(4 * (s0 + b)), 2048);
        }
        return;
#endif
        for (uint32_t d = 0; d < 8; d++) {
            const uint64_t a = g.get_noc_addr(pg * 16 + tr * 8 + d);
            if constexpr (QSA_KVSTATE) {  // one state set per tile (bank, size), two reads with the state
                noc_async_read_one_packet_set_state(a, nb);
                noc_async_read_one_packet_with_state(uint32_t(a) + so, dst + d * 2048 + dofs);
                noc_async_read_one_packet_with_state(uint32_t(a) + so + 512, dst + d * 2048 + dofs + 512);
            } else {
                noc_async_read(a + so, dst + d * 2048 + dofs, nb);
                noc_async_read(a + so + 512, dst + d * 2048 + dofs + 512, nb);
            }
        }
    }
    FORCE_INLINE void add(uint32_t c, uint32_t p, uint32_t t, uint32_t i, uint32_t sl, uint32_t d, uint32_t nv) {
        if (QSA_COAL && nv == 4) {
            if (on && c == cache && p == pg && t == tr && d == dst && i == i0 + n && sl == s0 + n && i / 4 == i0 / 4 &&
                sl / 4 == s0 / 4) {
                n++;
                return;
            }
            flush();
            on = true;
            cache = c;
            pg = p;
            tr = t;
            i0 = i;
            s0 = sl;
            n = 1;
            dst = d;
            return;
        }
        flush();
        gather_blk(c, p, t, i, sl, d, nv);
    }
};
FORCE_INLINE void zero_slots(uint32_t dst, uint32_t s0) {
    for (uint32_t s = s0; s < 8; s++) {
        const uint32_t o = qsa::row_off16(4 * s);
        for (uint32_t d = 0; d < 8; d++) {
            qsa::zero_l1(dst + d * 2048 + o, 128);
            qsa::zero_l1(dst + d * 2048 + o + 512, 128);
        }
    }
}

// read-modify-write of one row (r) of nt bf16 tiles (pages p0 + t) of `cache`; new row from row 0 of `src`
// tiles (bf16, 2 KB each; src_fp32: fp32 rows at src + t*128 (compact))
FORCE_INLINE void rmw_row(
    uint32_t cache, uint32_t p0, uint32_t nt, uint32_t r, uint32_t buf, uint32_t src, bool src_fp32) {
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = cache, .page_size = 2048, .data_format = DataFormat::Float16_b};
    for (uint32_t t = 0; t < nt; t++) {
        noc_async_read(g.get_noc_addr(p0 + t), buf + t * 2048, 2048);
    }
    noc_async_read_barrier();
    const uint32_t ro = qsa::row_off16(r);
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t col = 0; col < 32; col++) {
            const uint32_t doff = buf + t * 2048 + ro + (col < 16 ? col * 2 : 512 + (col - 16) * 2);
            uint16_t v;
            if (src_fp32) {
                v = qsa::bf16_rne(p32(src + t * 128 + col * 4)[0]);
            } else {
                v = p16(src + t * 2048 + (col < 16 ? col * 2 : 512 + (col - 16) * 2))[0];
            }
            p16(doff)[0] = v;
        }
    }
    for (uint32_t t = 0; t < nt; t++) {
        noc_async_write(buf + t * 2048, g.get_noc_addr(p0 + t), 2048);
    }
    noc_async_write_barrier();
}
#endif

#if defined(COMPILE_FOR_NCRISC)
struct MixPoll {
    uint32_t st = Role::leader ? 0 : 1;
    static FORCE_INLINE bool ge(uint32_t id, uint32_t n) {
        invalidate_l1_cache();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)) >= n;
    }
    FORCE_INLINE bool done() const { return st >= 4; }
    FORCE_INLINE void poll() {
        while (st < 4) {
            if (st == 0) {
                if (!ge(SEM_SS, 8)) {
                    return;
                }
                cb_reserve_back(cb_ssr, 8);
                cb_push_back(cb_ssr, 8);
                st = 1;
            } else if (st == 1) {
                if (!ge(SEM_R, 2)) {  // 1: const tiles (hub multicast), 2: r
                    return;
                }
                cb_reserve_back(cb_r, 4);
                cb_push_back(cb_r, 4);
                stamp<cb_ts>(11);
                st = 3;
            } else {
                if (!ge(SEM_H, 1)) {
                    return;
                }
                cb_reserve_back(cb_h, 8);
                cb_push_back(cb_h, 8);
                cb_reserve_back(cb_inj, 4);
                cb_push_back(cb_inj, 4);
                stamp<cb_ts>(13);
                st = 4;
            }
        }
    }
};

// reads in flight on one NOC (dynamic NOC mode: both DM RISCs' issue counters)
FORCE_INLINE uint32_t rd_inflight(uint32_t nc) {
    return get_noc_counter_val<proc_type, NocBarrierType::READS_NUM_ISSUED>(nc) +
           get_noc_counter_val<1 - proc_type, NocBarrierType::READS_NUM_ISSUED>(nc) -
           NOC_STATUS_READ_REG(nc, NIU_MST_RD_RESP_RECEIVED);
}
// bank-packed blob read in 8-tile chunks, at most rd_cap in flight per NOC, rd_on of every rd_den chunks on the other
// NOC, polling the mix in between (one big read stalls the issuing RISC and holds the mix semaphores back; gdn_layer)
FORCE_INLINE void read_blob_poll(uint32_t base_addr, uint32_t cb, uint32_t p0, uint32_t n, MixPoll& mp) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = base_addr, .page_size = tsz, .data_format = get_dataformat(cb)};
    for (uint32_t i = 0, k = 0; i < n; i += 8, k++) {
        const uint32_t nc = (k % NCT("rd_den")) < NCT("rd_on") ? 1 - noc_index : noc_index;
        while (rd_inflight(nc) >= NCT("rd_cap")) {
            mp.poll();
        }
        const uint32_t m = n - i < 8 ? n - i : 8;
        noc_async_read(g.get_noc_addr(p0 + i * 8, 0, nc), get_write_ptr(cb) + i * tsz, m * tsz, nc);
        mp.poll();
    }
}
FORCE_INLINE void read_barrier_both() {
    noc_async_read_barrier(noc_index);
    noc_async_read_barrier(1 - noc_index);
}

// attention core, NCRISC: context, constants, row gathers, tail cache writes, indexer scan reads, K chunks
#ifndef QSA_GQZERO
#define QSA_GQZERO 1  // 0: pre-fix behaviour (experiment / regression evidence only)
#endif
FORCE_INLINE void att_ncrisc(uint32_t idx) {
    // pos page -> cb_pos (offset 0)
    const InterleavedAddrGen<true> gp{.bank_base_address = CA(A_POS), .page_size = 128};
    noc_async_read(gp.get_noc_addr(0), DMA("pos"), 128);
    read_mask(DMA("pos") + 256);
    noc_async_read_barrier();
    const Att c = att_ctx(idx, DMA("pos"));
    stamp<cb_ts>(20);
    // control words for TRISC
    cb_reserve_back(cb_ctl, 1);
    {
        volatile tt_l1_ptr uint32_t* w = p32(get_write_ptr(cb_ctl));
        w[C_VALID] = c.valid;
        w[C_SPARSE] = c.sparse;
        w[C_NPAIRS] = c.npairs;
        w[C_TAIL] = c.tail;
        w[C_COMP] = c.comp;
        w[C_LEADER] = c.leader;
        w[C_NT] = c.nt;
    }
    cb_push_back(cb_ctl, 1);
    if (!c.valid) {
        return;
    }
    // constants, norm weights, cos/sin (pos: tiles 0, 1; compressed-key position 4 (nb - 1): tiles 2, 3), page table
    cb_reserve_back(cb_qc, NQC);
    read_pages(CA(A_QC), cb_qc, 0, 0, NQC, 1);
    cb_reserve_back(cb_anw, 24);
    read_pages(CA(A_NW), cb_anw, 0, 0, 24, 1);
    cb_reserve_back(cb_cs, 8);
    {  // rope rows (cos 32 | sin 32 fp32) for pos and the compressed-key position
        const InterleavedAddrGen<true> gr{.bank_base_address = CA(A_ROPE), .page_size = 256};
        noc_async_read(gr.get_noc_addr(c.pos), DMA("rope"), 256);
        noc_async_read(gr.get_noc_addr(c.comp ? 4 * (c.nb - 1) : c.pos), DMA("rope") + 256, 256);
        qsa::zero_l1(get_write_ptr(cb_cs), 8 * 4096);
        noc_async_read_barrier();
        const uint32_t cs = get_write_ptr(cb_cs);
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t rr = DMA("rope") + i * 256;
            for (uint32_t e = 0; e < 32; e++) {
                const uint32_t off = ((e >= 16) ? 3 * 1024 : 0) + ((e & 15) * 16 + (e & 15)) * 4;  // diagonal (e, e)
                const uint32_t cv = p32(rr + e * 4)[0], sv = p32(rr + 128 + e * 4)[0];
                p32(cs + (4 * i + 0) * 4096 + off)[0] = cv;
                p32(cs + (4 * i + 1) * 4096 + off)[0] = sv;
                p32(cs + (4 * i + 2) * 4096 + off)[0] = sv ^ 0x80000000u;
                p32(cs + (4 * i + 3) * 4096 + off)[0] = cv;
            }
        }
    }
    {
        const InterleavedAddrGen<true> gt{.bank_base_address = CA(A_PT), .page_size = CA(A_PTW)};
        const uint32_t nbytes = ((c.npg * 4 + 63) / 64) * 64;
        noc_async_read(gt.get_noc_addr(c.u), DMA("pt"), nbytes);
    }
    // zero-filled gather targets whose unused rows feed row-mixing matmuls
    // gq FIFO segments (tile slots): q 0..7, iq 8..11, k 12..19 (tail), gate after (leader)
    cb_reserve_back(cb_gq, 28);
    const uint32_t gq = get_write_ptr(cb_gq);
    const uint32_t g_iq = gq + 8 * 4096, g_k = gq + 12 * 4096, g_t = gq + (c.tail ? 20 : 12) * 4096;
    // q / k / gate tiles get one row per head (rows 0..7) pulled; rows 8..31 must be zero, not stale L1: the
    // running max reduces the whole m tile row, whose columns 8..31 carry the (transposed) score rows 8..31, so stale
    // q rows leaked into m of the real heads (a large stale value -> exp underflow -> wrong output; core-dependent)
#if QSA_GQZERO == 1  // q tiles (rows 8..31 feed the running max); iq is zeroed below; k / gate rows >= 8 stay local
    qsa::zero_l1(gq, 8 * 4096);
#elif QSA_GQZERO == 2  // all gather segments
    qsa::zero_l1(gq, (c.tail ? 20 : 12) * 4096 + (c.leader ? 8 * 4096 : 0));
#endif
    qsa::zero_l1(get_write_ptr(cb_raw4), 4 * 2048);
    qsa::zero_l1(get_write_ptr(cb_b), 3 * 2048);
    if (c.leader) {  // fold slots of absent group members
        const uint32_t nslot = c.nt * 4;
        for (uint32_t s = c.G; s < nslot; s++) {
            const uint32_t t = s / 4, k = s % 4;
            for (uint32_t d = 0; d < 9; d++) {
                const uint32_t o = get_write_ptr(cb_xo) + (t * 9 + d) * 2048 + qsa::row_off16(8 * k);
                qsa::zero_l1(o, 256);
                qsa::zero_l1(o + 512, 256);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_qc, NQC);
    cb_push_back(cb_anw, 24);
    cb_push_back(cb_cs, 8);
    flag_set(SEM_FPT);
    const uint32_t pt = DMA("pt");

    // projection outputs ready (hub multicast) -> pull this user's rows
    wait_sem(get_semaphore(SEM_PR), 1);
    stamp<cb_ts>(21);
    const uint32_t u = c.u;
    for (uint32_t h = 0; h < 8; h++) {
        for (uint32_t d = 0; d < 8; d++) {
            pull_row(h * 16 + d, u, gq + d * 4096, h);
        }
    }
    for (uint32_t h = 0; h < 4; h++) {
        for (uint32_t d = 0; d < 4; d++) {
            pull_row(144 + h * 4 + d, u, g_iq + d * 4096, h);
        }
    }
    if (c.leader) {
        for (uint32_t h = 0; h < 8; h++) {
            for (uint32_t d = 0; d < 8; d++) {
                pull_row(h * 16 + 8 + d, u, g_t + d * 4096, h);
            }
        }
    }
    if (c.tail) {
        for (uint32_t d = 0; d < 8; d++) {
            pull_row(128 + d, u, g_k + d * 4096, 0);
        }
        // v and ik rows, compact fp32: v row d at d*128, ik row d at 1024 + d*128
        const uint32_t vk = DMA("vk");
        for (uint32_t d = 0; d < 12; d++) {
            const uint32_t n = d < 8 ? 136 + d : 160 + (d - 8);
            const uint32_t pc = n % NPROJ, slot = n / NPROJ;
            const uint64_t s =
                get_noc_addr(core_x(pc), core_y(pc), raddr(NCT("off_po")) + slot * 4096 + qsa::row_off32(u));
            noc_async_read(s, vk + d * 128, 64);
            noc_async_read(s + 1024, vk + d * 128 + 64, 64);
        }
        // raw-key row of this user (ROW_MAJOR [32, 4 * 128] bf16: slot s at s * 256 bytes)
        const InterleavedAddrGen<true> gw{.bank_base_address = CA(A_RAW), .page_size = 1024};
        noc_async_read(gw.get_noc_addr(u), DMA("rawrow"), 1024);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gq, 12 + (c.tail ? 8 : 0) + (c.leader ? 8 : 0));
    stamp<cb_ts>(22);
    if (c.tail) {
        const uint32_t pg = p32(pt)[c.tp];
        const uint32_t tr = (c.pos % 64) / 32, r = c.pos % 32;
        const uint32_t vk = DMA("vk"), rb = DMA("rmw");
#if QSA_TAILLATE
        (void)pg;
        (void)tr;
        (void)r;
        (void)rb;
#else
        // V row
        rmw_row(CA(A_VC), pg * 16 + tr * 8, 8, r, rb, vk, true);
#endif
        // raw-key slot pos % 4 (bf16), written back as the whole 1 KB row
        const uint32_t rr = DMA("rawrow");
        const uint32_t s = c.pos & 3;
        for (uint32_t e = 0; e < 128; e++) {
            const uint32_t d = e / 32, col = e % 32;
            p16(rr + s * 256 + e * 2)[0] = qsa::bf16_rne(p32(vk + 1024 + d * 128 + col * 4)[0]);
        }
        {
            const InterleavedAddrGen<true> gw{.bank_base_address = CA(A_RAW), .page_size = 1024};
            noc_async_write(rr, gw.get_noc_addr(c.u), 1024);
        }
        if (c.comp) {  // raw4: tile d row s = raw slot s, columns d*32 ..
            cb_reserve_back(cb_raw4, 4);
            const uint32_t r4 = get_write_ptr(cb_raw4);
            for (uint32_t sl = 0; sl < 4; sl++) {
                for (uint32_t e = 0; e < 128; e++) {
                    const uint32_t d = e / 32, col = e % 32;
                    p16(r4 + d * 2048 + qsa::row_off16(sl) + (col < 16 ? col * 2 : 512 + (col - 16) * 2))[0] =
                        p16(rr + sl * 256 + e * 2)[0];
                }
            }
            cb_push_back(cb_raw4, 4);
        }
#if QSA_TAILLATE
    }
    // indexer scan before the tail core's K / V / compressed-key read-modify-writes (QSA_TAILLATE): the scan of the
    // tail page gets this step's compressed key patched into its buffer from cb_cn (same bytes the rmw writes)
#else
        // K row (normed + roped by TRISC, bf16 row 0)
        cb_wait_front(cb_kn, 8);
        rmw_row(CA(A_KC), pg * 16 + tr * 8, 8, r, rb, get_read_ptr(cb_kn), false);
        cb_pop_front(cb_kn, 8);
        if (c.comp) {
            cb_wait_front(cb_cn, 4);
            rmw_row(CA(A_CC), pg * 4, 4, (c.nb - 1) % 16, rb, get_read_ptr(cb_cn), false);
            cb_pop_front(cb_cn, 4);
        }
        noc_async_write_barrier();
        flag_set(SEM_FTAIL);
        stamp<cb_ts>(23);
    }
#endif
    // indexer scan: owned pages in pairs (4 tiles per pair; page A -> rows 0..15, page B -> rows 16..31)
    if (c.sparse) {
        const InterleavedAddrGenFast<true> gc{
            .bank_base_address = CA(A_CC), .page_size = 2048, .data_format = DataFormat::Float16_b};
        for (uint32_t q0 = 0; q0 < c.npairs; q0 += 4) {
            const uint32_t nq = c.npairs - q0 < 4 ? c.npairs - q0 : 4;
            cb_reserve_back(cb_c, 4 * nq);
            const uint32_t w = get_write_ptr(cb_c);
            for (uint32_t q = 0; q < nq; q++) {
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t k = 2 * (q0 + q) + h;
                    if (k >= c.nown) {
                        continue;
                    }
                    const uint32_t pg = p32(pt)[c.j + k * c.G];
                    for (uint32_t d = 0; d < 4; d++) {
                        noc_async_read(gc.get_noc_addr(pg * 4 + d), w + (q * 4 + d) * 2048 + h * 1024, 1024);
                    }
                }
            }
            noc_async_read_barrier();
            if (QSA_TAILLATE && c.tail && c.comp) {
                const uint32_t kt = (c.tp - c.j) / c.G;  // local index of the tail page
                if (kt / 2 >= q0 && kt / 2 < q0 + nq) {
                    cb_wait_front(cb_cn, 4);
                    const uint32_t cn = get_read_ptr(cb_cn), ro = qsa::row_off16(16 * (kt % 2) + (c.nb - 1) % 16);
                    for (uint32_t d = 0; d < 4; d++) {
                        const uint32_t dst = w + ((kt / 2 - q0) * 4 + d) * 2048 + ro;
                        for (uint32_t b = 0; b < 32; b += 4) {
                            p32(dst + b)[0] = p32(cn + d * 2048 + b)[0];
                            p32(dst + 512 + b)[0] = p32(cn + d * 2048 + 512 + b)[0];
                        }
                    }
                }
            }
            cb_push_back(cb_c, 4 * nq);
        }
        stamp<cb_ts>(24);
    }
#if QSA_TAILLATE
    if (c.tail) {
        const uint32_t pg = p32(pt)[c.tp];
        const uint32_t tr = (c.pos % 64) / 32, r = c.pos % 32;
        const uint32_t vk = DMA("vk"), rb = DMA("rmw");
        // V row
        rmw_row(CA(A_VC), pg * 16 + tr * 8, 8, r, rb, vk, true);
        // K row (normed + roped by TRISC, bf16 row 0)
        cb_wait_front(cb_kn, 8);
        rmw_row(CA(A_KC), pg * 16 + tr * 8, 8, r, rb, get_read_ptr(cb_kn), false);
        cb_pop_front(cb_kn, 8);
        if (c.comp) {
            cb_wait_front(cb_cn, 4);
            rmw_row(CA(A_CC), pg * 4, 4, (c.nb - 1) % 16, rb, get_read_ptr(cb_cn), false);
            cb_pop_front(cb_cn, 4);
        }
        noc_async_write_barrier();
        flag_set(SEM_FTAIL);
        stamp<cb_ts>(23);
    }
#endif
    // selection (BRISC) -> K chunks + bias
    flag_wait(SEM_FSEL);
    stamp<cb_ts>(25);
    volatile tt_l1_ptr uint32_t* fl = p32(DMA("flag"));
    Plan pl{c, fl[F_ALL], fl[F_T], DMA("keys"), pt, DMA("cand"), fl[F_NL], QSA_STREAM && !fl[F_ALL]};
    // count chunks (dry run)
    const uint32_t nch =
        pl.run([](uint32_t, uint32_t) {}, [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}, [](uint32_t) {});
    stamp<cb_ts>(27);
    cb_reserve_back(cb_ctl, 1);
    p32(get_write_ptr(cb_ctl))[0] = nch;
    cb_push_back(cb_ctl, 1);
    const uint32_t kc = CA(A_KC);
    bool open = false;
    uint32_t bias_words[16];
    auto set_bias = [&](uint32_t slot, uint32_t nv) {
        for (uint32_t r = 0; r < 4; r++) {
            const uint32_t col = 4 * slot + r;
            const uint16_t v = r < nv ? 0 : 0xC61C;
            uint16_t* bw = reinterpret_cast<uint16_t*>(bias_words);
            bw[col] = v;
        }
    };
    auto put_bias = [&]() {
        cb_reserve_back(cb_b, 1);
        const uint32_t bt = get_write_ptr(cb_b);
        const uint16_t* bw = reinterpret_cast<const uint16_t*>(bias_words);
        for (uint32_t col = 0; col < 32; col++) {
            p16(bt + (col < 16 ? col * 2 : 512 + (col - 16) * 2))[0] = bw[col];
        }
        cb_push_back(cb_b, 1);
    };
    RunGather rg;
    KvProf pf;
    const uint64_t pf0 = QSA_KVPROF ? get_timestamp() : 0;
    pl.run(
        [&](uint32_t p, uint32_t tr) {
            pf.beg();
            cb_reserve_back(cb_k, 8);
            pf.end(0);
            gather_full(kc, p32(pt)[p], tr, get_write_ptr(cb_k));
            pf.beg();
            noc_async_read_barrier();
            pf.end(1);
            cb_push_back(cb_k, 8);
            for (uint32_t s = 0; s < 8; s++) {
                set_bias(s, 4);
            }
            put_bias();
        },
        [&](uint32_t p, uint32_t tr, uint32_t i, uint32_t slot, uint32_t nv) {
            if (!open) {
                pf.beg();
                cb_reserve_back(cb_k, 8);
                pf.end(0);
                open = true;
            }
            pf.beg();
            rg.add(kc, p32(pt)[p], tr, i, slot, get_write_ptr(cb_k), nv);
            set_bias(slot, nv);
            pf.end(2);
        },
        [&](uint32_t ns) {
            if (!open) {
                pf.beg();
                cb_reserve_back(cb_k, 8);
                pf.end(0);
            }
            pf.beg();
            rg.flush();
            zero_slots(get_write_ptr(cb_k), ns);
            for (uint32_t s = ns; s < 8; s++) {
                set_bias(s, 0);
            }
            pf.end(3);
            pf.beg();
            kv_barrier();
            pf.end(1);
            pf.beg();
            cb_push_back(cb_k, 8);
            put_bias();
            pf.end(3);
            open = false;
        });
    if constexpr (QSA_KVPROF) {
        pf.t[4] = get_timestamp() - pf0;
        pf.write<cb_ts>();
    }
    stamp<cb_ts>(26);
}
#endif

#if defined(COMPILE_FOR_BRISC)
// BRISC local memory: kernel data and stack share 0x12a0 bytes past the firmware's (the linker guarantees only 256 B
// of stack). lbuf of 1024 + 128 words (QSA_LDMSEL bins) left 80 B over that, and the attention BRISC's stack ran into
// lbuf: r64/r65 hung (group members never saw the gather-select result). QSA_LDMSEL is off until its bins fit in
// 1024 words.
FORCE_INLINE uint32_t* lbuf_ptr() {
    static uint32_t lbuf[QSA_LDM ? 1024 + (QSA_LDMSEL ? 128 : 0) : 1];  // + 128: qsa_select_ldm bins
    return lbuf;
}
// attention core, BRISC: scores -> keys, radix select (core side + leader side), V chunks, max exchange, partials,
// leader output rows to the hub
// debug: attention-core CB contents after the step (4 KB slot per tile; order must match DUMP in the test)
FORCE_INLINE void att_dump(uint32_t a) {
    if (!CA(A_DBGA)) {
        return;
    }
    const InterleavedAddrGen<true> g{.bank_base_address = CA(A_DBGA), .page_size = 4096};
    uint32_t i = a * 208;
    auto put = [&](uint32_t off, uint32_t n, uint32_t bytes) {
        for (uint32_t t = 0; t < n; t++) {
            noc_async_write(base() + off + t * bytes, g.get_noc_addr(i++), bytes);
        }
    };
    put(NCT("off_gq"), 28, 4096);
    put(NCT("off_q"), 8, 4096);
    put(NCT("off_iq"), 4, 4096);
    put(NCT("off_k"), 24, 2048);
    put(NCT("off_v"), 24, 2048);
    put(NCT("off_b"), 3, 2048);
    put(NCT("off_cs"), 8, 4096);
    put(NCT("off_ctl"), 2, 2048);
    put(NCT("off_m"), 2, 4096);
    put(NCT("off_l"), 2, 4096);
    put(NCT("off_o"), 16, 4096);
    put(NCT("off_mloc"), 1, 4096);
    put(NCT("off_M"), 1, 4096);
    put(NCT("off_ob"), 9, 2048);
    put(NCT("off_out"), 8, 2048);
    put(NCT("off_anw"), 24, 2048);
    put(NCT("off_sc"), 4, 4096);
    put(NCT("off_c"), 32, 2048);
    put(NCT("off_kn"), 8, 2048);
    noc_async_write_barrier();
}

FORCE_INLINE void att_brisc(uint32_t idx) {
    const InterleavedAddrGen<true> gp{.bank_base_address = CA(A_POS), .page_size = 128};
    const uint32_t pl1 = DMA("pos") + 128;
    noc_async_read(gp.get_noc_addr(0), pl1, 128);
    read_mask(pl1 + 256);
    noc_async_read_barrier();
    const Att c = att_ctx(idx, pl1);
    if (!c.valid) {
        if (c.idle && c.j == c.G - 1) {  // inactive slot: its (absent) output rows count as delivered; of rows stay 0
            noc_semaphore_inc(get_noc_addr(CA(A_HUB), CA(A_HUB + 1), get_semaphore(SEM_OF2)), 1);
            noc_async_atomic_barrier();
        }
        return;
    }
    const uint32_t lx = att_x(c.lead_a), ly = att_y(c.lead_a);
    const uint32_t s_ld = get_semaphore(SEM_LD), s_cr = get_semaphore(SEM_CR);
    const uint32_t keys = DMA("keys");
    volatile tt_l1_ptr uint32_t* fl = p32(DMA("flag"));
    flag_wait(SEM_FPT);
    const uint32_t pt = DMA("pt");
    uint32_t rounds = 0;
    uint32_t all = 1, T = 0;
    uint32_t plist_n = 0;                 // QSA_PLIST entries (0: the plans scan the keys)
    uint32_t ncomp_dbg = 0;               // QSA_STREAM compactions (debug print)
    uint32_t ld_radix = 0, cr_radix = 0;  // radix-select increments of s_ld (leader) / s_cr (all) this step
    if (c.sparse) {
        // QSA_STREAM candidate buffer: keys at ck, indices (k * 16 + i) at ci, nk entries; after the first
        // compaction only keys > tau enter
        uint32_t* const ck = reinterpret_cast<uint32_t*>(keys);
        uint16_t* const ci = reinterpret_cast<uint16_t*>(keys + SCAP * 4);
        uint32_t nk = 0, tau = 0, ncomp = 0;
        bool strict = false;
        // window select: the TOPK-th largest of ck[0..nk) (nk > TOPK) as the local select did it: a threshold T0
        // from a strided sample (about 1.5 TOPK keys expected >= T0, local memory), one pass collecting the keys
        // >= T0 (cand; their window positions in the hist area while <= 2048), quickselect among them (exact: with
        // at least TOPK keys >= T0 the top TOPK are among them; else all keys). gt: keys > T; wn: positions valid.
        uint32_t* const wcd = reinterpret_cast<uint32_t*>(DMA("cand"));
        uint32_t* const wix = reinterpret_cast<uint32_t*>(DMA("hist"));
        uint32_t wn = 0;
        auto wsel = [&](uint32_t& gt) -> uint32_t {
            uint32_t* const lq = lbuf_ptr();
            uint32_t T0 = 0;
            if (nk > 1024) {  // (r78: nk 1025..2048 without a threshold quickselected in L1, 106 us at B=32 8K)
                const uint32_t st = (nk + 1023) / 1024;
                uint32_t ns = 0;
                for (uint32_t e = 0; e < nk; e += st) {
                    lq[ns++] = ck[e];
                }
                const uint32_t rk = (TOPK * 3 / 2) / st + 1;
                T0 = ns > rk ? qsa_kth_largest(lq, ns, rk) : 0;
            }
            stamp<cb_ts>(28);
            // locals: the captured references would be reloaded around every store (possible aliasing)
            const uint32_t* const kk = ck;
            const uint16_t* const ki = ci;
            uint32_t* const cd = wcd;
            uint32_t* const ix = wix;
            const uint32_t nn = nk;
            uint32_t n = 0;
            uint32_t* qa = cd;
            if (nn <= 1024) {  // no threshold: quickselect over all keys in local memory; take() walks the window
                for (uint32_t e = 0; e < nn; e++) {
                    lq[e] = kk[e];
                }
                n = nn;
                qa = lq;
                wn = 0;
            } else {
                // collect keys >= T0 in window order with their block indices (ix, first 1024)
                uint32_t e = 0;
                for (; e + 4 <= nn; e += 4) {
                    const uint32_t k0 = kk[e], k1 = kk[e + 1], k2 = kk[e + 2], k3 = kk[e + 3];
                    if (k0 >= T0) {
                        ix[n & 1023] = ki[e];
                        cd[n++] = k0;
                    }
                    if (k1 >= T0) {
                        ix[n & 1023] = ki[e + 1];
                        cd[n++] = k1;
                    }
                    if (k2 >= T0) {
                        ix[n & 1023] = ki[e + 2];
                        cd[n++] = k2;
                    }
                    if (k3 >= T0) {
                        ix[n & 1023] = ki[e + 3];
                        cd[n++] = k3;
                    }
                }
                for (; e < nn; e++) {
                    const uint32_t k0 = kk[e];
                    if (k0 >= T0) {
                        ix[n & 1023] = ki[e];
                        cd[n++] = k0;
                    }
                }
                if (n < TOPK) {  // sample overshot: all keys
                    n = 0;
                    for (uint32_t e2 = 0; e2 < nn; e2++) {
                        cd[n++] = kk[e2];
                    }
                }
                // wn: cd (in window order, kept: quickselect runs on the local copy) and ix valid for take()
                wn = n <= 1024 && T0 != 0 ? n : 0;
                if (n <= 1024) {
                    for (uint32_t e2 = 0; e2 < n; e2++) {
                        lq[e2] = cd[e2];
                    }
                    qa = lq;
                }
            }
            stamp<cb_ts>(30);
            const uint32_t T = qsa_kth_largest(qa, n, TOPK);
            gt = 0;
            for (uint32_t e = 0; e < n; e++) {
                gt += qa[e] > T ? 1 : 0;
            }
            return T;
        };
        // in-order compaction of the full window to its top TOPK (keys > T, then the earliest keys == T)
        auto compact = [&](uint32_t*) {
            uint32_t gt = 0;
            tau = wsel(gt);
            uint32_t quota = TOPK - gt, m = 0;
            for (uint32_t e = 0; e < nk; e++) {
                const uint32_t v = ck[e];
                bool keep = v > tau;
                if (v == tau && quota) {
                    quota--;
                    keep = true;
                }
                if (keep) {
                    ck[m] = v;
                    ci[m] = ci[e];
                    m++;
                }
            }
            nk = m;
            strict = true;
            ncomp++;
        };
        // scores -> keys (fp32 bits, >= 0 -> order-preserving as uint32); blocks >= nb invalid
        for (uint32_t q = 0; q < c.npairs; q++) {
            cb_wait_front(cb_sc, 1);
            invalidate_l1_cache();
            const uint32_t st = get_read_ptr(cb_sc);
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t k = 2 * q + h;
                if (k >= c.nown) {
                    continue;
                }
                const uint32_t p = c.j + k * c.G;
                if constexpr (QSA_STREAM) {
                    if (!strict && nk + 16 <= SCAP && p * 16 + 16 <= c.nb) {  // whole page, no compaction: 16 keys
                        const uint32_t* const sp = reinterpret_cast<const uint32_t*>(st + h * 1024);
                        uint32_t* const kd = ck + nk;
                        uint16_t* const id = ci + nk;
                        const uint32_t i0 = k * 16;
                        for (uint32_t i = 0; i < 16; i++) {
                            kd[i] = sp[i] & 0x7FFFFFFFu;
                            id[i] = uint16_t(i0 + i);
                        }
                        nk += 16;
                    } else {
                        for (uint32_t i = 0; i < 16; i++) {
                            const uint32_t b = p * 16 + i;
                            const uint32_t key = p32(st + h * 1024 + i * 4)[0] & 0x7FFFFFFFu;
                            if (b < c.nb && (!strict || key > tau)) {
                                if (nk == SCAP) {
                                    compact(lbuf_ptr());
                                    if (key <= tau) {
                                        continue;
                                    }
                                }
                                ck[nk] = key;
                                ci[nk] = uint16_t(k * 16 + i);
                                nk++;
                            }
                        }
                    }
                    if (CA(A_DBGS)) {  // debug: raw scores per (user, block), straight from the score tile row
                        const InterleavedAddrGen<true> gd{.bank_base_address = CA(A_DBGS), .page_size = CA(A_DBGSW)};
                        noc_async_write(st + h * 1024, gd.get_noc_addr(c.u) + p * 64, 64);
                        noc_async_writes_flushed();  // the score tile is popped below
                    }
                } else {
                    for (uint32_t i = 0; i < 16; i++) {
                        const uint32_t b = p * 16 + i;
                        const uint32_t bits = p32(st + h * 1024 + i * 4)[0];
                        p32(keys)[k * 16 + i] = b < c.nb ? (bits & 0x7FFFFFFFu) : INVALID_KEY;
                    }
                }
            }
            cb_pop_front(cb_sc, 1);
        }
        stamp<cb_ts>(20);
        // candidate keys for the selection paths below: the buffer (QSA_STREAM) or the whole key array
        ncomp_dbg = ncomp;
        uint32_t* const KP = QSA_STREAM ? ck : reinterpret_cast<uint32_t*>(keys);
        const uint32_t NK = QSA_STREAM ? nk : c.nown * 16;
        if (!QSA_STREAM && CA(A_DBGS)) {  // debug: scores per (user, block)
            const InterleavedAddrGen<true> gd{.bank_base_address = CA(A_DBGS), .page_size = CA(A_DBGSW)};
            for (uint32_t k = 0; k < c.nown; k++) {
                const uint32_t p = c.j + k * c.G;
                noc_async_write(keys + k * 64, gd.get_noc_addr(c.u) + p * 64, 64);
            }
            noc_async_write_barrier();
        }
        // radix select of the TOPK-th largest key over the group (4 rounds of 8/8/8/7 bits). Each core keeps the
        // keys that still match the prefix in `cand` (compacted while counting), so later rounds scan only those.
        // Merge of the per-core histograms: G == 1 local (no messages); G <= RS one level (members -> leader);
        // G > RS two levels (members -> sub-leader j % RS == 0, dense merge -> leader), so that no RISC merges
        // more than max(RS, G / RS) sparse lists per round.
        // QSA_LDM: the selection's random-access arrays (radix histograms, small candidate lists, the gather-select
        // and local-select quickselect arrays) live in BRISC local data memory (4 KB of .bss), not in L1
        // BRISC local memory: kernel data and stack share 0x12a0 bytes past the firmware's (the linker guarantees only
        // 256 B of stack). lbuf of 1024 + 128 words (QSA_LDMSEL bins) left 80 B over that, and the attention BRISC's
        // stack ran into lbuf: r64/r65 hung (group members never saw the gather-select result). QSA_LDMSEL is off
        // until its bins fit in 1024 words.
        uint32_t* const lbuf = lbuf_ptr();
        const uint32_t hist = DMA("hist"), msg = hist + 2048, rmsg = hist + 4096, msg2 = hist + 5120;
        uint32_t* const lb = QSA_LDM ? lbuf : reinterpret_cast<uint32_t*>(hist);  // hist area: 8 KB, same layout
        const uint32_t acc = reinterpret_cast<uint32_t>(lb + 256);
        const uint32_t mb = raddr(XOOFF("mb")), res = DMA("res");
        const uint32_t smb_l = DMA("smb"), smb_r = raddr(NCT("off_dm") + NCT("doff_smb"));
        const uint32_t s_sub = get_semaphore(SEM_SUB);
        uint32_t* const cand = (QSA_LDM && NK <= 512) ? lb + 512 : reinterpret_cast<uint32_t*>(DMA("cand"));
        uint32_t* const hp = lb;
        const bool two = c.G > RS;
        const uint32_t nsub = (c.G + RS - 1) / RS, q = c.j / RS, sl_j = q * RS;
        const uint32_t nmem = c.G - sl_j < RS ? c.G - sl_j : RS;
        const uint32_t sl_a = c.u * c.G + sl_j;
        const uint32_t nlists = two ? nsub : c.G;  // sparse lists the leader merges per round
        uint32_t ncand = 0;
        // QSA_TIECAP: more keys == T than TOPK leaves room for -> keep `allowed` of them; nidx: local select's
        // candidate indices (hist area) are valid
        uint32_t tie = 0, allowed = 0, nidx = 0;
        uint32_t prefix = 0, need = TOPK;
        constexpr uint32_t SH[4] = {23, 15, 7, 0}, W[4] = {8, 8, 8, 7};
        // sparse list (count, (bin << 16) | n ...) of the nonzero bins of dense histogram h (nb bins)
        auto compress = [](uint32_t h, uint32_t nb, uint32_t m) -> uint32_t {
            uint32_t n = 0;
            for (uint32_t i = 0; i < nb; i++) {
                const uint32_t v = p32(h)[i];
                if (v) {
                    p32(m)[1 + n] = (i << 16) | v;
                    n++;
                }
            }
            p32(m)[0] = n;
            return ((n + 1) * 4 + 15) / 16 * 16;
        };
        // dense a (nb bins) = sum of nl sparse lists in slots of `stride` bytes at `base`
        auto merge = [](uint32_t a, uint32_t nb, uint32_t base, uint32_t nl, uint32_t stride) {
            uint32_t* const ap = reinterpret_cast<uint32_t*>(a);
            for (uint32_t i = 0; i < nb; i++) {
                ap[i] = 0;
            }
            for (uint32_t sl = 0; sl < nl; sl++) {
                const uint32_t* const lp = reinterpret_cast<const uint32_t*>(base + sl * stride);
                const uint32_t ns = lp[0];
                for (uint32_t e = 0; e < ns; e++) {
                    const uint32_t v = lp[1 + e];
                    ap[v >> 16] += v & 0xFFFF;
                }
            }
        };
        // gather select (QSA_GSEL): few keys per group (nb <= 2048) -> every core sends its valid keys to the leader's
        // mailbox slot, the leader finds the TOPK-th largest by quickselect and returns T once (one round instead of
        // up to 4). Same selected set {key >= T} as the radix select.
        // measured (r46, outputs bit-identical to the radix): B=1 4K -7 us, B=2 4K -6, B=4 4K -10, B=8 4K (G=5) +10,
        // nb = 2048 +41 us (quickselect on BRISC). Used where it gains: nb <= 1024 and two-level radix groups.
        // the path choice must be the same on every core of the group: the largest per-core page count (core j = 0;
        // per-core nown differs by 1). Per-core nown here hung served B=1 at 44032..46784 tokens (pages 689..731,
        // G = 43): cores j < npg % G owned 17 pages (272 keys > 271) and took the radix while the rest took sgsel.
        const uint32_t nown_grp = (c.npg + c.G - 1) / c.G;
        const bool gsel = QSA_GSEL && c.G > RS && c.nb <= 1024 && nown_grp * 16 <= 271;
        if (gsel) {
            const uint32_t* const kp = KP;
            uint32_t n = 0;
            for (uint32_t i = 0; i < NK; i++) {
                if (kp[i] != INVALID_KEY) {
                    p32(msg)[1 + n++] = kp[i];
                }
            }
            p32(msg)[0] = n;
            send_to(msg, ((n + 1) * 4 + 15) / 16 * 16, lx, ly, mb + c.j * 1088, s_ld);
            stamp<cb_ts>(28);
            if (c.leader) {
                wait_sem(s_ld, c.G);
                invalidate_l1_cache();
                stamp<cb_ts>(29);
                uint32_t Tq = 0, gt = 0, eq = 0, tot = 0;
                if (QSA_GSEL_HIST && QSA_LDM) {
                    // ranged histogram: min / max pass, 1024 bins of (key - min) >> sh in local memory, the deciding
                    // bin's keys collected (local memory, reusing the bins) and quickselected. Exact, as below.
                    uint32_t kmin = 0xFFFFFFFFu, kmax = 0;
                    for (uint32_t s2 = 0; s2 < c.G; s2++) {
                        const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                        const uint32_t ns = lp[0];
                        for (uint32_t e = 0; e < ns; e++) {
                            const uint32_t v = lp[1 + e];
                            kmin = v < kmin ? v : kmin;
                            kmax = v > kmax ? v : kmax;
                        }
                        tot += ns;
                    }
                    if (tot >= TOPK) {
                        uint32_t sh = 0;
                        while (((kmax - kmin) >> sh) >= 1024) {
                            sh++;
                        }
                        for (uint32_t i = 0; i < 1024; i++) {
                            lb[i] = 0;
                        }
                        for (uint32_t s2 = 0; s2 < c.G; s2++) {
                            const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                            const uint32_t ns = lp[0];
                            for (uint32_t e = 0; e < ns; e++) {
                                lb[(lp[1 + e] - kmin) >> sh]++;
                            }
                        }
                        uint32_t cum = 0, bin = 1023;
                        while (cum + lb[bin] < TOPK) {  // terminates: the bins sum to tot >= TOPK
                            cum += lb[bin];
                            bin--;
                        }
                        const uint32_t need2 = TOPK - cum;
                        uint32_t nc = 0;
                        for (uint32_t s2 = 0; s2 < c.G; s2++) {
                            const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                            const uint32_t ns = lp[0];
                            for (uint32_t e = 0; e < ns; e++) {
                                const uint32_t v = lp[1 + e];
                                if (((v - kmin) >> sh) == bin) {
                                    lb[nc++] = v;  // the bins are no longer needed
                                }
                            }
                        }
                        Tq = qsa_kth_largest(lb, nc, need2);
                        gt = cum;
                        for (uint32_t e = 0; e < nc; e++) {
                            gt += lb[e] > Tq ? 1 : 0;
                            eq += lb[e] == Tq ? 1 : 0;
                        }
                    }
                } else {
                    uint32_t* const a = QSA_LDM ? lb : reinterpret_cast<uint32_t*>(hist);  // up to 1024 keys
                    for (uint32_t s2 = 0; s2 < c.G; s2++) {
                        const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                        const uint32_t ns = lp[0];
                        uint32_t e = 0;
                        for (; e + 4 <= ns; e += 4) {  // independent L1 loads in flight
                            const uint32_t v0 = lp[1 + e], v1 = lp[2 + e], v2 = lp[3 + e], v3 = lp[4 + e];
                            a[tot] = v0;
                            a[tot + 1] = v1;
                            a[tot + 2] = v2;
                            a[tot + 3] = v3;
                            tot += 4;
                        }
                        for (; e < ns; e++) {
                            a[tot++] = lp[1 + e];
                        }
                    }
                    stamp<cb_ts>(50);  // gathered (profiling split: gather / quickselect)
                    if (QSA_FRSEL_G && QSA_LDM && tot >= TOPK) {
                        // r88: bit-identical but slower (B1 4K 216.7 -> 221.0 us, B1 3K 197.7 -> 205.2: the L1 samples
                        // cost more than the LDM quickselect of <= 1024 keys). Off.
                        // samples / fallback bins in the hist area's first 2 KB (L1, free here: msg is at hist + 2048
                        // and already sent); lbuf holds the up to 1024 keys (no room for the bins, QSA_LDMSEL off)
                        bool miss = false;
                        Tq = qsa_select_fr(a, tot, TOPK, reinterpret_cast<uint32_t*>(hist), gt, eq, miss);
                        if (miss) {
                            stamp<cb_ts>(53);
                        }
                    } else if (QSA_LDMSEL && QSA_LDM && tot >= TOPK) {
                        Tq = qsa_select_ldm(a, tot, TOPK, lbuf + 1024, gt, eq);
                    } else {
                        Tq = tot >= TOPK ? qsa_kth_largest(a, tot, TOPK) : 0;
                        for (uint32_t e = 0; e < tot; e++) {
                            gt += a[e] > Tq ? 1 : 0;
                            eq += a[e] == Tq ? 1 : 0;
                        }
                    }
                }
                stamp<cb_ts>(30);
                volatile tt_l1_ptr uint32_t* rm = p32(rmsg);
                rm[0] = (QSA_TIECAP && tot >= TOPK && gt + eq > TOPK) ? 2 : 1;
                rm[1] = Tq;
                rm[2] = 0;
                rm[3] = TOPK - gt;
                grp_send(rmsg, 16, res, s_cr, c.u * c.G, c.G);
            }
            wait_sem(s_cr, 1);
            invalidate_l1_cache();
            T = p32(res)[1];
            tie = p32(res)[0] == 2;
            allowed = p32(res)[3];
            rounds = 1;
            stamp<cb_ts>(31);
        }
        // sampled gather select (QSA_SGSEL; G > RS, nb > 1024, <= 271 keys per core: B=1 up to ~44K, B=2 ~21K):
        // message rounds of the gather select instead of the radix's 4 two-level rounds. Round 1: every core sends
        // its keys at blocks b % st == 0 (st: the power of 2 with <= 1024 samples); the leader returns T0 = the
        // rk-th largest sample (about 1.5 TOPK keys expected >= T0). Round 2: every core sends its keys >= T0, the
        // leader selects the TOPK-th largest of those (exact: with at least TOPK keys >= T0 the top TOPK are among
        // them). Fallbacks on the leader: fewer than TOPK collected -> round 3 with T0 = 0 (all valid keys); more
        // than 1024 collected -> 128-bin histogram passes over the mailboxes narrow the key range until the keys in
        // it fit local memory. res[0]: 3 = send the keys >= res[1], 1 = final, 2 = final with ties to cap.
        // local memory: up to SG_CAP keys at lbuf, the 128 histogram bins at lbuf + SG_CAP (lbuf stays 1024 words:
        // the BRISC stack margin, see lbuf)
        constexpr uint32_t SG_CAP = 896;
        // r69 (bit-identical): B1 32K 269.4 -> 260.6 us, B2 16K 286.5 -> 276.6; slower at nb 2048 (B1 8K 234 -> 251,
        // B4 8K 288 -> 292): used past nb 4096
        const bool sgsel = QSA_SGSEL && QSA_LDM && c.G > RS && !gsel && c.nb > 4096 && nown_grp * 16 <= 271;
        if (sgsel) {
            const uint32_t* const kp = KP;
            const uint32_t nkeys = NK;
            uint32_t lst = 0;
            while (((c.nb - 1) >> lst) >= SG_CAP) {  // ceil(nb / 2^lst) <= SG_CAP samples
                lst++;
            }
            const uint32_t smask = (1u << lst) - 1;
            uint32_t n = 0;
            if constexpr (QSA_STREAM) {  // candidates in index order (no compaction: nown * 16 <= 271 < SCAP)
                for (uint32_t e = 0; e < nk; e++) {
                    const uint32_t x = ci[e], b = (c.j + (x >> 4) * c.G) * 16 + (x & 15);
                    if ((b & smask) == 0) {
                        p32(msg)[1 + n++] = ck[e];
                    }
                }
            } else {
                for (uint32_t k = 0; k < c.nown; k++) {
                    const uint32_t b0 = (c.j + k * c.G) * 16;
                    for (uint32_t i = 0; i < 16; i++) {
                        const uint32_t b = b0 + i;
                        if (b < c.nb && (b & smask) == 0) {
                            p32(msg)[1 + n++] = kp[k * 16 + i];
                        }
                    }
                }
            }
            p32(msg)[0] = n;
            send_to(msg, ((n + 1) * 4 + 15) / 16 * 16, lx, ly, mb + c.j * 1088, s_ld);
            stamp<cb_ts>(28);
            uint32_t nr = 0, T0 = 0;
            for (;;) {
                nr++;
                if (c.leader) {
                    wait_sem(s_ld, nr * c.G);
                    invalidate_l1_cache();
                    if (nr == 1) {
                        stamp<cb_ts>(29);
                    }
                    if (nr == 2) {
                        stamp<cb_ts>(51);  // round-2 lists all in
                    }
                    uint32_t tot = 0;
                    for (uint32_t s2 = 0; s2 < c.G; s2++) {
                        tot += p32(XOA("mb") + s2 * 1088)[0];
                    }
                    // k-th largest over the mailbox lists; gt / eq as qsa_select_ldm
                    auto sel_lists = [&](uint32_t k, uint32_t& gt, uint32_t& eq) -> uint32_t {
                        uint32_t* const h = lbuf + SG_CAP;
                        uint32_t lo = 0, hi = 0x7FFFFFFFu, nin = tot;
                        gt = 0;
                        eq = 0;
                        while (nin > SG_CAP && hi > lo) {
                            uint32_t sh = 0;
                            while (((hi - lo) >> sh) >= 128) {
                                sh++;
                            }
                            for (uint32_t b = 0; b < 128; b++) {
                                h[b] = 0;
                            }
                            uint32_t above = 0;
                            for (uint32_t s2 = 0; s2 < c.G; s2++) {
                                const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                                const uint32_t ns = lp[0];
                                for (uint32_t e = 0; e < ns; e++) {
                                    const uint32_t v = lp[1 + e];
                                    if (v > hi) {
                                        above++;
                                    } else if (v >= lo) {
                                        h[(v - lo) >> sh]++;
                                    }
                                }
                            }
                            (void)above;  // == gt: counted in earlier passes
                            uint32_t cum = 0, b = 127;
                            while (cum + h[b] < k) {  // the in-range keys sum to nin >= k
                                cum += h[b];
                                b--;
                            }
                            k -= cum;
                            gt += cum;
                            nin = h[b];
                            const uint32_t nlo = lo + (b << sh), top = nlo + ((1u << sh) - 1);
                            hi = top < hi ? top : hi;
                            lo = nlo;
                        }
                        if (hi == lo) {
                            eq = nin;
                            return lo;
                        }
                        uint32_t m = 0;
                        for (uint32_t s2 = 0; s2 < c.G; s2++) {
                            const uint32_t* const lp = reinterpret_cast<const uint32_t*>(XOA("mb") + s2 * 1088);
                            const uint32_t ns = lp[0];
                            if (lo == 0 && hi == 0x7FFFFFFFu) {  // all keys in range (no pass ran)
                                uint32_t e = 0;
                                for (; e + 4 <= ns; e += 4) {
                                    const uint32_t v0 = lp[1 + e], v1 = lp[2 + e], v2 = lp[3 + e], v3 = lp[4 + e];
                                    lbuf[m] = v0;
                                    lbuf[m + 1] = v1;
                                    lbuf[m + 2] = v2;
                                    lbuf[m + 3] = v3;
                                    m += 4;
                                }
                                for (; e < ns; e++) {
                                    lbuf[m++] = lp[1 + e];
                                }
                            } else {
                                for (uint32_t e = 0; e < ns; e++) {
                                    const uint32_t v = lp[1 + e];
                                    if (v >= lo && v <= hi) {
                                        lbuf[m++] = v;
                                    }
                                }
                            }
                        }
                        uint32_t g2 = 0, e2 = 0;
                        uint32_t Tq;
                        if constexpr (QSA_FRSEL) {
                            bool miss = false;
                            Tq = qsa_select_fr(lbuf, m, k, lbuf + SG_CAP, g2, e2, miss);
                            if (miss) {
                                stamp<cb_ts>(53);
                            }
                        } else {
                            Tq = qsa_select_ldm(lbuf, m, k, lbuf + SG_CAP, g2, e2);
                        }
                        gt += g2;
                        eq = e2;
                        return Tq;
                    };
                    volatile tt_l1_ptr uint32_t* rm = p32(rmsg);
                    if (nr == 1) {  // samples: T0
                        const uint32_t rk = (TOPK * 3 / 2) / (1u << lst) + 1;
                        uint32_t g0 = 0, e0 = 0;
                        T0 = tot > rk ? sel_lists(rk, g0, e0) : 0;
                        rm[0] = 3;
                        rm[1] = T0;
                        stamp<cb_ts>(50);                // round-1 threshold
                    } else if (tot < TOPK && T0 != 0) {  // sample overshot: all valid keys
                        T0 = 0;
                        rm[0] = 3;
                        rm[1] = 0;
                    } else {
                        uint32_t gt = 0, eq = 0, Tq = 0;
                        if (tot >= TOPK) {
                            Tq = sel_lists(TOPK, gt, eq);
                        }
                        stamp<cb_ts>(30);
                        rm[0] = (QSA_TIECAP && tot >= TOPK && gt + eq > TOPK) ? 2 : 1;
                        rm[1] = Tq;
                        rm[3] = TOPK - gt;
                    }
                    rm[2] = 0;
                    grp_send(rmsg, 16, res, s_cr, c.u * c.G, c.G);
                }
                wait_sem(s_cr, nr);
                invalidate_l1_cache();
                if (p32(res)[0] != 3) {
                    break;
                }
                const uint32_t t0 = p32(res)[1];
                if (nr == 1) {
                    stamp<cb_ts>(52);  // round-1 result in (member)
                }
                n = 0;
                for (uint32_t i = 0; i < nkeys; i++) {
                    const uint32_t key = kp[i];
                    // INVALID_KEY (0xFFFFFFFF) is the largest uint32: excluded by the != test
                    if (key >= t0 && key != INVALID_KEY) {
                        p32(msg)[1 + n++] = key;
                    }
                }
                p32(msg)[0] = n;
                send_to(msg, ((n + 1) * 4 + 15) / 16 * 16, lx, ly, mb + c.j * 1088, s_ld);
            }
            T = p32(res)[1];
            tie = p32(res)[0] == 2;
            allowed = p32(res)[3];
            rounds = nr;
            stamp<cb_ts>(31);
        }
        // local select (QSA_LSEL, G == 1, i.e. B >= 22): a threshold T0 from a strided sample (about 1.5 TOPK keys
        // expected above it), one pass collecting the keys >= T0, quickselect of the TOPK-th largest among those
        // (exact: every key of the top TOPK is >= T0 whenever at least TOPK keys were collected; else all valid keys
        // are collected). Same selected set {key >= T} as the radix. r49/r50: the 11-bit histogram pass alone took
        // 209 us for 8192 keys (dependent L1 read-modify-writes), the radix 407 us.
        // r51 (bit-identical to the radix): B=32 32K 1704 -> 1439 us (select 414 -> 160 us incl. the test's debug
        // score dump), B=24 16K 1228 -> 1133; at nb <= 2048 (B=32 4K) no gain over the radix, which stays there.
        const bool lsel = QSA_LSEL && !QSA_STREAM && c.G == 1 && !gsel && c.nown * 16 > 2048;
        // QSA_STREAM, G == 1: the buffer compacted to the top TOPK is the selection (in index order)
        const bool ssel = QSA_STREAM && c.G == 1;
        bool list_done = false;
        if (ssel) {  // the selection list straight from the window select (no compaction pass)
            uint32_t* const sl = reinterpret_cast<uint32_t*>(DMA("cand"));
            uint32_t n = 0;
            if (nk > TOPK) {
                uint32_t gt = 0;
                T = wsel(gt);
                stamp<cb_ts>(29);
                uint32_t quota = TOPK - gt;
                // keys > T and the earliest == T, in window order
                const uint32_t TT = T;
                if (wn) {  // the collected keys (wcd, in order) and their block indices (wix); sl = wcd: n <= q2
                    const uint32_t* const cd = wcd;
                    const uint32_t* const ix = wix;
                    const uint32_t nw = wn;
                    for (uint32_t q2 = 0; q2 < nw; q2++) {
                        const uint32_t v = cd[q2];
                        if (v > TT || (v == TT && quota)) {
                            quota -= v == TT ? 1 : 0;
                            sl[n++] = ix[q2];
                        }
                    }
                } else {
                    const uint32_t* const kk = ck;
                    const uint16_t* const ki = ci;
                    const uint32_t nn = nk;
                    for (uint32_t e = 0; e < nn; e++) {
                        const uint32_t v = kk[e];
                        if (v > TT || (v == TT && quota)) {
                            quota -= v == TT ? 1 : 0;
                            sl[n++] = ki[e];
                        }
                    }
                }
            } else {
                T = 0;  // at most TOPK valid keys: all selected
                for (uint32_t e = 0; e < nk; e++) {
                    sl[n++] = ci[e];
                }
            }
            plist_n = n;
            list_done = true;
            rounds = 1;
            stamp<cb_ts>(31);
        }
        if (lsel) {
            const uint32_t* const kp = reinterpret_cast<const uint32_t*>(keys);
            const uint32_t nkeys = c.nown * 16;
            uint32_t T0 = 0;
            if (nkeys > 2048) {
                const uint32_t st = (nkeys + 1023) / 1024;  // <= 1024 samples
                uint32_t* const sp = QSA_LDM ? lb : cand;
                uint32_t ns = 0;
                for (uint32_t i = 0; i < nkeys; i += st) {
                    const uint32_t key = kp[i];
                    if (key != INVALID_KEY) {
                        sp[ns++] = key;
                    }
                }
                const uint32_t rk = (TOPK * 3 / 2) / st + 1;
                if (ns > rk) {
                    if (QSA_LDMSEL && QSA_LDM) {
                        uint32_t g0 = 0, e0 = 0;
                        T0 = qsa_select_ldm(sp, ns, rk, lbuf + 1024, g0, e0);
                    } else {
                        T0 = qsa_kth_largest(sp, ns, rk);
                    }
                }
            }
            stamp<cb_ts>(28);
            uint32_t* const ix = reinterpret_cast<uint32_t*>(hist);  // candidate key indices (first 2048), in order
            for (uint32_t i = 0; i < nkeys; i += 4) {  // nkeys is a multiple of 16
                const uint32_t k0 = kp[i], k1 = kp[i + 1], k2 = kp[i + 2], k3 = kp[i + 3];
                // INVALID_KEY (0xFFFFFFFF) is the largest uint32: excluded by the != test
                if (k0 >= T0 && k0 != INVALID_KEY) {
                    ix[ncand & 2047] = i;
                    cand[ncand++] = k0;
                }
                if (k1 >= T0 && k1 != INVALID_KEY) {
                    ix[ncand & 2047] = i + 1;
                    cand[ncand++] = k1;
                }
                if (k2 >= T0 && k2 != INVALID_KEY) {
                    ix[ncand & 2047] = i + 2;
                    cand[ncand++] = k2;
                }
                if (k3 >= T0 && k3 != INVALID_KEY) {
                    ix[ncand & 2047] = i + 3;
                    cand[ncand++] = k3;
                }
            }
            nidx = ncand <= 2048 ? ncand : 0;
            if (ncand < need && T0 != 0) {  // sample overshot: all valid keys
                ncand = 0;
                nidx = 0;
                for (uint32_t i = 0; i < nkeys; i++) {
                    if (kp[i] != INVALID_KEY) {
                        cand[ncand++] = kp[i];
                    }
                }
            }
            uint32_t* qa = cand;
            if (QSA_LDM && ncand <= 1024) {
                for (uint32_t e = 0; e < ncand; e++) {
                    lb[e] = cand[e];
                }
                qa = lb;
            }
            stamp<cb_ts>(29);
            if (QSA_LDMSEL && QSA_LDM && qa == lb && ncand >= need) {
                uint32_t gt = 0, eq = 0;
                T = qsa_select_ldm(qa, ncand, need, lbuf + 1024, gt, eq);
                tie = QSA_TIECAP && gt + eq > TOPK;
                allowed = TOPK - gt;
            } else {
                T = ncand >= need ? qsa_kth_largest(qa, ncand, need) : 0;
                if (QSA_TIECAP && ncand >= need) {
                    uint32_t gt = 0, eq = 0;
                    for (uint32_t e = 0; e < ncand; e++) {
                        gt += qa[e] > T ? 1 : 0;
                        eq += qa[e] == T ? 1 : 0;
                    }
                    tie = gt + eq > TOPK;
                    allowed = TOPK - gt;
                }
            }
            rounds = 1;
            stamp<cb_ts>(31);
        }
        for (uint32_t r = 0; r < ((gsel || lsel || sgsel || ssel) ? 0u : 4u); r++) {
            const uint32_t sh = SH[r], w = W[r], hi = sh + w, mask = (1u << w) - 1;
            for (uint32_t i = 0; i <= mask; i++) {
                hp[i] = 0;
            }
            if (r == 0) {
                const uint32_t* const kp = KP;
                const uint32_t nkeys = NK;
                for (uint32_t i = 0; i < nkeys; i++) {
                    const uint32_t key = kp[i];
                    if (key != INVALID_KEY) {
                        hp[key >> sh]++;
                        cand[ncand++] = key;
                    }
                }
            } else {
                uint32_t n2 = 0;
                for (uint32_t i = 0; i < ncand; i++) {
                    const uint32_t key = cand[i];
                    if ((key >> hi) == prefix) {
                        hp[(key >> sh) & mask]++;
                        cand[n2++] = key;
                    }
                }
                ncand = n2;
            }
            uint32_t dn = 1, Tn = 0;
            uint32_t a_hist =
                reinterpret_cast<uint32_t>(hp);  // dense group histogram on the deciding core (the leader)
            if (c.G > 1) {
                const uint32_t nbytes = compress(reinterpret_cast<uint32_t>(hp), mask + 1, msg);
                if (two) {
                    send_to(msg, nbytes, att_x(sl_a), att_y(sl_a), smb_r + (c.j - sl_j) * 1088, s_sub);
                    if (c.j == sl_j) {  // sub-leader: dense merge of its members, sparse list -> leader
                        wait_sem(s_sub, nmem * (r + 1));
                        invalidate_l1_cache();
                        merge(acc, mask + 1, smb_l, nmem, 1088);
                        const uint32_t nb2 = compress(acc, mask + 1, msg2);
                        send_to(msg2, nb2, lx, ly, mb + q * 1088, s_ld);
                    }
                } else {
                    send_to(msg, nbytes, lx, ly, mb + c.j * 1088, s_ld);
                }
                stamp<cb_ts>(28 + 4 * r);
                if (c.leader) {
                    wait_sem(s_ld, nlists * (r + 1));
                    invalidate_l1_cache();
                    stamp<cb_ts>(29 + 4 * r);
                    merge(acc, mask + 1, XOA("mb"), nlists, 1088);
                    a_hist = acc;
                }
            }
            if (c.leader) {
                uint32_t cum = 0;
                bool found = false;
                for (int32_t bin = (int32_t)mask; bin >= 0; bin--) {
                    const uint32_t cnt = p32(a_hist)[bin];
                    if (cum + cnt >= need) {
                        need -= cum;
                        prefix = (prefix << w) | (uint32_t)bin;
                        // r == 3: the bin holds keys equal to T in all 31 bits; more of them than `need` are ties
                        dn = cnt == need ? 1 : (r == 3 ? ((QSA_TIECAP && cnt > need) ? 2 : 1) : 0);
                        Tn = prefix << sh;
                        found = true;
                        break;
                    }
                    cum += cnt;
                }
                if (!found) {
                    dn = 1;
                    Tn = 0;
                }
                stamp<cb_ts>(30 + 4 * r);
                if (c.G > 1) {
                    volatile tt_l1_ptr uint32_t* rm = p32(rmsg);
                    rm[0] = dn;
                    rm[1] = Tn;
                    rm[2] = prefix;
                    rm[3] = need;
                    grp_send(rmsg, 16, res, s_cr, c.u * c.G, c.G);
                }
            }
            if (c.G > 1) {
                wait_sem(s_cr, r + 1);
                invalidate_l1_cache();
                dn = p32(res)[0];
                Tn = p32(res)[1];
                prefix = p32(res)[2];
                need = p32(res)[3];
            }
            stamp<cb_ts>(31 + 4 * r);
            rounds = r + 1;
            T = Tn;
            if (dn) {
                tie = dn == 2;
                allowed = need;
                break;
            }
        }
        if (gsel) {
            ld_radix = c.G;
            cr_radix = 1;
        } else if (sgsel) {
            ld_radix = rounds * c.G;
            cr_radix = rounds;
        } else if (c.G > 1) {
            ld_radix = rounds * nlists;
            cr_radix = rounds;
        }
        if (tie) {  // keep exactly TOPK: every key > T, the first `quota` keys == T in (core j, block) order
            uint32_t* const kp = KP;
            const uint32_t nkeys = NK;
            uint32_t quota = allowed;
            if (c.G > 1) {  // tie counts -> leader, quotas in core order -> group
                uint32_t eq = 0;
                for (uint32_t i = 0; i < nkeys; i++) {
                    eq += kp[i] == T ? 1 : 0;
                }
                p32(msg)[0] = eq;
                send_to(msg, 16, lx, ly, mb + c.j * 1088, s_ld);
                const uint32_t qa = hist + 6144, qd = hist + 7168;
                if (c.leader) {
                    wait_sem(s_ld, ld_radix + c.G);
                    invalidate_l1_cache();
                    uint32_t rem = allowed;
                    for (uint32_t s2 = 0; s2 < c.G; s2++) {
                        const uint32_t e = p32(XOA("mb") + s2 * 1088)[0];
                        const uint32_t q2 = e < rem ? e : rem;
                        p32(qa)[s2] = q2;
                        rem -= q2;
                    }
                    grp_send(qa, (c.G * 4 + 15) / 16 * 16, qd, s_cr, c.u * c.G, c.G);
                }
                wait_sem(s_cr, cr_radix + 1);
                invalidate_l1_cache();
                quota = p32(qd)[c.j];
                ld_radix += c.G;
                cr_radix += 1;
            }
            if (nidx) {  // local select: the keys >= T are among the collected candidates (indices in order)
                const uint32_t* const ix = reinterpret_cast<const uint32_t*>(hist);
                for (uint32_t e = 0; e < nidx; e++) {
                    const uint32_t i = ix[e];
                    if (kp[i] == T) {
                        if (quota) {
                            quota--;
                        } else {
                            kp[i] = INVALID_KEY;
                        }
                    }
                }
            } else {
                for (uint32_t i = 0; i < nkeys; i++) {
                    if (kp[i] == T) {
                        if (quota) {
                            quota--;
                        } else {
                            kp[i] = INVALID_KEY;
                        }
                    }
                }
            }
            if (!QSA_STREAM && CA(A_DBGS)) {  // debug: the scores the plan uses
                const InterleavedAddrGen<true> gd{.bank_base_address = CA(A_DBGS), .page_size = CA(A_DBGSW)};
                for (uint32_t k = 0; k < c.nown; k++) {
                    noc_async_write(keys + k * 64, gd.get_noc_addr(c.u) + (c.j + k * c.G) * 64, 64);
                }
                noc_async_write_barrier();
            }
        }
        // QSA_PLIST: the selected key indices for the chunk plans (into the cand area: its keys are no longer needed).
        // The local select's candidate indices (hist area) hold every key >= T, in order; after the tie cap
        // demotion the selected set is {key >= T, != INVALID_KEY} among them.
        if (QSA_STREAM) {  // the selected candidates, in index order
            uint32_t* const sl = reinterpret_cast<uint32_t*>(DMA("cand"));
            uint32_t n = plist_n;
            if (!list_done) {
                for (uint32_t e = 0; e < nk; e++) {
                    const uint32_t key = ck[e];
                    if (key != INVALID_KEY && key >= T) {
                        sl[n++] = ci[e];
                    }
                }
                plist_n = n;
            }
            if (CA(A_DBGM)) {  // debug: selected-block mask rows of the owned pages
                const InterleavedAddrGen<true> gd{.bank_base_address = CA(A_DBGM), .page_size = CA(A_DBGSW)};
                uint32_t e = 0;
                for (uint32_t k = 0; k < c.nown; k++) {  // 64 B rows through 32 slots of msg (2 KB), one barrier per 32
                    const uint32_t row = msg + (k % 32) * 64;
                    for (uint32_t i = 0; i < 16; i++) {
                        const bool on = e < n && sl[e] == k * 16 + i;
                        p32(row)[i] = on ? 1 : 0;
                        e += on ? 1 : 0;
                    }
                    noc_async_write(row, gd.get_noc_addr(c.u) + (c.j + k * c.G) * 64, 64);
                    if (k % 32 == 31) {
                        noc_async_write_barrier();
                    }
                }
                noc_async_write_barrier();
            }
        } else if (QSA_PLIST && lsel && nidx) {
            const uint32_t* const ix = reinterpret_cast<const uint32_t*>(hist);
            const uint32_t* const kp = reinterpret_cast<const uint32_t*>(keys);
            uint32_t* const sl = reinterpret_cast<uint32_t*>(DMA("cand"));
            uint32_t n = 0;
            for (uint32_t e = 0; e < nidx; e++) {
                const uint32_t i = ix[e];
                const uint32_t key = kp[i];
                if (key != INVALID_KEY && key >= T) {
                    sl[n++] = i;
                }
            }
            plist_n = n;
        }
        all = 0;
        if (c.leader && CA(A_DBGT)) {
            p32(msg)[0] = T;
            p32(msg)[1] = rounds;
            p32(msg)[2] = QSA_STREAM;  // the test reads the selection from the A_DBGM mask
            p32(msg)[3] = ncomp_dbg;   // candidate-buffer compactions (the leader's)
            const InterleavedAddrGen<true> gd{.bank_base_address = CA(A_DBGT), .page_size = 64};
            noc_async_write(msg, gd.get_noc_addr(c.u), 64);
            noc_async_write_barrier();
        }
    }
    fl[F_T] = T;
    fl[F_ALL] = all;
    fl[F_ROUNDS] = rounds;
    fl[F_NL] = plist_n;
    flag_set(SEM_FSEL);
    stamp<cb_ts>(21);
    // V chunks (same plan as NCRISC's K chunks)
    Plan pl{c, all, T, keys, pt, DMA("cand"), plist_n, QSA_STREAM && !all};
    const uint32_t vc = CA(A_VC);
    const uint32_t tail_tr = (c.pos % 64) / 32;
    bool open = false;
    auto wait_tail = [&](uint32_t p, uint32_t tr) {
        if (c.tail && p == c.tp && tr == tail_tr) {
            flag_wait(SEM_FTAIL);
        }
    };
    RunGather rg;
    KvProf pf;
    const uint64_t pf0 = QSA_KVPROF ? get_timestamp() : 0;
    pl.run(
        [&](uint32_t p, uint32_t tr) {
            wait_tail(p, tr);
            pf.beg();
            cb_reserve_back(cb_v, 8);
            pf.end(0);
            gather_full(vc, p32(pt)[p], tr, get_write_ptr(cb_v));
            pf.beg();
            noc_async_read_barrier();
            pf.end(1);
            cb_push_back(cb_v, 8);
        },
        [&](uint32_t p, uint32_t tr, uint32_t i, uint32_t slot, uint32_t nv) {
            wait_tail(p, tr);
            if (!open) {
                pf.beg();
                cb_reserve_back(cb_v, 8);
                pf.end(0);
                open = true;
            }
            pf.beg();
            rg.add(vc, p32(pt)[p], tr, i, slot, get_write_ptr(cb_v), nv);
            pf.end(2);
        },
        [&](uint32_t ns) {
            if (!open) {
                pf.beg();
                cb_reserve_back(cb_v, 8);
                pf.end(0);
            }
            pf.beg();
            rg.flush();
            zero_slots(get_write_ptr(cb_v), ns);
            pf.end(3);
            pf.beg();
            kv_barrier();
            pf.end(1);
            pf.beg();
            cb_push_back(cb_v, 8);
            pf.end(3);
            open = false;
        });
    if constexpr (QSA_KVPROF) {
        pf.t[4] = get_timestamp() - pf0;
        pf.write<cb_ts>();
    }
    stamp<cb_ts>(22);
    // max exchange: local m (rows 0..7 of face 0) -> leader slot j; leader computes M and sends it to the group
    cb_wait_front(cb_mloc, 1);
    send_to(get_read_ptr(cb_mloc), 512, lx, ly, raddr(XOOFF("mg")) + c.j * 512, s_ld);
    if (c.leader) {
        wait_sem(s_ld, ld_radix + c.G);
        invalidate_l1_cache();
        const uint32_t mg = XOA("mg"), out = DMA("hist");
        for (uint32_t h = 0; h < 8; h++) {
            uint32_t best = p32(mg + h * 64)[0];
            for (uint32_t s = 1; s < c.G; s++) {
                const uint32_t v = p32(mg + s * 512 + h * 64)[0];
                if (qsa::fkey(v) > qsa::fkey(best)) {
                    best = v;
                }
            }
            for (uint32_t col = 0; col < 16; col++) {
                p32(out + h * 64 + col * 4)[0] = best;
            }
        }
        grp_send(out, 512, raddr(NCT("off_M")), s_cr, c.u * c.G, c.G);
    }
    wait_sem(s_cr, cr_radix + 1);
    cb_reserve_back(cb_M, 1);
    cb_push_back(cb_M, 1);
    stamp<cb_ts>(23);
    // partials -> leader fold slots (tile-set t = j / 4, row group k = j % 4)
    cb_wait_front(cb_ob, 9);
    {
        const uint32_t t = c.j / 4, k = c.j % 4;
        const uint32_t xo = raddr(NCT("off_xo"));
        const uint32_t ob = get_read_ptr(cb_ob);
        for (uint32_t d = 0; d < 9; d++) {
            const uint32_t dst = xo + (t * 9 + d) * 2048 + qsa::row_off16(8 * k);
            noc_async_write(ob + d * 2048, get_noc_addr(lx, ly, dst), 256);
            noc_async_write(ob + d * 2048 + 512, get_noc_addr(lx, ly, dst + 512), 256);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lx, ly, s_ld), 1);
        noc_async_atomic_barrier();
    }
    stamp<cb_ts>(24);
    if (c.leader) {
        wait_sem(s_ld, ld_radix + 2 * c.G);
        stamp<cb_ts>(54);  // all partials in (profiling split: wait / fold)
        cb_reserve_back(cb_xo, c.nt * 9);
        cb_push_back(cb_xo, c.nt * 9);
        // final rows (heads in rows, bf16) -> hub of tiles: row h of tile d -> row u of tile h * 8 + d
        cb_wait_front(cb_out, 8);
        const uint32_t hx = CA(A_HUB), hy = CA(A_HUB + 1), of = raddr(NCT("off_of"));
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < 8; h++) {
            for (uint32_t d = 0; d < 8; d++) {
                const uint32_t so = src + d * 2048 + qsa::row_off16(h);
                const uint32_t dofs = of + (h * 8 + d) * 2048 + qsa::row_off16(c.u);
                noc_async_write(so, get_noc_addr(hx, hy, dofs), 32);
                noc_async_write(so + 512, get_noc_addr(hx, hy, dofs + 512), 32);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_OF2)), 1);
        noc_async_atomic_barrier();
        stamp<cb_ts>(25);
    }
    att_dump(c.a);
}
#endif

#if defined(TRISC)
template <uint32_t cb_a, uint32_t cb_w, uint32_t cb_o>
ALWI void mm_cols(uint32_t nt) {
    cb_wait_front(cb_a, 64);
    cb_wait_front(cb_w, nt * 64);
    cfg_mm(cb_a, cb_w, cb_o);
    matmul_init(cb_a, cb_w);
    for (uint32_t i = 0; i < nt; i++) {
        cb_reserve_back(cb_o, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 64; k++) {
            matmul_tiles(cb_a, cb_w, k, i * 64 + k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_o, 0);
        tile_regs_release();
        cb_push_back(cb_o, 1);
    }
}

// ys = yp + rr (bf16 partials -> fp32); hn_s = x_s + ys * inj_s[col 0], with x exact (unpacked to DEST as fp32)
// and the add on the SFPU: the hyper state stays fp32 end to end (same as gdn_layer.cpp).
ALWI void combine() {
    cb_wait_front(cb_yp, 1);
    cb_wait_front(cb_rr, 1);
    cb_reserve_back(cb_ys, 1);
    cfg_bin(cb_yp, cb_rr, cb_ys);
    add_init(cb_yp, cb_rr);
    tile_regs_acquire();
    add_tiles(cb_yp, cb_rr, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_ys, 0);
    tile_regs_release();
    cb_push_back(cb_ys, 1);

    cb_wait_front(cb_ys, 1);
    cb_wait_front(cb_inj, 4);
    cb_wait_front(cb_xe, 4);
    cb_reserve_back(cb_hn, 4);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        cfg_un(cb_xe, cb_hn);
        copy_init(cb_xe);
        copy_tile(cb_xe, s, 0);
        cfg_bin(cb_ys, cb_inj, cb_hn);
        mul_bcast_cols_init(cb_ys, cb_inj);
        mul_tiles_bcast_cols(cb_ys, cb_inj, 0, s, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hn, s);
        tile_regs_release();
    }
    cb_push_back(cb_hn, 4);
}

ALWI void att_trisc(uint32_t eps_bits) {
    cb_wait_front(cb_ctl, 1);
    const uint32_t valid = read_tile_value(cb_ctl, 0, C_VALID);
    if (!valid) {
        return;
    }
    const uint32_t sparse = read_tile_value(cb_ctl, 0, C_SPARSE), npairs = read_tile_value(cb_ctl, 0, C_NPAIRS),
                   tail = read_tile_value(cb_ctl, 0, C_TAIL), comp = read_tile_value(cb_ctl, 0, C_COMP),
                   leader = read_tile_value(cb_ctl, 0, C_LEADER), nt = read_tile_value(cb_ctl, 0, C_NT);
    cb_wait_front(cb_qc, NQC);
    cb_wait_front(cb_anw, 24);
    cb_wait_front(cb_cs, 8);
    constexpr uint32_t M256 = 0x3b800000u, M128 = 0x3c000000u, P16 = 0x3d800000u, PI = 0x3db504f3u;
    norm_rope(cb_gq, 8, cb_anw, 0, cb_cs, 0, cb_qc, cb_asq, cb_w2, cb_atmp, cb_q, M256, eps_bits, P16);
    norm_rope(cb_gq, 4, cb_anw, 16, cb_cs, 0, cb_qc, cb_asq, cb_w2, cb_atmp, cb_iq, M128, eps_bits, PI);
#if QSA_TAILLATE
    // tail: the compressed key first (the scan buffer waits for it), the K row after the scores (only the late K rmw
    // and the tail chunk need it)
    if (tail && comp) {
        comp_mean(cb_raw4, cb_qc, cb_ct);
        norm_rope(cb_ct, 4, cb_anw, 20, cb_cs, 4, cb_qc, cb_asq, cb_w2, cb_atmp, cb_cn, M128, eps_bits, 0);
    }
    if (sparse) {
        scores(cb_iq, cb_c, cb_qc, cb_w1, cb_sc, npairs);
    }
    if (tail) {
        norm_rope(cb_gq, 8, cb_anw, 8, cb_cs, 0, cb_qc, cb_asq, cb_w2, cb_atmp, cb_kn, M256, eps_bits, 0);
    }
#else
    if (tail) {
        norm_rope(cb_gq, 8, cb_anw, 8, cb_cs, 0, cb_qc, cb_asq, cb_w2, cb_atmp, cb_kn, M256, eps_bits, 0);
        if (comp) {
            comp_mean(cb_raw4, cb_qc, cb_ct);
            norm_rope(cb_ct, 4, cb_anw, 20, cb_cs, 4, cb_qc, cb_asq, cb_w2, cb_atmp, cb_cn, M128, eps_bits, 0);
        }
    }
    if (sparse) {
        scores(cb_iq, cb_c, cb_qc, cb_w1, cb_sc, npairs);
    }
#endif
    cb_wait_front(cb_ctl, 2);
    const uint32_t nch = read_tile_value(cb_ctl, 1, 0);
    // running-max staging in a TRISC-only CB (cb_w2, idle during attn): cb_mloc carries only the final m to BRISC,
    // whose cb_wait_front(cb_mloc) would otherwise pass on any staged (intermediate) m and send it to the leader
    attn(cb_q, cb_k, cb_b, cb_v, cb_qc, cb_w1, cb_p, cb_al, cb_m, cb_l, cb_o, cb_w2, nch);
    copy1(cb_m, 0, cb_mloc);
    rescale(cb_m, cb_l, cb_o, cb_M, cb_al, cb_ob);
    if (leader) {
        fold(cb_xo, cb_gq, 0, cb_qc, cb_w2, cb_w1, cb_out, nt);
    }
}
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t idx = get_arg_val<uint32_t>(0);
    const uint32_t B = CA(A_B);
    stamp<cb_ts>(0);
#endif
#if defined(COMPILE_FOR_NCRISC)
    {
        volatile tt_l1_ptr uint64_t* p = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts));
        for (uint32_t i = 0; i < 64; i++) {
            p[192 + i] = get_write_ptr(i);
        }
    }
    const uint32_t nt = proj_nt(idx);
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        cb_reserve_back(cb_x, 4);
        read_pages(CA(A_HIN), cb_x, 0, j, 4, 64);
        cb_reserve_back(cb_nw, 4);
        read_pages(CA(A_HNW), cb_nw, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);
        cb_push_back(cb_nw, 4);
        cb_reserve_back(cb_xe, 4);  // exact fp32 copy of x for the combine
        noc_async_read(get_noc_addr(get_read_ptr(cb_x)), get_write_ptr(cb_xe), 4 * 4096);
        noc_async_read_barrier();
        cb_push_back(cb_xe, 4);
        cb_reserve_back(cb_wd, 36);
        cb_reserve_back(cb_wu, 32);
        // resident HC blob (gdn_layer.RES): the previous program may have left this layer's wd/wu in L1; its tag,
        // 64 B below cb_wd, says whose it is (cleared either way: used once)
        bool hit = false;
        if constexpr (NCT("res")) {
            volatile tt_l1_ptr uint32_t* tag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64);
            hit = CA(A_RES) != 0 && tag[0] == CA(A_RES);
            tag[0] = 0;
        }
        if (!hit) {
            read_blob(CA(A_HWD), cb_wd, 0, get_arg_val<uint32_t>(3), 36);
            read_blob(CA(A_HWD), cb_wu, 0, get_arg_val<uint32_t>(3) + 36 * 8, 32);
        } else {
            stamp<cb_ts>(40);
        }
        // const tiles: multicast by the hub (one DRAM read instead of 64 on the same pages); SEM_R count 1
        wait_sem(get_semaphore(SEM_R), 1);
        cb_reserve_back(cb_hcst, 12);
        cb_push_back(cb_hcst, 12);
        noc_async_read_barrier();
        cb_push_back(cb_wd, 36);
        cb_push_back(cb_wu, 32);
        stamp<cb_ts>(1);
        // HC mix inputs are in: tell the hub; bulk prefetch waits for its go (DRAM priority). The mix semaphores are
        // polled meanwhile, so a leader never holds its group's sum of squares behind the go.
        noc_semaphore_inc(get_noc_addr(CA(A_HUB), CA(A_HUB + 1), get_semaphore(SEM_WR)), 1);
        MixPoll mp;
        while (!MixPoll::ge(SEM_GO, 1)) {
            mp.poll();
        }
        if constexpr (Role::proj) {
            cb_reserve_back(cb_wp, nt * 64);
            read_blob_poll(CA(A_WP), cb_wp, get_arg_val<uint32_t>(4), nt * 64, mp);
        }
        if constexpr (!QSA_WOLATE) {
            cb_reserve_back(cb_wo, 64);
            read_blob_poll(CA(A_WO), cb_wo, get_arg_val<uint32_t>(5), 64, mp);
        }
        while (!mp.done()) {
            mp.poll();
        }
    } else if constexpr (Role::hub) {
        cb_reserve_back(cb_hcst, 12);
        read_pages(CA(A_CST), cb_hcst, 0, 0, 12, 1);
        noc_async_read_barrier();
        cb_push_back(cb_hcst, 12);
        mcast_tiles(
            cb_hcst,
            0,
            12,
            CA(A_HCR),
            CA(A_HCR + 1),
            CA(A_HCR + 2),
            CA(A_HCR + 3),
            CA(A_HCR + 4),
            get_semaphore(SEM_R));
        stamp<cb_ts>(15);
        if constexpr (!QSA_HUBZLATE) {
            // the of gather buffer: rows of absent users stay zero
            qsa::zero_l1(raddr(NCT("off_of")), 64 * 2048);
            noc_async_read_barrier();
        }
    }
    if constexpr (Role::proj && !Role::hc) {
        wait_sem(get_semaphore(SEM_GO), 1);
        cb_reserve_back(cb_wp, nt * 64);
        read_blob(CA(A_WP), cb_wp, 0, get_arg_val<uint32_t>(4), nt * 64);
    }
    if constexpr (Role::proj || Role::hc) {
        read_barrier_both();
        if constexpr (Role::hc && !QSA_WOLATE) {
            cb_push_back(cb_wo, 64);
        }
        if constexpr (Role::proj) {
            cb_push_back(cb_wp, nt * 64);
        }
        stamp<cb_ts>(2);
        if constexpr (Role::hc && QSA_WOLATE) {  // out-proj weights after the projection's (needed after attention)
            cb_reserve_back(cb_wo, 64);
            read_blob(CA(A_WO), cb_wo, 0, get_arg_val<uint32_t>(5), 64);
        }
        wait_sem(get_semaphore(SEM_XF), 1);
        cb_reserve_back(cb_xf, 64);
        cb_push_back(cb_xf, 64);
        stamp<cb_ts>(3);
        if constexpr (Role::hc && QSA_WOLATE) {
            read_barrier_both();
            cb_push_back(cb_wo, 64);
        }
    }
    // resident blob refill (HC cores): the successor's wd/wu into this program's consumed region (TRISC pops it
    // after the mix), at res_at 0: after the projection/out-proj weights are in (DRAM then carries only the
    // attention reads), 1: after the attention output is in (out-proj and all-reduce, DRAM idle). The tag is written
    // after the reads complete, before the exit barrier.
    bool res_filling = false;
    auto res_fill = [&]() {
        if constexpr (NCT("res") && Role::hc) {
            if (CA(A_RES + 1) != 0) {
                cb_reserve_back(cb_wd, 36);
                cb_reserve_back(cb_wu, 32);
                read_blob(CA(A_RES + 2), cb_wd, 0, get_arg_val<uint32_t>(3), 36);
                read_blob(CA(A_RES + 2), cb_wu, 0, get_arg_val<uint32_t>(3) + 36 * 8, 32);
                res_filling = true;
                stamp<cb_ts>(41);
            }
        }
    };
    if constexpr (NCT("res_at") == 0) {
        res_fill();
    }
    if constexpr (Role::red) {  // HC-mix down reducer n = idx - RED0: 64 fp32 partials from the HC cores
        if (idx - RED0 == hc::NT_H) {
            cb_reserve_back(cb_rcs, 12);
            read_pages(CA(A_CST), cb_rcs, 0, 0, 12, 1);
            noc_async_read_barrier();
            cb_push_back(cb_rcs, 12);
        }
        wait_sem(get_semaphore(SEM_DP), 64);
        cb_reserve_back(cb_rdp, 64);
        cb_push_back(cb_rdp, 64);
        stamp<cb_ts>(12);
    }
    if constexpr (Role::att) {
        wait_sem(get_semaphore(SEM_GO), 1);
        att_ncrisc(idx);
    }
    if constexpr (Role::hub) {  // GO (all HC mix weights in) and the leaders' sums of squares, whichever comes first
        bool go = false, ss = false;
        while (!go || !ss) {
            if (!go && MixPoll::ge(SEM_WR, 64)) {
                noc_semaphore_inc_multicast(
                    mc_addr(CA(A_ALLR), CA(A_ALLR + 1), CA(A_ALLR + 2), CA(A_ALLR + 3), get_semaphore(SEM_GO)),
                    1,
                    CA(A_ALLR + 4) - 1);
                noc_async_atomic_barrier();
                stamp<cb_ts>(14);
                go = true;
            }
            if (!ss && MixPoll::ge(SEM_SS, 8)) {
                cb_reserve_back(cb_ssr, 8);
                cb_push_back(cb_ssr, 8);
                stamp<cb_ts>(10);
                ss = true;
            }
        }
        if constexpr (QSA_HUBZLATE) {
            // the of gather buffer (rows of absent users stay zero), after GO: 128 KB of zero reads no longer hold the
            // GO back. The rows arrive after the attention, far later.
            qsa::zero_l1(raddr(NCT("off_of")), 64 * 2048);
            noc_async_read_barrier();
        }
    }
    if constexpr (Role::hc) {
        wait_sem(get_semaphore(SEM_OF), 1);
        cb_reserve_back(cb_of, 64);
        cb_push_back(cb_of, 64);
        stamp<cb_ts>(4);
        if constexpr (NCT("res_at") == 1) {
            res_fill();
        }
        cb_reserve_back(cb_rr, 1);
        hc_recv_packed(get_write_ptr(cb_rr), B, idx, CA(A_RB), CA(A_GSEM));
        cb_push_back(cb_rr, 1);
        stamp<cb_ts>(5);
    }
    if constexpr (Role::hub) {
        wait_sem(get_semaphore(SEM_G), 64);
        stamp<cb_ts>(1);
        fabric_send_packed(B, 0, raddr(NCT("off_gg")), CA(A_RB), CA(A_GSEM), 6);
        stamp<cb_ts>(2);
    }
    noc_async_full_barrier();
    if (res_filling) {
        noc_async_read_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64) = CA(A_RES + 1);
        stamp<cb_ts>(42);
    }
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();  // no NOC transaction may outlive the program (a late ack hangs the next one on this core)
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t s_ss = get_semaphore(SEM_SS), s_dp = get_semaphore(SEM_DP), s_r = get_semaphore(SEM_R),
                   s_h = get_semaphore(SEM_H), s_xf = get_semaphore(SEM_XF), s_of = get_semaphore(SEM_OF),
                   s_g = get_semaphore(SEM_G);
    const uint32_t hub_x = CA(A_HUB), hub_y = CA(A_HUB + 1);
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        const uint32_t lx = get_arg_val<uint32_t>(1), ly = get_arg_val<uint32_t>(2);
        cb_wait_front(cb_ss, 1);
        send_rows(get_read_ptr(cb_ss), 1, lx, ly, raddr(NCT("off_ssr")) + (j % 8) * 4096, s_ss, B);
        stamp<cb_ts>(10);
        if constexpr (Role::leader) {
            cb_wait_front(cb_ssl, 1);
            send_rows(get_read_ptr(cb_ssl), 1, hub_x, hub_y, raddr(NCT("off_ssr")) + (j / 8) * 4096, s_ss, B);
        }
        cb_wait_front(cb_dp, 9);
        {  // down partial tile n -> reducer n, slot j (rows < B); dp_noc 0: own NOC (NCRISC's NOC carries the weights)
            const uint32_t src = get_read_ptr(cb_dp), dst = raddr(NCT("off_rdp")) + j * 4096;
            const uint8_t nc = (NCT("dp_noc") == 1 || (NCT("dp_noc") == 2 && B > 16)) ? 1 - noc_index : noc_index;
            for (uint32_t k = 0; k < hc::NT_D; k++) {
                const uint32_t n = (j + k) % hc::NT_D;
                write_rows_f32(src + n * 4096, core_x(RED0 + n), core_y(RED0 + n), dst, 1, B, nc);
            }
            noc_async_write_barrier(nc);
            noc_async_write_barrier();
            for (uint32_t n = 0; n < hc::NT_D; n++) {
                noc_semaphore_inc(get_noc_addr(core_x(RED0 + n), core_y(RED0 + n), s_dp), 1);
            }
        }
        stamp<cb_ts>(11);
        cb_wait_front(cb_bin, 1);
        send_to(get_read_ptr(cb_bin), 2048, hub_x, hub_y, raddr(NCT("off_xf")) + j * 2048, get_semaphore(SEM_XG));
        write_pages(CA(A_DBGX), cb_bin, 0, j, 1, 1);
        stamp<cb_ts>(1);
    }
    if constexpr (Role::hub) {
        cb_wait_front(cb_r, 4);
        mcast_tiles(cb_r, 0, 4, CA(A_HCR), CA(A_HCR + 1), CA(A_HCR + 2), CA(A_HCR + 3), CA(A_HCR + 4), s_r);
        wait_sem(s_dp, hc::NT_D);  // h tiles 0..7 and the inject tiles, from the reducers
        {
            const uint32_t th = get_tile_size(cb_h), ti = get_tile_size(cb_inj);
            const uint32_t ah = raddr(NCT("off_h")), ai = raddr(NCT("off_inj"));
            const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                           n = CA(A_HCR + 4);
            noc_async_write_multicast(ah, mc_addr(x0, y0, x1, y1, ah), 8 * th, n);
            noc_async_write_multicast(ai, mc_addr(x0, y0, x1, y1, ai), 4 * ti, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_h), 1, n);
            noc_async_atomic_barrier();
        }
        stamp<cb_ts>(1);
        wait_sem(get_semaphore(SEM_XG), 64);
        {
            const uint32_t a = raddr(NCT("off_xf"));
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           n = CA(A_XFR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 64 * 2048, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_xf), 1, n);
            noc_async_atomic_barrier();
        }
        stamp<cb_ts>(3);
        // projection done everywhere -> attention cores may pull their rows
        wait_sem(get_semaphore(SEM_PJ), NPROJ);
        noc_semaphore_inc_multicast(
            mc_addr(CA(A_ATR), CA(A_ATR + 1), CA(A_ATR + 2), CA(A_ATR + 3), get_semaphore(SEM_PR)),
            1,
            CA(A_ATR + 4) - 1);
        noc_async_atomic_barrier();
        stamp<cb_ts>(5);
        // attention output rows of all users -> one multicast to the HC cores
        wait_sem(get_semaphore(SEM_OF2), B);
        {
            const uint32_t a = raddr(NCT("off_of"));
            const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                           n = CA(A_HCR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 64 * 2048, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_of), 1, n);
            noc_async_atomic_barrier();
            const InterleavedAddrGenFast<true> g{
                .bank_base_address = CA(A_DBGO), .page_size = 2048, .data_format = DataFormat::Float16_b};
            for (uint32_t t = 0; t < 64; t++) {
                noc_async_write(a + t * 2048, g.get_noc_addr(t), 2048);
            }
        }
        if (CA(A_ADV)) {
            // every attention core of a valid user has read pos (its leader finished after all its partials);
            // scratch: hub cb_ssr (HC mix reduction buffer, idle by now)
            const InterleavedAddrGen<true> gp{.bank_base_address = CA(A_POS), .page_size = 128};
            const uint32_t pb = get_write_ptr(cb_ssr);
            noc_async_read(gp.get_noc_addr(0), pb, 128);
            read_mask(pb + 256);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t u = 0; u < B; u++) {
                if (p32(pb + 256)[u]) {  // inactive slots keep their position
                    p32(pb)[u] = p32(pb)[u] + 1;
                }
            }
            noc_async_write(pb, gp.get_noc_addr(0), 128);
        }
        stamp<cb_ts>(4);
        wait_sem(s_g, 64);
        fabric_send_packed(B, 1, raddr(NCT("off_gg")), CA(A_RB), CA(A_GSEM), 6);
        stamp<cb_ts>(2);
    }
    if constexpr (Role::proj) {
        cb_wait_front(cb_po, proj_nt(idx));
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(SEM_PJ)), 1);
        noc_async_atomic_barrier();
        stamp<cb_ts>(2);
    }
    if constexpr (Role::red) {  // h tile n (or the 4 inject tiles) -> the hub, which multicasts them to the HC cores
        const uint32_t n = idx - RED0, ntl = n == hc::NT_H ? 4 : 1;
        cb_wait_front(cb_rh, ntl);
        const uint32_t dst = n == hc::NT_H ? raddr(NCT("off_inj")) : raddr(NCT("off_h")) + n * 2048;
        send_to(get_read_ptr(cb_rh), ntl * 2048, hub_x, hub_y, dst, s_dp);
        noc_async_atomic_barrier();
        stamp<cb_ts>(5);
    }
    if constexpr (Role::att) {
        att_brisc(idx);
    }
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        cb_wait_front(cb_yp, 1);
        hc_push_packed(get_read_ptr(cb_yp), B, j, hub_x, hub_y, raddr(NCT("off_gg")), s_g);
        stamp<cb_ts>(3);
        cb_wait_front(cb_hn, 4);
        for (uint32_t s = 0; s < 4; s++) {
            write_pages(CA(A_HOUT), cb_hn, s, s * 64 + j, 1, 1);
        }
        noc_async_write_barrier();
        stamp<cb_ts>(4);
    }
    noc_async_full_barrier();
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();  // no NOC transaction may outlive the program (a late ack hangs the next one on this core)
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t B = get_common_arg_val<uint32_t>(1);
    const uint32_t idx = get_arg_val<uint32_t>(0);
    if constexpr (Role::hc) {
        compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    } else if constexpr (Role::hub) {
        compute_kernel_hw_startup(cb_ssr, cb_ssr, cb_hs);
    } else if constexpr (Role::proj) {
        compute_kernel_hw_startup(cb_xf, cb_wp, cb_po);
    } else if constexpr (Role::att) {
        compute_kernel_hw_startup(cb_gq, cb_gq, cb_asq);
    }
    if constexpr (Role::hc) {
        hc::hc_sumsq<cb_x, cb_hcst, cb_sq, cb_ss>();
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_ssr, 8);
        cb_reserve_back(cb_ssl, 1);
        hc::sum_tiles(cb_ssr, 8, 1, 0, cb_ssl, 0);
        cb_push_back(cb_ssl, 1);
    }
    if constexpr (Role::hub) {
        hc::hub_norm<cb_ssr, cb_hs, cb_hcst, cb_r>(eps_bits);
    }
    if constexpr (Role::hc) {
        hc::hc_normalize<cb_x, cb_r, cb_nw, cb_tmp, cb_xn>();
        hc::hc_down_partial<cb_xn, cb_wd, cb_dp>();
        if constexpr (NCT("res")) {
            cb_pop_front(cb_wd, 36);  // frees the region for the resident-blob refill (NCRISC res_fill)
        }
    }
    if constexpr (Role::red) {
        hc::red_down<cb_rdp, cb_rcs, cb_w1, cb_rh>(idx - RED0, 64);
        if (idx - RED0 == hc::NT_H) {
            cb_pop_front(cb_w1, 1);  // red_down leaves its scratch tile pushed; cb_w1 is reused by the attention core
        }
    }
    if constexpr (Role::hc) {
        hc::hc_up_gate_b<cb_h, cb_wu, cb_g, cb_xn, cb_bin>(B);
        if constexpr (NCT("res")) {
            cb_pop_front(cb_wu, 32);
        }
    }
    if constexpr (Role::proj) {
        mm_cols<cb_xf, cb_wp, cb_po>(proj_nt(idx));
    }
    if constexpr (Role::att) {
        att_trisc(eps_bits);
    }
    if constexpr (Role::hc) {
        mm_cols<cb_of, cb_wo, cb_yp>(1);
        combine();
    }
    (void)idx;
#endif
}
