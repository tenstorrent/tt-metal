// SPDX-License-Identifier: Apache-2.0
// Fused GDN decode layer, attention half (one program per chip, 110 cores):
//   HC mix (64 HC cores + 8 leaders + hub 109 + 9 down reducers on GDN cores 99..107, docs/HC_MIX.md) -> x multicast to
//   proj cores -> qkvzab projection (cores 0..92, 2-3 N tiles each, full K) -> tiles to the 16 GDN cores (93..108, one
//   local v-head each) -> GDN core -> GDN output multicast to HC cores -> out-proj (HC core j: column tile j) -> 2-chip
//   all-reduce (gather to the hub, fabric to the other chip's HC cores) -> HC combine h + y * inj -> hyper state out.
// CB placement is per role; remote CB addresses = base (cb_ts) + host-computed offsets (LayoutAlloc).
#include "common.hpp"
#if defined(TRISC)
// compute timestamps (UNPACK thread) into the BRISC half of cb_ts, slots 100+ (BRISC flushes last on GDN cores)
#define Q4_TS(i)                                                                                                       \
    UNPACK(                                                                                                            \
        (reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_tile_l1_byte_address(NCT("cb_ts"), 0) + 2048)[100 + (i)] = \
             get_timestamp()))
#else
#define Q4_TS(i)
#endif
#include "hc_mix.hpp"
#include "gdn.hpp"
#include "allreduce.hpp"
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

using namespace q4;

struct Role {
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool leader = NCT("is_leader") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
    static constexpr bool proj = NCT("is_proj") == 1;
    static constexpr bool gdn = NCT("is_gdn") == 1;
    static constexpr bool red = NCT("is_red") == 1;  // HC-mix down reducer (GDN cores 99..107, idle during the mix)
};
constexpr uint32_t RED0 = 99;

// shared
constexpr uint32_t cb_ts = NCT("cb_ts"), cb_xf = NCT("cb_xf"), cb_of = NCT("cb_of");
// HC mix
constexpr uint32_t cb_xe = NCT("cb_xe");  // exact copy of x (UnpackToDestFp32) for the combine
constexpr uint32_t cb_x = NCT("cb_x"), cb_hcst = NCT("cb_hcst"), cb_nw = NCT("cb_nw"), cb_wd = NCT("cb_wd"),
                   cb_wu = NCT("cb_wu"), cb_sq = NCT("cb_sq"), cb_ss = NCT("cb_ss"), cb_ssr = NCT("cb_ssr"),
                   cb_ssl = NCT("cb_ssl"), cb_r = NCT("cb_r"), cb_xn = NCT("cb_xn"), cb_dp = NCT("cb_dp"),
                   cb_h = NCT("cb_h"), cb_inj = NCT("cb_inj"), cb_g = NCT("cb_g"), cb_bin = NCT("cb_bin"),
                   cb_hs = NCT("cb_hs"), cb_tmp = NCT("cb_tmp");
// down reducers: 64 fp32 partials in, h tile (or the 4 inject tiles) out; rcs = HC const tiles (reducer 8 only)
constexpr uint32_t cb_rdp = NCT("cb_rdp"), cb_rh = NCT("cb_rh"), cb_rt1 = NCT("cb_rt1"), cb_rcs = NCT("cb_rcs"),
                   cb_act = NCT("cb_act");
// out-proj, all-reduce, combine
constexpr uint32_t cb_wo = NCT("cb_wo"), cb_yp = NCT("cb_yp"), cb_rr = NCT("cb_rr"), cb_ys = NCT("cb_ys"),
                   cb_hn = NCT("cb_hn"), cb_gg = NCT("cb_gg");
// projection
constexpr uint32_t cb_wp = NCT("cb_wp"), cb_po = NCT("cb_po"), cb_pcs = NCT("cb_pcs"), cb_pcw = NCT("cb_pcw"),
                   cb_py = NCT("cb_py"), cb_gy = NCT("cb_gy"), cb_pf = NCT("cb_pf"), cb_wba = NCT("cb_wba");
// GDN core
constexpr uint32_t cb_gx = NCT("cb_gx"), cb_cst = NCT("cb_cst"), cb_adt = NCT("cb_adt"), cb_gnw = NCT("cb_gnw"),
                   cb_gsq = NCT("cb_gsq"), cb_rn = NCT("cb_rn"), cb_qk = NCT("cb_qk"), cb_t = NCT("cb_t"),
                   cb_gb = NCT("cb_gb"), cb_qkv0 = NCT("cb_qkv0"), cb_t1 = NCT("cb_t1"), cb_sc = NCT("cb_sc"),
                   cb_S = NCT("cb_S"), cb_sv = NCT("cb_sv"), cb_vr = NCT("cb_vr"), cb_u = NCT("cb_u"),
                   cb_kc = NCT("cb_kc"), cb_sn = NCT("cb_sn"), cb_gr = NCT("cb_gr"), cb_O = NCT("cb_O"),
                   cb_gtmp = NCT("cb_gtmp"), cb_out = NCT("cb_out");

constexpr uint32_t SEM_SS = NCT("sem_ss"), SEM_DP = NCT("sem_dp"), SEM_R = NCT("sem_r"), SEM_H = NCT("sem_h"),
                   SEM_XF = NCT("sem_xf"), SEM_GX = NCT("sem_gx"), SEM_CS = NCT("sem_cs"), SEM_OF = NCT("sem_of"),
                   SEM_G = NCT("sem_g"), SEM_XG = NCT("sem_xg"), SEM_WR = NCT("sem_wr"), SEM_GO = NCT("sem_go"),
                   SEM_OG = NCT("sem_og"), SEM_TWP = NCT("sem_twp"), SEM_TWO = NCT("sem_two");
// per-core DM args: idx, lead x y, sib x y, p0 hw, p0 wp, p0 wo, then the DRAM read chains (wp, wo): wait, succ x y
// wo_late: HC cores read wo after wp and push wp first (else the projection waits for wo as well)
constexpr bool WO_LATE = NCT("wo_late") != 0;
// xf_direct (as moe_layer xm_direct): each HC core multicasts its mixed-x tile j straight into cb_xf of cores 0..98
// (to the others; a unicast to self) and increments SEM_XF there; consumers wait for 64. 2: rows < B only.
// h_direct: each reducer multicasts its h tile (or the 4 inject tiles) to the HC rect; HC waits SEM_H 9.
constexpr uint32_t XF_DIRECT = NCT("xf_direct");
constexpr bool H_DIRECT = NCT("h_direct") != 0;
// xf_split: the hub multicasts xf tiles 0..31 from NCRISC and 32..63 from BRISC (both NOCs, as moe_layer's xm);
// consumers wait for 2 increments
constexpr bool XF_SPLIT = NCT("xf_split") != 0;
// conv_early: HC cores read their conv inputs at GO (else after the mix's h stage, ~36 us at B=1, then a DRAM
// round trip under the weight stream). wo_after_xf (wo_late): the wo reads go out after xf has landed, so they do
// not load the NOC during the hub's xf multicast.
constexpr bool CONV_EARLY = NCT("conv_early") != 0;
constexpr bool WO_AFTER_XF = NCT("wo_after_xf") != 0;
// proj_send_first: projection BRISC sends its tiles to the GDN cores before the conv-state DRAM writes (else each
// tile's send waits behind its 3 DRAM writes in the same write barrier, under the wo / refill read stream)
constexpr bool PROJ_SEND_FIRST = NCT("proj_send_first") != 0;
// gz_split: the z tiles (only needed by out_norm) count on their own semaphore (SEM_GZ), so the GDN core starts on
// q k v + b|a (SEM_GX, 13 tiles) without waiting for z, which 3-tile projection cores compute last.
// ba_first: the b|a projection core computes its b|a tile (needed by every head's gates) first, not last.
constexpr bool GZ_SPLIT = NCT("gz_split") != 0;
constexpr bool BA_FIRST = NCT("ba_first") != 0;
constexpr uint32_t P_CWP = 8, P_CWO = 11, NPA = 14;

constexpr uint32_t NPROJ = 93;  // projection cores 0..92
constexpr uint32_t NPT = 193;   // projection N tiles (6176 / 32)
constexpr uint32_t GDN0 = 93;   // first GDN core
constexpr uint32_t VOCAB = 248320;
// Projection tiles 0..191 (q k v z) use bfp8 weights (packed blobs). Tile 192 (b|a) keeps bf16 weights: bfp8 W_a
// moves the decay enough to cost state accuracy (tools/gdn_quant_study.py); it is the 3rd tile of proj-only core 92.
constexpr uint32_t BA_CORE = NCT("ba_core");  // 92, or >= 110: b|a tile in bfp8 as the 3rd tile of core 6
constexpr uint32_t NBF8 = BA_CORE < 110 ? 192 : 193;
constexpr uint32_t proj_nw(uint32_t idx) { return idx < NBF8 - 2 * NPROJ ? 3 : 2; }
constexpr uint32_t proj_nt(uint32_t idx) { return proj_nw(idx) + (idx == BA_CORE ? 1 : 0); }
constexpr uint32_t proj_n(uint32_t idx, uint32_t i) { return (idx == BA_CORE && i == 2) ? NBF8 : idx + NPROJ * i; }
// processing position p -> tile i (ba_first: on the b|a core the b|a tile, i = 2, goes first)
constexpr uint32_t proj_i(uint32_t idx, uint32_t p) {
    return (BA_FIRST && BA_CORE < 110 && idx == BA_CORE) ? (p == 0 ? 2 : p - 1) : p;
}

// common args (DM)
enum : uint32_t {
    A_HIN = 0,
    A_CST,
    A_HNW,
    A_HWD,
    A_HWU,
    A_WP,
    A_WO,
    A_CS,
    A_CW,
    A_ADT,
    A_GNW,
    A_S,
    A_HOUT,
    A_DBGX,
    A_DBGO,
    A_TS,
    A_B,
    A_RB,
    A_GSEM,
    A_HCR = 19,    // HC rect noc x0 y0 x1 y1, n (cores 0..65)
    A_XFR = 24,    // XF rect noc x0 y0 x1 y1, n (cores 0..98)
    A_HUB = 29,    // hub noc x y
    A_GDNT = 31,   // 16 x (x, y)
    A_HCT = 63,    // 64 x (x, y)
    A_ALLR = 191,  // whole grid rect noc x0 y0 x1 y1, n
    A_TOK = 196,   // EMB: token ids [1, 32] int32 row-major (one 128 B page)
    A_EMB = 197,   // EMB: embedding table [vocab, 2048] bf16 row-major (4 KB pages)
    A_WBA = 198,   // b|a projection weights [2048, 32] bf16 tiles (64 pages, K-major), per chip
    A_RED = 199,   // 9 x (x, y) of the HC-mix down reducers
    A_ACT = 217,   // active-slot mask [1, 32] int32 RM (tt.fused.common.active_tensor); 0: every slot active
    A_RES = 218,   // resident HC blob (gdn_layer.res_args): own tag, successor tag (0: none), successor blob address
};
constexpr bool EMB = NCT("emb") != 0;  // layer 0: hyper state = 4 copies of embed(token), built in L1
#define CA(i) get_common_arg_val<uint32_t>(i)

#if defined(DM)

// Before a DM RISC returns: every NOC transaction it (or its sibling) issued must be complete. The firmware re-reads
// the NOC status counters into the dynamic-NOC software counters at the next program's start; an ack that lands after
// that (e.g. of a semaphore inc sent just before exit) leaves hardware > software forever, and the next program's
// barrier on that NOC never returns (seen: GDN core send_to(..., SEM_OG) at exit -> MoE expert BRISC stuck in
// noc_async_atomic_barrier on the same core, ~1 in many hundred steps).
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

// active-slot mask -> bit r = slot r active (all ones without a mask tensor). Inactive slots (empty / mid-prefill)
// keep their recurrent state S and conv-state rows bit-identical; their hyper-state rows are don't-care.
FORCE_INLINE uint32_t read_active() {
    const uint32_t a = CA(A_ACT);
    if (a == 0) {
        return 0xFFFFFFFFu;
    }
    cb_reserve_back(cb_act, 1);
    const uint32_t l1 = get_write_ptr(cb_act);
    const InterleavedAddrGen<true> g{.bank_base_address = a, .page_size = 128};
    noc_async_read(g.get_noc_addr(0), l1, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr int32_t* v = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(l1);
    uint32_t m = 0;
    for (uint32_t r = 0; r < 32; r++) {
        m |= (v[r] != 0 ? 1u : 0u) << r;
    }
    return m;
}

// GDN cores: users that run the per-user state step. Active users only; if none of the B users is active, user 0
// runs (its S is not written back) so that the out-norm still gets an O tile. The same rule on all three RISCs.
FORCE_INLINE uint32_t gdn_users(uint32_t m, uint32_t B) {
    const uint32_t mb = B >= 32 ? m : (m & ((1u << B) - 1));
    return mb ? mb : 1u;
}

// Row runs of a row mask in a bf16 tile: row r = 32 B in faces 2*(r/16) and 2*(r/16)+1 at row r%16 (as ple_layer)
struct RowRuns {
    uint32_t n = 0;
    uint16_t off[64], len[64];
};
FORCE_INLINE void make_runs(uint32_t mask, RowRuns& rr) {
    rr.n = 0;
    for (uint32_t h = 0; h < 2; h++) {
        const uint32_t m = (mask >> (16 * h)) & 0xFFFFu;
        uint32_t a = 0;
        while (a < 16) {
            if (!((m >> a) & 1u)) {
                a++;
                continue;
            }
            uint32_t b = a + 1;
            while (b < 16 && ((m >> b) & 1u)) {
                b++;
            }
            for (uint32_t f = 2 * h; f < 2 * h + 2; f++) {
                rr.off[rr.n] = f * 512 + a * 32;
                rr.len[rr.n] = (b - a) * 32;
                rr.n++;
            }
            a = b;
        }
    }
}
// copy the rows of rr from bf16 tile at L1 `src` into the tile at L1 `dst` (own-L1 NOC reads), wait for them
FORCE_INLINE void copy_rows(uint32_t src, uint32_t dst, const RowRuns& rr) {
    for (uint32_t q = 0; q < rr.n; q++) {
        noc_async_read(get_noc_addr(src + rr.off[q]), dst + rr.off[q], rr.len[q]);
    }
    noc_async_read_barrier();
}

// conv channel tile (0..11 = q4 k4 v4) -> local channel tile in the 128-tile conv layout
FORCE_INLINE uint32_t ch_tile(uint32_t c, uint32_t h) {
    const uint32_t kh = h / 2;
    return c < 4 ? kh * 4 + c : (c < 8 ? 32 + kh * 4 + (c - 4) : 64 + h * 4 + (c - 8));
}

// Read n tiles of a bank-packed blob (pages p0, p0 + 8, ...: consecutive in one DRAM bank) in one transfer.
FORCE_INLINE void read_blob(uint32_t base_addr, uint32_t cb, uint32_t slot0, uint32_t p0, uint32_t n) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = base_addr, .page_size = tsz, .data_format = get_dataformat(cb)};
    noc_async_read(g.get_noc_addr(p0), get_write_ptr(cb) + slot0 * tsz, n * tsz);
}

// projection core: conv state (3 taps) and conv weights (4 taps) of its q/k/v channel tiles (n < 128)
FORCE_INLINE uint32_t read_conv_inputs(uint32_t idx, uint32_t nt) {
    uint32_t ci = 0;
    for (uint32_t i = 0; i < nt; i++) {
        const uint32_t n = proj_n(idx, i);
        if (n < 128) {
            for (uint32_t t = 0; t < 3; t++) {
                read_pages(CA(A_CS), cb_pcs, ci * 3 + t, t * 128 + n, 1, 1);
            }
            for (uint32_t t = 0; t < 4; t++) {
                read_pages(CA(A_CW), cb_pcw, ci * 4 + t, t * 128 + n, 1, 1);
            }
            ci++;
        }
    }
    return ci;
}

// EMB: column tile j of the hyper state for all 4 streams: row b = embed(tok_b)[32j : 32j + 32] (bf16).
// Staging: tokens (128 B) then 32 x 64 B row segments, in tile slot 1 of cb_x (rewritten as stream copy 1 below).
FORCE_INLINE void embed_tiles(uint32_t j) {
    // fp32 tiles: face f (16x16) at f*1024 B, element (r, c) at (r*16 + c)*4 B; bf16 -> fp32 is a 16-bit shift
    const uint32_t x0 = get_write_ptr(cb_x);
    const uint32_t stg = x0 + 4096;
    noc_async_read(
        get_noc_addr(0, InterleavedAddrGen<true>{.bank_base_address = CA(A_TOK), .page_size = 128}), stg, 128);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
    uint32_t ids[32];
    for (uint32_t b = 0; b < 32; b++) {
        const uint32_t t = tok[b];
        ids[b] = t < VOCAB ? t : 0;
    }
    const InterleavedAddrGen<true> g{.bank_base_address = CA(A_EMB), .page_size = 4096};
    for (uint32_t b = 0; b < 32; b++) {
        noc_async_read(get_noc_addr(ids[b], g, j * 64), stg + 128 + b * 64, 64);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stg + 128);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x0);
    for (uint32_t b = 0; b < 32; b++) {
        const uint32_t f = b < 16 ? 0 : 2;
        const uint32_t o0 = f * 256 + (b % 16) * 16, o1 = o0 + 256;
        for (uint32_t c = 0; c < 16; c++) {
            dst[o0 + c] = static_cast<uint32_t>(src[b * 32 + c]) << 16;
            dst[o1 + c] = static_cast<uint32_t>(src[b * 32 + 16 + c]) << 16;
        }
    }
    for (uint32_t s = 1; s < 4; s++) {
        volatile tt_l1_ptr uint32_t* d = dst + s * 1024;
        for (uint32_t w = 0; w < 1024; w++) {
            d[w] = dst[w];
        }
    }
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

#endif

#if defined(COMPILE_FOR_NCRISC)
// HC cores' NCRISC both streams bulk weights and forwards the HC-mix semaphores to CB pushes; it polls the
// latter between reads so the latency-critical mix chain is not stuck behind the read issue queue.
// Stages: 0 SS (leaders), 1 R (SEM_R 1: const tiles, 2: r), 3 H (h + inj from the hub), 4 done. (Stage 2, the
// leaders' dp partials, is gone: dp goes straight to the reducers.)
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
                stamp<cb_ts>(10);
                st = 1;
            } else if (st == 1) {
                if (!ge(SEM_R, 2)) {
                    return;
                }
                cb_reserve_back(cb_r, 4);
                cb_push_back(cb_r, 4);
                stamp<cb_ts>(11);
                st = 3;
            } else {
                if (!ge(SEM_H, H_DIRECT ? hc::NT_D : 1)) {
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

// bank-packed blob read in chunks of 8 tiles with a poll between chunks: one big noc_async_read stalls the issuing
// RISC until all its requests are out, which held the mix semaphores (r, h) back by ~10 us
FORCE_INLINE void read_blob_poll(uint32_t base_addr, uint32_t cb, uint32_t p0, uint32_t n, MixPoll& mp) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = base_addr, .page_size = tsz, .data_format = get_dataformat(cb)};
    // at most rd_cap chunks in flight on this NOC (dynamic NOC mode counters), so the issue never blocks: poll instead
    // rd_on of every rd_den chunks go over the other NOC (1 of 2 measured best: weights ready 89k ticks vs 111k on
    // NCRISC's NOC only)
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

// DRAM read chain (k concurrent readers per bank, tools: gdn_layer.py read_chains): wait for the predecessor's
// token, issue, poll until this RISC's reads are in, pass the token on. ~24-33 concurrent readers near the banks
// stream ~475 GB/s, 110+ only ~300-380 (hardware.md).
template <typename Issue>
FORCE_INLINE void chain_read(uint32_t sem_id, uint32_t a, MixPoll* mp, Issue issue) {
    if (get_arg_val<uint32_t>(a)) {
        while (!MixPoll::ge(sem_id, 1)) {
            if (mp) {
                mp->poll();
            }
        }
    }
    issue();
    while (!ncrisc_dynamic_noc_reads_flushed(noc_index) || !ncrisc_dynamic_noc_reads_flushed(1 - noc_index)) {
        if (mp) {
            mp->poll();
        }
    }
    const uint32_t sx = get_arg_val<uint32_t>(a + 1), sy = get_arg_val<uint32_t>(a + 2);
    if (sx != 0xFFFF) {
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(sem_id)), 1);
    }
}

// read_pages with a poll every 4 tiles
FORCE_INLINE void read_pages_poll(
    uint32_t base_addr, uint32_t cb, uint32_t slot0, uint32_t p0, uint32_t n, uint32_t stride, MixPoll& mp) {
    const uint32_t tsz = get_tile_size(cb);
    const InterleavedAddrGenFast<true> g{
        .bank_base_address = base_addr, .page_size = tsz, .data_format = get_dataformat(cb)};
    uint32_t l1 = get_write_ptr(cb) + slot0 * tsz;
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read_tile(p0 + i * stride, g, l1);
        l1 += tsz;
        if ((i & 3) == 3) {
            mp.poll();
        }
    }
}
#endif

#if defined(TRISC)
// out[i] = sum_k a[k] @ w[i*64 + k] for i < nt (one output tile per push). w is bfp8 (srcA, 7-bit mantissas) and a
// bf16 (srcB): HiFi2 covers both mantissas fully (as the MoE experts), half the HiFi4 passes. GDN_MM_HIFI4=1: HiFi4.
template <uint32_t cb_a, uint32_t cb_w, uint32_t cb_o>
ALWI void mm_cols(uint32_t nt) {
    constexpr MathFidelity F = NCT("mm_hifi4") ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
    cb_wait_front(cb_a, 64);
    cb_wait_front(cb_w, nt * 64);
    cfg_mm(cb_a, cb_w, cb_o);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(cb_a, cb_w, 0)));
    UNPACK((llk_unpack_AB_matmul_init(cb_a, cb_w, 0)));
    for (uint32_t i = 0; i < nt; i++) {
        cb_reserve_back(cb_o, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 64; k++) {
            UNPACK((llk_unpack_AB_matmul(cb_a, cb_w, k, i * 64 + k)));
            MATH((llk_math_matmul<F, MM_THROTTLE>(0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_o, 0);
        tile_regs_release();
        cb_push_back(cb_o, 1);
    }
}

// conv + silu of one channel tile: y = silu(sum_{t<3} cs[ci*3+t] * w[ci*4+t] + x[xi] * w[ci*4+3]) -> cb_py
ALWI void conv1(uint32_t xi, uint32_t ci) {
    cb_reserve_back(cb_py, 1);
    tile_regs_acquire();
    cfg_bin(cb_pcs, cb_pcw, cb_py);
    mul_bcast_rows_init(cb_pcs, cb_pcw);
    for (uint32_t t = 0; t < 3; t++) {
        mul_tiles_bcast_rows(cb_pcs, cb_pcw, ci * 3 + t, ci * 4 + t, t);
    }
    cfg_bin(cb_pf, cb_pcw, cb_py);
    mul_bcast_rows_init(cb_pf, cb_pcw);
    mul_tiles_bcast_rows(cb_pf, cb_pcw, xi, ci * 4 + 3, 3);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    silu_tile_init();
    silu_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_py, 0);
    tile_regs_release();
    cb_push_back(cb_py, 1);
}

// projection core: matmul each N tile (-> cb_po, bf16); q/k/v tiles also get conv + silu (-> cb_py, fp32)
ALWI void proj(uint32_t idx, uint32_t nt, uint32_t nconv) {
    cb_wait_front(cb_xf, 64);
    cb_wait_front(cb_wp, proj_nw(idx) * 64);
    if (nconv) {
        cb_wait_front(cb_pcs, 3 * nconv);
        cb_wait_front(cb_pcw, 4 * nconv);
    }
    Q4_TS(10);  // proj inputs in (TRISC); 11: matmuls + conv done
    uint32_t ci = 0;
    for (uint32_t p = 0; p < nt; p++) {
        const uint32_t i = proj_i(idx, p);
        cb_reserve_back(cb_po, 1);
        if (proj_n(idx, i) == NBF8) {
            cb_wait_front(cb_wba, 64);
            cfg_mm(cb_xf, cb_wba, cb_po);
            matmul_init(cb_xf, cb_wba);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 64; k++) {
                matmul_tiles(cb_xf, cb_wba, k, k, 0);
            }
        } else {
            cfg_mm(cb_xf, cb_wp, cb_po);
            matmul_init(cb_xf, cb_wp);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 64; k++) {
                matmul_tiles(cb_xf, cb_wp, k, i * 64 + k, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_po, 0);
        cb_reserve_back(cb_pf, 1);
        pack_reconfig_data_format(cb_pf);
        pack_to(0, cb_pf, 0);
        tile_regs_release();
        cb_push_back(cb_po, 1);
        cb_push_back(cb_pf, 1);
        if (proj_n(idx, i) < 128) {
            cb_wait_front(cb_pf, p + 1);
            conv1(p, ci++);
        }
    }
    Q4_TS(11);
}

// ys = yp + rr; yi_s = ys * inj_s[col 0]; hn_s = x_s + yi_s
ALWI void combine() {
    // ys = yp + rr (bf16 partials -> fp32); hn_s = x_s + ys * inj_s[col 0], with x exact (unpacked to DEST as fp32)
    // and the add on the SFPU: the hyper state stays fp32 end to end.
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
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t idx = get_arg_val<uint32_t>(0);
    const uint32_t B = CA(A_B);
    stamp<cb_ts>(0);
#endif
#if defined(COMPILE_FOR_NCRISC)
    {  // CB placement check: write pointers of all CB ids (host compares with LayoutAlloc)
        volatile tt_l1_ptr uint64_t* p = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts));
        for (uint32_t i = 0; i < 64; i++) {
            p[192 + i] = get_write_ptr(i);
        }
    }
    const uint32_t nt = Role::proj ? proj_nt(idx) : 0;
    uint32_t nconv = 0;
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        cb_reserve_back(cb_x, 4);
        if constexpr (EMB) {
            embed_tiles(j);
        } else {
            read_pages(CA(A_HIN), cb_x, 0, j, 4, 64);
        }
        cb_reserve_back(cb_nw, 4);
        read_pages(CA(A_HNW), cb_nw, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);
        cb_push_back(cb_nw, 4);
        cb_reserve_back(cb_xe, 4);
        noc_async_read(
            get_noc_addr(my_x[0], my_y[0], get_read_ptr(cb_x)), get_write_ptr(cb_xe), 4 * get_tile_size(cb_x));
        noc_async_read_barrier();
        cb_push_back(cb_xe, 4);
        if constexpr (NCT("x_first")) {
            // x first on DRAM: the 64 x reads (sums of squares -> GO path) do not queue behind the 4.7 MB of mix
            // weights; the hub counts x-ins on SEM_WR (64 x-ins, then 64 weight-ins) and releases the weight reads
            noc_semaphore_inc(get_noc_addr(CA(A_HUB), CA(A_HUB + 1), get_semaphore(SEM_WR)), 1);
            noc_async_atomic_barrier();
            wait_sem(get_semaphore(NCT("sem_xw")), 1);
        }
        // packed blob per HC core: wd (36 tiles) then wu (32 tiles). With the resident blob (gdn_layer.RES) the
        // previous program may have left it in L1: its tag, below cb_wd, says whose it is (used once).
        cb_reserve_back(cb_wd, 36);
        cb_reserve_back(cb_wu, 32);
        bool hit = false;
        if constexpr (NCT("res")) {
            volatile tt_l1_ptr uint32_t* tag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64);
            hit = CA(A_RES) != 0 && tag[0] == CA(A_RES);
            tag[0] = 0;
        }
        if (!hit) {
            read_blob(CA(A_HWD), cb_wd, 0, get_arg_val<uint32_t>(5), 36);
            read_blob(CA(A_HWD), cb_wu, 0, get_arg_val<uint32_t>(5) + 36 * 8, 32);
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
        // HC mix inputs are in: tell the hub; bulk prefetch everywhere waits for its go (DRAM priority). The mix
        // semaphores are polled meanwhile, so a leader never holds its group's sum of squares behind the go.
        noc_semaphore_inc(get_noc_addr(CA(A_HUB), CA(A_HUB + 1), get_semaphore(SEM_WR)), 1);
        MixPoll mp;
        while (!MixPoll::ge(SEM_GO, 1)) {
            mp.poll();
        }
        if constexpr (CONV_EARLY) {
            cb_reserve_back(cb_pcs, 9);
            cb_reserve_back(cb_pcw, 12);
            nconv = read_conv_inputs(idx, nt);
        }
        cb_reserve_back(cb_wp, proj_nw(idx) * 64);
        chain_read(SEM_TWP, P_CWP, &mp, [&] {
            read_blob_poll(CA(A_WP), cb_wp, get_arg_val<uint32_t>(6), proj_nw(idx) * 64, mp);
        });
        stamp<cb_ts>(7);  // wp reads flushed
        if constexpr (!WO_LATE) {
            cb_reserve_back(cb_wo, 64);
            chain_read(SEM_TWO, P_CWO, &mp, [&] { read_blob_poll(CA(A_WO), cb_wo, get_arg_val<uint32_t>(7), 64, mp); });
        }
        while (!mp.done()) {
            mp.poll();
        }
        if constexpr (!CONV_EARLY) {
            cb_reserve_back(cb_pcs, 9);
            cb_reserve_back(cb_pcw, 12);
            nconv = read_conv_inputs(idx, nt);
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
        if constexpr (NCT("x_first")) {  // all 64 x in -> release the HC weight reads
            wait_sem(get_semaphore(SEM_WR), 64);
            noc_semaphore_inc_multicast(
                mc_addr(CA(A_HCR), CA(A_HCR + 1), CA(A_HCR + 2), CA(A_HCR + 3), get_semaphore(NCT("sem_xw"))),
                1,
                CA(A_HCR + 4));
            noc_async_atomic_barrier();
            stamp<cb_ts>(17);
        }
    }
    if constexpr (Role::proj && !Role::hc) {
        wait_sem(get_semaphore(SEM_GO), 1);
    }
    if constexpr (Role::proj && !Role::hc) {
        cb_reserve_back(cb_wp, proj_nw(idx) * 64);
        MixPoll none;
        none.st = 4;
        chain_read(SEM_TWP, P_CWP, nullptr, [&] {
            read_blob_poll(CA(A_WP), cb_wp, get_arg_val<uint32_t>(6), proj_nw(idx) * 64, none);
        });
        if (idx == BA_CORE) {
            cb_reserve_back(cb_wba, 64);
            read_pages(CA(A_WBA), cb_wba, 0, 0, 64, 1);
        }
        cb_reserve_back(cb_pcs, 9);
        cb_reserve_back(cb_pcw, 12);
        nconv = read_conv_inputs(idx, nt);
    }
    // hub: GO (all HC mix weights in) and the leaders' sums of squares, whichever comes first
    if constexpr (Role::hub) {
        bool go = false, ss = false;
        while (!go || !ss) {
            if (!go && MixPoll::ge(SEM_WR, NCT("x_first") ? 128 : 64)) {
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
    }
    bool res_filling = false;
    if constexpr (Role::proj || Role::hc) {
        read_barrier_both();
        // resident blob refill: the successor's blob into this program's wd/wu region (consumed: TRISC popped
        // it), in the DRAM-idle window after the projection weights; tag written at the end (reads complete)
        auto refill = [&] {
            if constexpr (NCT("res")) {
                if (CA(A_RES + 1) != 0) {
                    cb_reserve_back(cb_wd, 36);
                    cb_reserve_back(cb_wu, 32);
                    read_blob(CA(A_RES + 2), cb_wd, 0, get_arg_val<uint32_t>(5), 36);
                    read_blob(CA(A_RES + 2), cb_wu, 0, get_arg_val<uint32_t>(5) + 36 * 8, 32);
                    res_filling = true;
                    stamp<cb_ts>(41);
                }
            }
        };
        if constexpr (Role::hc && !WO_LATE) {
            cb_push_back(cb_wo, 64);
            refill();
        }
        if constexpr (Role::proj) {
            cb_push_back(cb_wp, proj_nw(idx) * 64);
            if (idx == BA_CORE) {
                cb_push_back(cb_wba, 64);
            }
            cb_push_back(cb_pcs, 3 * nconv);
            cb_push_back(cb_pcw, 4 * nconv);
        }
        stamp<cb_ts>(2);
        bool xf = false;
        auto try_xf = [&] {
            if (!xf && MixPoll::ge(SEM_XF, XF_DIRECT ? 64 : (XF_SPLIT ? 2 : 1))) {
                cb_reserve_back(cb_xf, 64);
                cb_push_back(cb_xf, 64);
                stamp<cb_ts>(3);
                xf = true;
            }
        };
        if constexpr (Role::hc && WO_LATE) {
            // wo (needed only by the out-proj, ~40 us later) after wp: the projection starts on wp alone; xf is
            // taken as soon as it lands, between the wo chunks
            if constexpr (WO_AFTER_XF) {
                while (!xf) {
                    try_xf();
                }
            }
            cb_reserve_back(cb_wo, 64);
            const uint32_t tsz = get_tile_size(cb_wo), p0 = get_arg_val<uint32_t>(7);
            const InterleavedAddrGenFast<true> g{
                .bank_base_address = CA(A_WO), .page_size = tsz, .data_format = get_dataformat(cb_wo)};
            for (uint32_t i = 0, k = 0; i < 64; i += 8, k++) {
                const uint32_t nc = (k % NCT("rd_den")) < NCT("rd_on") ? 1 - noc_index : noc_index;
                while (rd_inflight(nc) >= NCT("rd_cap")) {
                    try_xf();
                }
                noc_async_read(g.get_noc_addr(p0 + i * 8, 0, nc), get_write_ptr(cb_wo) + i * tsz, 8 * tsz, nc);
                try_xf();
            }
        }
        while (!xf) {
            try_xf();
        }
        if constexpr (Role::hc && WO_LATE) {
            read_barrier_both();
            cb_push_back(cb_wo, 64);
            stamp<cb_ts>(6);
            refill();
        }
    }
    if constexpr (Role::hc) {
        wait_sem(get_semaphore(SEM_OF), 1);
        cb_reserve_back(cb_of, 64);
        cb_push_back(cb_of, 64);
        stamp<cb_ts>(4);
        // all-reduce receive (allreduce.hpp, packed at B <= 16): remote partial lands in rb (persistent L1)
        cb_reserve_back(cb_rr, 1);
        ar::hc_recv_packed(get_write_ptr(cb_rr), B, idx, A_HCT, CA(A_RB), CA(A_GSEM));
        cb_push_back(cb_rr, 1);
        stamp<cb_ts>(5);
    }
    if constexpr (Role::hub) {
        if constexpr (XF_SPLIT && !XF_DIRECT) {
            wait_sem(get_semaphore(SEM_XG), 64);
            const uint32_t a = raddr(NCT("off_xf"));
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           n = CA(A_XFR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 32 * 2048, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_XF)), 1, n);
            noc_async_atomic_barrier();
            stamp<cb_ts>(16);
        }
        wait_sem(get_semaphore(SEM_G), 64);
        stamp<cb_ts>(1);
        ar::fabric_send_packed(B, 0, raddr(NCT("off_gg")), A_HCT, CA(A_RB), CA(A_GSEM), NPA);
        stamp<cb_ts>(2);
    }
    if constexpr (Role::red) {  // HC-mix down reducer n = idx - RED0: 64 fp32 partials from the HC cores (before the
        // GDN constant reads: those queue behind the GO-time DRAM traffic until ~70 us)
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
    if constexpr (Role::gdn) {
        const uint32_t h = idx - GDN0;
        wait_sem(get_semaphore(SEM_GO), 1);
        cb_reserve_back(cb_cst, 108);
        if (h == 0) {  // the 108 const tiles (216 KB): one DRAM read, multicast to the other 15 GDN cores
            read_pages(CA(A_CST), cb_cst, 0, 0, 108, 1);
            noc_async_read_barrier();
            const uint32_t a = get_write_ptr(cb_cst), sz = 108 * get_tile_size(cb_cst), s_cs = get_semaphore(SEM_CS);
            // GDN cores 94..98 (row 8) and 99..108 (row 9)
            const uint32_t r1x0 = CA(A_GDNT + 2), r1y = CA(A_GDNT + 3), r1x1 = CA(A_GDNT + 10);
            const uint32_t r2x0 = CA(A_GDNT + 12), r2y = CA(A_GDNT + 13), r2x1 = CA(A_GDNT + 30);
            noc_async_write_multicast(a, mc_addr(r1x0, r1y, r1x1, r1y, a), sz, 5);
            noc_async_write_multicast(a, mc_addr(r2x0, r2y, r2x1, r2y, a), sz, 10);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(r1x0, r1y, r1x1, r1y, s_cs), 1, 5);
            noc_semaphore_inc_multicast(mc_addr(r2x0, r2y, r2x1, r2y, s_cs), 1, 10);
            noc_async_atomic_barrier();
        } else {
            wait_sem(get_semaphore(SEM_CS), 1);
        }
        cb_reserve_back(cb_adt, 2);
        read_pages(CA(A_ADT), cb_adt, 0, 0, 2, 1);
        cb_reserve_back(cb_gnw, 4);
        read_pages(CA(A_GNW), cb_gnw, 0, 0, 4, 1);
        noc_async_read_barrier();
        cb_push_back(cb_cst, 108);
        cb_push_back(cb_adt, 2);
        cb_push_back(cb_gnw, 4);
        stamp<cb_ts>(1);
        // active mask page -> cb_act for BRISC (S writes) and TRISC (which users run); all ones without a mask
        cb_reserve_back(cb_act, 1);
        uint32_t act = 0xFFFFFFFFu;
        {
            volatile tt_l1_ptr int32_t* v = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_act));
            if (CA(A_ACT) != 0) {
                const InterleavedAddrGen<true> ga{.bank_base_address = CA(A_ACT), .page_size = 128};
                noc_async_read(ga.get_noc_addr(0), get_write_ptr(cb_act), 128);
                noc_async_read_barrier();
                invalidate_l1_cache();
                act = 0;
                for (uint32_t b = 0; b < 32; b++) {
                    act |= (v[b] != 0 ? 1u : 0u) << b;
                }
            } else {
                for (uint32_t b = 0; b < 32; b++) {
                    v[b] = 1;
                }
            }
        }
        cb_push_back(cb_act, 1);
        const uint32_t users = gdn_users(act, B);
        bool first = true;
        for (uint32_t b = 0; b < B; b++) {
            if (!((users >> b) & 1u)) {  // inactive user: no S read, no state step (its S stays in DRAM)
                continue;
            }
            cb_reserve_back(cb_S, 16);
            const uint32_t s_l1 = get_write_ptr(cb_S);
            read_pages(CA(A_S), cb_S, 0, (b * 16 + h) * 16, 16, 1);
            if (first) {
                first = false;
                wait_sem(get_semaphore(SEM_GX), GZ_SPLIT ? gdn::NC + 1 : gdn::NX);
                if constexpr (!GZ_SPLIT) {
                    cb_reserve_back(cb_gx, gdn::NX);
                    cb_push_back(cb_gx, gdn::NX);
                }
                cb_reserve_back(cb_gy, gdn::NC + 1);
                cb_push_back(cb_gy, gdn::NC + 1);
                stamp<cb_ts>(2);
            }
            noc_async_read_barrier();
            cb_push_back(cb_S, 16);
            // matmul view of the same state (different unpack mode): local L1 copy
            cb_reserve_back(cb_sv, 16);
            noc_async_read(get_noc_addr(my_x[0], my_y[0], s_l1), get_write_ptr(cb_sv), 16 * 4096);
            noc_async_read_barrier();
            cb_push_back(cb_sv, 16);
        }
        if constexpr (GZ_SPLIT) {  // z tiles (out_norm gate)
            wait_sem(get_semaphore(NCT("sem_gz")), gdn::NX - gdn::NC - 1);
            cb_reserve_back(cb_gx, gdn::NX);
            cb_push_back(cb_gx, gdn::NX);
        }
        noc_async_atomic_barrier();
    }
    if (res_filling) {
        read_barrier_both();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64) = CA(A_RES + 1);
        stamp<cb_ts>(42);
    }
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t s_ss = get_semaphore(SEM_SS), s_dp = get_semaphore(SEM_DP), s_r = get_semaphore(SEM_R),
                   s_h = get_semaphore(SEM_H), s_xf = get_semaphore(SEM_XF), s_gx = get_semaphore(SEM_GX),
                   s_of = get_semaphore(SEM_OF), s_g = get_semaphore(SEM_G);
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
        {  // down partial tile n -> reducer n, slot j (rows < B), on the other NOC: the 64 x 9 incast into row 9
           // is 3-4x faster on NOC1 than on NOC0 (docs/HC_MIX.md)
            const uint32_t src = get_read_ptr(cb_dp), dst = raddr(NCT("off_rdp")) + j * 4096;
            // dp_noc 2 (default): own NOC at B <= 16 (NCRISC's NOC carries the weight reads), the other NOC above
            // (full tiles: the NOC0 incast into row 9 is ~4x slower)
            const uint8_t nc = (NCT("dp_noc") == 1 || (NCT("dp_noc") == 2 && B > 16)) ? 1 - noc_index : noc_index;
            for (uint32_t k = 0; k < hc::NT_D; k++) {
                const uint32_t n = (j + k) % hc::NT_D;
                write_rows_f32(src + n * 4096, CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), dst, 1, B, nc);
            }
            noc_async_write_barrier(nc);
            noc_async_write_barrier();
            for (uint32_t n = 0; n < hc::NT_D; n++) {
                noc_semaphore_inc(get_noc_addr(CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), s_dp), 1);
            }
        }
        stamp<cb_ts>(11);
        // mixed x tile j -> hub (gathered there, then one multicast to every projection core)
        cb_wait_front(cb_bin, 1);
        if constexpr (XF_DIRECT) {
            const uint32_t src = get_read_ptr(cb_bin), dst = raddr(NCT("off_xf")) + j * 2048;
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           nn = CA(A_XFR + 4);
            const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
            if (XF_DIRECT == 2 && B < 32) {  // bf16 tile: rows r of faces 0, 1 (rows 0..15) and 2, 3 (16..31)
                const uint32_t r8 = (B + 7) & ~7u, ra = r8 < 16 ? r8 : 16, rb = r8 > 16 ? r8 - 16 : 0;
                for (uint32_t f = 0; f < 4; f++) {
                    const uint32_t nr = f < 2 ? ra : rb;
                    if (nr) {
                        noc_async_write_multicast(
                            src + f * 512, mc_addr(x0, y0, x1, y1, dst + f * 512), nr * 32, nn - 1);
                        noc_async_write(src + f * 512, get_noc_addr(mx, my, dst + f * 512), nr * 32);
                    }
                }
            } else {
                noc_async_write_multicast(src, mc_addr(x0, y0, x1, y1, dst), 2048, nn - 1);
                noc_async_write(src, get_noc_addr(mx, my, dst), 2048);
            }
            noc_async_write_barrier();
            // dynamic NOC mode: BRISC's atomic cmd buf is its read cmd buf, whose transaction id the expert read
            // pipe sets (moe::rp_issue). A multicast atomic tagged with a live read trid gets nn - 1 responses on
            // that trid and the pipe's noc_async_read_barrier_with_trid never returns (job25/27 hangs): tag 0.
            noc_async_read_set_trid(0, noc_index);
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_xf), 1, nn - 1);
            noc_semaphore_inc(get_noc_addr(mx, my, s_xf), 1);
            noc_async_atomic_barrier();
        } else {
            send_to(get_read_ptr(cb_bin), 2048, hub_x, hub_y, raddr(NCT("off_xf")) + j * 2048, get_semaphore(SEM_XG));
        }
        write_pages(CA(A_DBGX), cb_bin, 0, j, 1, 1);
        stamp<cb_ts>(1);
    }
    if constexpr (Role::hub) {
        cb_wait_front(cb_r, 4);
        mcast_tiles(cb_r, 0, 4, CA(A_HCR), CA(A_HCR + 1), CA(A_HCR + 2), CA(A_HCR + 3), CA(A_HCR + 4), s_r);
        stamp<cb_ts>(10);
        if constexpr (!H_DIRECT) {
            wait_sem(s_dp, hc::NT_D);  // h tiles 0..7 and the inject tiles, from the reducers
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
        if constexpr (!XF_DIRECT) {
            wait_sem(get_semaphore(SEM_XG), 64);
            const uint32_t a = raddr(NCT("off_xf")) + (XF_SPLIT ? 32 * 2048 : 0);
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           n = CA(A_XFR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), (XF_SPLIT ? 32 : 64) * 2048, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_xf), 1, n);
            noc_async_atomic_barrier();
        }
        stamp<cb_ts>(3);
        wait_sem(get_semaphore(SEM_OG), 16);
        {
            const uint32_t a = raddr(NCT("off_of"));
            const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                           n = CA(A_HCR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 64 * 2048, n);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, s_of), 1, n);
            noc_async_atomic_barrier();
        }
        stamp<cb_ts>(4);
        wait_sem(s_g, 64);
        ar::fabric_send_packed(B, 1, raddr(NCT("off_gg")), A_HCT, CA(A_RB), CA(A_GSEM), NPA);
        stamp<cb_ts>(2);
    }
    if constexpr (Role::proj) {
        const uint32_t nt = proj_nt(idx);
        const uint32_t gx_off = NCT("off_gx");
        const uint32_t inact = ~read_active();
        RowRuns rr;
        make_runs(inact, rr);
        uint32_t ci = 0;
        auto cs_write = [&](uint32_t i, uint32_t ci, uint32_t n) {  // i: cb_po slot (processing position)
            // conv state shift: tap0 <- old tap1, tap1 <- old tap2, tap2 <- x
            if (inact) {
                // inactive rows keep their old taps: merge in L1, then full-tile writes (the conv of this tile
                // is done: cb_py has it). tap2' = x|T2, tap1' = T2|T1, tap0' = T1|T0, in that order (in place).
                const uint32_t t0 = get_read_ptr(cb_pcs) + ci * 3 * 2048, xa = get_read_ptr(cb_po) + i * 2048;
                copy_rows(t0 + 2 * 2048, xa, rr);
                write_pages(CA(A_CS), cb_po, i, 256 + n, 1, 1);
                copy_rows(t0 + 2048, t0 + 2 * 2048, rr);
                write_pages(CA(A_CS), cb_pcs, ci * 3 + 2, 128 + n, 1, 1);
                copy_rows(t0, t0 + 2048, rr);
                write_pages(CA(A_CS), cb_pcs, ci * 3 + 1, n, 1, 1);
            } else {
                write_pages(CA(A_CS), cb_pcs, ci * 3 + 1, n, 1, 1);
                write_pages(CA(A_CS), cb_pcs, ci * 3 + 2, 128 + n, 1, 1);
                write_pages(CA(A_CS), cb_po, i, 256 + n, 1, 1);
            }
        };
        for (uint32_t i = 0; i < nt; i++) {  // i: processing position (cb_po / cb_pf slot)
            const uint32_t n = proj_n(idx, proj_i(idx, i));
            uint32_t src, dst0, tsz;
            if (n < 128) {
                cb_wait_front(cb_py, ci + 1);
                src = get_read_ptr(cb_py) + ci * 4096;
                dst0 = raddr(NCT("off_gy"));
                tsz = 4096;
                cb_wait_front(cb_po, i + 1);
                if constexpr (!PROJ_SEND_FIRST) {
                    cs_write(i, ci, n);
                }
                ci++;
            } else if (n >= 192) {  // ba: fp32 (the decay is sensitive to a) -> gy slot 12
                cb_wait_front(cb_pf, i + 1);
                src = get_read_ptr(cb_pf) + i * 4096;
                dst0 = raddr(NCT("off_gy"));
                tsz = 4096;
            } else {
                cb_wait_front(cb_po, i + 1);
                src = get_read_ptr(cb_po) + i * 2048;
                dst0 = raddr(gx_off);
                tsz = 2048;
            }
            uint32_t h0, h1, slot;  // destination GDN heads [h0, h1)
            if (n < 64) {
                const uint32_t kh = (n % 32) / 4;
                h0 = 2 * kh;
                h1 = h0 + 2;
                slot = (n < 32 ? 0 : 4) + n % 4;
            } else if (n < 128) {
                h0 = (n - 64) / 4;
                h1 = h0 + 1;
                slot = 8 + n % 4;
            } else if (n < 192) {
                h0 = (n - 128) / 4;
                h1 = h0 + 1;
                slot = 12 + n % 4;
            } else {
                h0 = 0;
                h1 = 16;
                slot = 16;
            }
            for (uint32_t h = h0; h < h1; h++) {
                const uint32_t ys = n >= 192 ? 12 : slot;  // gy: q4 k4 v4 (conv'd) + ba (fp32); gx: z at 12..15
                noc_async_write(src, get_noc_addr(CA(A_GDNT + 2 * h), CA(A_GDNT + 2 * h + 1), dst0 + ys * tsz), tsz);
            }
            noc_async_write_barrier();
            const uint32_t sg = (GZ_SPLIT && n >= 128 && n < 192) ? get_semaphore(NCT("sem_gz")) : s_gx;
            for (uint32_t h = h0; h < h1; h++) {
                noc_semaphore_inc(get_noc_addr(CA(A_GDNT + 2 * h), CA(A_GDNT + 2 * h + 1), sg), 1);
            }
        }
        if constexpr (PROJ_SEND_FIRST) {
            for (uint32_t i = 0, c = 0; i < nt; i++) {
                const uint32_t n = proj_n(idx, proj_i(idx, i));
                if (n < 128) {
                    cs_write(i, c++, n);
                }
            }
            noc_async_write_barrier();
        }
        noc_async_atomic_barrier();
        stamp<cb_ts>(2);
    }
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        cb_wait_front(cb_yp, 1);
        ar::hc_push_packed(get_read_ptr(cb_yp), B, j, hub_x, hub_y, raddr(NCT("off_gg")), s_g);
        stamp<cb_ts>(3);
        cb_wait_front(cb_hn, 4);
        for (uint32_t s = 0; s < 4; s++) {
            write_pages(CA(A_HOUT), cb_hn, s, s * 64 + j, 1, 1);
        }
        noc_async_write_barrier();
        stamp<cb_ts>(4);
    }
    if constexpr (Role::red) {  // h tile n (or the 4 inject tiles) -> the hub, which multicasts them to the HC cores
        const uint32_t n = idx - RED0, nt = n == hc::NT_H ? 4 : 1;
        cb_wait_front(cb_rh, nt);
        const uint32_t dst = n == hc::NT_H ? raddr(NCT("off_inj")) : raddr(NCT("off_h")) + n * 2048;
        if constexpr (H_DIRECT) {  // reducers (row 9) sit outside the HC rect (rows 0..5)
            const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                           nn = CA(A_HCR + 4);
            noc_async_write_multicast(get_read_ptr(cb_rh), mc_addr(x0, y0, x1, y1, dst), nt * 2048, nn);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_H)), 1, nn);
        } else {
            send_to(get_read_ptr(cb_rh), nt * 2048, hub_x, hub_y, dst, s_dp);
        }
        noc_async_atomic_barrier();
        stamp<cb_ts>(5);
    }
    if constexpr (Role::gdn) {
        const uint32_t h = idx - GDN0;
        cb_wait_front(cb_act, 1);  // filled by NCRISC
        uint32_t act = 0;
        {
            invalidate_l1_cache();
            const volatile tt_l1_ptr int32_t* v =
                reinterpret_cast<const volatile tt_l1_ptr int32_t*>(get_read_ptr(cb_act));
            for (uint32_t b = 0; b < 32; b++) {
                act |= (v[b] != 0 ? 1u : 0u) << b;
            }
        }
        const uint32_t users = gdn_users(act, B);
        stamp<cb_ts>(1);
        for (uint32_t b = 0; b < B; b++) {
            if (!((users >> b) & 1u)) {
                continue;
            }
            cb_wait_front(cb_sn, 16);
            if ((act >> b) & 1u) {  // inactive slot: its S stays as it is in DRAM
                write_pages(CA(A_S), cb_sn, 0, (b * 16 + h) * 16, 16, 1);
                noc_async_write_barrier();
            }
            cb_pop_front(cb_sn, 16);
        }
        stamp<cb_ts>(2);
        cb_wait_front(cb_out, 4);
        stamp<cb_ts>(4);
        send_to(
            get_read_ptr(cb_out), 4 * 2048, hub_x, hub_y, raddr(NCT("off_of")) + h * 4 * 2048, get_semaphore(SEM_OG));
        stamp<cb_ts>(3);
        write_pages(CA(A_DBGO), cb_out, 0, h * 4, 4, 1);
        noc_async_write_barrier();
    }
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0), B = get_common_arg_val<uint32_t>(1);
    const uint32_t idx = get_arg_val<uint32_t>(0);
    if constexpr (Role::gdn) {
        compute_kernel_hw_startup(cb_gy, cb_cst, cb_gsq);
    } else if constexpr (Role::hc) {
        compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    } else if constexpr (Role::hub) {
        compute_kernel_hw_startup(cb_ssr, cb_ssr, cb_hs);
    } else if constexpr (Role::proj) {
        compute_kernel_hw_startup(cb_xf, cb_wp, cb_po);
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
            cb_pop_front(cb_wd, 36);  // frees the region for the resident-blob refill
        }
    }
    if constexpr (Role::red) {
        hc::red_down<cb_rdp, cb_rcs, cb_rt1, cb_rh>(idx - RED0, 64);
        Q4_TS(8);
    }
    if constexpr (Role::hc) {
        hc::hc_up_gate_b<cb_h, cb_wu, cb_g, cb_xn, cb_bin>(B);
        if constexpr (NCT("res")) {
            cb_pop_front(cb_wu, 32);
        }
    }
    if constexpr (Role::proj) {
        const uint32_t nt = proj_nt(idx);
        uint32_t nconv = 0;
        for (uint32_t i = 0; i < nt; i++) {
            nconv += (proj_n(idx, i) < 128) ? 1 : 0;
        }
        proj(idx, nt, nconv);
    }
    if constexpr (Role::gdn) {
        const uint32_t h = idx - GDN0;
        Q4_TS(0);
        cb_wait_front(cb_gy, gdn::NC + 1);
        Q4_TS(1);
        gdn::qk_norm<cb_gy, cb_cst, cb_gsq, cb_rn, cb_qk, NCT("norm_batch")>(eps_bits);
        Q4_TS(2);
        gdn::gates<cb_gy, cb_adt, cb_cst, cb_t, cb_gb, gdn::NC>(h);
        Q4_TS(3);
        cb_wait_front(cb_qk, 8);
        cb_wait_front(cb_gb, 2);
        gdn::dec_tile<cb_gb, cb_t1>();
        cb_wait_front(cb_act, 1);  // active mask (NCRISC): only these users run
        uint32_t act = 0;
        for (uint32_t b = 0; b < 32; b++) {
            act |= (read_tile_value(cb_act, 0, b) != 0 ? 1u : 0u) << b;
        }
        const uint32_t mb = B >= 32 ? act : (act & ((1u << B) - 1));
        const uint32_t users = mb ? mb : 1u;  // as gdn_users (DM)
        bool first = true;
        for (uint32_t b = 0; b < B; b++) {
            if (!((users >> b) & 1u)) {
                continue;
            }
            gdn::user_step2<
                cb_qk,
                cb_gy,
                cb_cst,
                cb_gb,
                cb_qkv0,
                cb_t1,
                cb_sc,
                cb_S,
                cb_sv,
                cb_vr,
                cb_u,
                cb_kc,
                cb_gr,
                cb_sn,
                cb_O>(b, first);
            first = false;
        }
        cb_pop_front(cb_t1, 1);
        Q4_TS(4);
        if constexpr (GZ_SPLIT) {  // z (gx) is pushed by NCRISC on its own semaphore, after the S reads
            cb_wait_front(cb_gx, gdn::NX);
        }
        gdn::out_norm<cb_O, cb_gx, cb_cst, cb_gsq, cb_rn, cb_gnw, cb_gtmp, cb_out, NCT("norm_batch")>(eps_bits);
        Q4_TS(5);
    }
    if constexpr (Role::hc) {
        mm_cols<cb_of, cb_wo, cb_yp>(1);
        combine();
    }
#endif
}
