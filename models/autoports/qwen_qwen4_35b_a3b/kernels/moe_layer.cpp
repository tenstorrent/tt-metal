// SPDX-License-Identifier: Apache-2.0
// Fused MoE decode layer half (one program per chip, 110 cores). See docs/MOE_LAYER.md.
//   HC mix (mlp hyper-connection; 64 HC cores + 8 leaders + mix hub 109, as in gdn_layer.cpp)
//   -> mixed x gathered at the mix hub -> one 128 KB multicast into cb_xm of cores 0..98 (routers + experts)
//   -> MoE stage (moe.hpp: 36 router cores, MoE hub 108, 8 x R expert cores, partial sums on HC cores)
//   -> 2-chip all-reduce of the partial (gather to the mix hub, fabric over 2 links into the other chip's HC cores)
//   -> HC combine h + (y + y_other) * inj -> hyper state out.
// Activation-independent weights (router, shared expert gate/up + down, selector constants) are prefetched right
// after the HC-mix weights are in (GO), i.e. while the HC mix runs.
// CB placement is per role (LayoutAlloc); remote addresses = base (cb_ts) + off_<name>.
#define Q4_MOE_D_HX 2  // 16 semaphores per core: the h all-gather ring uses 2 x (count, credit)
#include "moe.hpp"
#if defined(TRISC)
// compute timestamps (UNPACK thread) into the BRISC half of cb_ts, slots 100+ (BRISC flushes after the combine)
#define Q4_TS(i)                                                                                                       \
    UNPACK(                                                                                                            \
        (reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_tile_l1_byte_address(NCT("cb_ts"), 0) + 2048)[100 + (i)] = \
             get_timestamp()))
#else
#define Q4_TS(i)
#endif
#include "hc_mix.hpp"
#include "allreduce.hpp"
#if defined(TRISC)
#include "api/compute/copy_dest_values.h"
#endif
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

using namespace q4;

struct Role {
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool leader = NCT("is_leader") == 1;
    static constexpr bool mhub = NCT("is_mhub") == 1;  // HC-mix + all-reduce hub (109)
    static constexpr bool router = NCT("is_router") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;  // MoE routing hub (108)
    static constexpr bool exp = NCT("is_exp") == 1;
    static constexpr bool red = NCT("is_red") == 1;  // down-proj reducers (99..107)
};
constexpr uint32_t RED0 = 99;

// MoE CBs (names as moe.hpp expects)
struct C {
    static constexpr uint32_t cb_xm = NCT("cb_xm"), cb_cst = NCT("cb_cst"), cb_W = NCT("cb_W"), cb_rt = NCT("cb_rt"),
                              cb_pin = NCT("cb_pin"), cb_out = NCT("cb_yp"), cb_ts = NCT("cb_ts"), cb_rq = NCT("cb_rq"),
                              cb_wr = NCT("cb_wr"), cb_rpo = NCT("cb_rpo"), cb_lg = NCT("cb_lg"),
                              cb_sel = NCT("cb_sel"), cb_ws = NCT("cb_ws"), cb_p = NCT("cb_p"), cb_s = NCT("cb_s"),
                              cb_fid = NCT("cb_fid"), cb_tok = NCT("cb_tok"), cb_tok2 = NCT("cb_tok2"),
                              cb_ido = NCT("cb_ido"), cb_tk = NCT("cb_tk"), cb_tks = NCT("cb_tks"),
                              cb_gu = NCT("cb_gu"), cb_dn = NCT("cb_dn"), cb_h = NCT("cb_eh"), cb_hx = NCT("cb_hx"),
                              cb_acc = NCT("cb_acc"), cb_po = NCT("cb_po"), cb_act = NCT("cb_act");
    static constexpr bool rt_static = NCT("rt_static") != 0;  // batch-invariant expert-to-core map (moe.hpp)
};
static_assert(!(C::rt_static && NCT("gu_chain")), "gu_chain assumes the round-robin item list");
constexpr uint32_t cb_ts = C::cb_ts;
// HC mix + combine CBs
constexpr uint32_t cb_x = NCT("cb_x"), cb_hcst = NCT("cb_hcst"), cb_nw = NCT("cb_nw"), cb_wd = NCT("cb_wd"),
                   cb_wu = NCT("cb_wu"), cb_sq = NCT("cb_sq"), cb_ss = NCT("cb_ss"), cb_ssr = NCT("cb_ssr"),
                   cb_ssl = NCT("cb_ssl"), cb_r = NCT("cb_r"), cb_xn = NCT("cb_xn"), cb_dp = NCT("cb_dp"),
                   cb_h = NCT("cb_h"), cb_inj = NCT("cb_inj"), cb_g = NCT("cb_g"), cb_bin = NCT("cb_bin"),
                   cb_hs = NCT("cb_hs"), cb_tmp = NCT("cb_tmp"), cb_yp = NCT("cb_yp"), cb_rr = NCT("cb_rr"),
                   cb_xc = NCT("cb_xc"), cb_hn = NCT("cb_hn"), cb_gg = NCT("cb_gg"), cb_rdp = NCT("cb_rdp"),
                   cb_rh = NCT("cb_rh"), cb_rt1 = NCT("cb_rt1");
// dp_raw (hc_mix.hpp hc_xnw / red_down_r): the down partial on 4 column tiles of one stream, without r
constexpr bool DP_RAW = NCT("dp_raw") != 0;
constexpr uint32_t cb_xd = NCT("cb_xd"), cb_nwd = NCT("cb_nwd"), cb_xt = NCT("cb_xt");

constexpr uint32_t SEM_SS = NCT("sem_ss"), SEM_DP = NCT("sem_dp"), SEM_R = NCT("sem_r"), SEM_H = NCT("sem_h"),
                   SEM_XF = NCT("sem_xf"), SEM_GO = NCT("sem_go"), SEM_XG = NCT("sem_xg"), SEM_WR = NCT("sem_wr"),
                   SEM_G = NCT("sem_g"), SEM_RP = NCT("sem_rp"), SEM_RL = NCT("sem_rl"), SEM_RW = NCT("sem_rw"),
                   SEM_PO = NCT("sem_po"), SEM_CNT0 = NCT("sem_cnt0"), SEM_CRD0 = NCT("sem_crd0"),
                   SEM_CHAIN = NCT("sem_chain"), SEM_RT = NCT("sem_chain"), SEM_RQ = NCT("sem_rq"),
                   SEM_TK = NCT("sem_tk");       // SEM_CHAIN (experts) and SEM_RT (routers): id 14
constexpr bool TK_SPLIT = NCT("tk_split") != 0;  // top-k rows over the 4 router cores of a logit tile
constexpr uint32_t TK_STEP = TK_SPLIT ? 8 : 2;
// tk_merge: row b's top-8 merge runs on router b (moe.hpp topk_tile_send_m / topk_merge_send) instead of serially on
// the hub's two RISCs; the hub only collects the 96 B records (topk_collect)
constexpr bool TK_MERGE = NCT("tk_merge") != 0;
// xm_direct: each HC core multicasts its mixed-x tile j straight into cb_xm of cores 0..98 (the HC cores are inside
// the rect: multicast to the others, a unicast to self) and increments SEM_XF there; consumers wait for 64.
// 1: whole tiles, 2: rows < B only.
// Off: the tiles are gathered at the mix hub, which multicasts them in two halves (consumers wait for 2).
constexpr uint32_t XM_DIRECT = NCT("xm_direct");
// h_direct: each reducer multicasts its h tile (or the 4 inject tiles) straight to the HC rect; HC waits SEM_H 9.
constexpr bool H_DIRECT = NCT("h_direct") != 0;
constexpr uint32_t KB = NCT("gu_kb");
constexpr uint32_t GU_NBLK = NCT("gu_nblk");
constexpr uint32_t GU_DEPTH = NCT("gu_depth");

// common args (DM)
enum : uint32_t {
    A_HIN = 0,
    A_CST,
    A_HNW,
    A_HW,
    A_WR,
    A_SGU,
    A_SD,
    A_EGU,
    A_ED,
    A_FID,
    A_HOUT,
    A_DBGX,
    A_DBGO,
    A_IDS,
    A_LG,
    A_TS,
    A_B,
    A_FORCED,
    A_R,
    A_RB,
    A_GSEM,
    A_HCR = 21,    // HC rect (cores 0..65) noc x0 y0 x1 y1 n
    A_XFR = 26,    // xm rect (cores 0..98)
    A_MHUB = 31,   // mix hub noc x y
    A_RHUB = 33,   // MoE hub noc x y
    A_EXPR = 35,   // 2 expert-column rects (5 each)
    A_ALLR = 45,   // whole grid rect
    A_HCT = 50,    // 64 x (x, y) of HC cores
    A_RED = 178,   // 9 x (x, y) of the down-proj reducers
    A_RES = 196,   // resident HC blob (gdn_layer.res_args): own tag, successor tag (0: none), successor blob address
    A_RMAP = 199,  // rt_static: expert -> expert core map, 2 bits per expert (16 words)
    A_ACT = 215,   // active-slot mask [1, 32] int32 RM (tt.fused.common.active_tensor); 0: every slot active
    A_RTXY = 216,  // tk_merge: NOC x, y of router ridx 0..31 (the merger of row ridx)
};
#define CA(i) get_common_arg_val<uint32_t>(i)
// per-core args (DM): idx, lead x y, hw blob p0, ridx, b, r, peer[16], hct[16]; fabric args (mix hub) after NPA
constexpr uint32_t P_PEER = 7, P_HCT = 23, NPA = 39;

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
FORCE_INLINE uint32_t raddr(uint32_t off) { return get_write_ptr(cb_ts) + off; }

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

FORCE_INLINE void exp_rects(uint32_t* rc) {
    for (uint32_t i = 0; i < 10; i++) {
        rc[i] = CA(A_EXPR + i);
    }
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// (pattern of gdn_layer.cpp) HC NCRISC forwards the HC-mix semaphores to CB pushes. Stages: 0 SS (leaders), 1 R,
// 3 H (h + inj from the mix hub), 4 done (the old stage 2, leader dp partials, is gone: dp goes to the reducers).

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
                if (!ge(SEM_R, 2)) {  // 1: const tiles, 2: r
                    return;
                }
                cb_reserve_back(cb_r, 4);
                cb_push_back(cb_r, 4);
                stamp<cb_ts>(11);
                st = 3;  // dp partials go straight to the reducers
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
#endif

#if defined(TRISC)
// Exact fp32 combine on the SFPU: hn_s = x_s + (yp + rr) * inj_s[col 0]. x_s comes from cb_xc (fp32, unpacked to
// DEST in fp32); yp, rr, inj are bf16 (exact in DEST); no FPU srcA/srcB (tf32) path.
ALWI void combine() {
    cb_wait_front(cb_yp, 1);
    cb_wait_front(cb_rr, 1);
    cb_wait_front(cb_inj, 4);
    cb_wait_front(cb_xc, 4);
    cb_reserve_back(cb_hn, 4);
    for (uint32_t p = 0; p < 2; p++) {  // two streams per DEST batch (4 fp32 tiles)
        tile_regs_acquire();
        cfg_un(cb_yp, cb_hn);
        copy_init(cb_yp);
        copy_tile(cb_yp, 0, 0);
        copy_tile(cb_rr, 0, 1);  // same format as yp
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // ys
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        copy_init(cb_inj);
        copy_tile(cb_inj, 2 * p, 2);
        copy_tile(cb_inj, 2 * p + 1, 3);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 2);
        sfpu_mul_bcast_col(1, 3);
        cfg_un(cb_xc, cb_hn);
        copy_init(cb_xc);
        copy_tile(cb_xc, 2 * p, 2);
        copy_tile(cb_xc, 2 * p + 1, 3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hn, 2 * p);
        pack_to(1, cb_hn, 2 * p + 1);
        tile_regs_release();
    }
    cb_push_back(cb_hn, 4);
}
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t idx = get_arg_val<uint32_t>(0);
    const uint32_t ridx = get_arg_val<uint32_t>(4), b = get_arg_val<uint32_t>(5), r = get_arg_val<uint32_t>(6);
    const uint32_t B = CA(A_B), forced = CA(A_FORCED), R = CA(A_R);
    auto rmap = [](uint32_t e) { return (CA(A_RMAP + (e >> 4)) >> (2 * (e & 15))) & 3; };
    // active-slot mask -> bit b = slot b active (routers and the MoE hub; all ones without a mask tensor). Inactive
    // slots route nothing: no top-k, no experts in the union; their hout rows are don't-care.
    uint32_t act = 0xFFFFFFFFu;
    if constexpr (Role::router || Role::hub) {
        if (CA(A_ACT) != 0) {
#if defined(COMPILE_FOR_BRISC)
            const uint32_t l1 = get_write_ptr(C::cb_act) + 128;
#else
            const uint32_t l1 = get_write_ptr(C::cb_act);
#endif
            const InterleavedAddrGen<true> ga{.bank_base_address = CA(A_ACT), .page_size = 128};
            noc_async_read(ga.get_noc_addr(0), l1, 128);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const volatile tt_l1_ptr int32_t* v = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(l1);
            act = 0;
            for (uint32_t b = 0; b < 32; b++) {
                act |= (v[b] != 0 ? 1u : 0u) << b;
            }
        }
    }
    // router top-k rows b0, b0 + TK_STEP, ... of logit tile n: to the hub (cb_tk) or, tk_merge, to row b's router
    auto tk_send = [&](uint32_t a_t, uint32_t n, uint32_t b0, uint32_t a_scr) {
        if constexpr (TK_MERGE) {
            moe::topk_tile_send_m(
                a_t,
                n,
                b0,
                B,
                a_scr,
                raddr(NCT("off_tkr")),
                get_semaphore(NCT("sem_tkr")),
                TK_STEP,
                act,
                [](uint32_t b, uint32_t& x, uint32_t& y) {
                    x = CA(A_RTXY + 2 * b);
                    y = CA(A_RTXY + 2 * b + 1);
                });
        } else {
            moe::topk_tile_send(
                a_t,
                n,
                b0,
                B,
                a_scr,
                CA(A_RHUB),
                CA(A_RHUB + 1),
                raddr(NCT("off_tk")),
                get_semaphore(SEM_TK),
                TK_STEP,
                act);
        }
    };
    const uint32_t mhub_x = CA(A_MHUB), mhub_y = CA(A_MHUB + 1), hub_x = CA(A_RHUB), hub_y = CA(A_RHUB + 1);
    uint32_t peer[16], hct[16];
    for (uint32_t i = 0; i < 16; i++) {
        peer[i] = get_arg_val<uint32_t>(P_PEER + i);
        hct[i] = get_arg_val<uint32_t>(P_HCT + i);
    }
    const uint32_t s_rp = get_semaphore(SEM_RP), s_rl = get_semaphore(SEM_RL), s_rw = get_semaphore(SEM_RW),
                   s_po = get_semaphore(SEM_PO), s_rq = get_semaphore(SEM_RQ), s_tk = get_semaphore(SEM_TK);
    stamp<cb_ts>(0);
#endif

#if defined(COMPILE_FOR_NCRISC)
    {  // CB placement check: write pointers of all CB ids (host compares with LayoutAlloc)
        volatile tt_l1_ptr uint64_t* p = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts));
        for (uint32_t i = 0; i < 64; i++) {
            p[192 + i] = get_write_ptr(i);
        }
    }
    // HC blob (wd 36 + wu 32 tiles, contiguous pages p0 + 8t of one bank) into cb_wd/cb_wu at their write pointers
    auto read_hc_blob = [&](uint32_t base) {
        const uint32_t p0 = get_arg_val<uint32_t>(3);
        const InterleavedAddrGenFast<true> g{
            .bank_base_address = base, .page_size = get_tile_size(cb_wd), .data_format = get_dataformat(cb_wd)};
        if constexpr (NCT("hc_split")) {  // 8-tile chunks alternating over both NOCs (as gdn_layer: 111k -> 89k)
            const uint32_t tsz = get_tile_size(cb_wd);
            for (uint32_t i = 0, k = 0; i < 68; i += 8, k++) {
                const uint8_t nc = (k & 1) ? uint8_t(1 - noc_index) : uint8_t(noc_index);
                const uint32_t m = 68 - i < 8 ? 68 - i : 8;
                // wd then wu: contiguous in the blob (pages p0 + 8t) and in L1 only per CB, so split at tile 36
                for (uint32_t t = i; t < i + m;) {
                    const uint32_t e = t < 36 ? (i + m < 36 ? i + m : 36) : i + m;
                    const uint32_t l1 = t < 36 ? get_write_ptr(cb_wd) + t * tsz : get_write_ptr(cb_wu) + (t - 36) * tsz;
                    noc_async_read(g.get_noc_addr(p0 + t * 8, 0, nc), l1, (e - t) * tsz, nc);
                    t = e;
                }
            }
        } else {
            noc_async_read(g.get_noc_addr(p0), get_write_ptr(cb_wd), 36 * get_tile_size(cb_wd));
            noc_async_read(g.get_noc_addr(p0 + 36 * 8), get_write_ptr(cb_wu), 32 * get_tile_size(cb_wu));
        }
    };
    // resident blob refill: the successor's blob into this program's (consumed) wd/wu region; the tag is written at
    // the end, after the reads are complete (res_done)
    bool res_filling = false;
    auto res_fill = [&]() {
        if constexpr (NCT("res")) {
            if (CA(A_RES + 1) != 0) {
                cb_reserve_back(cb_wd, 36);  // TRISC has popped this program's blob
                cb_reserve_back(cb_wu, 32);
                read_hc_blob(CA(A_RES + 2));
                res_filling = true;
                stamp<cb_ts>(41);
            }
        }
    };
    auto res_done = [&]() {
        if (res_filling) {
            noc_async_read_barrier(0);
            noc_async_read_barrier(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64) = CA(A_RES + 1);
            stamp<cb_ts>(42);
        }
    };
    // ------------------------------------------------------------------ HC mix inputs (first on DRAM)
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        if constexpr (DP_RAW) {  // down-layout x and nw first: 4 column tiles of stream j / 16 (sums of squares, dp)
            const uint32_t pd = (j / 16) * 64 + (j % 16) * 4;
            cb_reserve_back(cb_xd, 4);
            read_pages(CA(A_HIN), cb_xd, 0, pd, 4, 1);
            cb_reserve_back(cb_nwd, 4);
            read_pages(CA(A_HNW), cb_nwd, 0, pd, 4, 1);
            noc_async_read_barrier();
            cb_push_back(cb_xd, 4);
            cb_push_back(cb_nwd, 4);
            stamp<cb_ts>(43);
        }
        cb_reserve_back(cb_x, 4);
        read_pages(CA(A_HIN), cb_x, 0, j, 4, 64);
        cb_reserve_back(cb_nw, 4);
        read_pages(CA(A_HNW), cb_nw, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);
        cb_push_back(cb_nw, 4);
        stamp<cb_ts>(3);
        // fp32 copy of x for the exact combine (separate CB: unpack-to-dest fp32 mode; cb_x feeds the FPU)
        cb_reserve_back(cb_xc, 4);
        noc_async_read(get_noc_addr(get_read_ptr(cb_x)), get_write_ptr(cb_xc), 4 * get_tile_size(cb_x));
        if constexpr (NCT("x_first")) {
            // x first on DRAM: the 64 x reads (sums of squares -> GO path) do not queue behind the 4.7 MB of mix
            // weights; the mix hub releases the weight reads once all 64 x are in
            // x-in count on the hub's SEM_WR (ids >= 9 do not exist on the hub): 64 x-ins, then 64 weight-ins
            noc_semaphore_inc(get_noc_addr(mhub_x, mhub_y, get_semaphore(SEM_WR)), 1);
            noc_async_atomic_barrier();
            wait_sem(get_semaphore(NCT("sem_xw")), 1);
        }
        // packed blob per HC core: wd (36 tiles) then wu (32 tiles), one bank (moe_layer.hc_banks). With the resident
        // blob (gdn_layer.RES), the previous program may have left it in L1: its tag, below cb_wd, says whose it is.
        cb_reserve_back(cb_wd, 36);
        cb_reserve_back(cb_wu, 32);
        bool hit = false;
        if constexpr (NCT("res")) {
            volatile tt_l1_ptr uint32_t* tag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wd) - 64);
            hit = CA(A_RES) != 0 && tag[0] == CA(A_RES);
            tag[0] = 0;  // used once
        }
        if (!hit) {
            read_hc_blob(CA(A_HW));
        } else {
            stamp<cb_ts>(40);
        }
        // const tiles: multicast by the mix hub (one DRAM read instead of 64 on the same pages); sem_r count 1
        wait_sem(get_semaphore(SEM_R), 1);
        cb_reserve_back(cb_hcst, 12);
        cb_push_back(cb_hcst, 12);
        noc_async_read_barrier(0);
        noc_async_read_barrier(1);
        cb_push_back(cb_wd, 36);
        cb_push_back(cb_wu, 32);
        cb_push_back(cb_xc, 4);
        stamp<cb_ts>(1);
        noc_semaphore_inc(get_noc_addr(mhub_x, mhub_y, get_semaphore(SEM_WR)), 1);
    }
    if constexpr (Role::mhub) {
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
        // GO (all mix weights in) and the leaders' sums of squares, whichever comes first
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
    if constexpr (Role::red) {  // parallel down-proj reducer n = idx - RED0
        if (idx - RED0 == hc::NT_H) {
            cb_reserve_back(cb_hcst, 12);
            read_pages(CA(A_CST), cb_hcst, 0, 0, 12, 1);
            noc_async_read_barrier();
            cb_push_back(cb_hcst, 12);
        }
        wait_sem(get_semaphore(SEM_DP), 64);
        cb_reserve_back(cb_rdp, 64);
        cb_push_back(cb_rdp, 64);
        stamp<cb_ts>(12);
        if constexpr (DP_RAW) {  // r from the mix hub (sent to the reducers before the HC-rect multicast)
            wait_sem(get_semaphore(SEM_R), 1);
            cb_reserve_back(cb_r, 4);
            cb_push_back(cb_r, 4);
            stamp<cb_ts>(13);
        }
    }
    // ------------------------------------------------------------------ prefetch (activation independent)
    auto prefetch = [&]() {
        stamp<cb_ts>(2);
        if constexpr (Role::router) {
            const uint32_t n = ridx / 4, q = ridx % 4;
            cb_reserve_back(C::cb_wr, moe::RT_KQ);
            read_pages(CA(A_WR), C::cb_wr, 0, q * moe::RT_KQ * 9 + n, moe::RT_KQ, 9);
        }
        if constexpr (Role::exp) {
            if (r == 0) {  // shared expert down rows
                cb_reserve_back(C::cb_dn, moe::DN_TILES);
                moe::read_bank(b, CA(A_SD), 0, get_write_ptr(C::cb_dn), moe::DN_TILES);
            }
        }
    };
    if constexpr (Role::hc) {
        // mix semaphores are polled together with GO, so a leader is never held back by the prefetch gate
        MixPoll mp;
        bool go = !(Role::router || Role::exp);
        while (!mp.done() || !go) {
            mp.poll();
            if (!go && MixPoll::ge(SEM_GO, 1)) {
                prefetch();
                go = true;
            }
        }
    } else if constexpr (Role::router || Role::exp) {
        wait_sem(get_semaphore(SEM_GO), 1);
        prefetch();
    }
    if constexpr (Role::hub) {
        wait_sem(get_semaphore(SEM_GO), 1);
        cb_reserve_back(C::cb_cst, moe::N_CST);
        read_pages(CA(A_CST), C::cb_cst, 0, 0, 1, 1);    // E0
        read_pages(CA(A_CST), C::cb_cst, 1, 12, 32, 1);  // P32_0..31
        if (forced) {
            cb_reserve_back(C::cb_fid, 1);
            const InterleavedAddrGen<true> g{.bank_base_address = CA(A_FID), .page_size = 1024};
            noc_async_read(get_noc_addr(0, g), get_write_ptr(C::cb_fid), 1024);
        }
        noc_async_read_barrier();
        cb_push_back(C::cb_cst, moe::N_CST);
        if (forced) {
            cb_push_back(C::cb_fid, 1);
        }
    }
    if constexpr (Role::mhub && !XM_DIRECT) {
        // mixed x: tiles 0..31 multicast here (NOC0), 32..63 by BRISC (NOC1); consumers wait for 2 increments
        wait_sem(get_semaphore(SEM_XG), 64);
        {
            const uint32_t a = raddr(NCT("off_xm"));
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           nn = CA(A_XFR + 4);
            noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 32 * 2048, nn);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_XF)), 1, nn);
            noc_async_atomic_barrier();
        }
        stamp<cb_ts>(16);
    }
    // ------------------------------------------------------------------ xm arrival (mix hub multicast)
    if constexpr (Role::router || Role::exp) {
        wait_sem(get_semaphore(SEM_XF), XM_DIRECT ? 64 : 2);
        cb_reserve_back(C::cb_xm, moe::KT);
        cb_push_back(C::cb_xm, moe::KT);
        stamp<cb_ts>(20);
    }
    if constexpr (Role::router) {
        noc_async_read_barrier();
        cb_push_back(C::cb_wr, moe::RT_KQ);
        if (ridx % 4 == 0) {
            wait_sem(s_rq, 3);
            cb_reserve_back(C::cb_rq, 3);
            cb_push_back(C::cb_rq, 3);
            if (!forced && ridx / 4 < 8) {  // odd rows of the distributed top-k
                cb_wait_front(C::cb_rpo, 1);
                tk_send(get_read_ptr(C::cb_rpo), ridx / 4, 1, get_write_ptr(C::cb_tks));
            }
        } else if (TK_SPLIT && !forced && ridx / 4 < 8) {
            // tk_split: router q of tile n takes rows 2q + 1 (+ 8k) of the final logit tile q=0 forwards
            const uint32_t q = ridx % 4;
            if (2 * q + 1 < B) {
                wait_sem(get_semaphore(SEM_RT), 1);
            }
            tk_send(get_write_ptr(C::cb_rpo), ridx / 4, 2 * q + 1, get_write_ptr(C::cb_tks));
        }
        if constexpr (TK_MERGE) {  // merger of row ridx: its 8 candidate lists -> one record at the hub
            if (!forced && ridx < B && ((act >> ridx) & 1)) {
                wait_sem(get_semaphore(NCT("sem_tkr")), 8);
                moe::topk_merge_send(
                    raddr(NCT("off_tkr")),
                    raddr(NCT("off_tkr")) + 1024,
                    hub_x,
                    hub_y,
                    raddr(NCT("off_tk")) + ridx * 128,
                    s_tk);
                stamp<cb_ts>(29);
            }
        }
    }
    if constexpr (Role::hub) {
        wait_sem(s_rp, 9);
        cb_reserve_back(C::cb_lg, 9);
        cb_push_back(C::cb_lg, 9);
        stamp<cb_ts>(21);
        {
            volatile tt_l1_ptr uint32_t* bm =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::cb_ido) + 264 * 4);
            if (!forced && !TK_MERGE) {
                wait_sem(s_tk, TK_SPLIT ? 64 : 16);
                cb_wait_front(C::cb_sel, 1);
                moe::topk_merge_rows(
                    1, B, get_write_ptr(C::cb_tk), get_read_ptr(C::cb_sel), get_write_ptr(C::cb_ido), bm, act);
            } else if (!forced) {  // tk_merge: the odd rows' records (the BRISC takes the even rows)
                const uint32_t mrows = act & (B >= 32 ? 0xFFFFFFFFu : ((1u << B) - 1));
                wait_sem(s_tk, __builtin_popcount(mrows));
                cb_wait_front(C::cb_sel, 1);
                moe::topk_collect(
                    1, B, act, get_write_ptr(C::cb_tk), get_read_ptr(C::cb_sel), get_write_ptr(C::cb_ido), bm);
            } else {
                for (uint32_t w = 0; w < 8; w++) {
                    bm[w] = 0;
                }
            }
        }
        cb_reserve_back(C::cb_tok2, 1);
        cb_push_back(C::cb_tok2, 1);
        stamp<cb_ts>(25);
    }
    // ------------------------------------------------------------------ expert: down stream + h all-gather
    if constexpr (Role::exp) {
        const uint32_t hx_base = get_write_ptr(C::cb_hx);
        if (r == 0) {
            noc_async_read_barrier();
            cb_push_back(C::cb_dn, moe::DN_TILES);
        }
        wait_sem(s_rl, 1);
        stamp<cb_ts>(22);
        cb_reserve_back(C::cb_cst, moe::N_CST);
        cb_push_back(C::cb_cst, moe::N_CST);
        cb_reserve_back(C::cb_rt, 1);
        cb_push_back(C::cb_rt, 1);
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt));
        const uint32_t n = C::rt_static ? rt[moe::RT_CNT + r] : moe::n_items(rt[0], r, R);
        const uint32_t a_sgu = CA(A_SGU), a_sd = CA(A_SD), a_egu = CA(A_EGU), a_ed = CA(A_ED);
        if (r != 0 && n > 0) {
            const moe::Item it = moe::item_of(r, rt, a_sgu, a_sd, a_egu, a_ed);
            cb_reserve_back(C::cb_dn, moe::DN_TILES);
            moe::read_bank(b, it.dn_base, it.dn_off, get_write_ptr(C::cb_dn), moe::DN_TILES);
        }
        wait_sem(s_rw, 1);
        stamp<cb_ts>(23);
        cb_reserve_back(C::cb_W, 9);
        cb_push_back(C::cb_W, 9);
        if (r != 0 && n > 0) {
            noc_async_read_barrier();
            cb_push_back(C::cb_dn, moe::DN_TILES);
        }
        for (uint32_t t = 0; t < n; t++) {
            const uint32_t s = t % moe::D_HX, k = t / moe::D_HX;
            const uint32_t s_cnt = get_semaphore(SEM_CNT0 + s), s_crd = get_semaphore(SEM_CRD0 + s);
            cb_reserve_back(C::cb_hx, moe::NPEER);
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_semaphore_inc(get_noc_addr(peer[2 * p], peer[2 * p + 1], s_crd), 1);
            }
            cb_wait_front(C::cb_h, 1);
            wait_sem(s_crd, moe::NPEER * (k + 1));
            const uint32_t src = get_read_ptr(C::cb_h), dst = hx_base + (s * moe::NPEER + b) * 2048;
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_async_write(src, get_noc_addr(peer[2 * p], peer[2 * p + 1], dst), 2048);
            }
            noc_async_write_barrier();
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_semaphore_inc(get_noc_addr(peer[2 * p], peer[2 * p + 1], s_cnt), 1);
            }
            cb_pop_front(C::cb_h, 1);
            if (t + 1 < n) {
                const moe::Item it = moe::item_of(r + (t + 1) * R, rt, a_sgu, a_sd, a_egu, a_ed);
                cb_reserve_back(C::cb_dn, moe::DN_TILES);
                moe::read_bank(b, it.dn_base, it.dn_off, get_write_ptr(C::cb_dn), moe::DN_TILES);
            }
            wait_sem(s_cnt, moe::NPEER * (k + 1));
            cb_push_back(C::cb_hx, moe::NPEER);
            if (t < 100) {
                stamp<cb_ts>(30 + t);
            }
            if (t + 1 < n) {
                noc_async_read_barrier();
                cb_push_back(C::cb_dn, moe::DN_TILES);
            }
        }
        noc_async_atomic_barrier();
    }
    // ------------------------------------------------------------------ HC: partials in, all-reduce receive
    if constexpr (Role::hc) {
        if constexpr (NCT("res_at") == 0) {
            res_fill();
        }
        wait_sem(s_po, R);
        cb_reserve_back(C::cb_pin, R);
        cb_push_back(C::cb_pin, R);
        stamp<cb_ts>(24);
        if constexpr (NCT("res_at") == 1) {
            res_fill();
        }
        // remote partial lands in rb (persistent L1, parity slot); allreduce.hpp, packed at B <= 16
        cb_reserve_back(cb_rr, 1);
        ar::hc_recv_packed(get_write_ptr(cb_rr), B, idx, A_HCT, CA(A_RB), CA(A_GSEM));
        cb_push_back(cb_rr, 1);
        stamp<cb_ts>(26);
    }
    if constexpr (Role::mhub) {
        wait_sem(get_semaphore(SEM_G), 64);
        stamp<cb_ts>(30);
        ar::fabric_send_packed(B, 0, raddr(NCT("off_gg")), A_HCT, CA(A_RB), CA(A_GSEM), NPA);
        stamp<cb_ts>(31);
    }
    res_done();
    stamp<cb_ts>(190);
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t s_ss = get_semaphore(SEM_SS), s_dp = get_semaphore(SEM_DP);
    constexpr uint32_t BT = 2 * KB;
    moe::ReadPipe gp;
    // ------------------------------------------------------------------ HC mix: sums of squares
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        const uint32_t lx = get_arg_val<uint32_t>(1), ly = get_arg_val<uint32_t>(2);
        cb_wait_front(cb_ss, 1);
        send_rows(get_read_ptr(cb_ss), 1, lx, ly, raddr(NCT("off_ssr")) + (j % 8) * 4096, s_ss, B);
        stamp<cb_ts>(10);
        if constexpr (Role::leader) {
            cb_wait_front(cb_ssl, 1);
            send_rows(get_read_ptr(cb_ssl), 1, mhub_x, mhub_y, raddr(NCT("off_ssr")) + (j / 8) * 4096, s_ss, B);
        }
    }
    // ------------------------------------------------------------------ shared expert gate/up prefetch (r == 0)
    if constexpr (Role::exp) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 0);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 1);
        const uint32_t depth = r == 0 ? moe::GU_TILES / BT : GU_DEPTH;  // shared: all blocks in flight at once
        moe::rp_init(gp, C::cb_gu, BT, GU_NBLK, depth > GU_DEPTH ? depth : GU_DEPTH);
        if (r == 0) {
            wait_sem(get_semaphore(SEM_GO), 1);
            for (uint32_t k0 = 0; k0 < moe::GU_TILES; k0 += BT) {
                moe::rp_issue(gp, b, CA(A_SGU) + k0 * moe::BFP8);
            }
        }
    }
    // ------------------------------------------------------------------ HC mix: down partials, mixed x
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        const uint32_t lx = get_arg_val<uint32_t>(1), ly = get_arg_val<uint32_t>(2);
        cb_wait_front(cb_dp, 9);
        {  // down partial tile n -> reducer n, slot j (rows < B only)
            const uint32_t src = get_read_ptr(cb_dp), dst = raddr(NCT("off_rdp")) + j * 4096;
            for (uint32_t k = 0; k < hc::NT_D; k++) {  // staggered start: the 64 senders spread over the 9 reducers
                const uint32_t n = (j + k) % hc::NT_D;
                // dp_noc (dynamic NOC mode only): 0 own NOC, 1 the other NOC, 2 by direction (west -> NOC1)
                // (reducer n sits in logical column n, HC core j in logical column j % 11)
                const uint8_t nc = NCT("dp_noc") == 0   ? noc_index
                                   : NCT("dp_noc") == 1 ? uint8_t(1 - noc_index)
                                                        : uint8_t(n < j % 11 ? 1 : 0);
                write_rows_f32(src + n * 4096, CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), dst, 1, B, nc);
            }
            noc_async_write_barrier();
            if (NCT("dp_noc") != 0) {
                noc_async_write_barrier(1 - noc_index);
            }
            for (uint32_t n = 0; n < hc::NT_D; n++) {
                noc_semaphore_inc(get_noc_addr(CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), s_dp), 1);
            }
        }
        stamp<cb_ts>(11);
        cb_wait_front(cb_bin, 1);
        if constexpr (XM_DIRECT) {
            const uint32_t src = get_read_ptr(cb_bin), dst = raddr(NCT("off_xm")) + j * 2048,
                           sx = get_semaphore(SEM_XF);
            const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                           nn = CA(A_XFR + 4);
            // the multicast excludes the sender (no loopback: a loopback multicast here left the expert BRISC's
            // trid reads on HC x expert cores hanging, job25); the own copy is a unicast write to self
            const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
            if (XM_DIRECT == 2 && B < 32) {  // bf16 tile: rows r of faces 0, 1 (rows 0..15) and 2, 3 (16..31)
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
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, sx), 1, nn - 1);  // no loopback: self below
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], sx), 1);
            noc_async_atomic_barrier();
        } else {
            send_to(get_read_ptr(cb_bin), 2048, mhub_x, mhub_y, raddr(NCT("off_xm")) + j * 2048, get_semaphore(SEM_XG));
        }
        write_pages(CA(A_DBGX), cb_bin, 0, j, 1, 1);
        stamp<cb_ts>(1);
    }
    if constexpr (Role::mhub) {
        cb_wait_front(cb_r, 4);
        if constexpr (DP_RAW) {  // the reducers apply r (red_down_r): they get it first, 9 unicasts
            const uint32_t a = get_read_ptr(cb_r), nb = 4 * get_tile_size(cb_r);
            for (uint32_t n = 0; n < hc::NT_D; n++) {
                noc_async_write(a, get_noc_addr(CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), a), nb);
            }
            noc_async_write_barrier();
            for (uint32_t n = 0; n < hc::NT_D; n++) {
                noc_semaphore_inc(get_noc_addr(CA(A_RED + 2 * n), CA(A_RED + 2 * n + 1), get_semaphore(SEM_R)), 1);
            }
            stamp<cb_ts>(18);
        }
        mcast_tiles(
            cb_r, 0, 4, CA(A_HCR), CA(A_HCR + 1), CA(A_HCR + 2), CA(A_HCR + 3), CA(A_HCR + 4), get_semaphore(SEM_R));
        stamp<cb_ts>(10);
        if constexpr (!H_DIRECT) {
            wait_sem(s_dp, hc::NT_D);  // h tiles 0..7 and the inject tiles from the reducers
            {
                const uint32_t ah = raddr(NCT("off_h")), ai = raddr(NCT("off_inj"));
                const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                               nn = CA(A_HCR + 4);
                noc_async_write_multicast(ah, mc_addr(x0, y0, x1, y1, ah), 8 * 2048, nn);
                noc_async_write_multicast(ai, mc_addr(x0, y0, x1, y1, ai), 4 * 2048, nn);
                noc_async_write_barrier();
                noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_H)), 1, nn);
                noc_async_atomic_barrier();
            }
        }
        stamp<cb_ts>(1);
        if constexpr (!XM_DIRECT) {
            wait_sem(get_semaphore(SEM_XG), 64);
            {
                const uint32_t a = raddr(NCT("off_xm")) + 32 * 2048;
                const uint32_t x0 = CA(A_XFR), y0 = CA(A_XFR + 1), x1 = CA(A_XFR + 2), y1 = CA(A_XFR + 3),
                               nn = CA(A_XFR + 4);
                noc_async_write_multicast(a, mc_addr(x0, y0, x1, y1, a), 32 * 2048, nn);
                noc_async_write_barrier();
                noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_XF)), 1, nn);
                noc_async_atomic_barrier();
            }
            stamp<cb_ts>(3);
        }
    }
    if constexpr (Role::red) {  // h tile n (or the 4 inject tiles) -> every HC core
        const uint32_t n = idx - RED0, nt = n == hc::NT_H ? 4 : 1;
        cb_wait_front(cb_rh, nt);
        const uint32_t src = get_read_ptr(cb_rh);
        const uint32_t dst = n == hc::NT_H ? raddr(NCT("off_inj")) : raddr(NCT("off_h")) + n * 2048;
        if constexpr (H_DIRECT) {  // reducers (row 9) sit outside the HC rect (rows 0..5): plain multicast
            const uint32_t x0 = CA(A_HCR), y0 = CA(A_HCR + 1), x1 = CA(A_HCR + 2), y1 = CA(A_HCR + 3),
                           nn = CA(A_HCR + 4);
            noc_async_write_multicast(src, mc_addr(x0, y0, x1, y1, dst), nt * 2048, nn);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, get_semaphore(SEM_H)), 1, nn);
        } else {
            send_to(src, nt * 2048, mhub_x, mhub_y, dst, s_dp);  // gathered at the mix hub, one multicast from there
        }
        noc_async_atomic_barrier();
        stamp<cb_ts>(1);
    }
    // ------------------------------------------------------------------ MoE
    if constexpr (Role::router) {
        cb_wait_front(C::cb_rpo, 1);
        if (ridx % 4 == 0) {
            send_tiles(C::cb_rpo, 0, 1, hub_x, hub_y, C::cb_lg, ridx / 4, s_rp);
            if (!forced && ridx / 4 < 8) {  // even rows of the distributed top-k
                if (TK_SPLIT && B > 2) {    // the final tile to routers q = 1..3 of this tile (same CB address)
                    const uint32_t a = get_read_ptr(C::cb_rpo), s_rt = get_semaphore(SEM_RT);
                    for (uint32_t q = 0; q < 3; q++) {
                        const uint32_t qx = get_arg_val<uint32_t>(NPA + 2 * q),
                                       qy = get_arg_val<uint32_t>(NPA + 2 * q + 1);
                        noc_async_write(a, get_noc_addr(qx, qy, a), 4096);
                    }
                    noc_async_write_barrier();
                    for (uint32_t q = 0; q < 3; q++) {
                        const uint32_t qx = get_arg_val<uint32_t>(NPA + 2 * q),
                                       qy = get_arg_val<uint32_t>(NPA + 2 * q + 1);
                        noc_semaphore_inc(get_noc_addr(qx, qy, s_rt), 1);
                    }
                }
                tk_send(get_read_ptr(C::cb_rpo), ridx / 4, 0, get_write_ptr(C::cb_tks));
            }
        } else {
            send_tiles(C::cb_rpo, 0, 1, peer[0], peer[1], C::cb_rq, ridx % 4 - 1, s_rq);
            if (TK_SPLIT && !forced && ridx / 4 < 8) {
                const uint32_t q = ridx % 4;
                noc_async_atomic_barrier();
                if (2 * q < B) {
                    wait_sem(get_semaphore(SEM_RT), 1);
                }
                tk_send(get_write_ptr(C::cb_rpo), ridx / 4, 2 * q, get_write_ptr(C::cb_tks));
            }
        }
        stamp<cb_ts>(20);
    }
    if constexpr (Role::hub) {
        uint32_t rc[10];
        exp_rects(rc);
        cb_wait_front(C::cb_cst, moe::N_CST);
        moe::mcast_rects(rc, 2, get_read_ptr(C::cb_cst) + 2048, 32 * 2048);  // P32 selectors
        cb_wait_front(C::cb_lg, 9);
        stamp<cb_ts>(21);
        const uint32_t a_ido = get_write_ptr(C::cb_ido);
        cb_wait_front(C::cb_sel, 1);
        if (!forced) {
            if constexpr (TK_MERGE) {
                const uint32_t mrows = act & (B >= 32 ? 0xFFFFFFFFu : ((1u << B) - 1));
                wait_sem(s_tk, __builtin_popcount(mrows));
                stamp<cb_ts>(33);
                moe::topk_collect(
                    0,
                    B,
                    act,
                    get_write_ptr(C::cb_tk),
                    get_read_ptr(C::cb_sel),
                    a_ido,
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4));
                stamp<cb_ts>(34);
            } else {
                wait_sem(s_tk, TK_SPLIT ? 64 : 16);
                moe::topk_merge_rows(
                    0,
                    B,
                    get_write_ptr(C::cb_tk),
                    get_read_ptr(C::cb_sel),
                    a_ido,
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4),
                    act);
            }
            cb_wait_front(C::cb_tok2, 1);
            if constexpr (C::rt_static) {
                moe::union_list_static(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 264 * 4),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt)),
                    R,
                    rmap);
            } else {
                moe::union_list(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 264 * 4),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt)));
            }
        } else {
            cb_wait_front(C::cb_fid, 1);
            cb_wait_front(C::cb_tok2, 1);
            moe::route_merge(
                B,
                true,
                get_read_ptr(C::cb_lg),
                get_write_ptr(C::cb_tk),
                get_read_ptr(C::cb_sel),
                get_read_ptr(C::cb_fid),
                a_ido,
                get_read_ptr(C::cb_rt),
                act);
            if constexpr (C::rt_static) {  // re-lay the forced list out per expert core
                volatile tt_l1_ptr uint32_t* rt =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt));
                uint32_t bm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                const uint32_t U = rt[0];
                for (uint32_t i = 1; i <= U; i++) {
                    bm[rt[i] >> 5] |= 1u << (rt[i] & 31);
                }
                moe::union_list_static(bm, bm, rt, R, rmap);
            }
        }
        cb_reserve_back(C::cb_tok, 1);
        cb_push_back(C::cb_tok, 1);
        stamp<cb_ts>(22);
        moe::mcast_rects(rc, 2, get_read_ptr(C::cb_rt), 2048);
        noc_async_write_barrier();
        moe::mcast_sem_rects(rc, 2, s_rl);
        noc_async_atomic_barrier();
        stamp<cb_ts>(23);
        cb_wait_front(C::cb_W, 9);
        cb_wait_front(C::cb_ws, 1);
        moe::scatter_weights(B, get_read_ptr(C::cb_ws), a_ido, get_read_ptr(C::cb_W));
        moe::mcast_rects(rc, 2, get_read_ptr(C::cb_W), 9 * 4096);
        noc_async_write_barrier();
        moe::mcast_sem_rects(rc, 2, s_rw);
        noc_async_atomic_barrier();
        stamp<cb_ts>(24);
        {  // debug: routing ids [B, 8], logits (9 fp32 tiles)
            const InterleavedAddrGen<true> g{.bank_base_address = CA(A_IDS), .page_size = 1024};
            noc_async_write(a_ido, get_noc_addr(0, g), 1024);
        }
        write_pages(CA(A_LG), C::cb_lg, 0, 0, 9, 1);
        noc_async_write_barrier();
    }
    if constexpr (Role::exp) {
        auto stream_gu = [&](uint32_t base, uint32_t off) {
            for (uint32_t k0 = 0; k0 < moe::GU_TILES; k0 += BT) {
                moe::rp_issue(gp, b, base + (off + k0) * moe::BFP8);
            }
        };
        if (r == 0) {
            moe::rp_flush(gp);
        }
        wait_sem(s_rl, 1);
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::cb_rt));
        const uint32_t n = C::rt_static ? rt[moe::RT_CNT + r] : moe::n_items(rt[0], r, R);
        const uint32_t a_sgu = CA(A_SGU), a_sd = CA(A_SD), a_egu = CA(A_EGU), a_ed = CA(A_ED);
        // gu_chain: the items of one bank are issued in item order i = r + t*R, one core at a time (a token to the
        // next core of the bank once this core's item is issued): fewer interleaved streams per DRAM bank
        const uint32_t U1 = rt[0] + 1;  // items 0..U
        uint32_t waits = 0;
        for (uint32_t t = (r == 0 ? 1 : 0); t < n; t++) {
            const uint32_t i = r + t * R;
            const moe::Item it = moe::item_of(i, rt, a_sgu, a_sd, a_egu, a_ed);
            if constexpr (NCT("gu_chain")) {
                if (i >= 2) {
                    waits++;
                    wait_sem(get_semaphore(SEM_CHAIN), waits);
                }
            }
            stream_gu(it.gu_base, it.gu_off);
            if constexpr (NCT("gu_chain")) {
                if (i + 1 < U1) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_arg_val<uint32_t>(NPA), get_arg_val<uint32_t>(NPA + 1), get_semaphore(SEM_CHAIN)),
                        1);
                }
            }
        }
        moe::rp_flush(gp);
        stamp<cb_ts>(25);
        cb_wait_front(C::cb_po, 8);
        {  // 8 partial tiles -> HC cores j = b + 8m, slot r
            const uint32_t src = get_read_ptr(C::cb_po), dst = raddr(NCT("off_pin")) + r * 4096;
            for (uint32_t m = 0; m < 8; m++) {
                noc_async_write(src + m * 4096, get_noc_addr(hct[2 * m], hct[2 * m + 1], dst), 4096);
            }
            noc_async_write_barrier();
            for (uint32_t m = 0; m < 8; m++) {
                noc_semaphore_inc(get_noc_addr(hct[2 * m], hct[2 * m + 1], s_po), 1);
            }
        }
        noc_async_atomic_barrier();
        stamp<cb_ts>(26);
    }
    // ------------------------------------------------------------------ HC: partial -> all-reduce, combine out
    if constexpr (Role::hc) {
        const uint32_t j = idx;
        cb_wait_front(cb_yp, 1);
        ar::hc_push_packed(get_read_ptr(cb_yp), B, j, mhub_x, mhub_y, raddr(NCT("off_gg")), get_semaphore(SEM_G));
        write_pages(CA(A_DBGO), cb_yp, 0, j, 1, 1);
        stamp<cb_ts>(27);
        cb_wait_front(cb_hn, 4);
        for (uint32_t s = 0; s < 4; s++) {
            write_pages(CA(A_HOUT), cb_hn, s, s * 64 + j, 1, 1);
        }
        noc_async_write_barrier();
        stamp<cb_ts>(28);
    }
    if constexpr (Role::mhub) {
        wait_sem(get_semaphore(SEM_G), 64);
        ar::fabric_send_packed(B, 1, raddr(NCT("off_gg")), A_HCT, CA(A_RB), CA(A_GSEM), NPA);
        stamp<cb_ts>(30);
    }
    stamp<cb_ts>(190);
    q4_exit_barrier();
    ts_flush<cb_ts>(CA(A_TS), idx);
    q4_exit_barrier();

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0), R = get_common_arg_val<uint32_t>(1),
                   B = get_common_arg_val<uint32_t>(2);
    const uint32_t ridx = get_arg_val<uint32_t>(0), r = get_arg_val<uint32_t>(1), idx = get_arg_val<uint32_t>(2);
    if constexpr (Role::hc) {
        compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    } else if constexpr (Role::mhub) {
        compute_kernel_hw_startup(cb_ssr, cb_ssr, cb_hs);
    } else if constexpr (Role::router || Role::exp) {
        compute_kernel_hw_startup(C::cb_xm, C::cb_xm, C::cb_xm);
    } else if constexpr (Role::hub) {
        compute_kernel_hw_startup(C::cb_lg, C::cb_lg, C::cb_lg);
    } else if constexpr (Role::red) {
        compute_kernel_hw_startup(cb_rdp, cb_rdp, cb_rh);
    }
    // HC mix
    Q4_TS(0);
    if constexpr (Role::hc) {
        if constexpr (DP_RAW) {
            hc::hc_sumsq_s<cb_xd, cb_hcst, cb_sq, cb_ss>(idx / 16);
            Q4_TS(1);
            hc::hc_xnw<cb_xd, cb_nwd, cb_xt>();
        } else {
            hc::hc_sumsq<cb_x, cb_hcst, cb_sq, cb_ss>();
            Q4_TS(1);
        }
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_ssr, 8);
        cb_reserve_back(cb_ssl, 1);
        hc::sum_tiles(cb_ssr, 8, 1, 0, cb_ssl, 0);
        cb_push_back(cb_ssl, 1);
        Q4_TS(5);
    }
    if constexpr (Role::mhub) {
        hc::hub_norm<cb_ssr, cb_hs, cb_hcst, cb_r>(eps_bits);
        Q4_TS(7);
    }
    if constexpr (Role::hc) {
        if constexpr (DP_RAW) {  // down first (no r), then normalize for the up/gate stage
            hc::hc_down_partial<cb_xt, cb_wd, cb_dp>();
            Q4_TS(3);
            if constexpr (NCT("res")) {
                cb_pop_front(cb_wd, 36);
            }
            hc::hc_normalize<cb_x, cb_r, cb_nw, cb_tmp, cb_xn>();
            Q4_TS(2);
        } else {
            hc::hc_normalize<cb_x, cb_r, cb_nw, cb_tmp, cb_xn>();
            Q4_TS(2);
            hc::hc_down_partial<cb_xn, cb_wd, cb_dp>();
            Q4_TS(3);
            if constexpr (NCT("res")) {
                cb_pop_front(cb_wd, 36);  // frees the region for the resident-blob refill (NCRISC res_fill)
            }
        }
    }
    if constexpr (Role::red) {
        if constexpr (DP_RAW) {
            hc::red_down_r<cb_rdp, cb_hcst, cb_rt1, cb_rh, cb_r>(idx - RED0);
        } else {
            hc::red_down<cb_rdp, cb_hcst, cb_rt1, cb_rh>(idx - RED0, 64);
        }
        Q4_TS(8);
    }
    if constexpr (Role::hc) {
        hc::hc_up_gate_b<cb_h, cb_wu, cb_g, cb_xn, cb_bin>(B);
        Q4_TS(4);
        if constexpr (NCT("res")) {
            cb_pop_front(cb_wu, 32);
        }
    }
    // MoE
    if constexpr (Role::router) {
        moe::router_partial<C>(ridx % 4);
    }
    if constexpr (Role::hub) {
        moe::hub_compute<C>();
    }
    if constexpr (Role::exp) {
        moe::expert_compute<C, KB>(r, R);
    }
    // partial sum, combine
    if constexpr (Role::hc) {
        moe::hc_sum<C>(R);
        combine();
    }
#endif
}
