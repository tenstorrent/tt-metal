// SPDX-License-Identifier: Apache-2.0
// Decode tail as one program per chip: final HC mixer -> LM head (vocab split per chip) -> per-core top-32 ->
// per-row merge -> 2-chip candidate exchange over fabric -> sampling -> token into DRAM. See docs/LMHEAD_STAGE.md.
//
// Roles (compile-time flags): hc (64 mixer cores, hidden column tile j), leader (hc with j % 8 == 0), hub (mixer hub
// + hs gather/multicast, logical (10,9)), lm (LM head readers/compute, R per DRAM bank), xc (exchange core: fabric
// send on NCRISC, token gather on BRISC). Mergers are lm cores with a per-core row index (mrow < B).
//
// RISC split on an lm core: NCRISC streams its LM-head columns (bank-local, W columns per block, trid pipelined);
// TRISC: mixer (if hc) then matmul hs @ W -> fp32 logits tiles; BRISC: mixer traffic (if hc), then per-tile top-32
// scan per user row, list send to the row's merger, and (merger) merge / exchange / sample.
#include "lmhead.hpp"
#include "hc_mix.hpp"
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

using namespace q4;

struct Role {
    static constexpr bool lm = NCT("is_lm") == 1;
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool leader = NCT("is_leader") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
    static constexpr bool xc = NCT("is_xc") == 1;
    static constexpr bool bd = NCT("is_bd") == 1;  // bound board (top-32 pruning), NCRISC
};

// shared CBs (all cores, same address everywhere)
constexpr uint32_t cb_hs = NCT("cb_hs"), cb_mrg = NCT("cb_mrg"), cb_xg = NCT("cb_xg"), cb_xr = NCT("cb_xr"),
                   cb_tok = NCT("cb_tok"), cb_meta = NCT("cb_meta"), cb_ts = NCT("cb_ts"), cb_r = NCT("cb_r"),
                   cb_h = NCT("cb_h"), cb_ssr = NCT("cb_ssr"), cb_bd = NCT("cb_bd"), cb_bnd = NCT("cb_bnd");
// mixer CBs
constexpr uint32_t cb_x = NCT("cb_x"), cb_cst = NCT("cb_cst"), cb_nw = NCT("cb_nw"), cb_wd = NCT("cb_wd"),
                   cb_wu = NCT("cb_wu"), cb_sq = NCT("cb_sq"), cb_ss = NCT("cb_ss"), cb_xn = NCT("cb_xn"),
                   cb_dp = NCT("cb_dp"), cb_g = NCT("cb_g"), cb_bin = NCT("cb_bin"), cb_tmp = NCT("cb_tmp"),
                   cb_ssl = NCT("cb_ssl"), cb_dl = NCT("cb_dl"), cb_hsc = NCT("cb_hsc"), cb_inj = NCT("cb_inj"),
                   cb_dpr = NCT("cb_dpr");
// LM CBs
constexpr uint32_t cb_w = NCT("cb_w"), cb_lg = NCT("cb_lg"), cb_cand = NCT("cb_cand"), cb_scr = NCT("cb_scr"),
                   cb_mx = NCT("cb_mx"), cb_l2 = NCT("cb_l2"), cb_rm = NCT("cb_rm");

constexpr uint32_t SEM_SS = NCT("sem_ss"), SEM_DP = NCT("sem_dp"), SEM_R = NCT("sem_r"), SEM_H = NCT("sem_h"),
                   SEM_HS = NCT("sem_hs"), SEM_HS2 = NCT("sem_hs2"), SEM_MRG = NCT("sem_mrg"), SEM_XG = NCT("sem_xg"),
                   SEM_XR = NCT("sem_xr"), SEM_TOK = NCT("sem_tok"), SEM_LD = NCT("sem_ld"), SEM_GO = NCT("sem_go"),
                   SEM_BDN = NCT("sem_bdn"), SEM_BDC = NCT("sem_bdc");

constexpr uint32_t KT = 64;               // K tiles (2048 / 32)
constexpr uint32_t W = NCT("wblk");       // columns per weight block
constexpr uint32_t NBUF = NCT("nbuf");    // blocks in the weight ring
constexpr uint32_t NBANK = NCT("nbank");  // DRAM banks
constexpr uint32_t CPB = NCT("cpb");      // column tiles per bank (3880 / 8)
constexpr uint32_t RNOC = NCT("rnoc");    // NOC for weight reads
constexpr uint32_t DBG_LOGITS = NCT("dbg_logits");
constexpr uint32_t GATE = NCT("gate");
constexpr uint32_t RM_B = 8;  // B > RM_B: TRISC row maxima filter the BRISC scan (small B scans cheaply without)
constexpr uint32_t SORT_B =
    8;  // B <= SORT_B: cores send sorted lists  // LM stream waits until every mixer core has its inputs
constexpr uint32_t WT_BYTES = 1088;   // bfp8 tile
constexpr uint32_t KC = NCT("kc");    // k-rows per chunk
constexpr uint32_t CPBLK = KT / KC;   // chunks per block
constexpr uint32_t CH = KC * W;       // pages per chunk
constexpr uint32_t BLK = KT * W;      // pages per block
constexpr uint32_t DFL = NCT("dfl");  // chunks in flight per reader
static_assert(W <= 4, "one DEST subblock per block");
static_assert(DFL < NBUF * CPBLK, "ring must hold the chunks in flight + 1");

// common args
enum CA : uint32_t {
    A_X = 0,
    A_CST,
    A_NW,
    A_WD,
    A_WU,
    A_LM,
    A_PAR,
    A_OUT,
    A_DBG,
    A_LG,
    A_TS,
    A_B,
    A_VOFF,
    A_HUBX,
    A_HUBY,
    A_XCX,
    A_XCY,
    A_RA = 17,  // rect A x0 y0 x1 y1, n
    A_RB = 22,  // rect B x0 y0 x1 y1, n
    A_L = 27,
    A_GSEM,
    A_RSEL,
    A_DBGTOPK,
    A_MRG = 31,  // 32 x (x, y) merger coordinates
    A_BDX = 95,  // bound board core
    A_BDY,
    A_BRC,        // bound multicast rect x0 y0 x1 y1, n (covers every LM core)
    A_BON = 102,  // 1: top-32 pruning with the bound board
};
// per-core args
enum PA : uint32_t { P_CIDX = 0, P_J, P_LX, P_LY, P_BANK, P_C0, P_NCOL, P_LI, P_MROW, P_SND = 9, P_RN = 9, P_FAB = 23 };

#if defined(DM)
FORCE_INLINE uint32_t ca(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t pa(uint32_t i) { return get_arg_val<uint32_t>(i); }

// Multicast n bytes at local l1 `a` (same address on the receivers) + semaphore increment to every core but the
// hub (two rectangles: A = rows 0..8, B = row 9 without the hub).
FORCE_INLINE void mcast_all(uint32_t a, uint32_t n, uint32_t sem) {
    for (uint32_t q = 0; q < 2; q++) {
        const uint32_t o = q ? A_RB : A_RA;
        const uint64_t d = mc_addr(ca(o), ca(o + 1), ca(o + 2), ca(o + 3), a);
        noc_async_write_multicast(a, d, n, ca(o + 4));
    }
    noc_async_write_barrier();
    for (uint32_t q = 0; q < 2; q++) {
        const uint32_t o = q ? A_RB : A_RA;
        noc_semaphore_inc_multicast(mc_addr(ca(o), ca(o + 1), ca(o + 2), ca(o + 3), sem), 1, ca(o + 4));
    }
    noc_async_atomic_barrier();
}

// bound board rows [r0, r1): 32nd largest posted key per row -> cb_bnd, multicast to the LM rows when it grows
FORCE_INLINE void board_loop(uint32_t r0, uint32_t r1) {
    const uint32_t L = ca(A_L);
    volatile tt_l1_ptr int32_t* board = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bd));
    volatile tt_l1_ptr int32_t* out = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bnd));
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BDN));
    const uint32_t src = get_write_ptr(cb_bnd) + r0 * 4;
    const uint64_t dst = mc_addr(ca(A_BRC), ca(A_BRC + 1), ca(A_BRC + 2), ca(A_BRC + 3), src);
    uint32_t nref = 0;
    int32_t a[64];
    while (r0 < r1 && *done < L) {
        invalidate_l1_cache();
        bool ch = false;
        for (uint32_t r = r0; r < r1; r++) {
            for (uint32_t c = 0; c < L; c++) {
                a[c] = board[c * 32 + r];
            }
            const int32_t b = lm::kth_largest(a, L, lm::K - 1);
            if (b > out[r]) {
                out[r] = b;
                ch = true;
            }
        }
        if (ch) {
            noc_async_write_multicast(src, dst, (r1 - r0) * 4, ca(A_BRC + 4));
            noc_async_write_barrier();
            nref++;
        }
    }
    stamp<cb_ts>(21);
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t half = 0;
#else
    constexpr uint32_t half = 2048;
#endif
    reinterpret_cast<volatile tt_l1_ptr uint64_t*>(get_write_ptr(cb_ts) + half)[22] = nref;
}

FORCE_INLINE void send_raw(uint32_t src, uint32_t n, uint32_t x, uint32_t y, uint32_t dst, uint32_t sem) {
    noc_async_write(src, get_noc_addr(x, y, dst), n);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
}
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t cidx = pa(P_CIDX);
    stamp<cb_ts>(0);
#endif
#if defined(COMPILE_FOR_NCRISC)
    // ------------------------------------------------------------------ mixer inputs
    if constexpr (Role::hc || Role::hub) {
        cb_reserve_back(cb_cst, 12);
        read_pages(ca(A_CST), cb_cst, 0, 0, 12, 1);
    }
    if constexpr (Role::hc) {
        const uint32_t j = pa(P_J);
        cb_reserve_back(cb_x, 4);
        read_pages(ca(A_X), cb_x, 0, j, 4, 64);
        cb_reserve_back(cb_nw, 4);
        read_pages(ca(A_NW), cb_nw, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_cst, 12);
        cb_push_back(cb_x, 4);
        cb_push_back(cb_nw, 4);
        cb_reserve_back(cb_wd, 36);
        for (uint32_t s = 0; s < 4; s++) {
            read_pages(ca(A_WD), cb_wd, s * 9, (s * 64 + j) * 9, 9, 1);
        }
        cb_reserve_back(cb_wu, 32);
        for (uint32_t s = 0; s < 4; s++) {
            read_pages(ca(A_WU), cb_wu, s * 8, s * 64 + j, 8, 256);
        }
        noc_async_read_barrier();
        cb_push_back(cb_wd, 36);
        cb_push_back(cb_wu, 32);
        if constexpr (GATE) {
            noc_semaphore_inc(get_noc_addr(ca(A_HUBX), ca(A_HUBY), get_semaphore(SEM_LD)), 1);
        }
    } else if constexpr (Role::hub) {
        noc_async_read_barrier();
        cb_push_back(cb_cst, 12);
        if constexpr (GATE) {
            // every mixer core has its inputs: release the LM-head weight streams
            wait_sem(get_semaphore(SEM_LD), 64);
            for (uint32_t q = 0; q < 2; q++) {
                const uint32_t o = q ? A_RB : A_RA;
                noc_semaphore_inc_multicast(
                    mc_addr(ca(o), ca(o + 1), ca(o + 2), ca(o + 3), get_semaphore(SEM_GO)), 1, ca(o + 4));
            }
            noc_async_atomic_barrier();
        }
    }
    stamp<cb_ts>(1);
    // ------------------------------------------------------------------ LM head weight stream
    if constexpr (Role::lm) {
        if constexpr (GATE) {
            wait_sem(get_semaphore(SEM_GO), 1);
        }
        const uint32_t bank = pa(P_BANK), c0 = pa(P_C0), ncol = pa(P_NCOL);
        const uint8_t rn = (uint8_t)pa(P_RN);  // NOC for this core's weight reads
        const uint32_t base = (uint32_t)get_noc_addr_from_bank_id<true>(bank, ca(A_LM), rn);
        const uint64_t base64 = get_noc_addr_from_bank_id<true>(bank, ca(A_LM), rn);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, rn);
        const uint32_t ring = get_write_ptr(cb_w);
        // chunk = KC k-rows x W columns (CH pages, pushed as a unit); at most DFL chunks in flight
        const uint32_t nblk = (ncol + W - 1) / W;
        const uint32_t nch = nblk * CPBLK;
        for (uint32_t i = 0; i < nch + DFL; i++) {
            if (i < nch) {
                const uint32_t b = i / CPBLK, c = i % CPBLK;
                const uint32_t w = (ncol - b * W) < W ? (ncol - b * W) : W;
                cb_reserve_back(cb_w, ((i < DFL ? i : DFL) + 1) * CH);
                uint32_t l1 = ring + ((b % NBUF) * BLK + c * CH) * WT_BYTES;
                const uint32_t trid = (i & 7) + 1;
                noc_async_read_one_packet_set_state(base64, w * WT_BYTES, 0, rn);
                noc_async_read_set_trid(trid, rn);
                uint32_t src = ((c * KC) * CPB + c0 + b * W) * WT_BYTES;
                for (uint32_t k = 0; k < KC; k++) {
                    noc_async_read_one_packet_with_state_with_trid(base, src, l1, trid, rn);
                    src += CPB * WT_BYTES;
                    l1 += w * WT_BYTES;
                }
            }
            if (i >= DFL) {
                noc_async_read_barrier_with_trid(((i - DFL) & 7) + 1, rn);
                cb_push_back(cb_w, CH);
                if (i == DFL) {
                    stamp<cb_ts>(2);
                }
            }
        }
        stamp<cb_ts>(3);
    }
    // ------------------------------------------------------------------ exchange core: fabric send of the B lists
    if constexpr (Role::xc) {
        const uint32_t B = ca(A_B);
        wait_sem(get_semaphore(SEM_XG), B);
        stamp<cb_ts>(4);
        size_t ai = P_FAB + 2;  // [dst_mesh, dst_chip] then the fabric connection args
        auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(ai);
        conn.open();
        auto rid = PacketHeaderPool::allocate_header_n(1);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
        fabric_set_unicast_route<false>(hdr, 1);
        const uint32_t xx = ca(A_XCX), xy = ca(A_XCY), gsem = ca(A_GSEM);
        const uint32_t dst0 = get_write_ptr(cb_xr) + ca(A_RSEL);
        const uint32_t src0 = get_write_ptr(cb_xg);
        uint32_t npk = 0;
        for (uint32_t r = 0; r < B; r += 8) {
            const uint32_t n = ((B - r) < 8 ? (B - r) : 8) * lm::LIST_BYTES;
            hdr->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(xx, xy, dst0 + r * lm::LIST_BYTES), get_noc_addr(xx, xy, gsem), 1, false},
                n);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src0 + r * lm::LIST_BYTES, n);
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            npk++;
        }
        conn.close();
        noc_async_full_barrier();
        stamp<cb_ts>(5);
        // global semaphore: the other chip may increment it before this program starts; reset by the receiver
        wait_sem(gsem, npk);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem), 0);
        stamp<cb_ts>(6);
        const uint32_t s_xr = get_semaphore(SEM_XR);
        for (uint32_t r = 0; r < B; r++) {
            noc_semaphore_inc(get_noc_addr(ca(A_MRG + 2 * r), ca(A_MRG + 2 * r + 1), s_xr), 1);
        }
        noc_async_atomic_barrier();
    }
    // ------------------------------------------------------------------ bound board (top-32 pruning)
    // Every LM core posts, per row, the best key it has inserted (slot li of cb_bd; posts only grow). Any 32 slots
    // are 32 distinct vocab entries, so the 32nd largest posted key of row r is a lower bound on row r's final
    // 32nd-best key: multicast to all LM cores (cb_bnd), which then skip values below it. Stale or lost posts only
    // weaken the bound; the board is cleared here before use and the LM cores clear their cb_bnd before scanning.
    // NCRISC clears the board and serves rows 0..15; BRISC (after its mixer work) serves rows 16..31.
    if constexpr (Role::bd) {
        if (ca(A_BON)) {
            volatile tt_l1_ptr int32_t* board = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bd));
            volatile tt_l1_ptr int32_t* out = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bnd));
            for (uint32_t i = 0; i < 64 * 32; i++) {
                board[i] = lm::KEY_MIN;
            }
            for (uint32_t r = 0; r < 32; r++) {
                out[r] = lm::KEY_MIN;
            }
            noc_semaphore_inc(get_noc_addr(get_semaphore(SEM_BDC)), 1);  // BRISC may start
            noc_async_atomic_barrier();
            stamp<cb_ts>(20);
            const uint32_t B = ca(A_B);
            board_loop(0, B < 16 ? B : 16);
        }
    }
    ts_flush<cb_ts>(ca(A_TS), cidx);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t B = ca(A_B);
    const uint32_t s_ss = get_semaphore(SEM_SS), s_dp = get_semaphore(SEM_DP), s_r = get_semaphore(SEM_R),
                   s_h = get_semaphore(SEM_H), s_hs = get_semaphore(SEM_HS);
    const uint32_t hub_x = ca(A_HUBX), hub_y = ca(A_HUBY);
    // merger: prefetch its sampling params row
    const uint32_t mrow = Role::lm ? pa(P_MROW) : 0xFFFFFFFFu;
    const bool merger = Role::lm && mrow < B;
    const uint32_t scr = Role::lm ? get_write_ptr(cb_scr) : 0;  // out list | remote list | params
    if (merger) {
        const InterleavedAddrGen<true> gp{.bank_base_address = ca(A_PAR), .page_size = 64};
        noc_async_read(gp.get_noc_addr(mrow), scr + 512, 64);
    }
    // ------------------------------------------------------------------ mixer traffic
    if constexpr (Role::leader) {
        // publish this leader's dpr address to the 7 other cores of its group (dpr exists on leaders + hub only)
        const uint32_t a = get_write_ptr(cb_dpr);
        for (uint32_t i = 0; i < 7; i++) {
            noc_inline_dw_write(get_noc_addr(pa(P_SND + 2 * i), pa(P_SND + 2 * i + 1), get_write_ptr(cb_meta)), a);
        }
        noc_async_write_barrier();
    }
    if constexpr (Role::hc) {
        const uint32_t j = pa(P_J), lx = pa(P_LX), ly = pa(P_LY);
        cb_wait_front(cb_ss, 1);
        send_tiles(cb_ss, 0, 1, lx, ly, cb_ssr, j % 8, s_ss);
        if constexpr (Role::leader) {
            wait_sem(s_ss, 8);
            cb_reserve_back(cb_ssr, 8);
            cb_push_back(cb_ssr, 8);
            cb_wait_front(cb_ssl, 1);
            send_tiles(cb_ssl, 0, 1, hub_x, hub_y, cb_ssr, j / 8, s_ss);
        }
        wait_sem(s_r, 1);
        cb_reserve_back(cb_r, 4);
        cb_push_back(cb_r, 4);
        stamp<cb_ts>(1);
        cb_wait_front(cb_dp, 9);
        {
            uint32_t dpr;
            if constexpr (Role::leader) {
                dpr = get_write_ptr(cb_dpr);
            } else {
                invalidate_l1_cache();
                dpr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0];
            }
            const uint32_t tsz = get_tile_size(cb_dp);
            send_raw(get_read_ptr(cb_dp), 9 * tsz, lx, ly, dpr + (j % 8) * 9 * tsz, s_dp);
        }
        if constexpr (Role::leader) {
            wait_sem(s_dp, 8);
            cb_reserve_back(cb_dpr, 72);
            cb_push_back(cb_dpr, 72);
            cb_wait_front(cb_dl, 9);
            send_tiles(cb_dl, 0, 9, hub_x, hub_y, cb_dpr, (j / 8) * 9, s_dp);
        }
        wait_sem(s_h, 1);
        cb_reserve_back(cb_h, 8);
        cb_push_back(cb_h, 8);
        stamp<cb_ts>(2);
        cb_wait_front(cb_bin, 1);
        send_tiles(cb_bin, 0, 1, hub_x, hub_y, cb_hs, j, s_hs);
        stamp<cb_ts>(3);
    }
    if constexpr (Role::hub) {
        wait_sem(s_ss, 8);
        cb_reserve_back(cb_ssr, 8);
        cb_push_back(cb_ssr, 8);
        cb_wait_front(cb_r, 4);
        mcast_all(get_read_ptr(cb_r), 4 * get_tile_size(cb_r), s_r);
        stamp<cb_ts>(1);
        wait_sem(s_dp, 8);
        cb_reserve_back(cb_dpr, 72);
        cb_push_back(cb_dpr, 72);
        cb_wait_front(cb_h, 8);
        mcast_all(get_read_ptr(cb_h), 8 * get_tile_size(cb_h), s_h);
        stamp<cb_ts>(2);
        wait_sem(s_hs, 64);
        stamp<cb_ts>(3);
        mcast_all(get_write_ptr(cb_hs), 64 * get_tile_size(cb_hs), get_semaphore(SEM_HS2));
        stamp<cb_ts>(4);
    }
    // ------------------------------------------------------------------ LM: top-32 per row over this core's columns
    if constexpr (Role::lm) {
        const uint32_t cand = get_write_ptr(cb_cand);
        for (uint32_t r = 0; r < B; r++) {
            lm::list_init(cand + r * lm::LIST_BYTES);
        }
        wait_sem(get_semaphore(SEM_HS2), 1);
        cb_reserve_back(cb_hs, 64);
        cb_push_back(cb_hs, 64);
        stamp<cb_ts>(4);
        const uint32_t bank = pa(P_BANK), c0 = pa(P_C0), ncol = pa(P_NCOL), voff = ca(A_VOFF);
        const InterleavedAddrGenFast<true> glg{
            .bank_base_address = ca(A_LG), .page_size = 4096, .data_format = DataFormat::Float32};
        // bound board: own bests (posted) and the board's bounds (multicast into cb_bnd)
        const bool bon = ca(A_BON) != 0;
        const bool use_rm = B > RM_B;
        const uint32_t mxa = get_write_ptr(cb_mx);
        int32_t* mx = reinterpret_cast<int32_t*>(mxa);
        volatile tt_l1_ptr int32_t* bnd = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bnd));
        for (uint32_t r = 0; r < 32; r++) {
            mx[r] = lm::KEY_MIN;
            bnd[r] = lm::KEY_MIN;
        }
        const uint64_t post = get_noc_addr(ca(A_BDX), ca(A_BDY), get_write_ptr(cb_bd) + pa(P_LI) * 128);
        for (uint32_t t = 0; t < ncol; t++) {
            cb_wait_front(cb_lg, 1);
            if (use_rm) {
                cb_wait_front(cb_rm, 1);
            }
            invalidate_l1_cache();
            const uint32_t n = (c0 + t) * NBANK + bank;  // local column tile
            const uint32_t tile = get_read_ptr(cb_lg);
            noc_async_writes_flushed();  // the previous post has left mx
            const bool grew = lm::scan_tile(tile, use_rm ? get_read_ptr(cb_rm) : 0, cand, B, voff + n * 32, bnd, mx);
            if (bon && grew) {
                noc_async_write(mxa, post, B * 4);
            }
            if constexpr (DBG_LOGITS) {
                noc_async_write_tile(n, glg, tile);
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_lg, 1);
            if (use_rm) {
                cb_pop_front(cb_rm, 1);
            }
        }
        if (bon) {
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(ca(A_BDX), ca(A_BDY), get_semaphore(SEM_BDN)), 1);
        }
        // small batches: sort the lists so the merger can stop early in each list
        // small batches: sort the lists so the merger can stop early in each list
        const bool sorted = B <= SORT_B;
        if (sorted) {
            for (uint32_t r = 0; r < B; r++) {
                lm::heap_sort(cand + r * lm::LIST_BYTES);
            }
        }
        stamp<cb_ts>(5);
        asm volatile("" ::: "memory");
        // send row r's list to its merger, slot li
        const uint32_t li = pa(P_LI), mrg = get_write_ptr(cb_mrg), s_mrg = get_semaphore(SEM_MRG);
        for (uint32_t r = 0; r < B; r++) {
            noc_async_write(
                cand + r * lm::LIST_BYTES,
                get_noc_addr(ca(A_MRG + 2 * r), ca(A_MRG + 2 * r + 1), mrg + li * lm::LIST_BYTES),
                lm::LIST_BYTES);
        }
        noc_async_write_barrier();
        for (uint32_t r = 0; r < B; r++) {
            noc_semaphore_inc(get_noc_addr(ca(A_MRG + 2 * r), ca(A_MRG + 2 * r + 1), s_mrg), 1);
        }
        noc_async_atomic_barrier();
        stamp<cb_ts>(6);
        // ---------------------------------------------------------------- merger of row mrow
        if (merger) {
            const uint32_t L = ca(A_L);
            const uint32_t out = scr, rem = scr + 256, par = scr + 512, fin = scr + 768;
            wait_sem(s_mrg, L);
            invalidate_l1_cache();
            stamp<cb_ts>(10);
            // the row's final board bound (cb_bnd) is a valid starting threshold for the unsorted merge
            lm::merge_lists(
                out,
                mrg,
                L,
                sorted,
                bon ? reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(cb_bnd))[mrow] : lm::KEY_MIN);
            stamp<cb_ts>(11);
            stamp<cb_ts>(7);
            asm volatile("" ::: "memory");
            const uint32_t xx = ca(A_XCX), xy = ca(A_XCY);
            send_raw(out, lm::LIST_BYTES, xx, xy, get_write_ptr(cb_xg) + mrow * lm::LIST_BYTES, get_semaphore(SEM_XG));
            wait_sem(get_semaphore(SEM_XR), 1);
            stamp<cb_ts>(8);
            noc_async_read(
                get_noc_addr(xx, xy, get_write_ptr(cb_xr) + ca(A_RSEL) + mrow * lm::LIST_BYTES), rem, lm::LIST_BYTES);
            noc_async_read_barrier();
            lm::merge2(fin, out, rem);
            volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(par);
            const uint32_t i = lm::sample(fin, p);
            const uint32_t tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fin + 128)[i];
            noc_inline_dw_write(get_noc_addr(xx, xy, get_write_ptr(cb_tok) + 4 * mrow), tok);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(xx, xy, get_semaphore(SEM_TOK)), 1);
            stamp<cb_ts>(9);
            // advance the draw counter (persistent params row); optional debug: final candidates (fp32 bits, ids)
            p[lm::P_COUNTER] = p[lm::P_COUNTER] + 1;
            const InterleavedAddrGen<true> gp{.bank_base_address = ca(A_PAR), .page_size = 64};
            noc_async_write(par, gp.get_noc_addr(mrow), 64);
            if (ca(A_DBGTOPK)) {
                int32_t* k = reinterpret_cast<int32_t*>(fin);
                for (uint32_t q = 0; q < lm::K; q++) {
                    k[q] = (int32_t)lm::key2f(k[q]);
                }
                asm volatile("" ::: "memory");
                const InterleavedAddrGen<true> gd{.bank_base_address = ca(A_DBG), .page_size = 256};
                noc_async_write(fin, gd.get_noc_addr(mrow), 256);
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
        }
    }
    if constexpr (Role::bd) {
        if (ca(A_BON) && B > 16) {
            wait_sem(get_semaphore(SEM_BDC), 1);  // board cleared by the NCRISC
            board_loop(16, B);
        }
    }
    // ------------------------------------------------------------------ exchange core: tokens -> DRAM
    if constexpr (Role::xc) {
        wait_sem(get_semaphore(SEM_TOK), B);
        stamp<cb_ts>(4);
        // rows >= B carry no token: write 0 (layer 0 of the next step gathers embedding rows for all 32 ids)
        volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tok));
        for (uint32_t r = B; r < 32; r++) {
            tk[r] = 0;
        }
        const InterleavedAddrGen<true> go{.bank_base_address = ca(A_OUT), .page_size = 128};
        noc_async_write(get_write_ptr(cb_tok), go.get_noc_addr(0), 128);
        noc_async_write_barrier();
        stamp<cb_ts>(5);
    }
    ts_flush<cb_ts>(ca(A_TS), cidx);
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    if constexpr (Role::hc || Role::hub) {
        compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    } else if constexpr (Role::lm) {
        compute_kernel_hw_startup(cb_hs, cb_w, cb_lg);
    }
    if constexpr (Role::hc) {
        hc::hc_sumsq<cb_x, cb_cst, cb_sq, cb_ss>();
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_ssr, 8);
        cb_reserve_back(cb_ssl, 1);
        hc::sum_tiles(cb_ssr, 8, 1, 0, cb_ssl, 0);
        cb_push_back(cb_ssl, 1);
    }
    if constexpr (Role::hub) {
        hc::hub_norm<cb_ssr, cb_hsc, cb_cst, cb_r>(eps_bits);
    }
    if constexpr (Role::hc) {
        hc::hc_normalize<cb_x, cb_r, cb_nw, cb_tmp, cb_xn>();
        hc::hc_down_partial<cb_xn, cb_wd, cb_dp>();
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_dpr, 72);
        cb_reserve_back(cb_dl, 9);
        for (uint32_t n = 0; n < 9; n++) {
            hc::sum_tiles(cb_dpr, 8, 9, n, cb_dl, n);
        }
        cb_push_back(cb_dl, 9);
    }
    if constexpr (Role::hub) {
        hc::hub_down<cb_dpr, cb_hsc, cb_cst, cb_h, cb_inj>();
    }
    if constexpr (Role::hc) {
        hc::hc_up_gate<cb_h, cb_wu, cb_g, cb_xn, cb_bin>();
    }
    if constexpr (Role::lm) {
        const uint32_t ncol = get_arg_val<uint32_t>(0);
        const bool use_rm = get_arg_val<uint32_t>(1) > RM_B;
        cb_wait_front(cb_hs, KT);
        cfg_mm(cb_hs, cb_w, cb_lg);
        matmul_init(cb_hs, cb_w);
        const uint32_t nblk = (ncol + W - 1) / W;
        for (uint32_t b = 0; b < nblk; b++) {
            const uint32_t w = (ncol - b * W) < W ? (ncol - b * W) : W;
            tile_regs_acquire();
            for (uint32_t c = 0; c < CPBLK; c++) {
                cb_wait_front(cb_w, CH);
                for (uint32_t k = 0; k < KC; k++) {
                    for (uint32_t q = 0; q < w; q++) {
                        matmul_tiles(cb_hs, cb_w, c * KC + k, k * w + q, q);
                    }
                }
                cb_pop_front(cb_w, CH);
            }
            tile_regs_commit();
            cb_reserve_back(cb_lg, w);
            if (use_rm) {
                cb_reserve_back(cb_l2, w);
            }
            tile_regs_wait();
            for (uint32_t q = 0; q < w; q++) {
                pack_tile<true>(q, cb_lg, q);
                if (use_rm) {
                    pack_tile<true>(q, cb_l2, q);
                }
            }
            tile_regs_release();
            cb_push_back(cb_lg, w);
            if (!use_rm) {
                continue;
            }
            cb_push_back(cb_l2, w);
            // exact fp32 row maxima of each logits tile (column 0 of cb_rm) for the BRISC scan's row filter:
            // the copy is unpacked straight to DEST (UnpackToDestFp32) and reduced on the SFPU
            cb_wait_front(cb_l2, w);
            cb_reserve_back(cb_rm, w);
            cfg_un(cb_l2, cb_rm);
            copy_init(cb_l2);
            sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
            for (uint32_t q = 0; q < w; q++) {
                tile_regs_acquire();
                copy_tile(cb_l2, q, 0);
                sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_rm, q);
                tile_regs_release();
            }
            cb_pop_front(cb_l2, w);
            cb_push_back(cb_rm, w);
            cfg_mm(cb_hs, cb_w, cb_lg);
            matmul_init(cb_hs, cb_w);
        }
    }
#endif
#if defined(DM)
    // exit barrier: no NOC transaction (e.g. a semaphore inc) of this RISC may still be in flight when the next
    // program starts on this core (dynamic-NOC counters resync at program start; see moe_layer.cpp q4_exit_barrier)
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        noc_async_full_barrier(0);
        noc_async_full_barrier(1);
    } else {
        noc_async_full_barrier();
    }
#endif
}
