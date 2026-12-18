// SPDX-License-Identifier: Apache-2.0
// PLE (per-layer n-gram embedding) decode program of layer 1, one program per chip (replicated work, no exchange).
// See docs/PLE_STAGE.md. Per user row (32 rows = slots, all processed):
//   key = emb @ Wk [8192 = 4 streams x 2048], val = emb @ Wv [2048]
//   d_s = <key_s * rk_s * (1+wk_s), h_s * rq_s * (1+wq_s)> / sqrt(2048),  rk/rq = rsqrt(mean(x_s^2) + eps)
//   gate_s = sign(d_s) sqrt(|d_s|); sg_s = sigmoid(gate_s); gv_s = sg_s * val
//   cin_s = gv_s * rsqrt(sg_s^2 mean(val^2) + eps) * (1 + wc_s)
//   conv = w0 st[0] + w1 st[3] + w2 st[6] + w3 cin; out = h + gv + silu(conv); state <- [st[1..8], cin]
//
// Roles: worker j (64 cores, hidden column tile j of all 4 streams, all reads from DRAM bank j % 8), hub (emb read +
// multicast, partial-sum reduce, per-row scalar math, multicast of [sg | cs]). Other cores run an empty kernel.
//
// Worker partial tile (fp32, row = user): col s = sum key_s^2, col 4+s = sum key_s h_s (1+wk)(1+wq),
// col 8+s = sum h_s^2, col 12 = sum val^2 over the core's 32 channels (via matmul with E_c, c = column).
#include "common.hpp"
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif
#if defined(TRISC)
#include "api/compute/eltwise_unary/sqrt.h"
#endif

using namespace q4;

struct Role {
    static constexpr bool wk = NCT("is_wk") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
    static constexpr bool lead = NCT("is_lead") == 1;  // worker j = 8 g: sums the partials of workers 8 g .. 8 g + 7
};

// shared CBs (same address on every core)
constexpr uint32_t cb_emb = NCT("cb_emb"), cb_g = NCT("cb_g"), cb_pr = NCT("cb_pr"), cb_ts = NCT("cb_ts"),
                   cb_lp = NCT("cb_lp");
// worker / hub CBs
constexpr uint32_t cb_cst = NCT("cb_cst"), cb_w = NCT("cb_w"), cb_h = NCT("cb_h"), cb_hd = NCT("cb_hd"),
                   cb_wqk = NCT("cb_wqk"), cb_wc = NCT("cb_wc"), cb_cw = NCT("cb_cw"), cb_st = NCT("cb_st"),
                   cb_key = NCT("cb_key"), cb_val = NCT("cb_val"), cb_a = NCT("cb_a"), cb_sq = NCT("cb_sq"),
                   cb_part = NCT("cb_part"), cb_gv = NCT("cb_gv"), cb_t = NCT("cb_t"), cb_cp = NCT("cb_cp"),
                   cb_wc3 = NCT("cb_wc3"), cb_ls = NCT("cb_ls"), cb_cinb = NCT("cb_cinb"), cb_out = NCT("cb_out"),
                   cb_hs = NCT("cb_hs"), cb_hx = NCT("cb_hx"), cb_hy = NCT("cb_hy"), cb_rx = NCT("cb_rx"),
                   cb_hs2 = NCT("cb_hs2"), cb_act = NCT("cb_act");

constexpr uint32_t SEM_EMB = NCT("sem_emb"), SEM_PR = NCT("sem_pr"), SEM_G = NCT("sem_g"), SEM_LP = NCT("sem_lp");
constexpr uint32_t SE = NCT("se");
constexpr uint32_t WLATE = NCT("wlate");  // conv-state shift writes after the partial send (1) or at state arrival (0)
                                          // // conv state read before (1) or after (0) the weight stream

constexpr uint32_t KT = 64;           // K tiles of emb (2048 / 32)
constexpr uint32_t NQ = 3;            // weight columns per worker: key streams 2c, 2c+1 (chip c) + val
constexpr uint32_t KC = NCT("kc");    // k-rows per chunk
constexpr uint32_t DFL = NCT("dfl");  // chunks in flight
constexpr uint32_t NCH = KT / KC;
constexpr uint32_t WT_BYTES = 1088;  // bfp8 tile
constexpr uint32_t NW = 64;          // workers
constexpr uint32_t NG = 8;           // leader groups
// const tiles (tt/fused/ple.py ple_consts): E_c (c < 13), Sh_k (k < 3: cols 4k+s -> s), Bc12 (col 12 -> cols 0..3),
// P_s (col s -> col 0)
constexpr uint32_t C_E = 0, C_SH = 13, C_BC = 16, C_P = 17, N_CST = 21;

enum CA : uint32_t {
    A_H = 0,  // hin [32, 8192] fp32
    A_EMB,    // emb [32, 2048] bf16
    A_WK,     // bank-packed [Wk | Wv] tiles, bfp8 (pack_ple_weights)
    A_WV,     // unused
    A_WQK,    // [32, 8192] fp32, row 0 = (1 + wk)(1 + wq)
    A_WC,     // [64, 8192] fp32: tile row 0: row 0 = 1 + norm_conv; tile row 1: row 0 = (1 + norm_conv) * tap 3
    A_CW,     // [4*32, 8192] bf16, tile row t: row 0 = conv tap t
    A_ST,     // conv state [9, 1, 32, 8192] bf16
    A_OUT,    // hout [32, 8192] fp32
    A_CST,    // const tiles
    A_TS,
    A_HUBX,
    A_HUBY,
    A_RA = 13,  // rect A x0 y0 x1 y1 n
    A_RB = 18,  // rect B x0 y0 x1 y1 n
    A_CHIP = 23,
    A_RX,    // hub: L1 address of the receive slot (persistent L1 buffer, parity slot) for the other chip's S
    A_GSEM,  // hub: global semaphore incremented by the other chip's packet
    A_ACT,   // active-slot mask [1, 32] int32 RM (tt.fused.common.active_tensor); 0: every slot active
};
enum PA : uint32_t { P_CIDX = 0, P_J, P_RN, P_LX, P_LY, P_FAB = 5 };

#if defined(DM)
FORCE_INLINE uint32_t ca(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t pa(uint32_t i) { return get_arg_val<uint32_t>(i); }

// active-slot mask -> bit r = slot r active (all ones without a mask tensor)
FORCE_INLINE uint32_t read_active() {
    const uint32_t a = ca(A_ACT);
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

// Row runs of an active mask: (byte offset in the tile, bytes) per face for each run of consecutive active rows.
// Row r of a bf16 tile = 32 B in face 2*(r/16) and 32 B in face 2*(r/16)+1 at row r%16.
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

// In L1: copy the active rows (runs) of tiles [src, src+n) of cb_s into tiles [dst, dst+n) of cb_d (NOC reads of
// this core's own L1; full-tile DRAM writes afterwards, so inactive rows keep their old bytes exactly: small partial
// DRAM writes were tried and slow the whole program by ~30 us).
FORCE_INLINE void copy_rows(uint32_t cb_s, uint32_t src, uint32_t cb_d, uint32_t dst, uint32_t n, const RowRuns& rr) {
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t ls = get_read_ptr(cb_s) + (src + i) * 2048, ld = get_read_ptr(cb_d) + (dst + i) * 2048;
        for (uint32_t q = 0; q < rr.n; q++) {
            noc_async_read(get_noc_addr(ls + rr.off[q]), ld + rr.off[q], rr.len[q]);
        }
    }
}

// multicast n bytes at local `a` (same address on the receivers) + semaphore increment to every core but the hub
FORCE_INLINE void mcast_all(uint32_t a, uint32_t n, uint32_t sem) {
    for (uint32_t q = 0; q < 2; q++) {
        const uint32_t o = q ? A_RB : A_RA;
        noc_async_write_multicast(a, mc_addr(ca(o), ca(o + 1), ca(o + 2), ca(o + 3), a), n, ca(o + 4));
    }
    noc_async_write_barrier();
    for (uint32_t q = 0; q < 2; q++) {
        const uint32_t o = q ? A_RB : A_RA;
        noc_semaphore_inc_multicast(mc_addr(ca(o), ca(o + 1), ca(o + 2), ca(o + 3), sem), 1, ca(o + 4));
    }
    noc_async_atomic_barrier();
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// conv state (9 rows), conv taps 0..2, (1 + wc) and (1 + wc) * tap 3 of the worker's 4 channel tiles
FORCE_INLINE void read_state(uint32_t j) {
    cb_reserve_back(cb_st, 36);
    for (uint32_t r = 0; r < 9; r++) {
        read_pages(ca(A_ST), cb_st, r * 4, r * 256 + j, 4, 64);
    }
    cb_reserve_back(cb_cw, 12);
    for (uint32_t t = 0; t < 3; t++) {
        read_pages(ca(A_CW), cb_cw, t * 4, t * 256 + j, 4, 64);
    }
    cb_reserve_back(cb_wc, 4);
    read_pages(ca(A_WC), cb_wc, 0, j, 4, 64);
    cb_reserve_back(cb_wc3, 4);
    read_pages(ca(A_WC), cb_wc3, 0, 256 + j, 4, 64);
    noc_async_read_barrier();
    cb_push_back(cb_st, 36);
    cb_push_back(cb_cw, 12);
    cb_push_back(cb_wc, 4);
    cb_push_back(cb_wc3, 4);
}
#endif

#if defined(TRISC)
// out[o0 + i] = a[ia + i] (*) b[ib + i] for i < n, plain multiply
// Hub per-row scalars live in cols 0..3: SFPU over faces 0 and 2 only (VectorMode::C), half the work of a full tile
constexpr VectorMode VC = VectorMode::C;
ALWI void vc_mul(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, 8 /* ITERATIONS */, DST_ACCUM_MODE),
        a,
        b,
        o,
        VC)));
}
ALWI void vc_sqrt(uint32_t i) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX, 8 /*ITERATIONS*/, DST_ACCUM_MODE, false), i, VC));
}
ALWI void mul_n(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib, uint32_t n, uint32_t o, uint32_t o0) {
    cfg_bin(a, b, o);
    mul_init(a, b);
    for (uint32_t i = 0; i < n; i++) {
        tile_regs_acquire();
        mul_tiles(a, b, ia + i, ib + i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, o, o0 + i);
        tile_regs_release();
    }
}
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t cidx = pa(P_CIDX);
    stamp<cb_ts>(0);
#endif
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (Role::hub) {
        cb_reserve_back(cb_emb, KT);
        read_pages(ca(A_EMB), cb_emb, 0, 0, KT, 1);
        cb_reserve_back(cb_cst, N_CST);
        read_pages(ca(A_CST), cb_cst, 0, 0, N_CST, 1);
        noc_async_read_barrier();
        cb_push_back(cb_emb, KT);
        cb_push_back(cb_cst, N_CST);
        stamp<cb_ts>(1);
        // S exchange: this chip's partial sums (key terms of its 2 streams) -> other chip's hub; receive theirs
        cb_wait_front(cb_hs, 1);
        stamp<cb_ts>(4);
        size_t ai = P_FAB + 2;  // [dst_mesh, dst_chip] then the fabric connection args
        auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(ai);
        conn.open();
        auto rid = PacketHeaderPool::allocate_header_n(1);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
        fabric_set_unicast_route<false>(hdr, 1);
        const uint32_t hx = ca(A_HUBX), hy = ca(A_HUBY), rx = ca(A_RX), gsem = ca(A_GSEM);
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(hx, hy, rx), get_noc_addr(hx, hy, gsem), 1, false},
            2048);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(get_read_ptr(cb_hs), 2048);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(hx, hy, rx + 2048), get_noc_addr(hx, hy, gsem), 1, false},
            2048);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(get_read_ptr(cb_hs) + 2048, 2048);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
        conn.close();
        noc_async_full_barrier();
        stamp<cb_ts>(5);
        wait_sem(gsem, 2);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem), 0);
        stamp<cb_ts>(6);
        cb_reserve_back(cb_rx, 1);
        noc_async_read(get_noc_addr(hx, hy, rx), get_write_ptr(cb_rx), 4096);
        noc_async_read_barrier();
        cb_push_back(cb_rx, 1);
    }
    if constexpr (Role::wk) {
        const uint32_t j = pa(P_J);
        cb_reserve_back(cb_cst, N_CST);
        read_pages(ca(A_CST), cb_cst, 0, 0, N_CST, 1);
        cb_reserve_back(cb_h, 4);
        read_pages(ca(A_H), cb_h, 0, j, 4, 64);
        cb_reserve_back(cb_hd, 4);  // same tiles, unpacked straight to DEST (exact fp32 residual)
        read_pages(ca(A_H), cb_hd, 0, j, 4, 64);
        cb_reserve_back(cb_wqk, 4);
        read_pages(ca(A_WQK), cb_wqk, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_cst, N_CST);
        cb_push_back(cb_h, 4);
        cb_push_back(cb_hd, 4);
        cb_push_back(cb_wqk, 4);
        stamp<cb_ts>(1);
        if constexpr (SE) {
            read_state(j);
            stamp<cb_ts>(3);
        }
        // weights (bank-packed, tt/fused/ple.py pack_ple_weights): worker j's 320 tiles are contiguous in bank j % 8
        // at bank-local tile (j / 8) * 320, k-major, slot k*5 + q (q < 4: Wk column s*64 + j, q = 4: Wv column j)
        const uint32_t bank = j % 8;
        const uint8_t rn = (uint8_t)pa(P_RN);
        const uint64_t bk64 = get_noc_addr_from_bank_id<true>(bank, ca(A_WK), rn);
        const uint32_t bk = (uint32_t)bk64;
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, rn);
        noc_async_read_one_packet_set_state(bk64, NQ * WT_BYTES, 0, rn);
        const uint32_t ring = get_write_ptr(cb_w);
        const uint32_t jl = j / 8;
        for (uint32_t i = 0; i < NCH + DFL; i++) {
            if (i < NCH) {
                const uint32_t trid = (i & 7) + 1;
                noc_async_read_set_trid(trid, rn);
                uint32_t l1 = ring + i * KC * NQ * WT_BYTES;
                for (uint32_t k = i * KC; k < (i + 1) * KC; k++) {
                    noc_async_read_one_packet_with_state_with_trid(
                        bk, (jl * KT * NQ + k * NQ) * WT_BYTES, l1, trid, rn);
                    l1 += NQ * WT_BYTES;
                }
            }
            if (i >= DFL) {
                noc_async_read_barrier_with_trid(((i - DFL) & 7) + 1, rn);
                cb_reserve_back(cb_w, KC * NQ);
                cb_push_back(cb_w, KC * NQ);
            }
        }
        stamp<cb_ts>(2);
        if constexpr (!SE) {
            read_state(j);
            stamp<cb_ts>(3);
        }
    }
    if constexpr (Role::wk || Role::hub) {
        ts_flush<cb_ts>(ca(A_TS), cidx);
    }
#elif defined(COMPILE_FOR_BRISC)
    if constexpr (Role::hub) {
        cb_wait_front(cb_emb, KT);
        mcast_all(get_read_ptr(cb_emb), KT * 2048, get_semaphore(SEM_EMB));
        stamp<cb_ts>(1);
        wait_sem(get_semaphore(SEM_PR), NG);
        cb_reserve_back(cb_pr, NG);
        cb_push_back(cb_pr, NG);
        stamp<cb_ts>(2);
        cb_wait_front(cb_g, 8);
        mcast_all(get_read_ptr(cb_g), 8 * 4096, get_semaphore(SEM_G));
        stamp<cb_ts>(3);
        ts_flush<cb_ts>(ca(A_TS), cidx);
    }
    if constexpr (Role::wk) {
        const uint32_t j = pa(P_J);
        // inactive slots (empty / mid-prefill): their conv-state rows are left exactly as they are (no shift)
        const uint32_t act = read_active();
        RowRuns rr;
        make_runs(act, rr);
        wait_sem(get_semaphore(SEM_EMB), 1);
        cb_reserve_back(cb_emb, KT);
        cb_push_back(cb_emb, KT);
        stamp<cb_ts>(4);
        // conv state shift, part 1: rows 0..7 <- old rows 1..8 (independent of the compute). WLATE and every slot
        // active: after the partial is sent, in the window where DRAM idles (hub math), instead of during the weight
        // stream (-9 us). With a partial mask: build new row t in L1 slot t (old row t with the active rows of old
        // row t+1; ascending, so slot t+1 is still old), once the TRISC is done reading cb_st (cp pushed), then write
        // full tiles: inactive rows get their own old bytes back.
        const bool all = act == 0xFFFFFFFFu;
        // (masked: always after the partial send; the leaders' TRISC computes cp only after the group sum)
        const bool late = WLATE || !all;
        auto shift_rows = [&]() {
            cb_wait_front(cb_st, 36);
            if (all) {
                for (uint32_t r = 0; r < 8; r++) {
                    write_pages(ca(A_ST), cb_st, (r + 1) * 4, r * 256 + j, 4, 64);
                }
                return;
            }
            cb_wait_front(cb_cp, 4);  // TRISC has finished with cb_st
            for (uint32_t r = 0; r < 8; r++) {
                copy_rows(cb_st, (r + 1) * 4, cb_st, r * 4, 4, rr);
                noc_async_read_barrier();
                write_pages(ca(A_ST), cb_st, r * 4, r * 256 + j, 4, 64);
            }
        };
        if (!late) {
            shift_rows();
        }
        // partial -> group leader (slot j % 8) -> hub (slot j / 8)
        if constexpr (Role::lead) {
            wait_sem(get_semaphore(SEM_LP), NG - 1);
            cb_reserve_back(cb_lp, NG);
            cb_push_back(cb_lp, NG);
            cb_wait_front(cb_ls, 1);
            stamp<cb_ts>(5);
            const uint32_t hx = ca(A_HUBX), hy = ca(A_HUBY);
            noc_async_write(get_read_ptr(cb_ls), get_noc_addr(hx, hy, get_write_ptr(cb_pr) + (j / 8) * 4096), 4096);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_PR)), 1);
        } else {
            cb_wait_front(cb_part, 1);
            stamp<cb_ts>(5);
            const uint32_t lx = pa(P_LX), ly = pa(P_LY);
            noc_async_write(get_read_ptr(cb_part), get_noc_addr(lx, ly, get_write_ptr(cb_lp) + (j % 8) * 4096), 4096);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(SEM_LP)), 1);
        }
        if (late) {
            shift_rows();
        }
        wait_sem(get_semaphore(SEM_G), 1);
        cb_reserve_back(cb_g, 8);
        cb_push_back(cb_g, 8);
        stamp<cb_ts>(6);
        // state row 8 <- cin; hout
        cb_wait_front(cb_cinb, 4);
        if (all) {
            write_pages(ca(A_ST), cb_cinb, 0, 8 * 256 + j, 4, 64);
        } else {
            // new row 8 = old row 8 (slot 8, untouched above) with the active rows of cin
            copy_rows(cb_cinb, 0, cb_st, 32, 4, rr);
            noc_async_read_barrier();
            write_pages(ca(A_ST), cb_st, 32, 8 * 256 + j, 4, 64);
        }
        cb_wait_front(cb_out, 4);
        write_pages(ca(A_OUT), cb_out, 0, j, 4, 64);
        noc_async_write_barrier();
        stamp<cb_ts>(7);
        ts_flush<cb_ts>(ca(A_TS), cidx);
    }
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    if constexpr (Role::hub) {
        compute_kernel_hw_startup(cb_pr, cb_pr, cb_hs);
        // S = sum of the 8 leader partials
        cb_wait_front(cb_pr, NG);
        cb_wait_front(cb_cst, N_CST);
        cb_reserve_back(cb_hs, 1);
        cfg_un(cb_pr, cb_hs);
        copy_init(cb_pr);
        tile_regs_acquire();
        copy_tile(cb_pr, 0, 0);
        reconfig_data_format(cb_pr, cb_pr);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_pr);
        for (uint32_t i = 1; i < NG; i++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_pr, i, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hs, 0);
        tile_regs_release();
        cb_push_back(cb_hs, 1);
        // S = own + other chip's (disjoint columns, so the sum is exact and the same on both chips)
        cb_wait_front(cb_hs, 1);
        cb_wait_front(cb_rx, 1);
        cb_reserve_back(cb_hs2, 1);
        cfg_bin(cb_hs, cb_rx, cb_hs2);
        add_init(cb_hs, cb_rx);
        tile_regs_acquire();
        add_tiles(cb_hs, cb_rx, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hs2, 0);
        tile_regs_release();
        cb_push_back(cb_hs2, 1);
        // hx = [K | P | Q | V] in cols 0..3 (K = sum key^2, P = cross sum, Q = sum h^2, V = sum val^2)
        cb_wait_front(cb_hs2, 1);
        cb_reserve_back(cb_hx, 4);
        cfg_mm(cb_hs2, cb_cst, cb_hx);
        matmul_init(cb_hs2, cb_cst);
        for (uint32_t i = 0; i < 4; i++) {
            tile_regs_acquire();
            matmul_tiles(cb_hs2, cb_cst, 0, i < 3 ? C_SH + i : C_BC, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_hx, i);
            tile_regs_release();
        }
        cb_push_back(cb_hx, 4);
        cb_wait_front(cb_hx, 4);
        cb_reserve_back(cb_hy, 2);
        cfg_un(cb_hx, cb_hy);
        copy_init(cb_hx);
        tile_regs_acquire();
        copy_tile(cb_hx, 0, 0);  // K
        copy_tile(cb_hx, 2, 1);  // Q
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3a000000u, VC);  // 1/2048
        add_unary_tile(0, eps_bits, VC);
        mul_unary_tile(1, 0x3a000000u, VC);
        add_unary_tile(1, eps_bits, VC);
        rsqrt_tile_init();
        rsqrt_tile(0, VC);
        rsqrt_tile(1, VC);
        mul_binary_tile_init();
        vc_mul(0, 1, 0);  // rk rq
        copy_init(cb_hx);
        copy_tile(cb_hx, 1, 1);  // P
        mul_binary_tile_init();
        vc_mul(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3cb504f3u, VC);  // 1/sqrt(2048) -> d
        // gate = d * |d|^(-1/2), |d| = sqrt(d^2 + 1e-12)
        mul_binary_tile_init();
        vc_mul(0, 0, 1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, 0x2b8cbccc, VC);  // 1e-12
        sqrt_tile_init();
        vc_sqrt(1);
        rsqrt_tile_init();
        rsqrt_tile(1, VC);
        mul_binary_tile_init();
        vc_mul(0, 1, 0);
        sigmoid_tile_init();
        sigmoid_tile<VC>(0);  // sg
        // cs = sg * rsqrt(sg^2 V / 2048 + eps)
        mul_binary_tile_init();
        vc_mul(0, 0, 1);
        copy_init(cb_hx);
        copy_tile(cb_hx, 3, 2);  // V
        mul_binary_tile_init();
        vc_mul(1, 2, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, 0x3a000000u, VC);
        add_unary_tile(1, eps_bits, VC);
        rsqrt_tile_init();
        rsqrt_tile(1, VC);
        mul_binary_tile_init();
        vc_mul(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hy, 0);
        pack_to(1, cb_hy, 1);
        tile_regs_release();
        cb_push_back(cb_hy, 2);
        // g[s] = sg_s in col 0, g[4 + s] = cs_s in col 0 (column-broadcast operands for the workers)
        cb_wait_front(cb_hy, 2);
        cb_reserve_back(cb_g, 8);
        cfg_mm(cb_hy, cb_cst, cb_g);
        matmul_init(cb_hy, cb_cst);
        for (uint32_t i = 0; i < 8; i++) {
            tile_regs_acquire();
            matmul_tiles(cb_hy, cb_cst, i / 4, C_P + (i % 4), 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_g, i);
            tile_regs_release();
        }
        cb_push_back(cb_g, 8);
    }
    if constexpr (Role::wk) {
        compute_kernel_hw_startup(cb_emb, cb_w, cb_key);
        cb_wait_front(cb_cst, N_CST);
        cb_wait_front(cb_h, 4);
        cb_wait_front(cb_wqk, 4);
        // own streams s0, s0 + 1 (chip c: s0 = 2c). sq: [key^2 (2) | key a (2) | h^2 (2) | val^2 (chip 0)]
        const uint32_t chip = get_common_arg_val<uint32_t>(1), s0 = 2 * chip, nsq = chip ? 6 : 7;
        cb_reserve_back(cb_sq, 7);
        mul_n(cb_h, s0, cb_h, s0, 2, cb_sq, 4);
        cb_reserve_back(cb_a, 2);
        cfg_bin(cb_h, cb_wqk, cb_a);
        mul_bcast_rows_init(cb_h, cb_wqk);
        for (uint32_t q = 0; q < 2; q++) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_h, cb_wqk, s0 + q, s0 + q, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_a, q);
            tile_regs_release();
        }
        cb_push_back(cb_a, 2);
        // key (own 2 streams) as the weights arrive
        cb_wait_front(cb_emb, KT);
        cfg_mm(cb_emb, cb_w, cb_key);
        matmul_init(cb_emb, cb_w);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_w, (c + 1) * KC * NQ);
            for (uint32_t k = c * KC; k < (c + 1) * KC; k++) {
                for (uint32_t q = 0; q < 3; q++) {
                    matmul_tiles(cb_emb, cb_w, k, k * NQ + q, q);  // q = 2: val
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_key, 2);
        cb_reserve_back(cb_val, 1);
        tile_regs_wait();
        pack_to(0, cb_key, 0);
        pack_to(1, cb_key, 1);
        pack_to(2, cb_val, 0);
        tile_regs_release();
        cb_push_back(cb_key, 2);
        cb_push_back(cb_val, 1);
        // partial sums
        cb_wait_front(cb_key, 2);
        cb_wait_front(cb_val, 1);
        cb_wait_front(cb_a, 2);
        mul_n(cb_key, 0, cb_key, 0, 2, cb_sq, 0);
        mul_n(cb_a, 0, cb_key, 0, 2, cb_sq, 2);
        if (chip == 0) {
            mul_n(cb_val, 0, cb_val, 0, 1, cb_sq, 6);
        }
        cb_push_back(cb_sq, 7);
        cb_wait_front(cb_sq, 7);
        cb_reserve_back(cb_part, 1);
        cfg_mm(cb_sq, cb_cst, cb_part);
        matmul_init(cb_sq, cb_cst);
        tile_regs_acquire();
        for (uint32_t i = 0; i < nsq; i++) {
            const uint32_t col = i < 6 ? (i / 2) * 4 + s0 + (i % 2) : 12;
            matmul_tiles(cb_sq, cb_cst, i, C_E + col, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_part, 0);
        tile_regs_release();
        cb_push_back(cb_part, 1);
        if constexpr (Role::lead) {  // group sum: own partial + slots 1..7 of cb_lp
            cb_wait_front(cb_part, 1);
            cb_wait_front(cb_lp, NG);
            cb_reserve_back(cb_ls, 1);
            cfg_un(cb_part, cb_ls);
            copy_init(cb_part);
            tile_regs_acquire();
            copy_tile(cb_part, 0, 0);
            reconfig_data_format(cb_lp, cb_lp);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lp);
            for (uint32_t i = 1; i < NG; i++) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lp, i, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_ls, 0);
            tile_regs_release();
            cb_push_back(cb_ls, 1);
        }
        // while the hub works: cp_s = w0 st0 + w1 st3 + w2 st6 (fp32)
        cb_wait_front(cb_st, 36);
        cb_wait_front(cb_cw, 12);
        cb_reserve_back(cb_cp, 4);
        cfg_bin(cb_st, cb_cw, cb_cp);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            mul_bcast_rows_init(cb_st, cb_cw);
            for (uint32_t t = 0; t < 3; t++) {
                mul_tiles_bcast_rows(cb_st, cb_cw, (3 * t) * 4 + s, t * 4 + s, t);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_cp, s);
            tile_regs_release();
        }
        cb_push_back(cb_cp, 4);
        cb_wait_front(cb_cp, 4);
        cb_wait_front(cb_wc, 4);
        cb_wait_front(cb_wc3, 4);
        cb_wait_front(cb_g, 8);  // g[s] = sg_s, g[4 + s] = cs_s (col 0)
        // gv_s = val * sg_s; t_s = val * cs_s
        cb_reserve_back(cb_gv, 4);
        cb_reserve_back(cb_t, 4);
        cfg_bin(cb_val, cb_g, cb_gv);
        mul_bcast_cols_init(cb_val, cb_g);
        for (uint32_t i = 0; i < 8; i++) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_val, cb_g, 0, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, i < 4 ? cb_gv : cb_t, i % 4);
            tile_regs_release();
        }
        cb_push_back(cb_gv, 4);
        cb_push_back(cb_t, 4);
        cb_wait_front(cb_t, 4);
        cb_wait_front(cb_gv, 4);
        cb_wait_front(cb_hd, 4);
        // cin_s = t_s (1 + wc_s) -> state; out_s = h_s + gv_s + silu(cp_s + t_s (1 + wc_s) w3)
        cb_reserve_back(cb_cinb, 4);
        cb_reserve_back(cb_out, 4);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            cfg_bin(cb_t, cb_wc, cb_out);
            mul_bcast_rows_init(cb_t, cb_wc);
            mul_tiles_bcast_rows(cb_t, cb_wc, s, s, 0);
            cfg_bin(cb_t, cb_wc3, cb_out);
            mul_bcast_rows_init(cb_t, cb_wc3);
            mul_tiles_bcast_rows(cb_t, cb_wc3, s, s, 1);
            cfg_un(cb_cp, cb_out);
            copy_init(cb_cp);
            copy_tile(cb_cp, s, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
            silu_tile_init();
            silu_tile(1);
            cfg_un(cb_hd, cb_out);
            copy_init(cb_hd);
            copy_tile(cb_hd, s, 2);
            cfg_un(cb_gv, cb_out);
            copy_init(cb_gv);
            copy_tile(cb_gv, s, 3);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
            add_binary_tile(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_cinb);
            pack_to(0, cb_cinb, s);
            pack_reconfig_data_format(cb_out);
            pack_to(1, cb_out, s);
            tile_regs_release();
        }
        cb_push_back(cb_cinb, 4);
        cb_push_back(cb_out, 4);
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
