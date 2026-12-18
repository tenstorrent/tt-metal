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
#if defined(TRISC)
#include "api/compute/eltwise_unary/sqrt.h"
#endif

using namespace q4;

struct Role {
    static constexpr bool wk = NCT("is_wk") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
};

// shared CBs (same address on every core)
constexpr uint32_t cb_emb = NCT("cb_emb"), cb_g = NCT("cb_g"), cb_pr = NCT("cb_pr"), cb_ts = NCT("cb_ts");
// worker / hub CBs
constexpr uint32_t cb_cst = NCT("cb_cst"), cb_w = NCT("cb_w"), cb_h = NCT("cb_h"), cb_wqk = NCT("cb_wqk"),
                   cb_wc = NCT("cb_wc"), cb_cw = NCT("cb_cw"), cb_st = NCT("cb_st"), cb_key = NCT("cb_key"),
                   cb_val = NCT("cb_val"), cb_a = NCT("cb_a"), cb_sq = NCT("cb_sq"), cb_part = NCT("cb_part"),
                   cb_gc = NCT("cb_gc"), cb_gv = NCT("cb_gv"), cb_t = NCT("cb_t"), cb_cin = NCT("cb_cin"),
                   cb_cinb = NCT("cb_cinb"), cb_out = NCT("cb_out"), cb_hs = NCT("cb_hs"), cb_hx = NCT("cb_hx");

constexpr uint32_t SEM_EMB = NCT("sem_emb"), SEM_PR = NCT("sem_pr"), SEM_G = NCT("sem_g");

constexpr uint32_t KT = 64;           // K tiles of emb (2048 / 32)
constexpr uint32_t NQ = 5;            // weight columns per worker: 4 key streams + val
constexpr uint32_t KC = NCT("kc");    // k-rows per chunk
constexpr uint32_t DFL = NCT("dfl");  // chunks in flight
constexpr uint32_t NCH = KT / KC;
constexpr uint32_t WT_BYTES = 1088;  // bfp8 tile
constexpr uint32_t NW = 64;          // workers
// const tiles (tt/fused/ple.py ple_consts): E_c (c < 13), Sh_k (k < 3: cols 4k+s -> s), Bc12 (col 12 -> cols 0..3),
// P_s (col s -> col 0)
constexpr uint32_t C_E = 0, C_SH = 13, C_BC = 16, C_P = 17, N_CST = 21;

enum CA : uint32_t {
    A_H = 0,  // hin [32, 8192] bf16
    A_EMB,    // emb [32, 2048] bf16
    A_WK,     // [2048, 8192] bfp8
    A_WV,     // [2048, 2048] bfp8
    A_WQK,    // [32, 8192] fp32, row 0 = (1 + wk)(1 + wq)
    A_WC,     // [32, 8192] fp32, row 0 = 1 + norm_conv
    A_CW,     // [4*32, 8192] bf16, tile row t: row 0 = conv tap t
    A_ST,     // conv state [9, 1, 32, 8192] bf16
    A_OUT,    // hout [32, 8192] bf16
    A_CST,    // const tiles
    A_TS,
    A_HUBX,
    A_HUBY,
    A_RA = 13,  // rect A x0 y0 x1 y1 n
    A_RB = 18,  // rect B x0 y0 x1 y1 n
};
enum PA : uint32_t { P_CIDX = 0, P_J, P_RN };

#if defined(DM)
FORCE_INLINE uint32_t ca(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t pa(uint32_t i) { return get_arg_val<uint32_t>(i); }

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

#if defined(TRISC)
// out[o0 + i] = a[ia + i] (*) b[ib + i] for i < n, plain multiply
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
    }
    if constexpr (Role::wk) {
        const uint32_t j = pa(P_J);
        cb_reserve_back(cb_cst, N_CST);
        read_pages(ca(A_CST), cb_cst, 0, 0, N_CST, 1);
        cb_reserve_back(cb_h, 4);
        read_pages(ca(A_H), cb_h, 0, j, 4, 64);
        cb_reserve_back(cb_wqk, 4);
        read_pages(ca(A_WQK), cb_wqk, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_cst, N_CST);
        cb_push_back(cb_h, 4);
        cb_push_back(cb_wqk, 4);
        stamp<cb_ts>(1);
        // weights: k-major, slot k*5 + q (q < 4: Wk column s*64 + j, q = 4: Wv column j); all in bank j % 8
        const uint32_t bank = j % 8;
        const uint8_t rn = (uint8_t)pa(P_RN);
        const uint64_t bk64 = get_noc_addr_from_bank_id<true>(bank, ca(A_WK), rn);
        const uint32_t bk = (uint32_t)bk64;
        const uint32_t bv = (uint32_t)get_noc_addr_from_bank_id<true>(bank, ca(A_WV), rn);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, rn);
        noc_async_read_one_packet_set_state(bk64, WT_BYTES, 0, rn);
        const uint32_t ring = get_write_ptr(cb_w);
        const uint32_t jl = j / 8;
        for (uint32_t i = 0; i < NCH + DFL; i++) {
            if (i < NCH) {
                const uint32_t trid = (i & 7) + 1;
                noc_async_read_set_trid(trid, rn);
                uint32_t l1 = ring + i * KC * NQ * WT_BYTES;
                for (uint32_t k = i * KC; k < (i + 1) * KC; k++) {
                    for (uint32_t s = 0; s < 4; s++) {
                        noc_async_read_one_packet_with_state_with_trid(
                            bk, (k * 32 + s * 8 + jl) * WT_BYTES, l1, trid, rn);
                        l1 += WT_BYTES;
                    }
                    noc_async_read_one_packet_with_state_with_trid(bv, (k * 8 + jl) * WT_BYTES, l1, trid, rn);
                    l1 += WT_BYTES;
                }
            }
            if (i >= DFL) {
                noc_async_read_barrier_with_trid(((i - DFL) & 7) + 1, rn);
                cb_reserve_back(cb_w, KC * NQ);
                cb_push_back(cb_w, KC * NQ);
            }
        }
        stamp<cb_ts>(2);
        // late inputs: conv state (9 rows), conv taps, conv norm
        cb_reserve_back(cb_st, 36);
        for (uint32_t r = 0; r < 9; r++) {
            read_pages(ca(A_ST), cb_st, r * 4, r * 256 + j, 4, 64);
        }
        cb_reserve_back(cb_cw, 16);
        for (uint32_t t = 0; t < 4; t++) {
            read_pages(ca(A_CW), cb_cw, t * 4, t * 256 + j, 4, 64);
        }
        cb_reserve_back(cb_wc, 4);
        read_pages(ca(A_WC), cb_wc, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_st, 36);
        cb_push_back(cb_cw, 16);
        cb_push_back(cb_wc, 4);
        stamp<cb_ts>(3);
    }
    if constexpr (Role::wk || Role::hub) {
        ts_flush<cb_ts>(ca(A_TS), cidx);
    }
#elif defined(COMPILE_FOR_BRISC)
    if constexpr (Role::hub) {
        cb_wait_front(cb_emb, KT);
        mcast_all(get_read_ptr(cb_emb), KT * 2048, get_semaphore(SEM_EMB));
        stamp<cb_ts>(1);
        wait_sem(get_semaphore(SEM_PR), NW);
        cb_reserve_back(cb_pr, NW);
        cb_push_back(cb_pr, NW);
        stamp<cb_ts>(2);
        cb_wait_front(cb_g, 2);
        mcast_all(get_read_ptr(cb_g), 2 * 4096, get_semaphore(SEM_G));
        stamp<cb_ts>(3);
        ts_flush<cb_ts>(ca(A_TS), cidx);
    }
    if constexpr (Role::wk) {
        const uint32_t j = pa(P_J);
        wait_sem(get_semaphore(SEM_EMB), 1);
        cb_reserve_back(cb_emb, KT);
        cb_push_back(cb_emb, KT);
        stamp<cb_ts>(4);
        // conv state shift, part 1: rows 0..7 <- old rows 1..8 (independent of the compute)
        cb_wait_front(cb_st, 36);
        for (uint32_t r = 0; r < 8; r++) {
            write_pages(ca(A_ST), cb_st, (r + 1) * 4, r * 256 + j, 4, 64);
        }
        // partial -> hub slot j
        cb_wait_front(cb_part, 1);
        stamp<cb_ts>(5);
        const uint32_t hx = ca(A_HUBX), hy = ca(A_HUBY);
        noc_async_write(get_read_ptr(cb_part), get_noc_addr(hx, hy, get_write_ptr(cb_pr) + j * 4096), 4096);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_PR)), 1);
        wait_sem(get_semaphore(SEM_G), 1);
        cb_reserve_back(cb_g, 2);
        cb_push_back(cb_g, 2);
        stamp<cb_ts>(6);
        // state row 8 <- cin; hout
        cb_wait_front(cb_cinb, 4);
        write_pages(ca(A_ST), cb_cinb, 0, 8 * 256 + j, 4, 64);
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
        // S = sum of the 64 worker partials
        cb_wait_front(cb_pr, NW);
        cb_wait_front(cb_cst, N_CST);
        cb_reserve_back(cb_hs, 1);
        cfg_un(cb_pr, cb_hs);
        copy_init(cb_pr);
        tile_regs_acquire();
        copy_tile(cb_pr, 0, 0);
        reconfig_data_format(cb_pr, cb_pr);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_pr);
        for (uint32_t i = 1; i < NW; i++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_pr, i, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_hs, 0);
        tile_regs_release();
        cb_push_back(cb_hs, 1);
        // hx = [K | P | Q | V] in cols 0..3 (K = sum key^2, P = cross sum, Q = sum h^2, V = sum val^2)
        cb_wait_front(cb_hs, 1);
        cb_reserve_back(cb_hx, 4);
        cfg_mm(cb_hs, cb_cst, cb_hx);
        matmul_init(cb_hs, cb_cst);
        for (uint32_t i = 0; i < 4; i++) {
            tile_regs_acquire();
            matmul_tiles(cb_hs, cb_cst, 0, i < 3 ? C_SH + i : C_BC, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_hx, i);
            tile_regs_release();
        }
        cb_push_back(cb_hx, 4);
        cb_wait_front(cb_hx, 4);
        cb_reserve_back(cb_g, 2);
        cfg_un(cb_hx, cb_g);
        copy_init(cb_hx);
        tile_regs_acquire();
        copy_tile(cb_hx, 0, 0);  // K
        copy_tile(cb_hx, 2, 1);  // Q
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3a000000u);  // 1/2048
        add_unary_tile(0, eps_bits);
        mul_unary_tile(1, 0x3a000000u);
        add_unary_tile(1, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // rk rq
        copy_init(cb_hx);
        copy_tile(cb_hx, 1, 1);  // P
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3cb504f3u);  // 1/sqrt(2048) -> d
        // gate = d * |d|^(-1/2), |d| = sqrt(d^2 + 1e-12)
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, 0x2b8cbccc);  // 1e-12
        sqrt_tile_init();
        sqrt_tile(1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);  // sg
        // cs = sg * rsqrt(sg^2 V / 2048 + eps)
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        copy_init(cb_hx);
        copy_tile(cb_hx, 3, 2);  // V
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, 0x3a000000u);
        add_unary_tile(1, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_g, 0);
        pack_to(1, cb_g, 1);
        tile_regs_release();
        cb_push_back(cb_g, 2);
    }
    if constexpr (Role::wk) {
        compute_kernel_hw_startup(cb_emb, cb_w, cb_key);
        cb_wait_front(cb_cst, N_CST);
        cb_wait_front(cb_h, 4);
        cb_wait_front(cb_wqk, 4);
        // early: a_s = h_s * wqk_s (row bcast), h_s^2 -> sq[8 + s]
        cb_reserve_back(cb_sq, 13);
        mul_n(cb_h, 0, cb_h, 0, 4, cb_sq, 8);
        cb_reserve_back(cb_a, 4);
        cfg_bin(cb_h, cb_wqk, cb_a);
        mul_bcast_rows_init(cb_h, cb_wqk);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_h, cb_wqk, s, s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_a, s);
            tile_regs_release();
        }
        cb_push_back(cb_a, 4);
        // key (4 streams) as the weights arrive
        cb_wait_front(cb_emb, KT);
        cfg_mm(cb_emb, cb_w, cb_key);
        matmul_init(cb_emb, cb_w);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_w, (c + 1) * KC * NQ);
            for (uint32_t k = c * KC; k < (c + 1) * KC; k++) {
                for (uint32_t s = 0; s < 4; s++) {
                    matmul_tiles(cb_emb, cb_w, k, k * NQ + s, s);
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_key, 4);
        tile_regs_wait();
        for (uint32_t s = 0; s < 4; s++) {
            pack_to(s, cb_key, s);
        }
        tile_regs_release();
        cb_push_back(cb_key, 4);
        // val
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k++) {
            matmul_tiles(cb_emb, cb_w, k, k * NQ + 4, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_val, 1);
        tile_regs_wait();
        pack_to(0, cb_val, 0);
        tile_regs_release();
        cb_push_back(cb_val, 1);
        // partial sums
        cb_wait_front(cb_key, 4);
        cb_wait_front(cb_val, 1);
        cb_wait_front(cb_a, 4);
        mul_n(cb_key, 0, cb_key, 0, 4, cb_sq, 0);
        mul_n(cb_a, 0, cb_key, 0, 4, cb_sq, 4);
        mul_n(cb_val, 0, cb_val, 0, 1, cb_sq, 12);
        cb_push_back(cb_sq, 13);
        cb_wait_front(cb_sq, 13);
        cb_reserve_back(cb_part, 1);
        cfg_mm(cb_sq, cb_cst, cb_part);
        matmul_init(cb_sq, cb_cst);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 13; i++) {
            matmul_tiles(cb_sq, cb_cst, i, C_E + i, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_part, 0);
        tile_regs_release();
        cb_push_back(cb_part, 1);
        // per-row scalars from the hub: gc[s] = sg_s in col 0, gc[4 + s] = cs_s in col 0
        cb_wait_front(cb_g, 2);
        cb_reserve_back(cb_gc, 8);
        cfg_mm(cb_g, cb_cst, cb_gc);
        matmul_init(cb_g, cb_cst);
        for (uint32_t i = 0; i < 8; i++) {
            tile_regs_acquire();
            matmul_tiles(cb_g, cb_cst, i / 4, C_P + (i % 4), 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_gc, i);
            tile_regs_release();
        }
        cb_push_back(cb_gc, 8);
        cb_wait_front(cb_gc, 8);
        // gv_s = val * sg_s; t_s = val * cs_s
        cb_reserve_back(cb_gv, 4);
        cb_reserve_back(cb_t, 4);
        cfg_bin(cb_val, cb_gc, cb_gv);
        mul_bcast_cols_init(cb_val, cb_gc);
        for (uint32_t i = 0; i < 8; i++) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_val, cb_gc, 0, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, i < 4 ? cb_gv : cb_t, i % 4);
            tile_regs_release();
        }
        cb_push_back(cb_gv, 4);
        cb_push_back(cb_t, 4);
        // cin_s = t_s * (1 + wc_s) -> fp32 (conv) and bf16 (state)
        cb_wait_front(cb_t, 4);
        cb_wait_front(cb_wc, 4);
        cb_reserve_back(cb_cin, 4);
        cb_reserve_back(cb_cinb, 4);
        cfg_bin(cb_t, cb_wc, cb_cin);
        mul_bcast_rows_init(cb_t, cb_wc);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_t, cb_wc, s, s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_cin);
            pack_to(0, cb_cin, s);
            pack_reconfig_data_format(cb_cinb);
            pack_to(0, cb_cinb, s);
            tile_regs_release();
        }
        cb_push_back(cb_cin, 4);
        cb_push_back(cb_cinb, 4);
        // out_s = h_s + gv_s + silu(w0 st0 + w1 st3 + w2 st6 + w3 cin)
        cb_wait_front(cb_cin, 4);
        cb_wait_front(cb_gv, 4);
        cb_wait_front(cb_st, 36);
        cb_wait_front(cb_cw, 16);
        cb_reserve_back(cb_out, 4);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            cfg_bin(cb_st, cb_cw, cb_out);
            mul_bcast_rows_init(cb_st, cb_cw);
            for (uint32_t t = 0; t < 3; t++) {
                mul_tiles_bcast_rows(cb_st, cb_cw, (3 * t) * 4 + s, t * 4 + s, t);
            }
            cfg_bin(cb_cin, cb_cw, cb_out);
            mul_bcast_rows_init(cb_cin, cb_cw);
            mul_tiles_bcast_rows(cb_cin, cb_cw, s, 12 + s, 3);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            silu_tile_init();
            silu_tile(0);
            cfg_un(cb_h, cb_out);
            copy_init(cb_h);
            copy_tile(cb_h, s, 1);
            cfg_un(cb_gv, cb_out);
            copy_init(cb_gv);
            copy_tile(cb_gv, s, 2);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out, s);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
    }
#endif
}
