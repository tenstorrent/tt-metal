// owner of 96 hidden values for 16 users, compute: sums the W cores' partial results, and its part of every layer boundary
#include "u_math.hpp"
#include "u_dsa.hpp"
#if U_SUM
#include "api/compute/eltwise_binary.h"
#endif
using namespace d16;
constexpr uint32_t F32T = bnd::C_DST, H32C = 1, H16C = 2, F16C = 12, O32 = bnd::C_O32, OH16 = 5, OF16 = 6, IA = 13, IB = 7, H_STATS = bnd::H_STATS, H_K = bnd::H_K, H_P = bnd::H_P,
                   H_X = bnd::H_X;
uint32_t B;
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void done() { cb_reserve_back(H_STATS, 1); cb_push_back(H_STATS, 1); }
inline void readback() {
    PACK((ckernel::tensix_sync()));
    cb_reserve_back(H_X, 1);
    cb_push_back(H_X, 1);
    next(H_X);
}
inline void ld(uint32_t cb, uint32_t addr, uint32_t dst) { rd_at(cb, addr); copy_tile(cb, 0, dst); }
inline void to_pack() { tile_regs_commit(); tile_regs_wait(); }
inline void st(uint32_t cb, uint32_t t, uint32_t addr) { wr_at(cb, addr); pack_tile<true>(t, cb, 0); }

// n half tiles in a row at `from`, in order -> half tile 7, left in DEST
void sum_halves(uint32_t from, uint32_t n) {
    BSFPU(u_acc_zero);
    for (uint32_t t = 0; t < n / 2; t += 6) {
        const uint32_t m = n / 2 - t < 6 ? n / 2 - t : 6;
        for (uint32_t i = 0; i < m; ++i) ld(F32T, from + (t + i) * T32, i);
        if (m == 6) BSFPU(u_acc<6>)
        else if (m == 5) BSFPU(u_acc<5>)
        else if (m == 4) BSFPU(u_acc<4>)
    }
}
#if U_SUM
// the same for sums that need not be exact, on the FPU: DEST (fp32, zero after the last release) += A + B, always in the same pairs. n is even
constexpr uint32_t A32 = bnd::C_O16;  // fp32 16x32, not among those that unpack to DEST: read as TF32
inline void adds_begin(uint32_t cb) {
    reconfig_full_operand<SrcOrder::Reverse>(cb, cb);
    add_init(cb, cb, true);
}
inline void adds(uint32_t cb, uint32_t from, uint32_t n) {
    rd_at(cb, from);
    for (uint32_t i = 0; i < n; i += 2) add_tiles(cb, cb, i, i + 1, 7);
}
#endif
// matmuls a[j] @ b[j]^T summed over the three hidden tiles j
inline void products_begin() {
    readback();
    reconfig_full_operand<SrcOrder::Reverse>(IA, IB);
    pack_reconfig_data_format<true>(O32);
    matmul_block_init(IA, IB, 1, 1, 1, 3);
}
inline void mul(uint32_t a, uint32_t sa, uint32_t b, uint32_t sb, uint32_t dst) {
    for (uint32_t j = 0; j < 3; ++j) {
        rd_at(IA, a + j * sa);
        rd_at(IB, b + j * sb);
        matmul_block(IA, IB, 0, 0, dst, 1, 1, 1, 3);
    }
}
// the products of a boundary that need only the streams as they are: V.V^T and V.F^T, before the item's output arrives
void stats_v(uint32_t co) {
    products_begin();
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t v = B + VR + h * T32;
        tile_regs_acquire();
        mul(v, 2 * T32, v, 2 * T32, 0);
        mul(v, 2 * T32, co, T32, 1);
        to_pack();
        st(O32, 0, B + SV + 2 * h * T32);
        st(O32, 1, B + SV + (2 * h + 1) * T32);
        tile_regs_release();
    }
}
// the others, and all of them -> one face per user in SO
void stats(uint32_t co) {
    products_begin();
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t v = B + VR + h * T32, w = B + WT + h * T32;
        reconfig_full_operand<SrcOrder::Reverse>(IA, IB);
        matmul_block_init(IA, IB, 1, 1, 1, 3);
        tile_regs_acquire();
        mul(v, 2 * T32, w, 2 * T32, 1);
        mul(w, 2 * T32, w, 2 * T32, 2);
        mul(w, 2 * T32, co, T32, 4);
        begin_sfpu();
        ld(F32T, B + SV + 2 * h * T32, 0);
        ld(F32T, B + SV + (2 * h + 1) * T32, 3);
        BSFPU(u_stats);
        to_pack();
        st(O32, 5, B + SO + 2 * h * T32);
        st(O32, 6, B + SO + (2 * h + 1) * T32);
        tile_regs_release();
    }
    done();
}

void kernel_main() {
    B = get_common_arg_val<uint32_t>(A_BASE);
    const uint32_t items = get_common_arg_val<uint32_t>(A_ITEMS), ntab = get_common_arg_val<uint32_t>(A_TABLE), chip = get_common_arg_val<uint32_t>(A_CHIP), me = get_arg_val<uint32_t>(0);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + STATE + 32 * TR);
    const uint32_t item0 = state[7];
    compute_kernel_hw_startup(F32T, O32);
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + TABLE + item % ntab * 32);
        const uint32_t kind = t[T_KIND], co = B + CO + (item & 1) * CO_BYTES, nw = co + 3 * T32, eco = B + ECO + t[T_SUB] * ECO_BYTES;
        if (kind == HEAD) continue;
        if (kind == START) {
            next(H_P);  // this owner's part of the 16 embeddings, as half tiles at PO
            begin_sfpu(H16C);
            for (uint32_t j = 0; j < 3; ++j) {
                tile_regs_acquire();
                ld(H16C, B + PO + j * H16, 4);
                BSFPU(u_start);
                to_pack();
                pack_reconfig_data_format<true>(O32);
                for (uint32_t h = 0; h < 2; ++h) {
                    st(O32, h, B + V + (2 * j + h) * T32);
                    st(O32, 2 + h, B + VR + (2 * j + h) * T32);
                    st(O32, 4, B + WT + (2 * j + h) * T32);
                }
                if (j < 2) st(O32, 4, B + AH + j * T32);
                tile_regs_release();
            }
        } else if (kind == ENG) {
            next(H_P);  // this chip's part of the projections
            for (uint32_t m = 0; m < 5; ++m) {
                for (uint32_t j = 0; j < 3; ++j) {
                    begin_sfpu(H32C);
                    tile_regs_acquire();
                    ld(H32C, B + EI + (3 * m + j) * H32, 0);
                    ld(H32C, eco + (m < 4 ? 3 + j : j) * H32, 1);
                    if (m == 0) BSFPU(u_bias<0>)
                    else if (m == 1) BSFPU(u_bias<1>)
                    else if (m == 2) BSFPU(u_bias<2>)
                    else BSFPU(u_bias<3>)
                    to_pack();
                    pack_reconfig_data_format<true>(OH16);
                    st(OH16, 0, B + PE + (m * 4 + chip) * PST + j * H16);
                    tile_regs_release();
                }
                done();
            }
            next(H_P);  // all chips' parts are here
            // ES: per j the value (half tile), the keys (4 half tiles); then per j and half the value and the keys in the layout of V
            for (uint32_t j = 0; j < 3; ++j) {
                for (uint32_t m = 0; m < 5; ++m) {
                    begin_sfpu(H16C);
                    tile_regs_acquire();
                    for (uint32_t c = 0; c < 4; ++c) ld(H16C, B + PE + (m * 4 + c) * PST + j * H16, c);
                    BSFPU(u_sum4h);
                    to_pack();
                    pack_reconfig_data_format<true>(O32);
                    st(O32, 0, B + EI + m * T32);  // the parts are not needed any more
                    tile_regs_release();
                }
                readback();
                begin_sfpu(H32C);
                tile_regs_acquire();
                for (uint32_t m = 0; m < 4; ++m) ld(H32C, B + EI + m * T32, m);
                BSFPU(u_keys);
                ld(H32C, B + EI + 4 * T32, 0);
                BSFPU(u_spread_value);
                to_pack();
                for (uint32_t h = 0; h < 2; ++h) {
                    st(O32, 4 + h, B + WT + (2 * j + h) * T32);  // W is written anew before it is used again
                    st(O32, 1 + h, B + ES + (2 * j + h) * T32);
                }
                tile_regs_release();
            }
            readback();
            begin_sfpu();
            for (uint32_t q = 0; q < 4; ++q) {  // users 4 q..
                tile_regs_acquire();
                BSFPU(u_tile7_zero);
                for (uint32_t j = 0; j < 3; ++j) {
                    const uint32_t o = (2 * j + q / 2) * T32;
                    ld(F32T, B + V + o, 0);
                    ld(F32T, B + WT + o, 1);
                    ld(F32T, B + ES + o, 2);
                    ld(F32T, eco + j * H32, 3);  // a half tile and what follows it
                    if (q & 1) BSFPU(u_dots<4>) else BSFPU(u_dots<0>)
                }
                to_pack();
                st(O32, 7, B + SO + q * T32);
                tile_regs_release();
            }
            done();
            next(H_K);
            for (uint32_t j = 0; j < 3; ++j) {
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t o = (2 * j + h) * T32;
                    tile_regs_acquire();
                    ld(F32T, B + V + o, 0);
                    ld(F32T, B + ES + o, 1);
                    ld(F32T, B + K + h * T32, 2);
                    ld(F32T, eco + j * H32, 3);
                    BSFPU(u_eng_add);
                    BSFPU(u_tile7_zero);
                    to_pack();
                    st(O32, 0, B + V + o);
                    st(O32, 1, B + VR + o);
                    st(O32, 7, B + WT + o);
                    if (h == 0 && j < 2) st(O32, 7, B + AH + j * T32);
                    tile_regs_release();
                }
            }
        } else {
            next(H_P);  // the item's constants are here
            if (kind == MOE) {
                if (me < LATO) {
                    next(H_P);
                    // the scores exactly in any case: read as TF32 their error was 1.5 times as large, and they decide which experts a token gets
                    if (U_SUM && me < 12) {
#if U_SUM
                        adds_begin(A32);
                        tile_regs_acquire();
                        adds(A32, B + IN, WS);
#endif
                    } else {
                        begin_sfpu();
                        tile_regs_acquire();
                        sum_halves(B + IN, WS);
                    }
                    if (me >= 12) {
                        ld(F32T, nw, 0);
                        BSFPU(u_scores);
                    }
                    to_pack();
                    const uint32_t o = me < 12 ? OH16 : (uint32_t)bnd::C_O16;
                    if (me < 12) pack_reconfig_data_format<true>(OH16); else pack_reconfig_data_format<true>(bnd::C_O16);
                    st(o, 7, B + PO);
                    tile_regs_release();
                    done();
                }
                stats_v(co);
                if (me < EXO) {
                    next(H_P);
                    for (uint32_t j = 0; j < 2; ++j) {
                        begin_sfpu();
                        tile_regs_acquire();
                        sum_halves(B + IN + j * WS * H32, WS);
                        to_pack();
                        pack_reconfig_data_format<true>(OH16);
                        st(OH16, 7, B + (me / 6 == chip ? P2 + chip * P2ST : PO) + j * H16);
                        tile_regs_release();
                    }
                    done();
                    if (me / 6 == chip) {
                        next(H_P);
                        begin_sfpu(F16C);
                        tile_regs_acquire();
                        for (uint32_t c = 0; c < 4; ++c) ld(F16C, B + P2 + c * P2ST, c);
                        BSFPU(u_sum4);
                        to_pack();
                        pack_reconfig_data_format<true>(OF16);
                        st(OF16, 0, B + XO);
                        tile_regs_release();
                        done();
                    }
                }
            }
            if ((kind == SWA && me < LATS) || (HAS_DSA == 2 && kind == DSA && me < LATD)) {
                next(H_P);
#if U_SUM
                adds_begin(A32);
                tile_regs_acquire();
                adds(A32, B + IN, WS);
#else
                begin_sfpu();
                tile_regs_acquire();
                sum_halves(B + IN, WS);
#endif
                to_pack();
                pack_reconfig_data_format<true>(bnd::C_O16);
                st(bnd::C_O16, 7, B + PO);
                tile_regs_release();
                done();
            }
            if (kind != MOE) stats_v(co);
            next(H_P);
#if U_SUM
            adds_begin(A32);
#endif
            for (uint32_t j = 0; j < 3; ++j) {
#if U_SUM
                tile_regs_acquire();
                if (kind == MOE) adds(A32, B + IN2 + j * 10 * H32, 10); else adds(A32, B + IN + j * WS * H32, WS);
                to_pack();
#else
                begin_sfpu();
                tile_regs_acquire();
                if (kind == MOE) sum_halves(B + IN2 + j * 10 * H32, 10); else sum_halves(B + IN + j * WS * H32, WS);
                to_pack();
#endif
                pack_reconfig_data_format<true>(OH16);
                st(OH16, 7, B + P + ((item & 1) * 4 + chip) * PST + j * H16);
                tile_regs_release();
            }
            done();
            next(H_P);
            for (uint32_t j = 0; j < 3; ++j) {
                tile_regs_acquire();
                begin_sfpu(H16C);
                for (uint32_t c = 0; c < 4; ++c) ld(H16C, B + P + ((item & 1) * 4 + c) * PST + j * H16, c);
                begin_sfpu(H32C);
                ld(H32C, nw + j * H32, 4);
                BSFPU(u_a);
                to_pack();
                pack_reconfig_data_format<true>(bnd::C_O16);
                st(bnd::C_O16, 0, B + AH + j * H32);
                pack_reconfig_data_format<true>(O32);
                st(O32, 5, B + WT + 2 * j * T32);
                st(O32, 6, B + WT + (2 * j + 1) * T32);
                tile_regs_release();
            }
        }
        if (kind == START || kind == ENG) stats_v(co);  // the streams are new
        stats(co);
        next(H_K);
        begin_sfpu();
        for (uint32_t j = 0; j < 3; ++j) {
            tile_regs_acquire();
            begin_sfpu();
            for (uint32_t h = 0; h < 2; ++h) {
                ld(F32T, B + V + (2 * j + h) * T32, h);
                ld(F32T, B + K + h * T32, 2 + h);
            }
            begin_sfpu(H32C);
            ld(H32C, B + AH + j * H32, 4);
            ld(H32C, nw + j * H32, 5);
            BSFPU(u_b);
            to_pack();
            pack_reconfig_data_format<true>(OH16);
            st(OH16, 6, B + XO + j * H16);
            done();
            pack_reconfig_data_format<true>(O32);
            for (uint32_t h = 0; h < 2; ++h) {
                st(O32, h, B + V + (2 * j + h) * T32);
                st(O32, 2 + h, B + VR + (2 * j + h) * T32);
            }
            tile_regs_release();
        }
    }
    PACK((state[7] = item0 + items));
}
