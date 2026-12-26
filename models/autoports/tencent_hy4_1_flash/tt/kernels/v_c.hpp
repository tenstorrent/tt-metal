// K core, compute: the scores of its batches (as score_batches in d_c.hpp) and the buckets they fall into
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/bnd_compute.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_map.h"
#ifndef V_GIVE_UP
#define V_GIVE_UP(t0, a, v) false
#endif
#ifdef TRISC_MATH
namespace vscore {
using namespace ckernel;
constexpr auto FP = InstrModLoadStore::FP32;
constexpr auto IN = InstrModLoadStore::INT32;
inline void weights() {  // LREG 4-7: they stay there for the user's batches
    TTI_SFPLOAD(p_sfpu::LREG4, FP, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG5, FP, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG6, FP, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG7, FP, ADDR_MOD_7, 12);
}
// DEST address A = the even or odd columns of a [16 heads x 16 groups] face: sum_h w_h (x + |x|) over the heads, still one
// partial sum per row, to T
template <uint32_t A, uint32_t T>
inline void fold() {
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, A);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG2, 1);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
#define V_ROW(G, WT)                                                          \
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, A + 4 * G);                    \
    TTI_SFPMAD(p_sfpu::LREG0, WT, p_sfpu::LREG1, p_sfpu::LREG1, 0);           \
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG2, 1);                           \
    TTI_SFPMAD(p_sfpu::LREG2, WT, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    V_ROW(1, p_sfpu::LREG5)
    V_ROW(2, p_sfpu::LREG6)
    V_ROW(3, p_sfpu::LREG7)
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG1, FP, ADDR_MOD_7, T);
}
// two blocks (tiles 2P, 2P + 1) -> plane P of the first four rows: 32 scores + 96; the same place of tile 1: OFFB + 2 x bucket
template <uint32_t P>
inline void pair() {
    constexpr uint32_t T = 128 * P;
    fold<T, T + 16>();
    fold<T + 2, T + 20>();
    fold<T + 64, T + 24>();
    fold<T + 66, T + 28>();
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, T + 16);
    TTI_SFPLOAD(p_sfpu::LREG1, FP, ADDR_MOD_7, T + 20);
    TTI_SFPLOAD(p_sfpu::LREG2, FP, ADDR_MOD_7, T + 24);
    TTI_SFPLOAD(p_sfpu::LREG3, FP, ADDR_MOD_7, T + 28);
    TTI_SFPTRANSP(0, 0, 0, 0);  // rows across registers, for LREG 4-7 too: undone below
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPLOADI(p_sfpu::LREG3, 0, 0x42C0);  // 96
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, FP, ADDR_MOD_7, 2 * P);
    TTI_SFPTRANSP(0, 0, 0, 0);
}
// their buckets, times 2, and in the first of the four rows the column's maximum << 11 as well
template <uint32_t P>
inline void bucket() {
    TTI_SFPLOAD(p_sfpu::LREG0, FP, ADDR_MOD_7, 2 * P);
    TTI_SFPLOADI(p_sfpu::LREG1, 0, vs::YLO >> 16);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, 1);  // the smaller one to LREG0
    TTI_SFPLOADI(p_sfpu::LREG0, 0, vs::YLO >> 16);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 6);  // LREG1 - LREG0
    TTI_SFPSHFT((-(int)vs::YSH) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPLOADI(p_sfpu::LREG1, 2, vs::BINS - 1);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, 1);
    TTI_SFPSHFT(1, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPSTORE(p_sfpu::LREG0, IN, ADDR_MOD_7, 64 + 2 * P);
    TTI_SFPLOADI(p_sfpu::LREG1, 2, 0);
    TTI_SFPLOADI(p_sfpu::LREG2, 2, 0);
    TTI_SFPLOADI(p_sfpu::LREG3, 2, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);  // the rows to the first row of LREG 0-3, zeros elsewhere
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, 1);  // LREG3 = the larger one
    TTI_SFPSHFT(10, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPSTORE(p_sfpu::LREG3, IN, ADDR_MOD_7, 80 + 2 * P);
    TTI_SFPTRANSP(0, 0, 0, 0);  // LREG 4-7 back
    TTI_SFPLOAD(p_sfpu::LREG0, IN, ADDR_MOD_7, 64 + 2 * P);
    TTI_SFPLOAD(p_sfpu::LREG1, IN, ADDR_MOD_7, 80 + 2 * P);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    TTI_SFPLOADI(p_sfpu::LREG1, 0, vs::OFFB >> 16);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    TTI_SFPSTORE(p_sfpu::LREG0, IN, ADDR_MOD_7, 64 + 2 * P);
}
inline void scores() { pair<0>(); pair<1>(); bucket<0>(); bucket<1>(); }
}  // namespace vscore
#define VSFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(__VA_ARGS__)))
#else
#define VSFPU(...)
#endif
namespace vs {
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
__attribute__((noinline)) inline void wait_eq(uint32_t a, uint32_t v) {
    [[maybe_unused]] const uint32_t t0 = now();
    do { ckernel::invalidate_data_cache(); } while (*W(a) != v && !(V_GIVE_UP(t0, a, v)));
}
void item(uint32_t seq) {
    static uint32_t ring = 0, out = 0;
    const uint32_t B = get_common_arg_val<uint32_t>(V_ARG0 + A_VB);
    [[maybe_unused]] volatile uint32_t* st = W(B + STAMPS + (seq & 7) * 128 + 64);
    for (uint32_t pass = 0; ; ++pass) {
        wait_eq(B + SEGH + 12, tag(seq, pass));
        const uint32_t ns = W(B + SEGH)[0], last = W(B + SEGH)[1];
        uint32_t o = B + SCORES;
        for (uint32_t s = 0; s < ns; ++s) {
            volatile uint32_t* g = W(B + SEG + s * 32);
            const uint32_t q = B + Q + g[S_U] * QS, nb = g[S_NB];
            UNPACK((wait_eq(q + QTAG, seq)));
            UNPACK((st[s ? 2 : 0] = now()));
            begin_sfpu(C_F32);
            tile_regs_acquire();
            rd_at(C_F32, q + WQ);
            copy_tile(C_F32, 0, 0);
            VSFPU(vscore::weights, 0, VectorMode::RC_custom);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
            reconfig_full_operand<SrcOrder::Reverse>(C_Q, C_KEY);
            pack_reconfig_data_format<true>(C_S);
            UNPACK((llk_unpack_AB_matmul_init(C_Q, C_KEY, 1, 4, 1, 4), _llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 4)));
            MATH((llk_math_matmul_init<MathFidelity::HiFi4>(C_Q, C_KEY, 0, 4, 1)));
            for (uint32_t i = 0; i < nb; ++i) {
                cb_wait_front(KR, 4);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; ++k) {  // the query against 4 pages at once (d_c.hpp)
                    rd_at(C_Q, q + k * 1024);
                    rd_at(C_KEY, B + KRING + ring * KEYPAGE + k * 544);
                    UNPACK((llk_unpack_AB_matmul(C_Q, C_KEY, 0, 0, 4, 1, 4)));
                    MATH((llk_math_matmul<MathFidelity::HiFi4>(0, 4, 1)));
                }
                VSFPU(vscore::scores, 0, VectorMode::RC_custom);
                tile_regs_commit();
                cb_reserve_back(VSB, 1);
                tile_regs_wait();
                wr_at(C_S, o);
                pack_tile<true>(0, C_S, 0);
                wr_at(C_S, B + ADR + out * 256);
                pack_tile<true>(1, C_S, 0);
                tile_regs_release();
                cb_pop_front(KR, 4);
                cb_push_back(VSB, 1);
                ring = ring + 4 == RINGP ? 0 : ring + 4;
                out = (out + 1) % ADRP;
                o += 256;
            }
            UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(544 >> 4, 1)));
        }
        UNPACK((st[1] = now()));
        if (last) break;
    }
}
}  // namespace vs
