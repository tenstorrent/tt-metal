// K core, compute: the scores of its batches (as score_batches in d_c.hpp) and the buckets they fall into
#pragma once
#include <utility>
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
// the four folds of two blocks (tiles 2P, 2P + 1) -> plane P of the first four rows: 32 scores + 96; the same place of tile 1: OFFB + 2 x bucket
template <uint32_t P>
inline void pair() {
    constexpr uint32_t T = 128 * P;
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
    TTI_SFPLOADI(p_sfpu::LREG1, 0, vs::OFFB >> 16);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    TTI_SFPSTORE(p_sfpu::LREG0, FP, ADDR_MOD_7, 64 + 2 * P);
}
// The FPU waits for the unpacker for two thirds of the time (a key tile of [32 x 16] is used once: 16 cycles of products, about 47 of
// unpacking). So the scores of a batch are made between the products of the next one, in the other half of DEST. Its 16 pieces:
template <uint32_t J>
inline void piece() {
    constexpr uint32_t P = J / 6, k = J % 6, T = 128 * P;
    if constexpr (P < 2 && k < 4) fold<T + (k >> 1) * 64 + (k & 1) * 2, T + 16 + k * 4>();
    else if constexpr (P < 2 && k == 4) pair<P>();
    else if constexpr (P < 2) bucket<P>();
    else if constexpr (J == 12) set_math_semaphores();  // to the packer, which has the last three products' time to clear this half
}
template <uint32_t J>
inline void step(uint32_t now, uint32_t before, bool mm, bool sfpu) {
    if (mm) {  // key tile J % 4 of step J / 4 (llk_math_matmul with ct_dim 4)
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, now + (J & 3) * 64);
        ckernel_template::run();
        if constexpr ((J & 3) == 3) TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
    if constexpr (J < 13) {
        if (sfpu) {
            TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_SFPU, p_stall::MATH);
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, before);
            piece<J>();
            TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_MATH, p_stall::SFPU1);
        }
    }
}
template <int... J>
inline void steps(uint32_t now, uint32_t before, bool mm, bool sfpu, std::integer_sequence<int, J...>) { (step<J>(now, before, mm, sfpu), ...); }
// the packer gets a half only when the one before is packed: at most one waits
inline void one_waits(bool on) {
    tensix_sync();
    while (semaphore_read(semaphore::MATH_PACK) > 0) {}
    if (on) TTI_SEMINIT(1, 0, p_stall::SEMAPHORE_1); else TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1);
}
__attribute__((noinline)) void batches(uint32_t n) {
    one_waits(true);
    const uint32_t base = get_dest_buffer_base();
    for (uint32_t i = 0; i <= n; ++i) {
        const uint32_t x = i & 1 ? DEST_REGISTER_HALF_SIZE - base : base;
        if (i < n) math_dest_wait();
        steps(x, DEST_REGISTER_HALF_SIZE - x, i < n, i > 0, std::make_integer_sequence<int, 16>{});
    }
    one_waits(false);
    if (n & 1) update_dest_offset_id();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
}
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
            MATH((vscore::batches(nb)));
            for (uint32_t i = 0; i < nb; ++i) {
                cb_wait_front(KR, 4);
                for (uint32_t k = 0; k < 4; ++k) {  // the query against 4 pages at once (d_c.hpp)
                    rd_at(C_Q, q + k * 1024);
                    rd_at(C_KEY, B + KRING + ring * KEYPAGE + k * 544);
                    UNPACK((llk_unpack_AB_matmul(C_Q, C_KEY, 0, 0, 4, 1, 4)));
                }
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
