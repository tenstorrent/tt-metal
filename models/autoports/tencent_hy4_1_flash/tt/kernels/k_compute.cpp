// K core, compute. Scores S = Q . L^T / 16 of 16 heads x 32 positions, exp, their partial sums; then o = P . L over the
// window, divided by exp(the head's sink logit) + the sum of all exponentials. Everything in L1 is bf16; DEST and the SFPU are fp32.
// Positions before the start of the text are zeros in the window: they add exp(0) = 1 each, which the divisor takes off.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/eltwise_unary/exp.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_common.h"

inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void refresh() { ckernel::invalidate_data_cache(); }
inline void wait_eq(uint32_t a, uint32_t v) {
    ckernel::invalidate_data_cache();
    if (*W(a) == v) return;
    Patience p;
    do {
        ckernel::invalidate_data_cache();
    } while (*W(a) != v && !p.over(WHO_C, a, v));
}
inline void wait_rows(uint32_t t) {  // the 16 rows of partial sums, marked in their last word
    Patience p;
    for (uint32_t i = 0; i < 16;) {
        ckernel::invalidate_data_cache();
        while (i < 16 && *W(t + i * 64 + 60) != 0) ++i;
        if (i < 16 && p.over(WHO_C, t + i * 64 + 60, 1)) return;
    }
}
inline void set_rd(uint32_t cb, uint32_t a) { get_local_cb_interface(cb).fifo_rd_ptr = a >> 4; }

#ifdef TRISC_PACK
// a [16 x 32] tile of DEST as 16 contiguous rows of 32 bf16 values at L1 address `a`: one packer interface, row by row
inline void pack_rows32(uint32_t dst, uint32_t a) {
    using namespace ckernel;
    using namespace ckernel::packer;
    addr_mod_pack_t{.y_src = {.incr = 0}, .z_src = {.incr = 1}}.set(ADDR_MOD_3);
    addr_mod_pack_t{.y_src = {.incr = 1}, .z_src = {.incr = 0, .clr = 1}}.set(ADDR_MOD_2);
    set_dst_write_addr(dst);
    program_packer_destination((a >> 4) - 1);
#define K_PACR(MOD, LAST)                                                                                                    \
    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, MOD, p_pacr::ADDR_CNT_CTXT_0,         \
             p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::SINGLE_INTF_ACTIVE, 0, 0, 0, 0, LAST)
    for (uint32_t r = 0; r < 15; ++r) {
        K_PACR(ADDR_MOD_3, 0);
        K_PACR(ADDR_MOD_2, 0);
    }
    K_PACR(ADDR_MOD_3, 0);
    K_PACR(ADDR_MOD_2, 1);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    addr_mod_pack_t{.y_src = {.incr = 0, .clr = 1}, .z_src = {.incr = 1, .clr = 0}}.set(ADDR_MOD_2);  // back to the tile pack's
}
#endif

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
sfpi_inline sfpi::vFloat row_sum(sfpi::vFloat v) {  // every lane: the sum of its row's 8 lanes
    v = v + sfpi::subvec_shflror1(v);
    sfpi::vFloat t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    v = v + t;
    t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    return v + t;
}
sfpi_inline sfpi::vFloat exp16(sfpi::vFloat x) {  // exp(x / 16) rounded to bf16 (exp_21f)
    sfpi::vFloat z = x * sfpi::vConstFloatPrgm0 + 127.f;
    z = sfpi::clamp(z, 0.0f, 255.0f);
    z = sfpi::as<sfpi::vFloat>(ckernel::sfpu::_float_to_int32_for_exp_21f_(z));
    sfpi::vInt e = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag m = sfpi::exman(z);
    sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    f = (f * sfpi::vConstFloatPrgm2 + sfpi::vConstFloatPrgm1) * f + ckernel::sfpu::EXP_21F_C0;
    return sfpi::convert<sfpi::vFloat16b>(sfpi::setexp(f, e), sfpi::RoundMode::Nearest);
}
inline void exp_sum() {  // tile 0: exp(S / 16); tile 1: its row sums as bf16 high (column 0) and low (column 1)
    for (uint32_t g = 0; g < 4; ++g) {
        sfpi::vFloat y = exp16(sfpi::dst_reg[0]);
        sfpi::dst_reg[0] = y;
        sfpi::vFloat v = y;
        y = exp16(sfpi::dst_reg[1]);
        sfpi::dst_reg[1] = y;
        v = v + y;
        y = exp16(sfpi::dst_reg[8]);
        sfpi::dst_reg[8] = y;
        v = v + y;
        y = exp16(sfpi::dst_reg[9]);
        sfpi::dst_reg[9] = y;
        v = row_sum(v + y);
        y = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[32] = y;
        sfpi::dst_reg[33] = v - y;
        sfpi::dst_reg += 2;
    }
}
template <uint32_t TILE>
inline void recip_all(float bias) {  // 1 / (bias + row sum of tile TILE, 16 rows, faces 0-2: partial sums and exp(sink)), to LREG4-7, which nothing else here uses
    constexpr uint32_t V = 32 * TILE;
    for (uint32_t g = 0; g < 4; ++g) {
        sfpi::vFloat a = sfpi::dst_reg[V], b = sfpi::dst_reg[V + 1];
        a = a + b;
        b = sfpi::dst_reg[V + 8];
        a = a + b;
        b = sfpi::dst_reg[V + 9];
        a = a + b;
        b = sfpi::dst_reg[V + 16];
        a = a + b;
        b = sfpi::dst_reg[V + 17];
        a = row_sum(a + b) + bias;
        sfpi::vFloat y = sfpi::approx_recip(a);
        y = y * (2.0f - a * y);
        y = y * (2.0f - a * y);
        sfpi::dst_reg[V] = y;
        sfpi::dst_reg += 2;
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::FP32, ADDR_MOD_7, 2 * V);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::FP32, ADDR_MOD_7, 2 * V + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::FP32, ADDR_MOD_7, 2 * V + 8);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::FP32, ADDR_MOD_7, 2 * V + 12);
}
inline void scale(uint32_t n) {  // tiles 0..n-1 times the reciprocals, two vectors interleaved
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t a = t * 64 + f * 16;
#define K_BAND(R, O)                                                              \
    TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, a + O);        \
    TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_7, a + O + 2);    \
    TTI_SFPMUL(p_sfpu::LREG0, R, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);             \
    TTI_SFPMUL(p_sfpu::LREG1, R, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);             \
    TTI_SFPNOP;                                                                   \
    TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, a + O);       \
    TT_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_7, a + O + 2);
            K_BAND(p_sfpu::LREG4, 0)
            K_BAND(p_sfpu::LREG5, 4)
            K_BAND(p_sfpu::LREG6, 8)
            K_BAND(p_sfpu::LREG7, 12)
        }
    }
}
#endif

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(A_BASE);
    const uint32_t Q = base + OFF_Q, P = base + OFF_P, L = base + OFF_L, user = SPREAD ? 0 : me, c0 = SPREAD ? me : 0;
    // The order of every sum is fixed and the same in both buckets, so a user's o does not depend on the bucket.
    // (q tile, window tile): the rotary pairs first, q_rot arrives before qv
    constexpr uint32_t NROT = ROT_LO ? 6 : 2;
    constexpr uint8_t RQ[6] = {16, 17, 18, 19, 16, 17}, RL[6] = {16, 17, 16, 17, 18, 19};
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_IN1, CB_OUT);
    sfpu_row_sum_init();
    MATH((sfpi::vConstFloatPrgm0 = ckernel::sfpu::EXP_21F_ONE_LN2 / 16));
    MATH((sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1));
    MATH((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
    for_layers(WHO_C, user, refresh, [&](const Layer& y) {
        const uint32_t seq = y.seq;
        const int32_t pos = y.pos;
        [[maybe_unused]] volatile uint32_t* st = y.st;
        if (pos < 0) return;
        [[maybe_unused]] const float bias = (float)(pos >= 511 ? 0 : pos - 511);  // - (positions that do not exist)
        matmul_block_init(CB_IN0, CB_IN1, 1, 1, 1, 1);
        UNPACK((wait_eq(base + WIN, seq)));
        for (uint32_t i = 0; i < UNITS; ++i) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < NROT + 16; ++j) {
                const uint32_t n = j - NROT, q = j < NROT ? RQ[j] : (c0 + i + (n >> 1) + 8 * (n & 1)) & 15, l = j < NROT ? RL[j] : q;
                UNPACK((wait_eq(Q + q * SLOT + 1024, seq)));
                UNPACK((set_rd(CB_IN0, Q + q * SLOT)));
                UNPACK((set_rd(CB_IN1, L + i * UNIT + l * LT)));
                matmul_block(CB_IN0, CB_IN1, 0, 0, 0, 1, 1, 1, 1);
                if (i == 0 && j == NROT) UNPACK((st[10] = now()));
            }
            if (i == 0) UNPACK((st[11] = now()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(exp_sum, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            PACK((get_local_cb_interface(CB_OUT).fifo_wr_ptr = (P + (c0 + i) * SLOT) >> 4));
            pack_tile<true>(0, CB_OUT, 0);
            cb_push_back(SIG_B, 1);
            if constexpr (SPREAD) cb_push_back(SIG_A, 1);
            PACK((get_local_cb_interface(CB_OUT).fifo_wr_ptr = (base + OFF_SUM + i * 1024) >> 4));
            pack_tile<true>(1, CB_OUT, 0);
            cb_push_back(SIG_A, 1);
            tile_regs_release();
        }
        if constexpr (!SPREAD) {
            tile_regs_acquire();
            copy_init(CB_IN1, 0, 1);
            UNPACK((wait_rows(base + OFF_T)));
            UNPACK((set_rd(CB_IN1, base + OFF_T)));
            copy_tile(CB_IN1, 0, 0);
            MATH((_llk_math_eltwise_unary_sfpu_params_(recip_all<0>, 0, VectorMode::None, bias)));
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        matmul_block_init(CB_IN0, CB_IN1, 0, CT, 1, 1);
        for (uint32_t d = 0; d < OUT_TILES; d += CT) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t k = ((SPREAD ? me & ~3u : d) + j) & 15;
                UNPACK((wait_eq(P + k * SLOT + 1024, seq)));
                UNPACK((set_rd(CB_IN0, P + k * SLOT)));
                UNPACK((set_rd(CB_IN1, SPREAD ? base + OFF_D + k * LT : L + k * UNIT + d * LT)));
                matmul_block(CB_IN0, CB_IN1, 0, 0, 0, 0, CT, 1, 1);
            }
            if (d == 0) UNPACK((st[12] = now()));
            if constexpr (SPREAD) {
                copy_init(CB_IN1, 0, 1);
                UNPACK((wait_rows(base + OFF_T)));
                UNPACK((st[13] = now()));
                UNPACK((set_rd(CB_IN1, base + OFF_T)));
                copy_tile(CB_IN1, 0, 1);
                MATH((_llk_math_eltwise_unary_sfpu_params_(recip_all<1>, 0, VectorMode::None, bias)));
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(scale, 0, VectorMode::None, CT)));
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (SPREAD) {
                PACK((pack_rows32(0, base + OFF_O)));
            } else {
                PACK((get_local_cb_interface(CB_OUT).fifo_wr_ptr = (base + OFF_O + d * 1024) >> 4));
                for (uint32_t t = 0; t < CT; ++t) pack_tile<true>(t, CB_OUT, t);
            }
            cb_push_back(SIG_A, 1);
            cb_push_back(SIG_B, 1);
            tile_regs_release();
        }
    });
}
