// K core, compute, one user (k_compute.cpp, bucket 16). Scores S = Q . L^T / 16 of 16 heads x 32 positions, exp, their partial sums; then
// o = P . L over the window, divided by exp(the head's sink logit) + the sum of all exponentials. L1 holds bf16; DEST and the SFPU fp32.
// Positions before the start of the text are zeros in the window: they add exp(0) = 1 each, which the divisor takes off.
#include <cstdint>
#if HAS_DSA
#include "s_d_c.hpp"
#define now k_now
#endif
#ifndef K_SPARSE_ONLY
#define K_SPARSE_ONLY 0
#endif
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/reconfig_data_format.h"
#include "s_k.hpp"
constexpr uint32_t CB_IN0 = 0, CB_IN1 = 1, CB_OUT = 2, SIG_A = 3, SIG_B = 4, CB_SUM = 5, HL = 6;  // SUM: fp32 32x32, into DEST. HL: what is packed is in L1
uint32_t B;
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline uint32_t now() { return *W(RISCV_DEBUG_REG_WALL_CLOCK_L); }
template <class C>
inline void wait_until(uint32_t a, uint32_t v, C c) {
#ifdef U_BAIL
    const uint32_t t0 = now();
#endif
    for (;;) {
        ckernel::invalidate_data_cache();
        if (c()) return;
#ifdef U_BAIL
        if (now() - t0 > U_BAIL) {
            volatile uint32_t* k = W(B + sv::STUCK + 16 * sv::TR);
            if (k[0] == 0) { k[1] = v; k[2] = *W(a); k[0] = a; }
            return;
        }
#endif
    }
}
inline void wait_eq(uint32_t a, uint32_t v) { if (*W(a) != v) wait_until(a, v, [&] { return *W(a) == v; }); }
inline void set_rd(uint32_t cb, uint32_t a) { get_local_cb_interface(cb).fifo_rd_ptr = a >> 4; }

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
inline void recip_all(float bias) {  // 1 / (bias + sum + exp(sink)) of 16 heads to LREG4-7, which nothing else here uses. Tiles 0 and 2, face 2: sums over units 0-7, 8-15. Tile 1: sinks
    for (uint32_t g = 0; g < 4; ++g) {
        sfpi::vFloat a = sfpi::dst_reg[16], b = sfpi::dst_reg[32], c = sfpi::dst_reg[80];
        a = a + c + b + bias;
        sfpi::vFloat y = sfpi::approx_recip(a);
        y = y * (2.0f - a * y);
        y = y * (2.0f - a * y);
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg += 2;
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::FP32, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::FP32, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::FP32, ADDR_MOD_7, 12);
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

#ifdef TRISC_PACK
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "sfpu/ckernel_sfpu_converter.h"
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
sfpi_inline sfpi::vFloat exp16(sfpi::vFloat x) {  // 2^(x c) rounded to bf16 (exp_21f), c = log2(e) / 16 / rms of the query
    sfpi::vFloat z = x * sfpi::vConstFloatPrgm0 + 127.f;
    z = sfpi::clamp(z, 0.0f, 255.0f);
    z = sfpi::as<sfpi::vFloat>(ckernel::sfpu::_float_to_int32_for_exp_21f_(z));
    sfpi::vInt e = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag m = sfpi::exman(z);
    sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    f = (f * sfpi::vConstFloatPrgm2 + sfpi::vConstFloatPrgm1) * f + ckernel::sfpu::EXP_21F_C0;
    return sfpi::convert<sfpi::vFloat16b>(sfpi::setexp(f, e), sfpi::RoundMode::Nearest);
}
uint32_t k_factor;
inline void exp_init() {
    sfpi::vConstFloatPrgm0 = ckernel::sfpu::Converter::as_float(k_factor);
    sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1;
    sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2;
}
template <uint32_t P>
sfpi_inline sfpi::vFloat exp_add(sfpi::vFloat v) {
    sfpi::vFloat y = exp16(sfpi::dst_reg[P]);
    sfpi::dst_reg[P] = y;
    return v + y;
}
template <uint32_t G>
inline void exp_group() {  // rows 4 G.. of the four half tiles; their sums to face 2 of tile 0, in all even columns
    sfpi::vFloat v = 0.0f;
    v = exp_add<2 * G>(v); v = exp_add<2 * G + 1>(v); v = exp_add<2 * G + 8>(v); v = exp_add<2 * G + 9>(v);
    v = exp_add<32 + 2 * G>(v); v = exp_add<33 + 2 * G>(v); v = exp_add<40 + 2 * G>(v); v = exp_add<41 + 2 * G>(v);
    v = exp_add<64 + 2 * G>(v); v = exp_add<65 + 2 * G>(v); v = exp_add<72 + 2 * G>(v); v = exp_add<73 + 2 * G>(v);
    v = exp_add<96 + 2 * G>(v); v = exp_add<97 + 2 * G>(v); v = exp_add<104 + 2 * G>(v); v = exp_add<105 + 2 * G>(v);
    sfpi::dst_reg[16 + 2 * G] = row_sum(v);
}
inline void exp_here() {  // on the half of DEST about to be packed, while the next products are under way
    using namespace ckernel;
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    exp_group<0>(); exp_group<1>(); exp_group<2>(); exp_group<3>();
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}
#endif

void kernel_main() {
    B = get_common_arg_val<uint32_t>(sv::A_BASE);
    const uint32_t me = get_arg_val<uint32_t>(0), Q = B + sv::KQ, P = B + sv::KP;
    // The order of every sum is the one-user program's. (q tile, window tile): the rotary pairs first, they arrive before qv
    constexpr uint32_t NROT = 6;
    constexpr uint8_t RQ[6] = {16, 17, 18, 19, 16, 17}, RL[6] = {16, 17, 16, 17, 18, 19};
#if K_SPARSE_ONLY
    compute_kernel_hw_startup<SrcOrder::Reverse>(dsa::C_L, dsa::C_P, dsa::C_P);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_IN1, CB_OUT);
#endif
#if HAS_DSA
    dsa::start();
#endif
    k_layers(B, sv::TR, me, [] { ckernel::invalidate_data_cache(); }, [](uint32_t a, uint32_t v) { wait_until(a, v, [&] { return (int32_t)(*W(a) - v) >= 0; }); }, [&](const KLayer& y) {
#if !K_SPARSE_ONLY
        const uint32_t seq = y.seq;
        const int32_t pos = y.pos;
        if (pos < 0) return;
        pack_reconfig_data_format<true>(CB_OUT);
        [[maybe_unused]] const float bias = (float)(pos >= 511 ? 0 : pos - 511);  // - (positions that do not exist)
        // scores of four units at once: the same latent tile of consecutive units lies KNQ tiles apart
        reconfig_full_operand<SrcOrder::Reverse>(CB_IN0, CB_IN1);
        matmul_block_init(CB_IN0, CB_IN1, 1, K_CT, 1, 1);
        UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(K_LT >> 4, sv::KNQ)));
        UNPACK((wait_eq(B + sv::S_KWIN, seq)));
        PACK((wait_eq(B + sv::S_KWIN, seq), k_factor = *W(B + sv::KTOK + sv::KTOKEN)));
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, exp_init)));
        for (uint32_t i = y.from(); i < y.to(); i += K_CT) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < NROT + 16; ++j) {
                const uint32_t n = j - NROT, q = j < NROT ? RQ[j] : (n >> 1) + 8 * (n & 1), l = j < NROT ? RL[j] : q;
                if (i == y.from()) UNPACK((wait_eq(Q + q * sv::KSLOT + 1024, seq)));
                UNPACK((set_rd(CB_IN0, Q + q * sv::KSLOT)));
                UNPACK((set_rd(CB_IN1, B + sv::kl(i) + l * K_LT)));
                matmul_block(CB_IN0, CB_IN1, 0, 0, 0, 1, K_CT, 1, 1);
            }
            tile_regs_commit();
            PACK((exp_here()));
            for (uint32_t t = 0; t < K_CT; ++t) {
                PACK((get_local_cb_interface(CB_OUT).fifo_wr_ptr = (P + (i + t) * sv::KSLOT) >> 4));
                pack_tile<true>(t, CB_OUT, 0);
            }
            pack_reconfig_data_format<true>(CB_SUM);
            pack_reconfig_l1_acc((i & 7) > 0);
            PACK((get_local_cb_interface(CB_SUM).fifo_wr_ptr = (B + (i < 8 ? sv::KSUM : sv::KSUM2)) >> 4));
            pack_tile<true>(0, CB_SUM, 0);
            pack_reconfig_l1_acc(0);
            pack_reconfig_data_format<true>(CB_OUT);
            tile_regs_release();
        }
        UNPACK((_llk_unpack_AB_matmul_set_in1_column_stride_(K_LT >> 4, 1)));
        PACK((ckernel::tensix_sync()));
        cb_reserve_back(HL, 1);
        cb_push_back(HL, 1);
        cb_wait_front(HL, 1);
        cb_pop_front(HL, 1);
        if (!y.whole) {
            cb_push_back(SIG_B, 1);
            for (uint32_t k = 0; k < 8; ++k) UNPACK((wait_eq(P + (k + 8 - y.from()) * sv::KSLOT + 1024, seq)));  // the other half's
        }
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_SUM);
        copy_init(CB_SUM);
        UNPACK((set_rd(CB_SUM, B + sv::KSUM)));
        copy_tile(CB_SUM, 0, 0);
        UNPACK((set_rd(CB_SUM, B + sv::KT)));
        copy_tile(CB_SUM, 0, 1);
        UNPACK((set_rd(CB_SUM, B + sv::KSUM2)));
        copy_tile(CB_SUM, 0, 2);
        // uses LREG0, so not before the pack thread's last exponentials: the tiles above come after them
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(recip_all, 0, VectorMode::None, bias)));
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
        reconfig_full_operand<SrcOrder::Reverse>(CB_IN0, CB_IN1);
        matmul_block_init(CB_IN0, CB_IN1, 0, K_CT, 1, 1);
        for (uint32_t d = y.from(); d < y.to(); d += K_CT) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t k = (d + j) & 15;
                UNPACK((set_rd(CB_IN0, P + k * sv::KSLOT)));
                UNPACK((set_rd(CB_IN1, B + sv::kl(k) + d * K_LT)));
                matmul_block(CB_IN0, CB_IN1, 0, 0, 0, 0, K_CT, 1, 1);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(scale, 0, VectorMode::None, K_CT)));
            tile_regs_commit();
            tile_regs_wait();
            PACK((get_local_cb_interface(CB_OUT).fifo_wr_ptr = (B + sv::KO + d * 1024) >> 4));
            for (uint32_t t = 0; t < K_CT; ++t) pack_tile<true>(t, CB_OUT, t);
            cb_push_back(SIG_A, 1);
            cb_push_back(SIG_B, 1);
            tile_regs_release();
        }
#endif
    }, [&]([[maybe_unused]] const KJob& j) {
#if HAS_DSA
#ifdef TRISC_UNPACK
        wait_until(B + sv::S_X, j.item + 1, [&] { return (int32_t)(*W(B + sv::S_X) - (j.item + 1)) >= 0; });  // the tables come after the header, before the item's input
        for (uint32_t i = 0; i < j.n; ++i)
            for (uint32_t t = 0; t < 2; ++t)  // cos, sin of the row's position, 64 values each, from the step's tables
                for (uint32_t f = 0; f < 4; ++f)
                    for (uint32_t c = 0; c < 16; ++c) W(B + sv::KROPE + 512 * i + 256 * t + 64 * f)[c] = W(B + sv::ROPE + (2 + t) * sv::RT + 512 * f + 64 * (j.first + i))[c];
        (void)*W(B + sv::KROPE + 512 * j.n - 4);
#endif
#ifdef TRISC_MATH  // the window's exponentials, on the pack thread, use other constants. The page table comes after that thread's last ones
        dsa::wait_ge(B + sv::DBLK + dsa::C_PT, j.seq);
        sfpi::vConstFloatPrgm0 = ckernel::sfpu::EXP_21F_ONE_LN2 / 16;
        sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_21F_C1;
        sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2;
#endif
        dsa::Batch b{j.seq, j.before, j.first, j.n, j.slot, j.layer, {}};
        for (uint32_t i = 0; i < j.n; ++i) b.pos[i] = j.pos[i];
        dsa::item(b, B + sv::KROPE);
#endif
    });
#if HAS_DSA
    dsa::finish();
#endif
}
