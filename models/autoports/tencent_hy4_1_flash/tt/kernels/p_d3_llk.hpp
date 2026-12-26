// Prefill sparse attention, stage 3, helpers of the compute kernels.
#pragma once
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "p_d3.hpp"
#include "p_d_sfpu.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void exp_constants() { vConstFloatPrgm1 = EXP_21F_C1; vConstFloatPrgm2 = EXP_21F_C2; }
// exp(x / 16)
sfpi_inline vFloat exp16_(vFloat x) {
    vFloat z = sfpi::max(x * (1.4426950216293334961f / 16) + 127.0f, 0.0f);
    z = as<vFloat>(_float_to_int32_for_exp_21f_(z));
    vInt e = exexp(z, ExponentMode::Biased);
    vMag m = exman(z);
    vFloat f = convert<vFloat>(m, RoundMode::Nearest);
    f = (f * vConstFloatPrgm2 + vConstFloatPrgm1) * f + EXP_21F_C0;
    return setexp(f, e);
}
// tiles 0, 1 = scores, 2, 3 = masks of 0 and 1
template <int p> struct expmask_ { static sfpi_inline void run() {
    vFloat y = exp16_(dst_reg[p]);
    y = y * dst_reg[64 + p];
    dst_reg[p] = nearest16(y);
} };
inline void expmask() { each<expmask_>(std::make_integer_sequence<int, 64>{}); }
template <int i> struct turn2_ { static sfpi_inline void run() {
    constexpr int p = 2 * i;
    vFloat x = dst_reg[p], y = dst_reg[p + 1], c = dst_reg[64 + p], s = dst_reg[65 + p];
    vFloat a = x * c - y * s;
    y = y * c + x * s;
    dst_reg[p] = nearest16(a);
    dst_reg[p + 1] = nearest16(y);
} };
inline void turn2() { each<turn2_>(std::make_integer_sequence<int, 32>{}); }
inline void round_n(uint32_t n) { for (uint32_t p = 0; p < 32 * n; ++p) { dst_reg[0] = nearest16(dst_reg[0]); dst_reg++; } }
template <int p> struct sum4_ { static sfpi_inline void run() {
    vFloat s = dst_reg[p];
    s = s + dst_reg[32 + p];
    s = s + dst_reg[64 + p];
    s = s + dst_reg[96 + p];
    dst_reg[p] = s;
} };
inline void sum4() { each<sum4_>(std::make_integer_sequence<int, 32>{}); }
template <int p>
sfpi_inline void recip_one(float bias) {
    vFloat s = vFloat(dst_reg[p]) + bias;
    vFloat y = approx_recip(s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    dst_reg[p] = y;
}
template <int... p>
sfpi_inline void recip_all(float bias, std::integer_sequence<int, p...>) { (recip_one<p>(bias), ...); }
inline void recip(float bias) { recip_all(bias, std::make_integer_sequence<int, 32>{}); }
template <int p> struct times3_ { static sfpi_inline void run() {
    vFloat y = dst_reg[p];
    y = y * dst_reg[32 + p];
    y = y * dst_reg[64 + p];
    dst_reg[p] = nearest16(y);
} };
inline void times3() { each<times3_>(std::make_integer_sequence<int, 32>{}); }
}  // namespace ckernel::sfpu
#endif
#define SFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::__VA_ARGS__)))
constexpr auto M3 = MathFidelity::HiFi3, M4 = MathFidelity::HiFi4;
static uint32_t B;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void stamp(uint32_t i) { PACK((ckernel::tensix_sync(), W32(B + STAMP_C)[i] = now())); }
inline void rd(uint32_t cb, uint32_t a) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = (B + a) >> 4)); }
inline void begin(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
inline void load(uint32_t cb, uint32_t a, uint32_t dst) { rd(cb, a); copy_tile(cb, 0, dst); }
inline void store(uint32_t cb, uint32_t a, uint32_t dst) {
    PACK((get_local_cb_interface(cb).fifo_wr_ptr = (B + a) >> 4));
    pack_tile<true>(dst, cb, 0);
}
inline void math_done() { tile_regs_commit(); tile_regs_wait(); }
inline void signal(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void await(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline void packed() { signal(H_L1); await(H_L1); }
// [1 x kt] @ [kt x ct] added to DEST 0 .. ct - 1. in1 tile of (k, c): i1 + k * kstride + c * stride
template <MathFidelity F>
inline void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t kt, uint32_t stride) {
    reconfig_full_operand<SrcOrder::Reverse>(in0, in1);
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, 1, kt)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1, stride)));
    MATH((llk_math_matmul_init<F, 0, true>(in0, in1, transpose, ct, 1)));
}
template <MathFidelity F>
inline void mm(uint32_t in0, uint32_t in1, uint32_t a0, uint32_t a1, uint32_t i1, uint32_t ct, uint32_t kt, uint32_t kstride) {
    rd(in0, a0);
    rd(in1, a1);
    UNPACK(({ for (uint32_t k = 0; k < kt; ++k) llk_unpack_AB_matmul(in0, in1, k, i1 + k * kstride, ct, 1, kt); }));
    MATH((llk_math_matmul<F, 0, true>(0, ct, 1, kt)));
}
