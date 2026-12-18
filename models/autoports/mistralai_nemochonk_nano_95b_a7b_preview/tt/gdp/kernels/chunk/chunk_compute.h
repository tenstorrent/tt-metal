// Chunked GDP prefill recurrence (tt/gdp/README.md "Chunked recurrence kernel", CPU model tt/gdp/chunked_ref.py):
// compute helpers shared by the three phases (transfer pairs, scan, outputs). All tiles fp32 unless noted; matmul
// operands are tf32 (fp32 CBs through srcA/srcB), DST fp32 (half sync: 4 tiles).
#pragma once
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
// x -> x with the low 13 mantissa bits cleared (exactly representable as a tf32 matmul operand)
template <int ITERATIONS>
inline void gc_trunc_tf32() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vInt u = sfpi::as<sfpi::vInt>(x);
        u = u & sfpi::vInt(0xFFFFE000u);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(u);
        sfpi::dst_reg++;
    }
}
// x -> x rounded to the nearest tf32 (10 explicit mantissa bits, ties away from zero). The unpacker truncates fp32
// to tf32 on the way into srcA / srcB; truncation shrinks every value by 2^-11 on average, and the chained passes
// of the chunked recurrence compounded that into a -0.4 % gain on o. Rounding first makes the truncation exact.
template <int ITERATIONS>
inline void gc_round_tf32() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vInt u = sfpi::as<sfpi::vInt>(x);
        u = (u + sfpi::vInt(0x1000)) & sfpi::vInt(0xFFFFE000u);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(u);
        sfpi::dst_reg++;
    }
}
// Fused gate SFPU pass on DST tile t (+ the tiles after it): t <- [-] exp(v) [* t+F1 [* t+F1+1]], rounded to tf32
// (ROUND), with v = t (OFF = 0), t - t+OFF, or t+OFF - t (REV); CLAMP: v <- min(v, 0) (masked decay entries have
// v >= 0 and are zeroed by the mask factor after the exp; the valid ones are <= 0: the log decay G is nonincreasing).
// One pass replaces the sub / mask / exp / mul / round passes of separate tile ops.
template <int OFF, bool REV, bool CLAMP, int NF, int F1, bool NEG, bool ROUND>
inline void gc_gexp() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        if constexpr (OFF != 0) {
            const sfpi::vFloat w = sfpi::dst_reg[OFF * 32];
            v = REV ? w - v : v - w;
        }
        if constexpr (CLAMP) {
            v_if(v > 0.0f) { v = 0.0f; }
            v_endif;
        }
        sfpi::vFloat e = _sfpu_exp_fp32_accurate_(v);
        if constexpr (NF >= 1) {
            e = e * sfpi::dst_reg[F1 * 32];
        }
        if constexpr (NF >= 2) {
            e = e * sfpi::dst_reg[(F1 + 1) * 32];
        }
        if constexpr (NEG) {
            e = -e;
        }
        if constexpr (ROUND) {
            sfpi::vInt u = sfpi::as<sfpi::vInt>(e);
            u = (u + sfpi::vInt(0x1000)) & sfpi::vInt(0xFFFFE000u);
            e = sfpi::as<sfpi::vFloat>(u);
        }
        sfpi::dst_reg[0] = e;
        sfpi::dst_reg++;
    }
}
// exact split of the fp32 state: hi = S with the low 13 mantissa bits cleared (tf32-exact) -> tile t+4, lo = S - hi
// (exact) -> tile t, in one pass (P2: S in DST 0..3, full sync)
template <int ITERATIONS>
inline void gc_split_hi_lo() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFFE000u));
        sfpi::dst_reg[4 * 32] = hi;
        sfpi::dst_reg[0] = x - hi;
        sfpi::dst_reg++;
    }
}
// t <- tf32(t * t+1 * t+2)
template <int ITERATIONS>
inline void gc_mul2_rnd() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat e = sfpi::dst_reg[0] * sfpi::dst_reg[32] * sfpi::dst_reg[64];
        sfpi::vInt u = sfpi::as<sfpi::vInt>(e);
        u = (u + sfpi::vInt(0x1000)) & sfpi::vInt(0xFFFFE000u);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(u);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
#ifdef TRISC_MATH
#define GC_SFPU(fn, d)                                                                      \
    do {                                                                                     \
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {});           \
        _llk_math_eltwise_unary_sfpu_params_(fn, d, VectorMode::RC);                         \
    } while (0)
#else
#define GC_SFPU(fn, d)
#endif

namespace gc {

constexpr uint32_t F_EPS_L2 = 0x358637BD;  // 1e-6
constexpr uint32_t F_MINUS1 = 0xBF800000;  // -1
constexpr uint32_t F_QSCALE = 0x3DB504F3;  // 128^-0.5
constexpr uint32_t F_INV64 = 0x3C800000;   // 1/64
constexpr uint32_t F_EPS_RMS = 0x3727C5AC; // 1e-5
// constant tiles (cb_c, chunked.py const_tiles): ones, c <= r, c < r, identity; the recursive-inverse masks M_k
// (k = 1, 2, 4, 8, 16: r, c in one 2k-block, r in its lower k-block, c in its upper); the output masks Q_s
// (row t sees rows 32 s + c <= 3 t + 2 of block s)
constexpr uint32_t C_J = 0, C_TRIL = 1, C_TRIS = 2, C_I = 3, C_M1 = 4, C_Q0 = 9, N_CONST = 12;

ALWI void acq() { tile_regs_acquire(); }
// DST tile d rounded to the nearest tf32 (see gc_round_tf32)
ALWI void rnd(uint32_t d) {
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gc_round_tf32<8>, d, VectorMode::RC)));
}
// hand DST to the packer; nr > 0 first rounds tiles 0 .. nr-1 to tf32 (every tile the next phase reads through
// srcA / srcB: matmul operands, FPU eltwise operands, copies of non-UnpackToDestFp32 CBs)
ALWI void commit(uint32_t nr = 0) {
    if (nr) {
        MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})));
    }
    for (uint32_t d = 0; d < nr; ++d) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gc_round_tf32<8>, d, VectorMode::RC)));
    }
    tile_regs_commit();
    tile_regs_wait();
}
ALWI void rel() { tile_regs_release(); }

ALWI void packn(uint32_t cb, uint32_t d0, uint32_t n) {
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(d0 + i, cb);
    }
    cb_push_back(cb, n);
}
// pack one dst tile (no reserve/push: caller reserves the group)
ALWI void pack1(uint32_t cb, uint32_t d) {
    pack_reconfig_data_format(cb);
    pack_tile(d, cb);
}
ALWI void cp_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
// transpose = 1: in1 tiles are transposed (in0 @ in1^T per tile)
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}
// matmul at a fixed fidelity (the kernel's MATH_FIDELITY is HiFi4): the lo parts of hi + lo operands are 2^-11 of the
// hi parts, so their products need far fewer multiplier passes (GC_LO_FID, chunked.py LO_FIDELITY)
#ifndef GC_EXPT
#define GC_EXPT 0
#endif
#ifndef GC_LO_FID
#define GC_LO_FID 4
#endif
constexpr auto LO_FID = static_cast<ckernel::MathFidelity>(GC_LO_FID);
ALWI void mm_init_lo(uint32_t in0, uint32_t in1) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    MATH((llk_math_matmul_init<LO_FID, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
ALWI void matmul_lo(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t d) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<LO_FID, MM_THROTTLE>(d)));
}
ALWI void emul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    mul_init(a, b, false);
}
ALWI void esub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    sub_init(a, b, false);
}
// DST[d] <- cb[i] * DST[d]  /  cb[i] - DST[d]  /  cb[i] + DST[d]
ALWI void rmul(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format(cb, cb);  // srcB carries the fp32 DST tile
    rnd(d);  // DST goes through srcB
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb);
    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb, i, d);
}
ALWI void rsub(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format(cb, cb);
    rnd(d);  // DST goes through srcB
    sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb);
    sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb, i, d);
}
ALWI void radd(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format(cb, cb);
    rnd(d);  // DST goes through srcB
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb);
    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb, i, d);
}
ALWI void smul(uint32_t d, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, bits);
}
ALWI void sadd(uint32_t d, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(d, bits);
}
ALWI void sexp(uint32_t d) {
    exp_tile_init<false>();
    exp_tile<false>(d);
}
ALWI void trunc_tf32(uint32_t d) {
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gc_trunc_tf32<8>, d, VectorMode::RC)));
}

// exp(GC - GR) on the SFPU in fp32 from the reader's exact gate tiles (cb_gx, UnpackToDestFp32, waited: tile gc
// G by row, tile gr G by column); mask (cb_c tile, 0xFF = none) applied before the exp (no overflow on the
// unused side) and after; times cb_b tile bi (0xFF = none) and cb_col tile ci (ci 0xFF = none; with bi set only)
// -> pushed to cb_out (tf32-rounded).
// Fused form for P1 (b and column factors both present): F = tf32(exp(min(GC - GR, 0)) [* mask] * b * col), the
// mask tile (cb_c) only on the diagonal tiles.
ALWI void decay_tile_fused(uint32_t cb_gx, uint32_t gc, uint32_t gr, uint32_t cb_c, uint32_t mask, uint32_t cb_b,
                           uint32_t bi, uint32_t cb_out, uint32_t cb_col, uint32_t ci) {
    acq();
#if GC_EXPT == 1  // timing experiment: the copies only
    cp_init(cb_gx);
    copy_tile(cb_gx, gc, 0);
    copy_tile(cb_gx, gr, 1);
    cp_init(cb_b);
    copy_tile(cb_b, bi, 2);
    cp_init(cb_col);
    copy_tile(cb_col, ci, 3);
    if (mask != 0xFF) {
        cp_init(cb_c);
        copy_tile(cb_c, mask, 2);
    }
    tile_regs_commit();
    tile_regs_wait();
    packn(cb_out, 0, 1);
    rel();
    return;
#elif GC_EXPT == 2  // timing experiment: one copy, the SFPU pass
    cp_init(cb_gx);
    copy_tile(cb_gx, gc, 0);
    GC_SFPU((ckernel::sfpu::gc_gexp<1, false, true, 2, 2, false, true>), 0);
    tile_regs_commit();
    tile_regs_wait();
    packn(cb_out, 0, 1);
    rel();
    return;
#endif
    cp_init(cb_gx);
    copy_tile(cb_gx, gc, 0);
    copy_tile(cb_gx, gr, 1);
    if (mask != 0xFF) {
        cp_init(cb_c);
        copy_tile(cb_c, mask, 2);
        GC_SFPU((ckernel::sfpu::gc_gexp<1, false, true, 1, 2, false, false>), 0);
        cp_init(cb_b);
        copy_tile(cb_b, bi, 1);
        cp_init(cb_col);
        copy_tile(cb_col, ci, 2);
        GC_SFPU(ckernel::sfpu::gc_mul2_rnd<8>, 0);
    } else {
        cp_init(cb_b);
        copy_tile(cb_b, bi, 2);
        cp_init(cb_col);
        copy_tile(cb_col, ci, 3);
        GC_SFPU((ckernel::sfpu::gc_gexp<1, false, true, 2, 2, false, true>), 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    packn(cb_out, 0, 1);
    rel();
}
ALWI void decay_tile(uint32_t cb_gx, uint32_t gc, uint32_t gr, uint32_t cb_c, uint32_t mask, uint32_t cb_b,
                     uint32_t bi, uint32_t cb_out, uint32_t cb_col = 0, uint32_t ci = 0xFF) {
    acq();
    cp_init(cb_gx);
    copy_tile(cb_gx, gc, 0);
    copy_tile(cb_gx, gr, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    if (mask != 0xFF) {
        cp_init(cb_c);
        copy_tile(cb_c, mask, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    sexp(0);
    if (mask != 0xFF) {
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    if (bi != 0xFF) {
        cp_init(cb_b);
        copy_tile(cb_b, bi, 2);
        if (ci != 0xFF) {
            cp_init(cb_col);
            copy_tile(cb_col, ci, 3);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        if (ci != 0xFF) {
            mul_binary_tile(0, 3, 0);
        }
    }
    commit(1);
    packn(cb_out, 0, 1);
    rel();
}

// Row l2 normalization of n row blocks of 4 tiles (cb_in, bf16, waited, tiles b*4+kt) -> cb_out (fp32, 4n tiles),
// times `scale` (fp32 bits, 0 = none). Scratch cb_tmp (4), cb_rs (1).
ALWI void l2norm_rows(uint32_t cb_in, uint32_t nblk, uint32_t cb_c, uint32_t cb_tmp, uint32_t cb_rs, uint32_t cb_out,
                      uint32_t scale) {
    for (uint32_t b = 0; b < nblk; ++b) {
        acq();
        emul_init(cb_in, cb_in);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            mul_tiles(cb_in, cb_in, b * 4 + kt, b * 4 + kt, kt);
        }
        commit(4);
        packn(cb_tmp, 0, 4);
        rel();
        cb_wait_front(cb_tmp, 4);
        acq();
        mm_init(cb_tmp, cb_c);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            matmul_tiles(cb_tmp, cb_c, kt, C_J, 0);
        }
        sadd(0, F_EPS_L2);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (scale) {
            smul(0, scale);
        }
        commit(1);
        packn(cb_rs, 0, 1);
        rel();
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_rs, 1);
        acq();
        emul_init(cb_in, cb_rs);
        for (uint32_t kt = 0; kt < 4; ++kt) {
            mul_tiles(cb_in, cb_rs, b * 4 + kt, 0, kt);
        }
        commit(4);
        packn(cb_out, 0, 4);
        rel();
        cb_pop_front(cb_rs, 1);
    }
}

// n tiles of cb_in (waited) transposed -> cb_out (n)
ALWI void transpose_n(uint32_t cb_in, uint32_t n, uint32_t cb_out) {
    for (uint32_t i0 = 0; i0 < n; i0 += 4) {
        const uint32_t m = n - i0 < 4 ? n - i0 : 4;
        acq();
        reconfig_data_format_srca(cb_in);
        transpose_init(cb_in);
        for (uint32_t i = 0; i < m; ++i) {
            transpose_tile(cb_in, i0 + i, i);
        }
        commit();
        packn(cb_out, 0, m);
        rel();
    }
}

// cb_out[i] = cb_a[i] * cb_b[f(i)] for i < n, where f(i) = i / div (row-block broadcast of one tile)
ALWI void emul_n(uint32_t cb_a, uint32_t n, uint32_t cb_b, uint32_t b0, uint32_t div, uint32_t cb_out) {
    for (uint32_t i0 = 0; i0 < n; i0 += 4) {
        const uint32_t m = n - i0 < 4 ? n - i0 : 4;
        acq();
        emul_init(cb_a, cb_b);
        for (uint32_t i = 0; i < m; ++i) {
            mul_tiles(cb_a, cb_b, i0 + i, b0 + (i0 + i) / div, i);
        }
        commit(m);
        packn(cb_out, 0, m);
        rel();
    }
}

// Exact fp32 x (cb_x, UnpackToDestFp32, waited, n tiles) -> hi (tf32-exact) to cb_hi, lo = x - hi to cb_lo; with
// cb_copy != 0xFF also x itself to cb_copy.
ALWI void split_hi_lo(uint32_t cb_x, uint32_t n, uint32_t cb_hi, uint32_t cb_lo, uint32_t cb_copy) {
    for (uint32_t i = 0; i < n; ++i) {
        acq();
        cp_init(cb_x);
        copy_tile(cb_x, i, 0);
        copy_tile(cb_x, i, 1);
        if (cb_copy != 0xFF) {
            copy_tile(cb_x, i, 2);
        }
        trunc_tf32(1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        commit();
        cb_reserve_back(cb_hi, 1);
        pack1(cb_hi, 1);
        cb_push_back(cb_hi, 1);
        cb_reserve_back(cb_lo, 1);
        pack1(cb_lo, 0);
        cb_push_back(cb_lo, 1);
        if (cb_copy != 0xFF) {
            cb_reserve_back(cb_copy, 1);
            pack1(cb_copy, 2);
            cb_push_back(cb_copy, 1);
        }
        rel();
    }
}

}  // namespace gc
