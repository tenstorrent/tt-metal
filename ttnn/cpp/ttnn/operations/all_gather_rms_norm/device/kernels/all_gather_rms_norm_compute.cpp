// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm compute (TRISC0/1/2). Block operations (op_design.md -> Block Operation Realization):
//
// RMS:
//   local_stats_block    sum_squares_block (x*x DEST-accumulated per tile-row, FPU) -> cb_sumsq
//                        reduce<SUM, ROW, ReduceTile, Accurate>(crt x 1) -> cb_partial (raw sum x^2, column 0, Float32)
//   combine_stats_block  reduce<SUM, ROW, ReduceTile, Accurate>(crt x gather_tiles) over the P = G*k partition
//                        columns + finalize rsqrt(sum / W + eps) -> cb_inv (fp32 SFPU sums: prompt precision rule)
//   normalize_block      eltwise_chain BinaryFpu(x * inv bcast Col) [-> MulGammaRowBcast] -> cb_out_block
// LN (shifted sums, one stats round, exact in fp32 — op_design.md Key Risks):
//   [copy x -> cb_x32]   non-Float32 x only: an exact Float32 copy (UnpackToDestFp32 consumers need Float32)
//   local_stats_block    m  = reduce<SUM, ROW, Accurate>(x) * (1/n)  -> cb_partial (stat 0) and cb_ln_m
//                        K  = UnaryBcast<Col>(m) (= tf32(m), exact in every column) -> cb_ln_shift
//                        T  = reduce<AccumulateViaAdd>( (x - K)^2 [W tail masked] ) -> cb_partial (stat 1)
//                        K column -> cb_partial (stat 2)
//   combine_stats_block  mean = sum_j n_j m_j / W                     -> cb_mean_col (reader broadcasts it exactly)
//                        M2   = sum_j [T_j - n_j (m_j - K_j)^2 + n_j (m_j - mean)^2] -> rstd -> cb_inv -> cb_rstd_b
//   normalize_block      ((x - K) - d) * rstd (one fused SFPU pass) [* gamma] [+ beta] -> cb_out_block
// LN fast paths (Refinement 4, fp32 DEST):
//   local, cw == 1       S1 once: CopyTile + SfpuRowSum + 1/n, packed to cb_partial AND cb_ln_m; T in one chain
//                        ((x - K)^2 + SfpuRowSum, no W tail) -> cb_partial
//   combine, gt == 1     ONE chain per tile-row (ln_combine_fused): row-form gather tiles transposed in DEST, the
//                        one-pass combine against c = K_own -> d (cb_ln_m) and rstd (cb_inv), column 0; the normalize
//                        broadcasts both inside its chain (UnaryBcast) — no cb_gathered / cb_mean_b / cb_rstd_b
//
// Raw API / raw LLK (documented exceptions, ported from the base op rms_norm_compute.cpp):
//  * sum_squares_block: eltwise_chain's DestAccumulation::PerRow packs one tile-row per acquire; the base op's raw
//    batched loop (DEST_AUTO_LIMIT tile-rows per acquire) is ported unchanged.
//  * MulGammaRowBcast / AddBetaRowBcast: DestReuseBinary has no BroadcastDim; the LLK supports a ROW-broadcast CB
//    operand on the dest-reuse op, which lets cb_gamma / cb_beta keep only row 0 of faces 0/1.
//  * FinalizeInvRms: column-0-scoped SFPU body (x * 1/W + eps -> rsqrt) as the reduce() post_reduce_op.
//  * LN fused chain elements (LnCombCenter / LnCombTerms / LnCombFinalize / LnCenterScale, SfpuRowSum,
//    TransposeDestElem): no kernel_lib element is a multi-slot fused SFPU body, the in-tile SFPU row collapse, or an
//    in-DEST transpose; they wrap the same LLK calls (sfpu params, sfpu_reduce, transpose_dest) as chain elements so
//    one chain keeps the whole per-row combine in DEST (Refinement 4: each extra element costs ~0.1-0.15 us per tile).
//  * LnCombTerms16 / LnCombFinalize16 (Perf 1 reiterate, 16-bit DEST, ln_k_is_m): the same raw-SFPU chain-element
//    style for the 16-bit-DEST one-pass combine. Measured authorization: target 73e2c368790d (LN 640x32, HiFi2,
//    fp32_dest_acc_en=False) 22.49 -> 18.05 us vs the helper-built transpose_gathered + mean / d / M2 chains + reduces.
//    Do not replace with the helper chains. Its outputs must land in the TRANSPOSED slots (faces 1/3 zero), see
//    ln_comb_terms16_body.
//  * cnc_body / ln_cnc (perf round 2, comb_norm_chain; 16-bit DEST LN, gt == 1, cw == 1): combine + normalize in ONE
//    DEST window and ONE SFPU pass. Capability bypass: no kernel_lib element or LLK fuses the per-row partition sum
//    with its column broadcast — the sum is an in-register 8-lane all-reduce (SFPSHFT2 rotate + add), so d / rstd
//    are already broadcast in the register (sfpu_reduce writes column 0 only; the LLK SFPU bcast and the FPU
//    UnaryBcast read a stored column 0, i.e. need the pack / CB round trip this removes). Gamma / beta are
//    row-broadcast unpacked into DEST during the stats-round shadow and applied in the same SFPU pass (fp32).
//    Measured: target 73e2c368790d 14.74 / 15.09 -> 13.28 / 13.61 us (fastest / slowest chip), part 2.97 -> ~1.5 us;
//    rel RMS 0.0057 -> 0.0034. Helper path (LnCombTerms16 chain + ln_normalize chain): 2.97 us for the part.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/reduce_helpers_compute.hpp"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "ttnn/cpp/ttnn/operations/all_gather_rms_norm/device/kernels/agrn_kernel_lib/dest_helpers.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/transpose.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_sqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif
#include "agrn_worker_args.hpp"
#include "lltt.h"  // lltt::replay (ckernel.h no longer includes it)

using namespace compute_kernel_lib;
using namespace agrn;
static_assert(dest16 == !DST_ACCUM_MODE, "AGRN_DEST16 must mirror fp32_dest_acc_en");

// rsqrt(sum * (1/W) + eps) on column 0 of DST[dst]: VectorMode::C visits faces 0/2, the body the even-parity
// vectors (column 0 lives only there). Base op FinalizeInvRms.
#ifdef TRISC_MATH
sfpi_inline void finalize_col0_body(const uint32_t inv_w_bits, const uint32_t eps_bits) {
#pragma GCC unroll 0
    for (int rg = 0; rg < 4; rg++) {
        const sfpi::vFloat inv_w = ckernel::sfpu::Converter::as_float(inv_w_bits);
        const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
        sfpi::vFloat y =
            ckernel::sfpu::_calculate_sqrt_body_<APPROX, true /*RECIPROCAL*/, false>(sfpi::dst_reg[0] * inv_w + eps);
        if constexpr (!DST_ACCUM_MODE) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg += 2;
    }
}
#endif

struct FinalizeInvRms {
    uint32_t inv_w_bits;
    uint32_t eps_bits;
    ALWI void operator()(uint32_t dst) const {
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(finalize_col0_body, dst, VectorMode::C, inv_w_bits, eps_bits)));
    }
};

// ---- LN fused combine (Refinement 4): one chain per tile-row of column-form gather tiles (gt == 1) ----
// With c = K_own (this core's centering shift, exact, in every column) the combine is ONE pass over the partitions:
//   u_j = m_j - c, a_j = m_j - K_j, A_j = n_j u_j, B_j = T_j - n_j a_j^2 + n_j u_j^2
//   d = sum A / W (= mean - K_own), M2 = sum B - W d^2, rstd = rsqrt(M2 / W + eps)
// (sum B - W d^2 = sum_j [T_j - n_j a_j^2] + sum_j n_j (m_j - mean)^2 exactly; c is one of the partition shifts, so
// W d^2 <= P x the between-partition term: the subtraction costs at most ~P fp32 ulps of M2.) Every value is an
// exact fp32 DEST value (SFPU), the row sums are the SFPU in-tile collapse. Padding columns (j >= P) carry n = m = T =
// K = 0 and contribute 0. P <= 16: every partition column sits in faces 0 / 2, so the elementwise passes visit only
// those (VectorMode::C).
// Raw SFPU (documented helper bypass): no kernel_lib element expresses a multi-slot fused SFPU body or the in-tile
// row collapse as a chain element; these are column-local bodies in the base op's FinalizeInvRms style.
constexpr VectorMode ln_comb_vmode = (P <= 16) ? VectorMode::C : VectorMode::RC;
#ifdef TRISC_MATH
constexpr uint32_t SFPI_TILE = 32;  // dst_reg rows per DEST tile
// D0 = m, D1 = K, D2 = c  ->  D0 = u = m - c, D1 = a = m - K
sfpi_inline void ln_comb_center_body() {
#pragma GCC unroll 0
    for (int i = 0; i < 8; i++) {
        const sfpi::vFloat m = sfpi::dst_reg[0];
        const sfpi::vFloat k = sfpi::dst_reg[SFPI_TILE];
        const sfpi::vFloat c = sfpi::dst_reg[2 * SFPI_TILE];
        sfpi::dst_reg[SFPI_TILE] = m - k;
        sfpi::dst_reg[0] = m - c;
        sfpi::dst_reg++;
    }
}
// D0 = u, D1 = a, D2 = T, D3 = n  ->  D0 = A = n u, D1 = B = T - n a^2 + n u^2
sfpi_inline void ln_comb_terms_body() {
#pragma GCC unroll 0
    for (int i = 0; i < 8; i++) {
        const sfpi::vFloat u = sfpi::dst_reg[0];
        const sfpi::vFloat a = sfpi::dst_reg[SFPI_TILE];
        const sfpi::vFloat t = sfpi::dst_reg[2 * SFPI_TILE];
        const sfpi::vFloat n = sfpi::dst_reg[3 * SFPI_TILE];
        const sfpi::vFloat nu = n * u;
        sfpi::dst_reg[0] = nu;
        sfpi::dst_reg[SFPI_TILE] = (t - n * a * a) + nu * u;
        sfpi::dst_reg++;
    }
}
// normalize: D0 = x, D1 = K, D2 = d, D3 = rstd  ->  D0 = ((x - K) - d) * rstd (one SFPU pass, every face)
sfpi_inline void ln_center_scale_body() {
#pragma GCC unroll 0
    for (int i = 0; i < 8; i++) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat k = sfpi::dst_reg[SFPI_TILE];
        const sfpi::vFloat d = sfpi::dst_reg[2 * SFPI_TILE];
        const sfpi::vFloat r = sfpi::dst_reg[3 * SFPI_TILE];
        sfpi::dst_reg[0] = ((x - k) - d) * r;
        sfpi::dst_reg++;
    }
}
// column 0 of D0 = sum A, D1 = sum B  ->  D0 = d = sum A / W, D1 = rstd = rsqrt(max(sum B / W - d^2, 0) + eps)
sfpi_inline void ln_comb_finalize_body(const uint32_t inv_w_bits, const uint32_t eps_bits) {
#pragma GCC unroll 0
    for (int rg = 0; rg < 4; rg++) {
        const sfpi::vFloat inv_w = ckernel::sfpu::Converter::as_float(inv_w_bits);
        const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
        const sfpi::vFloat d = sfpi::dst_reg[0] * inv_w;
        sfpi::vFloat v = sfpi::dst_reg[SFPI_TILE] * inv_w - d * d;
        v_if(v < 0.0f) { v = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = d;
        sfpi::dst_reg[SFPI_TILE] = ckernel::sfpu::_calculate_sqrt_body_<APPROX, true /*RECIPROCAL*/, false>(v + eps);
        sfpi::dst_reg += 2;
    }
}
// ln_combine_dest16 (b9): 16-bit DEST, K == m bit for bit (ln_k_is_m): a = m - K = 0 -> no K load / transpose, no
// n a^2 term, center folded into the terms pass (one SFPU pass instead of two).
// D0 = m (transposed), D1 = c, D2 = T (transposed), D3 = n  ->  D0 = A = n u, D2 = B = T + n u^2, u = m - c.
// The outputs land in the TRANSPOSED slots (D0, D2): their faces 1/3 are the gather tiles' zero padding columns, so the
// full-width SfpuRowSum sees zeros there (D1 = c holds K_own in every column and must not be summed).
// u is rounded to bf16 once in the register so A and B use the same u (the fp32 chain's stored-u consistency, which
// keeps sum B - W d^2 from mixing two roundings of u).
sfpi_inline void ln_comb_terms16_body() {
#pragma GCC unroll 0
    for (int i = 0; i < 8; i++) {
        const sfpi::vFloat m = sfpi::dst_reg[0];
        const sfpi::vFloat c = sfpi::dst_reg[SFPI_TILE];
        const sfpi::vFloat t = sfpi::dst_reg[2 * SFPI_TILE];
        const sfpi::vFloat n = sfpi::dst_reg[3 * SFPI_TILE];
        const sfpi::vFloat u = sfpi::convert<sfpi::vFloat16b>(m - c, sfpi::RoundMode::Nearest);
        const sfpi::vFloat nu = n * u;
        sfpi::dst_reg[0] = nu;
        sfpi::dst_reg[2 * SFPI_TILE] = t + nu * u;
        sfpi::dst_reg++;
    }
}
// column 0 of D0 = sum A, D2 = sum B  ->  D0 = d, D2 = rstd (ln_comb_finalize_body on slots 0 / 2)
sfpi_inline void ln_comb_finalize16_body(const uint32_t inv_w_bits, const uint32_t eps_bits) {
#pragma GCC unroll 0
    for (int rg = 0; rg < 4; rg++) {
        const sfpi::vFloat inv_w = ckernel::sfpu::Converter::as_float(inv_w_bits);
        const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
        const sfpi::vFloat d = sfpi::dst_reg[0] * inv_w;
        sfpi::vFloat v = sfpi::dst_reg[2 * SFPI_TILE] * inv_w - d * d;
        v_if(v < 0.0f) { v = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = d;
        sfpi::dst_reg[2 * SFPI_TILE] =
            ckernel::sfpu::_calculate_sqrt_body_<APPROX, true /*RECIPROCAL*/, false>(v + eps);
        sfpi::dst_reg += 2;
    }
}
// ---- comb_norm_chain (perf experiment): combine + normalize in ONE DEST window, ONE SFPU pass ----
// DEST slots (16-bit DEST, half sync: 8 tiles): m^T, c (K_own, every column), T^T, n (column j = n_j), x, gamma
// (row-broadcast), beta (row-broadcast). Per 4-row band: the partition terms of the band's rows are summed over the
// partition columns with an in-register 8-lane all-reduce (SFPSHFT2 rotate + add), which leaves every row's sum in
// EVERY lane of that row: d and rstd are then already "column broadcast" in the register, so the normalize of the
// band's 4 x slots runs in the same pass — no column-0 pack, no CB round trip, no FPU broadcast, no FPU gamma / beta.
// Raw SFPU (helper bypass, capability): no kernel_lib element / LLK expresses an in-register row all-reduce fused with
// the column broadcast; sfpu_reduce (SfpuRowSum) writes column 0 only and the LLK SFPU bcast reads a stored DEST col 0.
constexpr uint32_t cnc_slots_p = (P <= 16) ? 2 : 4;  // 8-column groups that can hold partition columns (gt == 1)
// gather_first split (remote slice): the fp32 r / ndr of a band survive the x wait in DEST as raw 16-bit halves (16-bit
// DEST: UINT16 load / store move bits unconverted, as ckernel_sfpu_where does) — slots M (r) and T (ndr), offsets +0
// low / +1 high, read once per band (every lane of a row holds the row's value). Restored bit for bit, so the split
// normalize is the fused one's arithmetic on the same operands (bit-identical outputs).
sfpi_inline void cnc_keep(int lo_off, sfpi::vFloat v) {
    const sfpi::vUInt b = sfpi::as<sfpi::vUInt>(v);
    sfpi::dst_reg[lo_off].mode<sfpi::DataLayout::U16>() = b;
    sfpi::dst_reg[lo_off + 1].mode<sfpi::DataLayout::U16>() = b >> 16;
}
sfpi_inline sfpi::vFloat cnc_restore(int lo_off) {
    const sfpi::vUInt lo = sfpi::vUInt(sfpi::dst_reg[lo_off].mode<sfpi::DataLayout::U16>()) & 0xFFFF;
    const sfpi::vUInt hi = sfpi::vUInt(sfpi::dst_reg[lo_off + 1].mode<sfpi::DataLayout::U16>()) << 16;
    return sfpi::as<sfpi::vFloat>(hi | lo);
}
template <bool kGamma, bool kBeta, bool kExtract = false, bool kKeep = false>
sfpi_inline void cnc_body(const uint32_t inv_w_bits, const uint32_t eps_bits) {
    constexpr int M_ = 0 * SFPI_TILE, C_ = 1 * SFPI_TILE, T_ = 2 * SFPI_TILE, N_ = 3 * SFPI_TILE;
    constexpr int X_ = 4 * SFPI_TILE, G_ = 5 * SFPI_TILE, B_ = 6 * SFPI_TILE;
    // called per face pair (VectorMode::C: faces 0 and 2, the finalize16 stepping): 4 bands of 4 rows
    {
#pragma GCC unroll 0
        for (int band = 0; band < 4; band++) {
            if constexpr (kExtract) {
                // gather_first remote slice: C holds the one-hot column selector E of partition j; c = m_j of each
                // row, in every lane (8-lane all-reduce of m * E: one exact nonzero term), stored back over E (m_j
                // is a DEST bf16: exact) so the rest of the body reads it like K_own
                sfpi::vFloat e =
                    sfpi::dst_reg[M_ + 0] * sfpi::dst_reg[C_ + 0] + sfpi::dst_reg[M_ + 1] * sfpi::dst_reg[C_ + 1];
                if constexpr (cnc_slots_p == 4) {
                    e += sfpi::dst_reg[M_ + 8] * sfpi::dst_reg[C_ + 8] + sfpi::dst_reg[M_ + 9] * sfpi::dst_reg[C_ + 9];
                }
                e += sfpi::vFloat(sfpi::subvec_shflror1(e));
                {
                    sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(e));
                    t = sfpi::vFloat(sfpi::subvec_shflror1(t));
                    e += t;
                }
                {
                    sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(e));
                    t = sfpi::vFloat(sfpi::subvec_shflror1(t));
                    t = sfpi::vFloat(sfpi::subvec_shflror1(t));
                    t = sfpi::vFloat(sfpi::subvec_shflror1(t));
                    e += t;
                }
                sfpi::dst_reg[C_ + 0] = e;
            }
            // slot offsets (dst_reg units): +0 / +1 the two 8-column groups of the left face, +8 / +9 the right face.
            // c = K_own is column-broadcast: the same per-row value in every slot of the band (loaded once).
            sfpi::vFloat a, b;
            {
                const sfpi::vFloat c = sfpi::dst_reg[C_ + 0];
#define CNC_TERMS(OFF, FIRST)                           \
    {                                                   \
        const sfpi::vFloat m = sfpi::dst_reg[M_ + OFF]; \
        const sfpi::vFloat n = sfpi::dst_reg[N_ + OFF]; \
        const sfpi::vFloat t = sfpi::dst_reg[T_ + OFF]; \
        const sfpi::vFloat u = m - c;                   \
        const sfpi::vFloat nu = n * u;                  \
        if constexpr (FIRST) {                          \
            a = nu;                                     \
            b = nu * u + t;                             \
        } else {                                        \
            a += nu;                                    \
            b += nu * u + t;                            \
        }                                               \
    }
                CNC_TERMS(0, true)
                CNC_TERMS(1, false)
                if constexpr (cnc_slots_p == 4) {
                    CNC_TERMS(8, false)
                    CNC_TERMS(9, false)
                }
#undef CNC_TERMS
            }
            // 8-lane all-reduce (rotate by 1, 2, 4 + add): every lane of a row holds the row's sum
            a += sfpi::vFloat(sfpi::subvec_shflror1(a));
            b += sfpi::vFloat(sfpi::subvec_shflror1(b));
            {
                sfpi::vFloat ta = sfpi::vFloat(sfpi::subvec_shflror1(a));
                sfpi::vFloat tb = sfpi::vFloat(sfpi::subvec_shflror1(b));
                ta = sfpi::vFloat(sfpi::subvec_shflror1(ta));
                tb = sfpi::vFloat(sfpi::subvec_shflror1(tb));
                a += ta;
                b += tb;
            }
            {
                sfpi::vFloat ta = sfpi::vFloat(sfpi::subvec_shflror1(a));
                sfpi::vFloat tb = sfpi::vFloat(sfpi::subvec_shflror1(b));
                ta = sfpi::vFloat(sfpi::subvec_shflror1(ta));
                tb = sfpi::vFloat(sfpi::subvec_shflror1(tb));
                ta = sfpi::vFloat(sfpi::subvec_shflror1(ta));
                tb = sfpi::vFloat(sfpi::subvec_shflror1(tb));
                ta = sfpi::vFloat(sfpi::subvec_shflror1(ta));
                tb = sfpi::vFloat(sfpi::subvec_shflror1(tb));
                a += ta;
                b += tb;
            }
            // finalize (ln_comb_finalize_body): d = sum A / W, rstd = rsqrt(max(sum B / W - d^2, 0) + eps)
            const sfpi::vFloat inv_w = ckernel::sfpu::Converter::as_float(inv_w_bits);
            const sfpi::vFloat d = a * inv_w;
            sfpi::vFloat v = b * inv_w - d * d;
            v_if(v < 0.0f) { v = 0.0f; }
            v_endif;
            const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(eps_bits);
            const sfpi::vFloat r = ckernel::sfpu::_calculate_sqrt_body_<APPROX, true /*RECIPROCAL*/, false>(v + eps);
            // normalize the band's 4 x slots: ((x - K) - d) * rstd [* gamma] [+ beta] as (x - K) * rstd + (-d rstd)
            const sfpi::vFloat ndr = -(d * r);
            if constexpr (kKeep) {
                cnc_keep(M_ + 0, r);
                cnc_keep(T_ + 0, ndr);
                sfpi::dst_reg += 2;
                continue;
            }
            const sfpi::vFloat c = sfpi::dst_reg[C_ + 0];  // reloaded: not live across the rsqrt (8 lregs)
#define CNC_NORM(OFF)                                                                          \
    {                                                                                          \
        const sfpi::vFloat xv = sfpi::dst_reg[X_ + OFF];                                       \
        sfpi::vFloat y = (xv - c) * r + ndr;                                                   \
        if constexpr (kGamma && kBeta) {                                                       \
            const sfpi::vFloat gv = sfpi::dst_reg[G_ + OFF];                                   \
            const sfpi::vFloat bv = sfpi::dst_reg[B_ + OFF];                                   \
            y = y * gv + bv;                                                                   \
        } else if constexpr (kGamma) {                                                         \
            const sfpi::vFloat gv = sfpi::dst_reg[G_ + OFF];                                   \
            y = y * gv;                                                                        \
        } else if constexpr (kBeta) {                                                          \
            const sfpi::vFloat bv = sfpi::dst_reg[B_ + OFF];                                   \
            y = y + bv;                                                                        \
        }                                                                                      \
        sfpi::dst_reg[X_ + OFF] = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest); \
    }
            CNC_NORM(0)
            CNC_NORM(1)
            CNC_NORM(8)
            CNC_NORM(9)
#undef CNC_NORM
            sfpi::dst_reg += 2;
        }
    }
}
// gather_first split, pass B (after x landed): ((x - c) * r + ndr) [* gamma] [+ beta] with c from C (the extracted
// shift) and r / ndr restored from pass A — the same expression as cnc_body's CNC_NORM
template <bool kGamma, bool kBeta>
sfpi_inline void cnc_norm_body(const uint32_t, const uint32_t) {
    constexpr int M_ = 0 * SFPI_TILE, C_ = 1 * SFPI_TILE, T_ = 2 * SFPI_TILE;
    constexpr int X_ = 4 * SFPI_TILE, G_ = 5 * SFPI_TILE, B_ = 6 * SFPI_TILE;
#pragma GCC unroll 0
    for (int band = 0; band < 4; band++) {
        const sfpi::vFloat r = cnc_restore(M_ + 0);
        const sfpi::vFloat ndr = cnc_restore(T_ + 0);
        const sfpi::vFloat c = sfpi::dst_reg[C_ + 0];
#define CNC_NORM(OFF)                                                                          \
    {                                                                                          \
        const sfpi::vFloat xv = sfpi::dst_reg[X_ + OFF];                                       \
        sfpi::vFloat y = (xv - c) * r + ndr;                                                   \
        if constexpr (kGamma && kBeta) {                                                       \
            const sfpi::vFloat gv = sfpi::dst_reg[G_ + OFF];                                   \
            const sfpi::vFloat bv = sfpi::dst_reg[B_ + OFF];                                   \
            y = y * gv + bv;                                                                   \
        } else if constexpr (kGamma) {                                                         \
            const sfpi::vFloat gv = sfpi::dst_reg[G_ + OFF];                                   \
            y = y * gv;                                                                        \
        } else if constexpr (kBeta) {                                                          \
            const sfpi::vFloat bv = sfpi::dst_reg[B_ + OFF];                                   \
            y = y + bv;                                                                        \
        }                                                                                      \
        sfpi::dst_reg[X_ + OFF] = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest); \
    }
        CNC_NORM(0)
        CNC_NORM(1)
        CNC_NORM(8)
        CNC_NORM(9)
#undef CNC_NORM
        sfpi::dst_reg += 2;
    }
}
#endif

struct LnCombTerms16 : TernaryOp<LnCombTerms16, Dst::D0, Dst::D1, Dst::D3, Dst::D0> {
    static ALWI void init() { square_tile_init(); }
    static ALWI void exec_impl(uint32_t off) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ln_comb_terms16_body, to_u32(Dst::D0) + off, ln_comb_vmode)));
    }
};

struct LnCombCenter : TernaryOp<LnCombCenter, Dst::D0, Dst::D1, Dst::D2, Dst::D0> {
    static ALWI void init() { square_tile_init(); }
    static ALWI void exec_impl(uint32_t off) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ln_comb_center_body, to_u32(Dst::D0) + off, ln_comb_vmode)));
    }
};
struct LnCombTerms : TernaryOp<LnCombTerms, Dst::D0, Dst::D1, Dst::D3, Dst::D0> {
    static ALWI void init() { square_tile_init(); }
    static ALWI void exec_impl(uint32_t off) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ln_comb_terms_body, to_u32(Dst::D0) + off, ln_comb_vmode)));
    }
};
struct LnCenterScale : TernaryOp<LnCenterScale, Dst::D0, Dst::D1, Dst::D3, Dst::D0> {
    static ALWI void init() { square_tile_init(); }
    static ALWI void exec_impl(uint32_t off) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ln_center_scale_body, to_u32(Dst::D0) + off, VectorMode::RC)));
    }
};
// In-tile row collapse (column 0 = sum over the 32 columns) — the reduce helper's AccumulateViaAdd finalize as a
// chain element. The SFPU sums in fp32 registers; the DEST format follows the build (fp32 DEST: Float32, exact;
// 16-bit DEST: Float16_b, the fp32 sum rounded once to the DEST width — no worse than the FPU reduce it replaces).
constexpr DataFormat sfpu_row_sum_fmt = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
template <Dst Slot>
struct SfpuRowSum : UnaryOp<SfpuRowSum<Slot>, Slot> {
    static ALWI void init() { sfpu_reduce_init<PoolType::SUM, sfpu_row_sum_fmt>(); }
    static ALWI void exec_impl(uint32_t off) {
        sfpu_reduce<PoolType::SUM, sfpu_row_sum_fmt, ReduceDim::REDUCE_ROW>(to_u32(Slot) + off);
    }
};
// In-DEST transpose of one slot (exact for fp32 DEST: no srcA round trip). Raw compute API, the base op's
// transpose_dest mechanism (transpose_gathered) as a chain element: its init reprograms the math MOP / address modes,
// which every following CopyTile / FPU element re-inits anyway (no cohort hoist in a chain that mixes element types).
template <Dst Slot>
struct TransposeDestElem : UnaryOp<TransposeDestElem<Slot>, Slot> {
    static ALWI void init() { transpose_dest_init<DST_ACCUM_MODE>(); }
    static ALWI void exec_impl(uint32_t off) { transpose_dest<DST_ACCUM_MODE>(to_u32(Slot) + off); }
};
// x * scalar (fp32 bits) as a chain element (the reduce post-op MulScalarPost)
template <Dst Slot>
struct MulScalarElem : UnaryOp<MulScalarElem<Slot>, Slot> {
    uint32_t bits;
    static ALWI void init() { binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t off) const { mul_unary_tile(to_u32(Slot) + off, bits); }
};
// LN local stats over a one-tile-column block take the chain paths above, in both DEST widths (Refinement 4: fp32
// DEST; reiterate Refinement 2: 16-bit DEST, SfpuRowSum on Float16_b DEST — one row sum for m instead of two FPU
// reduces, T in one chain instead of a cb_ln_sq round trip + AccumulateViaAdd).
// Compile-time gate: member cw = min(cw_nom, Wlt - m cw_nom), so every member has cw == 1 iff cw_nom == 1. Gating on
// the compile-time fact (not a runtime cw == 1 branch) keeps the fast path out of builds that cannot use it — with
// both paths compiled in, fp32-DEST LN builds outgrew the kernel config buffer (64x1000 WIDTH_SHARDED LN).
constexpr bool ln_fused_local = cw_nom == 1;
struct LnCombFinalize : compute_kernel_lib::BinaryOp<LnCombFinalize, Dst::D0, Dst::D1, Dst::D0> {
    uint32_t inv_w_bits;
    uint32_t eps_bits;
    static ALWI void init() { rsqrt_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t off) const {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ln_comb_finalize_body, to_u32(Dst::D0) + off, VectorMode::C, inv_w_bits, eps_bits)));
    }
};

struct LnCombFinalize16 : compute_kernel_lib::BinaryOp<LnCombFinalize16, Dst::D0, Dst::D2, Dst::D0> {
    uint32_t inv_w_bits;
    uint32_t eps_bits;
    static ALWI void init() { rsqrt_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t off) const {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ln_comb_finalize16_body, to_u32(Dst::D0) + off, VectorMode::C, inv_w_bits, eps_bits)));
    }
};

// ---- LN local stats of ONE tile in ONE raw SFPU pass (16-bit DEST) ----
// Raw LLK (documented helper bypass): the helper path is CopyTile + SfpuRowSum + MulScalarElem -> pack m, then
// unary_bcast(m) -> cb_ln_shift, then a second chain CopyTile x + CopyTile K + SubBinary + Square + SfpuRowSum -> T
// (two DEST windows and an L1 round trip of K between them: m at the writer 0.5 us, T 1.7 us after x lands). No
// kernel_lib element computes a row mean AND the row sum of squared deviations from it in one pass: this body reuses
// the sfpu_reduce row-sum building blocks (its recorded 6-instruction tree replay + horizontal_reduce lane rotation)
// to do both while x stays in the SFPU registers' reach.
//   D0 = x  ->  D1 = m = bf16_rne(rowsum(x) * inv_n) in EVERY column (the m record AND the K = m broadcast tile)
//               D2 col 0 = T = bf16_rne(sum_row (x - m)^2) (fp32 SFPU arithmetic, m the stored bf16 value: K == m bit
//               for bit, the ln_k_is_m wire contract)
// WH SFPU: one SFPLOAD = 4 rows x 8 lanes (offset +0 even / +2 odd columns of a face, +16 the next face); a tile is 64
// address rows. MAD-class results need one instruction between producer and consumer (no interlock).
#ifdef TRISC_MATH
inline void ln_local_stats16_body(const uint32_t inv_n_bits) {
    using namespace ckernel;
    using namespace ckernel::sfpu;
    constexpr uint32_t MODE = 0;  // InstrModLoadStore::DEFAULT: the DEST format (Float16_b)
    constexpr uint32_t D1 = 64, D2 = 128;
    const uint32_t hi = inv_n_bits >> 16, lo = inv_n_bits & 0xFFFF;
#pragma GCC unroll 0
    for (uint32_t g = 0; g < 4; g++) {
        const uint32_t a = (g >> 1) * 32 + (g & 1) * 8;  // rows a..a+3 of face pair (g>>1); b: the next 4 rows
        const uint32_t b = a + 4;
        // ---- pass 1: row sums -> m ----
        TT_SFPLOAD(p_sfpu::LREG0, MODE, ADDR_MOD_3, a);
        TT_SFPLOAD(p_sfpu::LREG1, MODE, ADDR_MOD_3, a + 2);
        TT_SFPLOAD(p_sfpu::LREG2, MODE, ADDR_MOD_3, a + 16);
        TT_SFPLOAD(p_sfpu::LREG3, MODE, ADDR_MOD_3, a + 18);
        TT_SFPLOAD(p_sfpu::LREG4, MODE, ADDR_MOD_3, b);
        TT_SFPLOAD(p_sfpu::LREG5, MODE, ADDR_MOD_3, b + 2);
        TT_SFPLOAD(p_sfpu::LREG6, MODE, ADDR_MOD_3, b + 16);
        TT_SFPLOAD(p_sfpu::LREG7, MODE, ADDR_MOD_3, b + 18);
        lltt::replay(0, 6);          // L0 / L4 = per-lane partial sums of rows a.. / b..
        horizontal_reduce();  // L0 / L4 = the row sums, in every lane of the row
        TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, hi);
        TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, lo);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TTI_SFPNOP;
        TT_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_3, D1 + a);
        TT_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_3, D1 + a + 2);
        TT_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_3, D1 + a + 16);
        TT_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_3, D1 + a + 18);
        TT_SFPSTORE(p_sfpu::LREG4, MODE, ADDR_MOD_3, D1 + b);
        TT_SFPSTORE(p_sfpu::LREG4, MODE, ADDR_MOD_3, D1 + b + 2);
        TT_SFPSTORE(p_sfpu::LREG4, MODE, ADDR_MOD_3, D1 + b + 16);
        TT_SFPSTORE(p_sfpu::LREG4, MODE, ADDR_MOD_3, D1 + b + 18);
        const uint32_t ra = D2 + a - 16;  // T stores below land at D2 + a / D2 + b (column 0)
        const uint32_t rb = D2 + b - 16;
        TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG3, 0);  // L3 = m_b, L0 = m_a
        // ---- pass 2, rows a: (x - m)^2 summed per lane -> L4 ----
        TT_SFPLOAD(p_sfpu::LREG4, MODE, ADDR_MOD_3, a);
        TT_SFPLOAD(p_sfpu::LREG5, MODE, ADDR_MOD_3, a + 2);
        TT_SFPLOAD(p_sfpu::LREG6, MODE, ADDR_MOD_3, a + 16);
        TT_SFPLOAD(p_sfpu::LREG7, MODE, ADDR_MOD_3, a + 18);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG4, p_sfpu::LREG4, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG6, p_sfpu::LREG6, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG7, p_sfpu::LREG7, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
        // ---- rows b loads interleaved (L0 = m_a is dead after the MADs) ----
        TT_SFPLOAD(p_sfpu::LREG0, MODE, ADDR_MOD_3, b);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
        TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
        TT_SFPLOAD(p_sfpu::LREG1, MODE, ADDR_MOD_3, b + 2);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG4, 0);
        TT_SFPLOAD(p_sfpu::LREG2, MODE, ADDR_MOD_3, b + 16);
        TT_SFPLOAD(p_sfpu::LREG6, MODE, ADDR_MOD_3, b + 18);
        // ---- pass 2, rows b -> L0 ----
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG2, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG6, p_sfpu::LREG6, 0);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPNOP;
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        // L4 = rows a, L0 = rows b: swap so horizontal_reduce's L0 / L4 are rows a / b
        horizontal_reduce();
        TTI_SFPNOP;
        TT_SFPSTORE(p_sfpu::LREG4, MODE, ADDR_MOD_3, ra + 16);
        TT_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_3, rb + 16);
    }
}
#endif
struct LnLocalStats16 : UnaryOp<LnLocalStats16, Dst::D0> {
    uint32_t inv_n_bits;
    static ALWI void init() { sfpu_reduce_init<PoolType::SUM, DataFormat::Float16_b>(); }
    ALWI void exec(uint32_t /*i*/, uint32_t off) const {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ln_local_stats16_body, to_u32(Dst::D0) + off, VectorMode::RC_custom, inv_n_bits)));
    }
};

struct MulScalarPost {
    uint32_t bits;
    ALWI void operator()(uint32_t dst) const {
        binop_with_scalar_tile_init();
        mul_unary_tile(dst, bits);
    }
};

// DEST[d] (*|+)= row-broadcast(cb tile): a DestReuseBinary<op, In, DEST_TO_SRCA> whose CB operand (srcB) is
// ROW-broadcast (base op MulGammaRowBcast). Only row 0 of faces 0/1 of the CB page is read.
template <InputSpec In, EltwiseBinaryType ElwOp, BinaryFpuOp ChainOp>
struct DestReuseRowBcast : DestReuseBinary<ChainOp, In, DestReuseType::DEST_TO_SRCA> {
    using Base = DestReuseBinary<ChainOp, In, DestReuseType::DEST_TO_SRCA>;
    static constexpr uint32_t GCb = In.cb_id;
    constexpr DestReuseRowBcast() noexcept = default;
    constexpr explicit DestReuseRowBcast(uint32_t base) noexcept : Base(base) {}

    static ALWI void init() {
        state_configure(GCb, __builtin_LINE());
        UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0, 0, GCb)));
        MATH((llk_math_eltwise_binary_init<
              ElwOp,
              BroadcastType::ROW,
              MATH_FIDELITY,
              EltwiseBinaryReuseDestType::DEST_TO_SRCA>(GCb, GCb, 0)));
    }

    ALWI void exec(uint32_t i_flat, uint32_t ht, uint32_t wt, uint32_t slot_offset) const {
        const uint32_t in_idx =
            compute_kernel_lib::tile_base_value<Base::Addressing>(this->tile_base) +
            compute_kernel_lib::detail::input_idx<Base::Mapping, Base::Wait, Base::Pop, Base::Addressing>(
                i_flat, ht, wt, this->row_stride);
        const uint32_t dst = to_u32(Base::DstSlot) + slot_offset;
        UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(GCb, in_idx)));
        MATH((llk_math_eltwise_binary<
              ElwOp,
              BroadcastType::ROW,
              DST_ACCUM_MODE,
              MATH_FIDELITY,
              EltwiseBinaryReuseDestType::DEST_TO_SRCA>(GCb, GCb, dst, true)));
    }
};

constexpr auto gamma_in = input(
    cb_gamma,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Row,
    DataFormatReconfig::Enabled,
    TileAddressing::Direct);
constexpr auto beta_in = input(
    cb_beta,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Row,
    DataFormatReconfig::Enabled,
    TileAddressing::Direct);
using TimesGamma = DestReuseRowBcast<gamma_in, EltwiseBinaryType::ELWMUL, BinaryFpuOp::Mul>;
using PlusBeta = DestReuseRowBcast<beta_in, EltwiseBinaryType::ELWADD, BinaryFpuOp::Add>;

// x block addressing: WIDTH shards (pre_combine) keep the shard's row pitch (cw_nom tiles), so a ragged last member
// reads only its cw valid tiles of each row; every other path reads a dense block (pitch = cw, Direct addressing).
constexpr bool x_strided = pre_combine;
ALWI uint32_t x_row_pitch(uint32_t cw) { return x_strided ? cw_nom : cw; }
template <uint32_t cbx>
constexpr auto x_input = input(
    cbx,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Block,
    DataFormatReconfig::Enabled,
    x_strided ? TileAddressing::Strided : TileAddressing::Direct);
template <typename E>
ALWI E x_elem() {
    if constexpr (x_strided) {
        return E{StridedTileRange{0, cw_nom}};
    } else {
        return E{};
    }
}
ALWI ReduceInputMemoryLayout x_layout(uint32_t cw) {
    return x_strided ? ReduceInputMemoryLayout::with_row_stride(cw_nom) : ReduceInputMemoryLayout::contiguous();
}

// ---- transpose_gathered: row-form gather tiles (row j = partition j) -> column form (column j) ----
// Raw compute API (documented helper bypass): no kernel_lib helper transposes a tile in DEST. copy_tile from the
// UnpackToDestFp32-tagged cb_gather_rows and transpose_dest keep every fp32 bit (an unpacker / FPU transpose would
// round the partial sums to tf32 — the LN mean records must stay exact). Base op mechanism (transpose_dest).
ALWI void transpose_gathered(uint32_t n) {
    cb_wait_front(cb_gather_rows, n);
    cb_reserve_back(cb_gathered, n);
    reconfig_data_format_srca(cb_gather_rows);
    pack_reconfig_data_format(cb_gathered);
    for (uint32_t t = 0; t < n; ++t) {
        tile_regs_acquire();
        copy_init(cb_gather_rows);
        copy_tile(cb_gather_rows, t, 0);
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gathered);
        tile_regs_release();
    }
    cb_push_back(cb_gathered, n);
    cb_pop_front(cb_gather_rows, n);
}

// ---- RMS pass 1: per tile-row sum_j x[r][j]^2 accumulated in DEST (base op sum_squares_block) ----
template <uint32_t cbx = cb_x>
ALWI void sum_squares_block(uint32_t rows, uint32_t cw, uint32_t pitch) {
    constexpr uint32_t batch = compute_kernel_lib::DEST_AUTO_LIMIT;
    reconfig_data_format(cbx, cbx);
    pack_reconfig_data_format(cb_sumsq);
    mul_init(cbx, cbx, true);
    for (uint32_t r0 = 0; r0 < rows; r0 += batch) {
        const uint32_t n = (rows - r0) < batch ? (rows - r0) : batch;
        cb_reserve_back(cb_sumsq, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t base = (r0 + i) * pitch;
            for (uint32_t j = 0; j < cw; ++j) {
                mul_tiles(cbx, cbx, base + j, base + j, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_sumsq);
        }
        tile_regs_release();
        cb_push_back(cb_sumsq, n);
    }
}

// Exact fp32 sums of the RMS partials need fp32 DEST (UnpackToDestFp32-tagged Float32 CBs, host side).
constexpr ReduceFp32Mode partial_sum_fp32_mode = DST_ACCUM_MODE ? ReduceFp32Mode::Accurate : ReduceFp32Mode::Fast;

// A sharded input's W tail is never zeroed in the caller's shard: on the member that owns the tail, every sum over x
// multiplies its block by a row-broadcast mask block (cb_mask: cw row-0 masks, ones but the tail tile's valid
// columns; DestReuse, like gamma) before a plain reduce. (AccumulateViaAdd's masked fold of a lone tail tile — cw == 1
// — accumulates onto an unseeded DEST when crt > 1, so the mask is applied in the chain instead.)
constexpr bool masked_tail_path = x_sharded && (w_valid_last < TILE);
constexpr auto mask_in = input(
    cb_mask,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Row,
    DataFormatReconfig::Enabled,
    TileAddressing::Direct);
using TimesMask = DestReuseRowBcast<mask_in, EltwiseBinaryType::ELWMUL, BinaryFpuOp::Mul>;

// Row sums of the (already masked) cb_ln_sq block -> cb_dst (column 0), consuming it.
template <uint32_t cb_dst, typename Post>
ALWI void masked_block_row_sum(uint32_t crt, uint32_t cw, Post post) {
    reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_ln_sq,
        cb_scaler,
        cb_dst,
        ReduceInputPolicy::BulkWaitBulkPop,
        ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast,
        ReduceAlgorithm::ReduceTile>(
        ReduceInputBlockShape::of(crt, cw), ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, post);
}

// RMS local_stats_block over `crt` tile-rows at the front of cbx (waited by the caller, not popped) -> cb_partial.
template <uint32_t cbx>
ALWI void rms_local_stats(uint32_t crt, uint32_t cw, bool tail) {
    if constexpr (masked_tail_path) {
        if (tail) {
            // masked x^2 tiles of the block (padding lanes of the tail tile x 0), then the row sums
            cb_wait_front(cb_mask, cw);
            eltwise_chain(
                IterationShape::grid(crt, cw),
                x_elem<CopyTile<x_input<cbx>, Dst::D0>>(),
                Square<Dst::D0>{},
                TimesMask{},
                PackTile<output(cb_ln_sq)>{});
            masked_block_row_sum<cb_partial>(crt, cw, NoOp{});
        }
    }
    if (!masked_tail_path || !tail) {
        sum_squares_block<cbx>(crt, cw, x_row_pitch(cw));
        // Partial sums stay fp32 when summed (prompt precision contract): with fp32 DEST, cb_sumsq is a Float32
        // UnpackToDestFp32 CB and the Accurate (SFPU) reduce copies it into DEST exactly; the FPU path would truncate
        // every per-tile-row sum to tf32 before the collapse.
        reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cb_sumsq,
            cb_scaler,
            cb_partial,
            ReduceInputPolicy::BulkWaitBulkPop,
            ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            partial_sum_fp32_mode,
            ReduceAlgorithm::ReduceTile>(ReduceInputBlockShape::of(crt, 1));
    }
}

// Sum of the gathered partition columns (gt gather tiles per row, n rows) -> cb_partial / cb_inv, fp32 (SFPU, exact
// copies from the UnpackToDestFp32 cb_gathered): AccumulateViaAdd / the FPU reduce would read them as tf32.
template <uint32_t gt, uint32_t cb_out, typename Post>
ALWI void rms_combine(uint32_t n, Post post) {
    transpose_gathered(n * gt);
    reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_gathered,
        cb_scaler,
        cb_out,
        ReduceInputPolicy::BulkWaitBulkPop,
        ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        partial_sum_fp32_mode,
        ReduceAlgorithm::ReduceTile>(
        ReduceInputBlockShape::of(n, gt), ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, post);
}

// x * inv (bcast col) [* gamma] over grid(n, cw) at the front of cb_x -> cb_out_block (gamma waited by the caller).
template <uint32_t cb_inv_src>
ALWI void rms_normalize(uint32_t n, uint32_t cw) {
    constexpr auto x_in = x_input<cb_x>;
    constexpr auto inv_in =
        input(cb_inv_src, BroadcastDim::Col, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    using XTimesInv = BinaryFpu<BinaryFpuOp::Mul, x_in, inv_in>;
    if constexpr (has_gamma) {
        eltwise_chain(IterationShape::grid(n, cw), x_elem<XTimesInv>(), TimesGamma{}, PackTile<output(cb_out_block)>{});
    } else {
        eltwise_chain(IterationShape::grid(n, cw), x_elem<XTimesInv>(), PackTile<output(cb_out_block)>{});
    }
}

// xg_pre: x * gamma of the block -> cb_xg, in the stats shadow (before the gather tiles arrive)
ALWI void rms_x_times_gamma(uint32_t crt, uint32_t cw) {
    eltwise_chain(
        IterationShape::grid(crt, cw), CopyTile<x_input<cb_x>, Dst::D0>{}, TimesGamma{}, PackTile<output(cb_xg)>{});
}

// xg_pre normalize: (x * gamma) * inv (bcast col) over grid(n, cw) of cb_xg -> cb_out_block
ALWI void rms_normalize_xg(uint32_t n, uint32_t cw) {
    constexpr auto xg_in = input(
        cb_xg,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        DataFormatReconfig::Enabled,
        TileAddressing::Direct);
    constexpr auto inv_in = input(cb_inv, BroadcastDim::Col, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    eltwise_chain(
        IterationShape::grid(n, cw), BinaryFpu<BinaryFpuOp::Mul, xg_in, inv_in>{}, PackTile<output(cb_out_block)>{});
}

ALWI void rms_block(const WorkerId& w, FinalizeInvRms finalize, bool tail) {
    const uint32_t crt = w.crt, cw = w.cw;
    cb_wait_front(cb_x, crt * cw);
    // local_stats_block
    rms_local_stats<cb_x>(crt, cw, tail);
    if constexpr (xg_pre) {
        cb_wait_front(cb_gamma, cw);
        rms_x_times_gamma(crt, cw);
        cb_pop_front(cb_gamma, cw);
        cb_pop_front(cb_x, crt * cw);
    }
    // combine_stats_block (waits for the reader's gather tiles)
    rms_combine<gather_tiles, cb_inv>(crt, finalize);
    // normalize_block
    cb_wait_front(cb_inv, crt);
    if constexpr (xg_pre) {
        cb_wait_front(cb_xg, crt * cw);
        rms_normalize_xg(crt, cw);
        cb_pop_front(cb_xg, crt * cw);
    } else {
        if constexpr (has_gamma) {
            cb_wait_front(cb_gamma, cw);
        }
        rms_normalize<cb_inv>(crt, cw);
        if constexpr (has_gamma) {
            cb_pop_front(cb_gamma, cw);
        }
        cb_pop_front(cb_x, crt * cw);
    }
    cb_pop_front(cb_inv, crt);
}

// WIDTH_SHARDED row-owner pre-combine (RMS): per row chunk local sums -> the owners; the owner sums the K members'
// partials of its rows (one record per row -> the hubs), then the G chips' records (finalize -> inv -> the members);
// every member normalizes its block with the returned inv, one row chunk at a time.
ALWI void rms_block_pc(const WorkerId& w, FinalizeInvRms finalize, bool tail) {
    const uint32_t cw = w.cw;
    for (uint32_t r0 = 0; r0 < w.crt; r0 += row_chunk) {
        const uint32_t n = min_u32(row_chunk, w.crt - r0);
        cb_wait_front(cb_x_stats, n * x_row_pitch(cw));
        rms_local_stats<cb_x_stats>(n, cw, tail);
        cb_pop_front(cb_x_stats, n * x_row_pitch(cw));
    }
    const uint32_t orows = owner_rows(w.m);
    for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
        rms_combine<gt_pc, cb_partial>(min_u32(row_chunk, orows - r0), NoOp{});  // raw sum of the K members
    }
    for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
        rms_combine<gather_tiles, cb_partial>(min_u32(row_chunk, orows - r0), finalize);  // G chips -> inv
    }
    if constexpr (has_gamma) {
        cb_wait_front(cb_gamma, cw);
    }
    for (uint32_t r0 = 0; r0 < w.crt; r0 += row_chunk) {
        const uint32_t n = min_u32(row_chunk, w.crt - r0);
        cb_wait_front(cb_x, n * x_row_pitch(cw));
        cb_wait_front(cb_final_inv, n);
        rms_normalize<cb_final_inv>(n, cw);
        cb_pop_front(cb_final_inv, n);
        cb_pop_front(cb_x, n * x_row_pitch(cw));
    }
    if constexpr (has_gamma) {
        cb_pop_front(cb_gamma, cw);
    }
}

// The x block the LN paths read: fp32 DEST -> a Float32 block (UnpackToDestFp32: exact in DEST); 16-bit DEST -> cb_x
// itself (nothing is UnpackToDestFp32-tagged, every DEST value is 16-bit anyway).
constexpr bool ln_x_copy = !x_is_f32 && DST_ACCUM_MODE && !x_sharded;  // sharded: bf16 / bf8b x is exact in DEST
constexpr uint32_t cb_xs = ln_x_copy ? cb_x32 : cb_x;
// Exact (SFPU) fp32 sums need fp32 DEST; under 16-bit DEST the FPU path sums (the caller chose 16-bit accumulation).
constexpr ReduceFp32Mode ln_exact_mode = DST_ACCUM_MODE ? ReduceFp32Mode::Accurate : ReduceFp32Mode::Fast;

// Row sums of the resident x block with the W-tail tile masked (sharded input: the caller's shard keeps its padding).
template <uint32_t cbx, uint32_t cb_dst>
ALWI void masked_row_sum(uint32_t crt, uint32_t cw, MulScalarPost post) {
    eltwise_chain(
        IterationShape::grid(crt, cw),
        x_elem<CopyTile<x_input<cbx>, Dst::D0>>(),
        TimesMask{},
        PackTile<output(cb_ln_sq)>{});
    masked_block_row_sum<cb_dst>(crt, cw, post);
}

// LN combine over the gather tiles of a row: one gather tile -> AccumulateViaAdd's in-tile collapse (Phase 0 path);
// several -> the exact ReduceTile path the RMS combine uses (AccumulateViaAdd's cross-tile add_tiles would read the
// UnpackToDestFp32-tagged cb_ln_tmp through srcA).
// pre_combine always takes the exact ReduceTile path (row chunks of several tile-rows).
template <uint32_t gt>
constexpr bool ln_comb_exact = gt > 1 || pre_combine;
template <uint32_t gt>
constexpr ReduceAlgorithm ln_comb_alg =
    ln_comb_exact<gt> ? ReduceAlgorithm::ReduceTile : ReduceAlgorithm::AccumulateViaAdd;
template <uint32_t gt>
constexpr ReduceFp32Mode ln_comb_mode = ln_comb_exact<gt> ? ln_exact_mode : ReduceFp32Mode::Fast;

// ---- LN local_stats_block over `crt` tile-rows at the front of cbx (waited by the caller, not popped) ----
// -> cb_partial [m][T][K] (stat-major); leaves K broadcast in cb_ln_shift (crt tiles, waited, not popped).
template <uint32_t cbx>
ALWI void ln_local_stats(uint32_t crt, uint32_t cw, uint32_t inv_n_bits, bool tail) {
    // Perf (local_stats_records): one tile-column, 16-bit DEST, no W tail -> m, K and T in ONE DEST window
    if constexpr (ln_fused_local && ln_k_is_m) {
        if (!tail && crt == 1) {  // crt > 1: the per-row packs would interleave [m][T] (cb_partial is stat-major)
            eltwise_chain(
                IterationShape::grid(crt, 1),
                x_elem<CopyTile<x_input<cbx>, Dst::D0>>(),
                LnLocalStats16{{}, inv_n_bits},
                PackTile<output(cb_partial), Dst::D1>{},
                PackTile<output(cb_partial), Dst::D2>{},
                PackTile<output(cb_ln_shift), Dst::D1>{});
            cb_wait_front(cb_ln_shift, crt);
            return;
        }
    }
    // m (stat 0), then a second copy of m for the shift broadcast
    if constexpr (masked_tail_path) {
        if (tail) {
            // sharded input, tail member: S1 over the valid columns only (the shard is not zeroed)
            cb_wait_front(cb_mask, cw);
            masked_row_sum<cbx, cb_partial>(crt, cw, MulScalarPost{inv_n_bits});
            masked_row_sum<cbx, cb_ln_m>(crt, cw, MulScalarPost{inv_n_bits});
        }
    }
    // one tile-column (cw == 1, fp32 DEST): ONE exact row sum packed twice (cb_partial for the writer, cb_ln_m for the
    // shift broadcast) instead of two Accurate reduces over the block
    if constexpr (ln_fused_local) {
        if (!masked_tail_path || !tail) {
            eltwise_chain(
                IterationShape::grid(crt, 1),
                x_elem<CopyTile<x_input<cbx>, Dst::D0>>(),
                SfpuRowSum<Dst::D0>{},
                MulScalarElem<Dst::D0>{{}, inv_n_bits},
                PackTile<output(cb_partial), Dst::D0>{},
                PackTile<output(cb_ln_m), Dst::D0>{});
        }
    } else if (!masked_tail_path || !tail) {
        reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cbx,
            cb_scaler,
            cb_partial,
            ReduceInputPolicy::NoWaitNoPop,
            ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ln_exact_mode,
            ReduceAlgorithm::ReduceTile>(
            ReduceInputBlockShape::of(crt, cw), x_layout(cw), NoAccumulation{}, MulScalarPost{inv_n_bits});
        reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cbx,
            cb_scaler,
            cb_ln_m,
            ReduceInputPolicy::NoWaitNoPop,
            ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ln_exact_mode,
            ReduceAlgorithm::ReduceTile>(
            ReduceInputBlockShape::of(crt, cw), x_layout(cw), NoAccumulation{}, MulScalarPost{inv_n_bits});
    }
    // K = tf32(m) in every column
    unary_bcast<BroadcastDim::Col, input(cb_ln_m), output(cb_ln_shift)>(IterationShape::tiles(crt));
    cb_wait_front(cb_ln_shift, crt);
    // T = sum (x - K)^2 (padding columns masked in the reduce; sharded tail: by the mask block in the chain)
    constexpr auto xs_blk = x_input<cbx>;
    constexpr auto shift_col = input(cb_ln_shift, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    if constexpr (masked_tail_path) {
        if (tail) {
            eltwise_chain(
                IterationShape::grid(crt, cw),
                x_elem<CopyTile<xs_blk, Dst::D0>>(),
                CopyTile<shift_col, Dst::D1>{},
                SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
                Square<Dst::D0>{},
                TimesMask{},
                PackTile<output(cb_ln_sq)>{});
            masked_block_row_sum<cb_partial>(crt, cw, NoOp{});
        }
    }
    if (ln_fused_local && !tail) {
        // one tile-column, no W tail: the row sum of (x - K)^2 in the same chain (no cb_ln_sq round trip)
        eltwise_chain(
            IterationShape::grid(crt, 1),
            x_elem<CopyTile<xs_blk, Dst::D0>>(),
            CopyTile<shift_col, Dst::D1>{},
            SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
            Square<Dst::D0>{},
            SfpuRowSum<Dst::D0>{},
            PackTile<output(cb_partial), Dst::D0>{});
    } else if (!masked_tail_path || !tail) {
        eltwise_chain(
            IterationShape::grid(crt, cw),
            x_elem<CopyTile<xs_blk, Dst::D0>>(),
            CopyTile<shift_col, Dst::D1>{},
            SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
            Square<Dst::D0>{},
            PackTile<output(cb_ln_sq)>{});
        reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cb_ln_sq,
            cb_mask,
            cb_partial,
            ReduceInputPolicy::BulkWaitBulkPop,
            ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast,
            ReduceAlgorithm::AccumulateViaAdd>(
            ReduceInputBlockShape::of(crt, cw),
            ReduceInputMemoryLayout::contiguous(),
            NoAccumulation{},
            NoOp{},
            tail ? ReducePartialScaler::only_partial() : ReducePartialScaler::none());
    }
    // K (stat 2): tf32-exact, so the copy is exact. 16-bit DEST: K == m, the writer publishes it from m's record.
    if constexpr (!ln_k_is_m) {
        eltwise_chain(
            IterationShape::tiles(crt),
            CopyTile<input(cb_ln_shift, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block)>{},
            PackTile<output(cb_partial)>{});
    }
}

// Gathered tiles of one row chunk ([m, T, K] x gt per row, partition j -> column j % 32 of gather tile j / 32, all
// UnpackToDestFp32 under fp32 DEST: exact copies; padding columns carry n_j = 0 and contribute 0).
template <uint32_t gt>
constexpr auto g_m = input(
    cb_gathered,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Block,
    DataFormatReconfig::Enabled,
    TileAddressing::Strided);
template <uint32_t cb_n>
constexpr auto g_n = input(cb_n, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row);  // n_j of gather tile c
constexpr auto shift_in = input(cb_ln_shift, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
constexpr auto mean_b_in = input(cb_mean_b, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);

// mean = sum_j n_j m_j * inv -> cb_mean_col (column 0, n tiles, pushed)
template <uint32_t gt, uint32_t cb_n>
ALWI void ln_combine_mean(uint32_t n, uint32_t inv_bits) {
    eltwise_chain(
        IterationShape::grid(n, gt),
        CopyTile<g_m<gt>, Dst::D0>{StridedTileRange{0 * gt, nstats_t * gt}},
        CopyTile<g_n<cb_n>, Dst::D1>{},
        MulBinary<Dst::D0, Dst::D1, Dst::D0>{},
        PackTile<output(cb_ln_tmp)>{});
    reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_ln_tmp,
        cb_scaler,
        cb_mean_col,
        ReduceInputPolicy::BulkWaitBulkPop,
        ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ln_comb_mode<gt>,
        ln_comb_alg<gt>>(
        ReduceInputBlockShape::of(n, gt),
        ReduceInputMemoryLayout::contiguous(),
        NoAccumulation{},
        MulScalarPost{inv_bits});
}

// d = mean - K (exact in fp32 SFPU), then broadcast -> cb_mean_b (n tiles, waited): x - mean = (x - K) - d with both
// K (tf32-exact) and the small d (its tf32 truncation is ~1e-3 of d, i.e. of the partition-mean scatter, not of the
// mean) safe to broadcast on the FPU — no exact fp32 broadcast of the mean is needed (op_design.md Key Risks).
template <uint32_t cb_mean_src>
ALWI void ln_mean_minus_shift(uint32_t n) {
    eltwise_chain(
        IterationShape::grid(n, 1),
        CopyTile<input(cb_mean_src, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col), Dst::D0>{},
        CopyTile<shift_in, Dst::D1>{},
        SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
        PackTile<output(cb_ln_m)>{});
    unary_bcast<BroadcastDim::Col, input(cb_ln_m), output(cb_mean_b)>(IterationShape::tiles(n));
    cb_wait_front(cb_mean_b, n);
}

// pre_combine: the centering shift from the row mean itself — K = tf32(mean) broadcast (exact, cb_ln_shift) and
// d = mean - K (cb_mean_b); the mean (column 0, tagged: exact) is read through an untagged Float32 copy for the FPU
// broadcast. cb_mean_src stays (not popped).
template <uint32_t cb_mean_src>
ALWI void ln_shift_from_mean(uint32_t n) {
    eltwise_chain(
        IterationShape::tiles(n),
        CopyTile<input(cb_mean_src, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block)>{},
        PackTile<output(cb_ln_m)>{});
    unary_bcast<BroadcastDim::Col, input(cb_ln_m), output(cb_ln_shift)>(IterationShape::tiles(n));
    cb_wait_front(cb_ln_shift, n);
    ln_mean_minus_shift<cb_mean_src>(n);
}

// M2 = sum_j [T_j - n_j (m_j - K_j)^2 + n_j (m_j - mean)^2] -> reduce (post) -> cb_out; pops the gathered tiles.
template <uint32_t gt, uint32_t cb_n, uint32_t cb_out, typename Post>
ALWI void ln_combine_m2(uint32_t n, Post post) {
    if constexpr (drop_k) {
        // K_j == m_j bit for bit (ln_k_is_m): n (m - K)^2 == 0 exactly and T - 0 == T, so the first term is T itself
        // (measured: the M2 chain alone ~1 us shorter on the target; the table carries no K)
        eltwise_chain(
            IterationShape::grid(n, gt),
            CopyTile<g_m<gt>, Dst::D1>{StridedTileRange{1 * gt, nstats_t * gt}},  // T
            CopyTile<g_m<gt>, Dst::D0>{StridedTileRange{0 * gt, nstats_t * gt}},
            CopyTile<shift_in, Dst::D2>{},
            SubBinary<Dst::D0, Dst::D2, Dst::D0>{},  // m - K
            CopyTile<mean_b_in, Dst::D2>{},
            SubBinary<Dst::D0, Dst::D2, Dst::D0>{},  // m - mean = (m - K) - d
            Square<Dst::D0>{},
            CopyTile<g_n<cb_n>, Dst::D2>{},
            MulBinary<Dst::D0, Dst::D2, Dst::D0>{},  // n (m - mean)^2
            AddBinary<Dst::D1, Dst::D0, Dst::D1>{},
            PackTile<output(cb_ln_tmp), Dst::D1>{});
    } else {
        eltwise_chain(
            IterationShape::grid(n, gt),
            CopyTile<g_m<gt>, Dst::D0>{StridedTileRange{0 * gt, nstats_t * gt}},
            CopyTile<g_m<gt>, Dst::D1>{StridedTileRange{2 * gt, nstats_t * gt}},  // K
            SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
            Square<Dst::D0>{},
            CopyTile<g_n<cb_n>, Dst::D1>{},
            MulBinary<Dst::D0, Dst::D1, Dst::D0>{},                               // n (m - K)^2
            CopyTile<g_m<gt>, Dst::D1>{StridedTileRange{1 * gt, nstats_t * gt}},  // T
            SubBinary<Dst::D1, Dst::D0, Dst::D1>{},                               // T - n (m - K)^2 = sum (x - m)^2
            CopyTile<g_m<gt>, Dst::D0>{StridedTileRange{0 * gt, nstats_t * gt}},
            CopyTile<shift_in, Dst::D2>{},
            SubBinary<Dst::D0, Dst::D2, Dst::D0>{},  // m - K
            CopyTile<mean_b_in, Dst::D2>{},
            SubBinary<Dst::D0, Dst::D2, Dst::D0>{},  // m - mean = (m - K) - d
            Square<Dst::D0>{},
            CopyTile<g_n<cb_n>, Dst::D2>{},
            MulBinary<Dst::D0, Dst::D2, Dst::D0>{},  // n (m - mean)^2
            AddBinary<Dst::D1, Dst::D0, Dst::D1>{},
            PackTile<output(cb_ln_tmp), Dst::D1>{});
    }
    cb_pop_front(cb_gathered, n * nstats_t * gt);
    reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_ln_tmp,
        cb_scaler,
        cb_out,
        ReduceInputPolicy::BulkWaitBulkPop,
        ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ln_comb_mode<gt>,
        ln_comb_alg<gt>>(
        ReduceInputBlockShape::of(n, gt), ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, post);
}

// normalize_block: (x - K) - d, * rstd [* gamma] [+ beta] over grid(n, cw) at the front of cbx -> cb_out_block
// (gamma / beta waited by the caller). bcast_in_chain: d / rstd are column-0 tiles (cb_ln_m / cb_inv, the fused
// combine) broadcast inside the chain (UnaryBcast: the same FPU column broadcast unary_bcast would materialize in
// cb_mean_b / cb_rstd_b, without the extra pack + unpack per tile); otherwise the materialized broadcasts are read.
// bcast_rstd_in_chain (the non-fused combine): rstd alone is read as the column-0 cb_inv tile and broadcast in the
// chain (d still comes materialized from cb_mean_b, which the M2 chain needs anyway) — no cb_rstd_b pass between the
// combine and the normalize.
template <uint32_t cbx, bool bcast_in_chain = false, bool bcast_rstd_in_chain = bcast_in_chain>
ALWI void ln_normalize(uint32_t n, uint32_t cw) {
    constexpr auto xs_in = x_input<cbx>;
    constexpr auto rstd_in = input(cb_rstd_b, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    constexpr auto d_col_in = input(cb_ln_m, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    constexpr auto rstd_col_in = input(cb_inv, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col);
    using LoadX = CopyTile<xs_in, Dst::D0>;
    using LoadShift = CopyTile<shift_in, Dst::D1>;
    using LoadMean = std::conditional_t<
        bcast_in_chain,
        UnaryBcast<BroadcastDim::Col, d_col_in, Dst::D2>,
        CopyTile<mean_b_in, Dst::D2>>;  // d = mean - K
    using LoadRstd = std::conditional_t<
        bcast_rstd_in_chain,
        UnaryBcast<BroadcastDim::Col, rstd_col_in, Dst::D3>,
        CopyTile<rstd_in, Dst::D3>>;
    if constexpr (has_gamma && has_beta) {
        eltwise_chain(
            IterationShape::grid(n, cw),
            x_elem<LoadX>(),
            LoadShift{},
            LoadMean{},
            LoadRstd{},
            LnCenterScale{},
            TimesGamma{},
            PlusBeta{},
            PackTile<output(cb_out_block)>{});
    } else if constexpr (has_gamma) {
        eltwise_chain(
            IterationShape::grid(n, cw),
            x_elem<LoadX>(),
            LoadShift{},
            LoadMean{},
            LoadRstd{},
            LnCenterScale{},
            TimesGamma{},
            PackTile<output(cb_out_block)>{});
    } else {
        eltwise_chain(
            IterationShape::grid(n, cw),
            x_elem<LoadX>(),
            LoadShift{},
            LoadMean{},
            LoadRstd{},
            LnCenterScale{},
            PackTile<output(cb_out_block)>{});
    }
}

ALWI void wait_affine(uint32_t cw) {
    if constexpr (has_gamma) {
        cb_wait_front(cb_gamma, cw);
    }
    if constexpr (has_beta) {
        cb_wait_front(cb_beta, cw);
    }
}

ALWI void pop_affine(uint32_t cw) {
    if constexpr (has_gamma) {
        cb_pop_front(cb_gamma, cw);
    }
    if constexpr (has_beta) {
        cb_pop_front(cb_beta, cw);
    }
}

// Fused LN combine (gt == 1, both DEST widths; 16-bit DEST: the ln_k_is_m chain, Perf 1 reiterate): per tile-row of the
// gather tiles -> d (col 0) in cb_ln_m and rstd (col 0) in cb_inv (n tiles each, waited; the normalize broadcasts them
// in its chain). Pops the gathered tiles. Replaces ln_combine_mean + ln_mean_minus_shift + ln_combine_m2 (three chains,
// two reduces).
constexpr bool ln_fused_comb = gather_tiles == 1;  // ln_combine_dest16 (a): both DEST widths
// The row-form gather tiles (partition j = row j, as the reader placed them) are read straight from cb_gather_rows
// and transposed in DEST (TransposeDestElem): no transpose_gathered pass, no cb_gathered round trip.
constexpr auto g_rows = input(
    cb_gather_rows,
    WaitPolicy::None,
    PopPolicy::None,
    InputTileMapping::Block,
    DataFormatReconfig::Enabled,
    TileAddressing::Strided);
template <bool Enabled = ln_fused_comb>
ALWI void ln_combine_fused(uint32_t n, uint32_t inv_w_bits, uint32_t eps_bits) {
    cb_wait_front(cb_gather_rows, n * nstats_t);
    if constexpr (ln_k_is_m) {
        // ln_combine_dest16 (b9): K == m -> 12 elements (fp32 chain: 15)
        {
            AGRN_ZONE("c_comb16_in");
        }
        eltwise_chain(
            IterationShape::grid(n, 1),
            CopyTile<g_rows, Dst::D0>{StridedTileRange{0, nstats_t}},  // m (row form)
            TransposeDestElem<Dst::D0>{},
            CopyTile<shift_in, Dst::D1>{},                             // c = K_own
            CopyTile<g_rows, Dst::D2>{StridedTileRange{1, nstats_t}},  // T
            TransposeDestElem<Dst::D2>{},
            CopyTile<g_n<cb_stat_consts>, Dst::D3>{},  // n
            LnCombTerms16{},
            SfpuRowSum<Dst::D0>{},
            SfpuRowSum<Dst::D2>{},
            LnCombFinalize16{{}, inv_w_bits, eps_bits},
            PackTile<output(cb_ln_m), Dst::D0>{},
            PackTile<output(cb_inv), Dst::D2>{});
    } else {
        eltwise_chain(
            IterationShape::grid(n, 1),
            CopyTile<g_rows, Dst::D0>{StridedTileRange{0, nstats_t}},  // m (row form)
            TransposeDestElem<Dst::D0>{},
            CopyTile<g_rows, Dst::D1>{StridedTileRange{2, nstats_t}},  // K
            TransposeDestElem<Dst::D1>{},
            CopyTile<shift_in, Dst::D2>{},  // c = K_own
            LnCombCenter{},
            CopyTile<g_rows, Dst::D2>{StridedTileRange{1, nstats_t}},  // T
            TransposeDestElem<Dst::D2>{},
            CopyTile<g_n<cb_stat_consts>, Dst::D3>{},  // n
            LnCombTerms{},
            SfpuRowSum<Dst::D0>{},
            SfpuRowSum<Dst::D1>{},
            LnCombFinalize{{}, inv_w_bits, eps_bits},
            PackTile<output(cb_ln_m), Dst::D0>{},
            PackTile<output(cb_inv), Dst::D1>{});
    }
    cb_pop_front(cb_gather_rows, n * nstats_t);
    cb_wait_front(cb_ln_m, n);
    cb_wait_front(cb_inv, n);
}

// comb_norm_chain: per tile-row ONE acquire window. Before the gather lands (the stats-round shadow): x, c = K_own,
// n, gamma / beta (row-broadcast unpack) into DEST. After: m and T transposed by the unpacker (16-bit DEST: copy_tile
// goes through srcA as well, so the unpacker transpose loses nothing vs copy + transpose_dest), one SFPU pass
// (cnc_body), one pack. Requires cw == 1 (one x tile per row), gt == 1, 16-bit DEST (ln_k_is_m).
constexpr bool cnc_path = ln_fused_comb && ln_k_is_m && ln_fused_local;
template <bool kRemote = false>
ALWI void ln_cnc(uint32_t crt, uint32_t inv_w_bits, uint32_t eps_bits) {
    constexpr uint32_t dX = 4, dC = 1, dN = 3, dG = 5, dB = 6, dM = 0, dT = 2;
    for (uint32_t r = 0; r < crt; ++r) {
        tile_regs_acquire();
        if constexpr (!kRemote) {
            reconfig_data_format_srca(cb_xs);
            copy_init(cb_xs);
            copy_tile(cb_xs, r, dX);
        }
        reconfig_data_format_srca(cb_ln_shift);
        copy_init(cb_ln_shift);
        copy_tile(cb_ln_shift, r, dC);
        copy_tile(cb_stat_consts, 0, dN);
        if constexpr (has_gamma) {
            reconfig_data_format(cb_gamma, cb_gamma);
            unary_bcast_init<BroadcastType::ROW>(cb_gamma);
            unary_bcast<BroadcastType::ROW>(cb_gamma, 0, dG);
        }
        if constexpr (has_beta) {
            reconfig_data_format(cb_beta, cb_beta);
            unary_bcast_init<BroadcastType::ROW>(cb_beta);
            unary_bcast<BroadcastType::ROW>(cb_beta, 0, dB);
        }
        rsqrt_tile_init();  // SFPU constants: math-only, survives the datacopy inits below
        if (r == 0) {
            AGRN_ZONE("c_cnc_pre");
        }
        cb_wait_front(cb_gather_rows, 1);  // m (the reader pushes one stat tile at a time)
        if (r == 0) {
            AGRN_ZONE("c_comb16_in");
        }
        reconfig_data_format_srca(cb_gather_rows);
        transpose_init(cb_gather_rows);
        transpose_tile(cb_gather_rows, 0, dM);
        cb_wait_front(cb_gather_rows, nstats_t);
        transpose_tile(cb_gather_rows, 1, dT);
        if constexpr (kRemote) {
            // gather_first remote slice: x lands last (raw tiles from the peers): the combine runs first (pass A,
            // r / ndr kept in DEST), only the normalize (pass B) waits for x
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                cnc_body<has_gamma, has_beta, true, true>, 0, VectorMode::C, inv_w_bits, eps_bits)));
            if (r == 0) {
                AGRN_ZONE("c_comb_rem");
            }
            cb_wait_front(cb_xs, r + 1);
            if (r == 0) {
                AGRN_ZONE("c_x_in");
            }
            reconfig_data_format_srca(cb_xs);
            copy_init(cb_xs);
            copy_tile(cb_xs, r, dX);
        }
        if (r == 0) {
            AGRN_ZONE("c_cnc_tr");
        }
        if constexpr (kRemote) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                cnc_norm_body<has_gamma, has_beta>, 0, VectorMode::C, inv_w_bits, eps_bits)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                cnc_body<has_gamma, has_beta>, 0, VectorMode::C, inv_w_bits, eps_bits)));
        }
        if (r == 0) {
            AGRN_ZONE("c_cnc_sfpu");
        }
        tile_regs_commit();
        cb_pop_front(cb_gather_rows, nstats_t);
        cb_reserve_back(cb_out_block, 1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out_block);
        pack_tile(dX, cb_out_block);
        tile_regs_release();
        cb_push_back(cb_out_block, 1);
    }
}

ALWI void ln_block(const WorkerId& w, FinalizeInvRms finalize, uint32_t inv_n_bits, uint32_t inv_w_bits, bool tail) {
    const uint32_t crt = w.crt, cw = w.cw;
#if defined(AGRN_GF)
    if constexpr (cnc_path) {
        if (w.s > 0) {
            // gather_first remote slice: no local stats (the shift is extracted from the gathered m records), x
            // waited inside the window after every other operand
            cb_wait_front(cb_stat_consts, 1);
            cb_wait_front(cb_ln_shift, crt);
            wait_affine(cw);
            ln_cnc<true>(crt, inv_w_bits, finalize.eps_bits);
            pop_affine(cw);
            {
                AGRN_ZONE("c_norm_done");
            }
            cb_pop_front(cb_ln_shift, crt);
            cb_pop_front(cb_xs, crt * cw);
            return;
        }
    }
#endif
    cb_wait_front(cb_x, crt * cw);
    if constexpr (ln_x_copy) {
        eltwise_chain(
            IterationShape::grid(crt, cw),
            CopyTile<input(cb_x, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block)>{},
            PackTile<output(cb_x32)>{});
        cb_pop_front(cb_x, crt * cw);
        cb_wait_front(cb_x32, crt * cw);
    }
    {
        AGRN_ZONE("c_local_start");
    }
    // ---- local_stats_block ----
    ln_local_stats<cb_xs>(crt, cw, inv_n_bits, tail);
    // cb_ln_shift (K in every column, exact) stays: it is the centering shift of the normalize

    {
        AGRN_ZONE("c_combine_start");
    }
    // ---- combine_stats_block ----
    {
        AGRN_ZONE("c_gather_in");
    }
    cb_wait_front(cb_stat_consts, 1);
    if constexpr (cnc_path) {
        wait_affine(cw);
        ln_cnc(crt, inv_w_bits, finalize.eps_bits);
        pop_affine(cw);
        {
            AGRN_ZONE("c_norm_done");
        }
        cb_pop_front(cb_ln_shift, crt);
        cb_pop_front(cb_xs, crt * cw);
        return;
    }
    if constexpr (ln_fused_comb) {
        ln_combine_fused(crt, inv_w_bits, finalize.eps_bits);
    } else {
        transpose_gathered(crt * nstats_t * gather_tiles);
        {
            AGRN_ZONE("c_transposed");
        }
        cb_wait_front(cb_gathered, crt * nstats_t * gather_tiles);
        ln_combine_mean<gather_tiles, cb_stat_consts>(crt, inv_w_bits);
        {
            AGRN_ZONE("c_mean_done");
        }
        cb_wait_front(cb_mean_col, crt);
        ln_mean_minus_shift<cb_mean_col>(crt);
        cb_pop_front(cb_mean_col, crt);
        {
            AGRN_ZONE("c_meanb_in");
        }
        ln_combine_m2<gather_tiles, cb_stat_consts, cb_inv>(crt, finalize);
        {
            AGRN_ZONE("c_m2_done");
        }
        cb_wait_front(cb_inv, crt);  // rstd (column 0): broadcast inside the normalize chain
    }

    {
        AGRN_ZONE("c_rstd_done");
    }
    // ---- normalize_block ----
    wait_affine(cw);
    ln_normalize<cb_xs, ln_fused_comb, true>(crt, cw);
    pop_affine(cw);
    {
        AGRN_ZONE("c_norm_done");
    }
    cb_pop_front(cb_inv, crt);
    if constexpr (ln_fused_comb) {
        cb_pop_front(cb_ln_m, crt);
    } else {
        cb_pop_front(cb_mean_b, crt);
    }
    cb_pop_front(cb_ln_shift, crt);
    cb_pop_front(cb_xs, crt * cw);
}

// Copy n column-0 tiles of cb_mean_col (exact, tagged) into cb_partial (one stat of a record set).
ALWI void mean_to_partial(uint32_t n) {
    eltwise_chain(
        IterationShape::tiles(n),
        CopyTile<input(cb_mean_col, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block)>{},
        PackTile<output(cb_partial)>{});
}

// WIDTH_SHARDED row-owner pre-combine (LN). Per row chunk: local (m, T, K) -> the owners. The owner combines the K
// members' records of its rows into ONE exact record per row, (mean, M2, mean) (K = mean: the (m - K)^2 term of the
// cross-chip combine vanishes), then the G chips' records -> (mean, rstd) -> the members. The centering shift of
// both combines and of the normalize is K = tf32(mean) of the row itself (the member's own local K is never needed
// after its records are out). Every member normalizes its block with the returned (mean, rstd), one chunk at a time.
ALWI void ln_block_pc(const WorkerId& w, FinalizeInvRms finalize, uint32_t inv_n_bits, uint32_t inv_w_bits, bool tail) {
    const uint32_t cw = w.cw;
    for (uint32_t r0 = 0; r0 < w.crt; r0 += row_chunk) {
        const uint32_t n = min_u32(row_chunk, w.crt - r0);
        cb_wait_front(cb_x_stats, n * x_row_pitch(cw));
        ln_local_stats<cb_x_stats>(n, cw, inv_n_bits, tail);
        cb_pop_front(cb_ln_shift, n);
        cb_pop_front(cb_x_stats, n * x_row_pitch(cw));
    }
    const uint32_t orows = owner_rows(w.m);
    if (orows > 0) {
        const uint32_t inv_wl_bits = get_common_arg_val<uint32_t>(CRT_INV_WL);
        cb_wait_front(cb_stat_consts, gt_pc);
        for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
            const uint32_t n = min_u32(row_chunk, orows - r0);
            transpose_gathered(n * nstats * gt_pc);
            cb_wait_front(cb_gathered, n * nstats * gt_pc);
            ln_combine_mean<gt_pc, cb_stat_consts>(n, inv_wl_bits);
            cb_wait_front(cb_mean_col, n);
            ln_shift_from_mean<cb_mean_col>(n);
            mean_to_partial(n);                                           // stat 0: mean
            ln_combine_m2<gt_pc, cb_stat_consts, cb_partial>(n, NoOp{});  // stat 1: M2 (raw)
            mean_to_partial(n);                                           // stat 2: K = mean
            cb_pop_front(cb_mean_col, n);
            cb_pop_front(cb_mean_b, n);
            cb_pop_front(cb_ln_shift, n);
        }
        cb_wait_front(cb_stat_consts_x, gather_tiles);
        for (uint32_t r0 = 0; r0 < orows; r0 += row_chunk) {
            const uint32_t n = min_u32(row_chunk, orows - r0);
            transpose_gathered(n * nstats * gather_tiles);
            cb_wait_front(cb_gathered, n * nstats * gather_tiles);
            ln_combine_mean<gather_tiles, cb_stat_consts_x>(n, inv_w_bits);
            cb_wait_front(cb_mean_col, n);
            ln_shift_from_mean<cb_mean_col>(n);
            mean_to_partial(n);                                                      // final 0: mean
            ln_combine_m2<gather_tiles, cb_stat_consts_x, cb_partial>(n, finalize);  // final 1: rstd
            // pad the set to nstats stats: every cb_partial block is row_chunk * nstats tiles (contiguous in its ring)
            mean_to_partial(n);
            cb_pop_front(cb_mean_col, n);
            cb_pop_front(cb_mean_b, n);
            cb_pop_front(cb_ln_shift, n);
        }
    }
    wait_affine(cw);
    for (uint32_t r0 = 0; r0 < w.crt; r0 += row_chunk) {
        const uint32_t n = min_u32(row_chunk, w.crt - r0);
        cb_wait_front(cb_final_mean, n);
        ln_shift_from_mean<cb_final_mean>(n);
        cb_pop_front(cb_final_mean, n);
        unary_bcast<BroadcastDim::Col, input(cb_final_inv), output(cb_rstd_b)>(IterationShape::tiles(n));
        cb_wait_front(cb_rstd_b, n);
        cb_wait_front(cb_x, n * x_row_pitch(cw));
        ln_normalize<cb_x>(n, cw);
        cb_pop_front(cb_rstd_b, n);
        cb_pop_front(cb_mean_b, n);
        cb_pop_front(cb_ln_shift, n);
        cb_pop_front(cb_x, n * x_row_pitch(cw));
    }
    pop_affine(cw);
}

void kernel_main() {
    const WorkerId w = my_worker_id();
    if (!w.active) {
        return;
    }
    const FinalizeInvRms finalize{
        get_common_arg_val<uint32_t>(CRT_INV_W_BITS), get_common_arg_val<uint32_t>(CRT_EPS_BITS)};
    if constexpr (is_ln) {
        compute_kernel_hw_startup(cb_xs, cb_scaler, cb_partial);
        const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(CRT_INV_N + w.m);
        const uint32_t inv_w_bits = get_common_arg_val<uint32_t>(CRT_INV_W_BITS);
        if constexpr (pre_combine) {
            ln_block_pc(w, finalize, inv_n_bits, inv_w_bits, member_owns_tail(w));
        } else {
            ln_block(w, finalize, inv_n_bits, inv_w_bits, member_owns_tail(w));
        }
    } else {
        compute_kernel_hw_startup(cb_x, cb_x, cb_sumsq);
        if constexpr (pre_combine) {
            rms_block_pc(w, finalize, member_owns_tail(w));
        } else {
            rms_block(w, finalize, member_owns_tail(w));
        }
    }
}
