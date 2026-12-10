// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul compute: block operations `accumulate_k_block` and `pack_unit`.
//
// Stationary strip (the multicast regime with a stationary strip; `in0_stationary` / `in1_stationary`, unstaged path
// only): the strip ring holds the block's whole strip as num_k_blocks chunks back to
// back (a: chunk k at k * strip_rows * kb, its rows kb apart; b: chunk k at k * kb * strip_cols, its K rows
// strip_cols apart). The first round waits for chunk k cumulatively, later rounds index it, and it is popped once at
// the end.
//
// RAW LLK, NOT THE HELPER — the reason:
//   * compute_kernel_lib::matmul_block (matmul_block_helpers.hpp) does not compile for Quasar:
//     buffer_compat.hpp:20 (`buf_id(const ::DataflowBuffer&)`, ill-formed for the class template) and
//     sfpu_activation_helpers.hpp:86-180 (pack-thread SFPU calls absent here), which are not this op's to edit.
//   * the raw `matmul_block` LLK asserts idst == 0 on Quasar (matmul.h) and walks a block's tiles as contiguous
//     entries, which reads other NEOs' tiles on a STRIDED slice with C > 1.
//   * an eltwise_chain PackTile opens its own DEST window and cannot pack a DEST the matmul filled.
// What would close the gap: a Quasar-compiling matmul helper with a stride-aware block unpack.
//
// The matmul unpack (llk_unpack_AB_matmul_api.h) adds a tile index to the ring cursor WITHOUT the ring's stride,
// unlike llk_unpack_AB / the packer. On a STRIDED ring with C > 1 this NEO's consecutive entries are `stride`
// physical slots apart, so every in-ring index is scaled by get_consumer_stride_tiles() here (MATH's value of 1
// is unused: only UNPACK reads the index). A block never straddles the ring end: each NEO's slice holds exactly
// IN_BUFFER_DEPTH whole chunks and every wait/pop moves one whole chunk.
//
// One NEO of C, the single-threaded loop over its rounds: per unit, DEST is acquired once, K streams through in
// k_block_tiles chunks accumulating sub_block_m x sub_block_n tiles in DEST, and the unit is packed once.
//   Per-NEO regime: in0 / in1 are STRIDED, this NEO sees its own slice: a chunk is its unit's sm x kb / kb x sn
//       tiles.
//   Shared regime (and the multicast regime, whose rounds are the same): in0 / in1 are ALL rings (stride 1), every
//       NEO sees the round's union chunk, (round_m * sm) x kb of a and kb x (round_n * sn) of b, and NEO t multiplies
//       its rows (t % round_m) * sm ... and columns (t / round_m) * sn ... of it. The per-NEO regime is the 1 x 1
//       round: the same indices with t's offsets 0.
//
// Resident shards (in0_resident / in1_resident): a resident operand's ring is its shard on this cluster, waited for
// once and indexed at each unit's rows / columns of it (one NEO a cluster).
//
// apply_activation: the finished sum of every unit tile is passed once through the activation in DEST,
// after the last K-chunk and before pack_unit, so the result is rounded into its dtype once. Raw SFPU LLK, not the
// library: compute_kernel_lib's activation bundle (sfpu_activation_helpers.hpp) does not compile for Quasar, and an
// eltwise_chain opens its own DEST window and cannot act on the DEST the matmul
// filled. The SFPU uses ADDR_MOD_7 and the matmul ADDR_MOD_0..5; the SFPU start stalls on the FPU and the DEST
// section release waits for the SFPU. The matmul state is re-initialised before the next unit regardless.
//
// stage_operands (STAGED; stage_in0 / stage_in1, matmul_program_artifacts.stage_modes) — first, stage_transposed_a
// (transpose_a on a matrix product; stage_in0 == STAGE_TRANSPOSE): the reader delivers a's stored
// tiles (k, m), and the product needs their transposes in in0, which is SrcB: the matmul unpacker transposes SrcA
// only (llk_unpack_matmul.h:121), and no reformulation avoids it (both operands carry K along their tile rows). So
// per K-chunk this NEO first transposes its sm x kb tiles (`transpose_tile`: unpack to SrcA transposed, copy to
// DEST, in sections of up to dest_limit tiles) and packs them into its own ring `a_staged`, then multiplies
// from that ring. The transposes need DEST, so a unit's sum cannot stay in DEST across K-chunks: between chunks it
// is packed into the NEO's own ring `partial_sums` (DEST's width: lossless) and reloaded with `copy_tile` before the
// next chunk's products (SPILL_PARTIAL_SUMS; with one chunk there is nothing to spill). Raw LLK, not a helper: the
// eltwise chain's CopyTile / PackTile open their own DEST window and cannot leave the reloaded sum for the matmul,
// and no kernel-library helper transposes. Each ring switch re-aims the packer with pack_init
// (pack_reconfig_data_format alone keeps the previous target) and each unpack switch re-runs its op init.
//
// The same staging converts (STAGE_CONVERT) an MXFP4 operand whose matmul partner is not MXFP4: Quasar's
// matmul unpacks MXFP4 as a 2x-packed source format that both sources must share. The NEO copies its tiles of the
// chunk (copy_tile: unpacked expanded to bfloat16, exact) into its own bfloat16 ring, a_staged (in0) or b_staged
// (in1: its kb x sn tiles), and multiplies from it. After each chunk's matmuls mm_uninit undoes the 2x source format
// (a no-op unless an MXFP4 ring fed the matmul) before the next chunk's copies unpack in the table's formats.
//
// STAGE_TILIZE: a row-major operand's ring holds its rows, one entry a tile row of this NEO's chunk
// (a: 32 rows x kb tiles, b: 32 rows x sn tiles), read a row a transfer by the reader. The NEO tilizes each entry
// into its staging ring with the kernel library's `tilize` (one entry a call: the helper's row-page form with one
// page, which waits for and pops that entry; init once per chunk), giving a_staged[i*kb + k] / b_staged[k*sn + j]
// as the other stages do, and multiplies from there. A row-major entry is contiguous whatever the dealing, so the
// tilize unpack reads it from this NEO's own slot of a STRIDED ring.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/hardmish.h"
#include "api/compute/eltwise_unary/hardtanh.h"
#include "api/compute/eltwise_unary/mish.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/selu.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/eltwise_unary/xielu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

// The activation codes; the host's ACTIVATIONS table (matmul_program_artifacts.py) is the one source, with the
// parameters of each (p0..p2: the raw bits of float32 values, passed as compile-time arguments).
constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1, ACT_GELU = 2, ACT_SILU = 3, ACT_RELU6 = 4, ACT_TANH = 5,
                   ACT_SIGMOID = 6, ACT_HARDSIGMOID = 7, ACT_HARDTANH = 8, ACT_SELU = 9, ACT_SOFTPLUS = 10,
                   ACT_GELU_APPROX = 11, ACT_SIGMOID_APPROX = 12, ACT_EXP = 13, ACT_SIN = 14, ACT_COS = 15,
                   ACT_COSH = 16, ACT_SINH = 17, ACT_ABS = 18, ACT_SIGN = 19, ACT_SQUARE = 20, ACT_XIELU = 21,
                   ACT_ALT_COMPLEX_ROTATE90 = 22, ACT_HARDMISH = 23, ACT_MISH = 24, ACT_MISH_APPROX = 25,
                   ACT_GELU_TANH = 26;
constexpr uint32_t ACT_LAST = ACT_GELU_TANH;

#if defined(TRISC_MATH)
namespace ckernel::sfpu {
// gelu_tanh: torch's gelu(x, approximate="tanh") = 0.5 x (1 + tanh(u)), u = sqrt(2/pi) (x + 0.044715
// x^3), computed here as x * sigmoid(2u) (0.5 (1 + tanh(u)) = sigmoid(2u)). tt-metal's gelu_tanh_tile is not built
// for Quasar (gelu.h: under #ifndef ARCH_QUASAR), so the op computes it with the LLK's own SFPI sigmoid body
// (exp_21f and a Newton reciprocal; the fp32 forms under a 32-bit DEST). Where 2u < -GELU_TANH_FLOOR the sigmoid's
// exp(-2u) overflows: the value there is 0 (|x sigmoid(2u)| < 1e-30), set without it. Under a 16-bit DEST the value
// is rounded to nearest bfloat16 before the store (which would truncate), as the LLK's gelu does.
constexpr float GELU_TANH_TWO_C = 1.5957691216057308f;  // 2 sqrt(2 / pi)
constexpr float GELU_TANH_TWO_CK = GELU_TANH_TWO_C * 0.044715f;
constexpr float GELU_TANH_FLOOR = 80.0f;

template <bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_matmul_gelu_tanh() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat z = x * (x * x * GELU_TANH_TWO_CK + GELU_TANH_TWO_C);
        sfpi::vFloat s = _sfpu_sigmoid_<is_fp32_dest_acc_en>(z);
        v_if(z < -GELU_TANH_FLOOR) { s = 0.0f; }
        v_endif;
        sfpi::vFloat result = x * s;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

// each_tile: one SFPU call per tile of the unit's DEST (its init is issued once, before).
template <uint32_t unit_tiles, typename Op>
inline void each_tile(Op op) {
    for (uint32_t d = 0; d < unit_tiles; ++d) {
        op(d);
    }
}

// apply_activation: every tile of the unit's DEST, in place (one init, then the unit's tiles). Each name maps to the
// SFPU call tt-metal's unary op table gives it (unary_op_utils.cpp), with its parameters; where tt-metal picks a fast
// approximation for a name whose function is the exact one (exp is torch.exp), the accurate call is used.
template <uint32_t activation, uint32_t unit_tiles, uint32_t p0, uint32_t p1, uint32_t p2>
inline void apply_activation() {
    if constexpr (activation == ACT_RELU) {
        relu_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { relu_tile(d); });
    } else if constexpr (activation == ACT_GELU || activation == ACT_GELU_APPROX) {
        // gelu: the erf form (torch's gelu); gelu_approx: the same function by the fast approximation.
        constexpr bool fast = activation == ACT_GELU_APPROX;
        gelu_tile_init<fast>();
        each_tile<unit_tiles>([](uint32_t d) { gelu_tile<fast>(d); });
    } else if constexpr (activation == ACT_SILU) {
        silu_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { silu_tile(d); });
    } else if constexpr (activation == ACT_RELU6) {
        // min(max(x, 0), p0): relu_max clamps above at the threshold, then takes the relu.
        relu_max_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { relu_max_tile(d, p0); });
    } else if constexpr (activation == ACT_TANH) {
        tanh_tile_init<false>();
        each_tile<unit_tiles>([](uint32_t d) { tanh_tile<false>(d); });
    } else if constexpr (activation == ACT_SIGMOID || activation == ACT_SIGMOID_APPROX) {
        constexpr bool fast = activation == ACT_SIGMOID_APPROX;
        sigmoid_tile_init<fast>();
        each_tile<unit_tiles>([](uint32_t d) { sigmoid_tile<VectorMode::RC, fast>(d); });
    } else if constexpr (activation == ACT_HARDSIGMOID) {
        hardsigmoid_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { hardsigmoid_tile(d); });
    } else if constexpr (activation == ACT_HARDTANH) {
        hardtanh_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { hardtanh_tile(d, p0, p1); });  // [p0, p1]
    } else if constexpr (activation == ACT_SELU) {
        selu_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { selu_tile(d, p0, p1); });  // scale, alpha
    } else if constexpr (activation == ACT_SOFTPLUS) {
        softplus_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { softplus_tile(d, p0, p1, p2); });  // beta, 1 / beta, threshold
    } else if constexpr (activation == ACT_EXP) {
        exp_tile_init<false>();
        each_tile<unit_tiles>([](uint32_t d) { exp_tile<false>(d); });
    } else if constexpr (activation == ACT_SIN) {
        sin_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { sin_tile(d); });
    } else if constexpr (activation == ACT_COS) {
        cos_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { cos_tile(d); });
    } else if constexpr (activation == ACT_COSH) {
        cosh_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { cosh_tile(d); });
    } else if constexpr (activation == ACT_SINH) {
        sinh_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { sinh_tile(d); });
    } else if constexpr (activation == ACT_ABS) {
        abs_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { abs_tile(d); });
    } else if constexpr (activation == ACT_SIGN) {
        sign_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { sign_tile(d); });
    } else if constexpr (activation == ACT_SQUARE) {
        square_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { square_tile(d); });
    } else if constexpr (activation == ACT_XIELU) {
        xielu_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { xielu_tile(d, p0, p1); });  // alpha_p, alpha_n
    } else if constexpr (activation == ACT_ALT_COMPLEX_ROTATE90) {
        // (re, im) -> (-im, re) on neighbouring columns: a pair never straddles a tile (32 columns, N even).
        alt_complex_rotate90_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { alt_complex_rotate90_tile(d); });
    } else if constexpr (activation == ACT_HARDMISH) {
        hardmish_tile_init();
        each_tile<unit_tiles>([](uint32_t d) { hardmish_tile(d); });
    } else if constexpr (activation == ACT_MISH || activation == ACT_MISH_APPROX) {
        constexpr bool fast = activation == ACT_MISH_APPROX;
        mish_tile_init<fast>();
        each_tile<unit_tiles>([](uint32_t d) { mish_tile<fast>(d); });
    } else if constexpr (activation == ACT_GELU_TANH) {
        // The op's own SFPI function (calculate_matmul_gelu_tanh), with the sigmoid's reciprocal constants.
        MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false)));
        each_tile<unit_tiles>([](uint32_t d) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_matmul_gelu_tanh, (DST_ACCUM_MODE), d,
                                 VectorMode::RC));
        });
    }
}

#if defined(SPLIT_K)
// combine_partials (a K split): DEST[d] += the n partial units the other slices' clusters sent (partial unit j's tile
// d at entry j * unit_tiles + d of partials_in), on the unit's own slice already in DEST. FPU adds into DEST
// (acc_to_dest): two partials a step, so DEST is read once per pair and the sum never leaves DEST at its own width;
// an odd last partial is added onto DEST through SrcA (dest reuse). The unpack of an eltwise add steps by the ring's
// stride itself (llk_unpack_AB), so the indices here are this NEO's own. Raw LLK, not the eltwise helpers: they open
// their own DEST window and cannot add onto the sum the matmul left in DEST.
template <uint32_t unit_tiles>
inline void combine_partials(uint32_t n) {
    DataflowBuffer partials_in(dfb::partials_in);
    partials_in.wait_front(n * unit_tiles);
    reconfig_data_format(dfb::partials_in, dfb::partials_in);
    add_init(dfb::partials_in, dfb::partials_in, true /* acc_to_dest */);
    for (uint32_t j = 0; j + 1 < n; j += 2) {
        for (uint32_t d = 0; d < unit_tiles; ++d) {
            add_tiles(dfb::partials_in, dfb::partials_in, j * unit_tiles + d, (j + 1) * unit_tiles + d, d);
        }
    }
    if (n & 1u) {
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::partials_in);
        for (uint32_t d = 0; d < unit_tiles; ++d) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                dfb::partials_in, (n - 1) * unit_tiles + d, d);
        }
    }
    partials_in.pop_front(n * unit_tiles);
}
#endif

// pack_unit: the unit's sum leaves DEST once, between tile_regs_wait and tile_regs_release. Tiled: sm x sn ring
// entries, row-major (entry i*sn + j). UNTILIZE_OUT (a row-major result): one ring entry per tile row of the unit, sn
// tiles wide, which the packer writes row-major (32 rows of sn * 32 elements: pack_untilize_dest, DEST tiles
// i*sn ... i*sn+sn-1); each entry is the next of this NEO's slots, so the rows of a STRIDED ring's NEOs never
// interleave.
template <uint32_t sm, uint32_t sn, typename Ring>
inline void pack_unit(Ring& out) {
#if defined(UNTILIZE_OUT)
    for (uint32_t i = 0; i < sm; ++i) {
        out.reserve_back(1);
        pack_untilize_dest<sn, sn>(dfb::out_tiles, 1 /* tile rows */, 0 /* column block */, i * sn);
        out.push_back(1);
    }
#else
    out.reserve_back(sm * sn);
    for (uint32_t d = 0; d < sm * sn; ++d) {
        pack_tile(d, dfb::out_tiles);
    }
    out.push_back(sm * sn);
#endif
}

// pack_unit_init: aim the packer at the out ring (after a pack into another ring): pack_init, or the untilize MOP.
template <uint32_t sn>
inline void pack_unit_init() {
#if defined(UNTILIZE_OUT)
    pack_untilize_dest_init<sn, sn>(dfb::out_tiles);
#else
    pack_init(dfb::out_tiles);
#endif
}

#if defined(BLOCK_MATMUL)
// BLOCK_MATMUL: accumulate_k_block as one matmul_block_k per K-chunk, the whole sm x sn unit
// per K step (one unpack MOP per reuse row or column, the reused operand's tile unpacked once for the row). The host
// defines it only where both input rings are contiguous to this NEO (stride 1: one NEO a cluster, or the shared and
// multicast regimes' ALL rings; the Quasar block unpack adds its indices to the ring cursor without the stride) and
// where the unit reuses enough tiles for it to be the faster call (`block_matmul_wins`). A chunk's in0 rows are
// `in0_row_stride` tiles apart, in1's K steps `in1_k_stride`; the unit's tiles land at DEST i * sn + j from 0, as
// matmul_tiles puts them. Without the define the kernel is the per-tile loop, unchanged.
#if defined(STAGED)
#error "the staged path multiplies from its own STRIDED staging rings"
#endif
template <uint32_t sm, uint32_t sn, uint32_t in0_row_stride>
inline void accumulate_block_init(uint32_t transpose) {
    matmul_block_init(dfb::in0_tiles, dfb::in1_tiles, transpose, sn, sm, in0_row_stride);
}
#endif

#if defined(STAGED)
// tilize_entries (STAGE_TILIZE): `count` entries of the row-major ring `src`, each one tile row `width` tiles wide,
// tilized into `width` tiles of `dst` each. The helper's row-page form with one page an entry: it waits for the entry,
// reserves and pushes its tiles, pops it. The tilize init is paid once for the `count` entries.
template <uint32_t width, uint32_t count, uint32_t src, uint32_t dst, typename In, typename Out>
inline void tilize_entries(In& in, Out& out) {
    using compute_kernel_lib::tilize_config::InitUninitMode;
    if constexpr (count == 1) {
        compute_kernel_lib::tilize<width, src, dst>(in, out, 1, 1);
    } else {
        compute_kernel_lib::tilize<width, src, dst, InitUninitMode::InitOnly>(in, out, 1, 1);
        for (uint32_t e = 1; e + 1 < count; ++e) {
            compute_kernel_lib::tilize<width, src, dst, InitUninitMode::Neither>(in, out, 1, 1);
        }
        compute_kernel_lib::tilize<width, src, dst, InitUninitMode::UninitOnly>(in, out, 1, 1);
    }
}
#endif

#if defined(SPILL_PARTIAL_SUMS) && !defined(STAGED)
#error "partial sums are spilled only on the staged path"
#endif
// A K split on the staged path: only with tilized operands, whose sum stays in DEST at the last
// chunk as on the path that multiplies the operand rings as read (static_assert below).
// Before a staging copy / transpose of `src` (which reconfigures SrcA's unpack format): with a 32-bit DEST each
// SrcA-only unpack also unpacks one row of `src` through unpacker 1 (it retags the cleared SrcB), so unpacker 1 takes
// `src`'s format too: an MXFP4 ring cannot unpack to the TF32 a float32 matmul operand left it in.
inline void stage_srcb_format(uint32_t src) {
    if constexpr (DST_ACCUM_MODE) {
        reconfig_data_format_srcb(src);
    }
}

void kernel_main() {
    const uint32_t num_rounds = get_arg(args::num_rounds);
    constexpr uint32_t sm = get_arg(args::sub_block_m);
    constexpr uint32_t sn = get_arg(args::sub_block_n);
    constexpr uint32_t kb = get_arg(args::k_block_tiles);
    constexpr uint32_t num_k_blocks = get_arg(args::num_k_blocks);
    constexpr uint32_t dest_limit = get_arg(args::dest_limit);
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);  // test probe: odd NEOs add every product twice
    // in1 (SrcA) transposed by the matmul unpacker: a matrix-vector product's a tiles (unless a is stored transposed),
    // a matrix product's b tiles when b is stored transposed (transpose_b).
    constexpr uint32_t transpose_in1 = get_arg(args::transpose_in1);
    constexpr uint32_t rm = get_arg(args::round_m);  // units of a shared round along M; 1 in the per-NEO regime
    constexpr uint32_t rn = get_arg(args::round_n);  // units of a shared round along N; 1 in the per-NEO regime
    constexpr uint32_t activation = get_arg(args::activation);  // ACT_*: applied to the finished sum
    static_assert(activation <= ACT_LAST, "unknown activation code");
    constexpr uint32_t act_p0 = get_arg(args::act_p0);
    constexpr uint32_t act_p1 = get_arg(args::act_p1);
    constexpr uint32_t act_p2 = get_arg(args::act_p2);
    constexpr uint32_t a_rows = rm * sm;             // rows of a in a chunk
    constexpr uint32_t b_cols = rn * sn;             // columns of b in a chunk
    constexpr uint32_t unit_tiles = sm * sn;
    static_assert(unit_tiles <= dest_limit, "a unit's accumulators must all stay live in DEST");
    static_assert(unit_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT, "a unit's accumulators must fit DEST");

    const uint32_t neo = get_my_thread_id();
    const uint32_t products = (tag_threads && (neo & 1u)) ? 2u : 1u;
    const uint32_t row0 = (neo % rm) * sm;         // this NEO's first row of a in a chunk
    const uint32_t col0 = ((neo / rm) % rn) * sn;  // this NEO's first column of b in a chunk

    DataflowBuffer in0(dfb::in0_tiles);
    DataflowBuffer in1(dfb::in1_tiles);
    DataflowBuffer out(dfb::out_tiles);
    const uint32_t s0 = in0.get_consumer_stride_tiles();
    const uint32_t s1 = in1.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0_tiles, dfb::in1_tiles, dfb::out_tiles);
#if defined(STAGED)
    // matmul_program_artifacts.STAGE_*
    constexpr uint32_t STAGE_NONE = 0, STAGE_TRANSPOSE = 1, STAGE_CONVERT = 2, STAGE_TILIZE = 3;
    constexpr uint32_t stage_in0 = get_arg(args::stage_in0);
    constexpr uint32_t stage_in1 = get_arg(args::stage_in1);
    static_assert(stage_in0 <= STAGE_TILIZE && stage_in1 != STAGE_TRANSPOSE && stage_in1 <= STAGE_TILIZE,
                  "in0 is transposed, converted or tilized, in1 converted or tilized");
    static_assert(
        (stage_in0 != STAGE_TILIZE && stage_in1 != STAGE_TILIZE) || (rm == 1 && rn == 1),
        "a tilized ring holds one NEO's chunk (the per-NEO regime)");
    constexpr bool tilize0 = stage_in0 == STAGE_TILIZE;
    constexpr bool tilize1 = stage_in1 == STAGE_TILIZE;
    // A K split (SPLIT_K) on the tilized path: the owner adds the other slices' partial units at the last chunk, a
    // sender packs its partial (without the activation) into partial_out, as on the unstaged path below.
    constexpr uint32_t k_split = get_arg(args::k_split);
#if defined(SPLIT_K)
    static_assert(k_split > 1 && (stage_in0 == STAGE_NONE || tilize0) && (stage_in1 == STAGE_NONE || tilize1),
                  "a K split on the staged path is the tilized operands'");
    const bool owner = get_arg(args::owner) != 0;
    DataflowBuffer partial_out(dfb::partial_out);
#else
    static_assert(k_split == 1, "a K split needs SPLIT_K's rings");
    constexpr bool owner = true;
#endif
    static_assert(stage_in0 != STAGE_NONE || stage_in1 != STAGE_NONE, "STAGED stages an operand");
    // The matmul's two rings: a staged one where it exists (its define names it), else the operand ring as read.
#if defined(STAGED_A)
    static_assert(stage_in0 != STAGE_NONE, "a_staged is in0's staging ring");
    constexpr uint32_t mm_in0 = dfb::a_staged;
    DataflowBuffer a_staged(dfb::a_staged);
    const uint32_t st0 = a_staged.get_consumer_stride_tiles();
#else
    static_assert(stage_in0 == STAGE_NONE, "in0 is staged into a_staged");
    constexpr uint32_t mm_in0 = dfb::in0_tiles;
    auto& a_staged = in0;
    const uint32_t st0 = s0;
#endif
#if defined(STAGED_B)
    static_assert(stage_in1 != STAGE_NONE, "b_staged is in1's staging ring");
    constexpr uint32_t mm_in1 = dfb::b_staged;
    DataflowBuffer b_staged(dfb::b_staged);
    const uint32_t st1 = b_staged.get_consumer_stride_tiles();
#else
    static_assert(stage_in1 == STAGE_NONE, "in1 is staged into b_staged");
    constexpr uint32_t mm_in1 = dfb::in1_tiles;
    auto& b_staged = in1;
    const uint32_t st1 = s1;
#endif
    constexpr uint32_t staged_a_tiles = sm * kb;  // this NEO's staged tiles of a chunk: the whole of its slice
    constexpr uint32_t staged_b_tiles = kb * sn;
#if defined(SPILL_PARTIAL_SUMS)
    static_assert(num_k_blocks > 1, "partial sums are spilled between K-chunks");
    DataflowBuffer partial_sums(dfb::partial_sums);
#endif
    // stage: `count` tiles of `src` (this NEO's tile t at src_index(t)) through DEST into `dst`, in sections of up to
    // dest_limit tiles: transposed (transpose_tile) or copied (copy_tile).
    auto stage = [&](uint32_t src, uint32_t dst, auto& ring, uint32_t count, bool transpose,
                     auto src_index) __attribute__((always_inline)) {
        reconfig_data_format_srca(src);
        if (transpose) {
            transpose_init(src);
        } else {
            copy_init(src);
        }
        pack_reconfig_data_format(dst);
        pack_init(dst);
        for (uint32_t first = 0; first < count; first += dest_limit) {
            const uint32_t n = count - first < dest_limit ? count - first : dest_limit;
            tile_regs_acquire();
            for (uint32_t d = 0; d < n; ++d) {
                if (transpose) {
                    transpose_tile(src, src_index(first + d), d);
                } else {
                    copy_tile(src, src_index(first + d), d);
                }
            }
            tile_regs_commit();
            ring.reserve_back(n);
            tile_regs_wait();
            for (uint32_t d = 0; d < n; ++d) {
                pack_tile(d, dst);
            }
            tile_regs_release();
            ring.push_back(n);
        }
    };
    for (uint32_t round = 0; round < num_rounds; ++round) {
        for (uint32_t k_block = 0; k_block < num_k_blocks; ++k_block) {
            const bool last = k_block == num_k_blocks - 1;
            if constexpr (!tilize0) {
                in0.wait_front(a_rows * kb);
            }
            if constexpr (!tilize1) {
                in1.wait_front(kb * b_cols);
            }
            // tilize: entry i (tile row i of the chunk, kb tiles) -> a_staged[i*kb ...]; entry k -> b_staged[k*sn ...].
            if constexpr (tilize0) {
                tilize_entries<kb, sm, dfb::in0_tiles, mm_in0>(in0, a_staged);
            }
            if constexpr (tilize1) {
                tilize_entries<sn, kb, dfb::in1_tiles, mm_in1>(in1, b_staged);
            }
            // stage_transposed_a / convert: this NEO's rows (row0 + i) of the chunk, tile (i, k) -> a_staged[i*kb + k].
            if constexpr (stage_in0 == STAGE_TRANSPOSE || stage_in0 == STAGE_CONVERT) {
                stage_srcb_format(dfb::in0_tiles);
                stage(dfb::in0_tiles, mm_in0, a_staged, staged_a_tiles, stage_in0 == STAGE_TRANSPOSE,
                      [&](uint32_t t) { return (row0 + t / kb) * kb + t % kb; });
                in0.pop_front(a_rows * kb);
            }
            // convert in1: this NEO's columns (col0 + j) of the chunk, tile (k, j) -> b_staged[k*sn + j].
            if constexpr (stage_in1 == STAGE_CONVERT) {
                stage_srcb_format(dfb::in1_tiles);
                stage(dfb::in1_tiles, mm_in1, b_staged, staged_b_tiles, false,
                      [&](uint32_t t) { return (t / sn) * b_cols + col0 + t % sn; });
                in1.pop_front(kb * b_cols);
            }

            // accumulate_k_block on the staged tiles, onto the sum of the earlier chunks.
            if constexpr (stage_in0 != STAGE_NONE) {
                a_staged.wait_front(staged_a_tiles);
            }
            if constexpr (stage_in1 != STAGE_NONE) {
                b_staged.wait_front(staged_b_tiles);
            }
            tile_regs_acquire();
#if defined(SPILL_PARTIAL_SUMS)
            if (k_block > 0) {
                partial_sums.wait_front(unit_tiles);
                reconfig_data_format_srca(dfb::partial_sums);
                copy_init(dfb::partial_sums);
                for (uint32_t d = 0; d < unit_tiles; ++d) {
                    copy_tile(dfb::partial_sums, d, d);
                }
                partial_sums.pop_front(unit_tiles);
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(mm_in0, mm_in1);
            matmul_init(mm_in0, mm_in1, transpose_in1);
            for (uint32_t i = 0; i < sm; ++i) {
                for (uint32_t j = 0; j < sn; ++j) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        // A staged ring holds this NEO's own tiles (i, k) / (k, j); an operand ring the chunk's.
                        const uint32_t a_index = stage_in0 != STAGE_NONE ? (i * kb + k) * st0 : ((row0 + i) * kb + k) * s0;
                        const uint32_t b_index = stage_in1 != STAGE_NONE ? (k * sn + j) * st1
                                                                         : (k * b_cols + col0 + j) * s1;
                        for (uint32_t rep = 0; rep < products; ++rep) {
                            matmul_tiles(mm_in0, mm_in1, a_index, b_index, i * sn + j);
                        }
                    }
                }
            }
            // An MXFP4 operand leaves the unpacker and the ALU in its 2x-packed source format (matmul_init); the
            // next chunk's stage and copy unpack in the table's formats (a no-op for every other format).
            mm_uninit(mm_in0, mm_in1);
            if constexpr (stage_in0 != STAGE_NONE) {
                a_staged.pop_front(staged_a_tiles);
            } else {
                in0.pop_front(a_rows * kb);
            }
            if constexpr (stage_in1 != STAGE_NONE) {
                b_staged.pop_front(staged_b_tiles);
            } else {
                in1.pop_front(kb * b_cols);
            }
            if (last && owner) {
#if defined(SPLIT_K)
                combine_partials<unit_tiles>(k_split - 1);  // mm_uninit is behind (after the chunk's matmuls)
#endif
                apply_activation<activation, unit_tiles, act_p0, act_p1, act_p2>();
            }
            tile_regs_commit();
#if defined(SPLIT_K)
            if (last && !owner) {
                pack_reconfig_data_format(dfb::partial_out);
                pack_init(dfb::partial_out);
                partial_out.reserve_back(unit_tiles);
                tile_regs_wait();
                for (uint32_t d = 0; d < unit_tiles; ++d) {
                    pack_tile(d, dfb::partial_out);
                }
                tile_regs_release();
                partial_out.push_back(unit_tiles);
                continue;
            }
#endif
#if defined(SPILL_PARTIAL_SUMS)
            if (!last) {
                pack_reconfig_data_format(dfb::partial_sums);
                pack_init(dfb::partial_sums);
                partial_sums.reserve_back(unit_tiles);
                tile_regs_wait();
                for (uint32_t d = 0; d < unit_tiles; ++d) {
                    pack_tile(d, dfb::partial_sums);
                }
                tile_regs_release();
                partial_sums.push_back(unit_tiles);
                continue;
            }
#endif
            // pack_unit
            pack_reconfig_data_format(dfb::out_tiles);
            pack_unit_init<sn>();
            tile_regs_wait();
            pack_unit<sm, sn>(out);
            tile_regs_release();
        }
    }
#else
    // A K split (SPLIT_K): this cluster sums its units over one K slice. The owner (slice 0) adds the other slices'
    // partial units before the activation and pack_unit; a sender packs its partial, without the activation, into
    // partial_out, which its writer sends to the owner.
    constexpr uint32_t k_split = get_arg(args::k_split);
#if defined(SPLIT_K)
    static_assert(k_split > 1, "SPLIT_K is the K split's path");
    const bool owner = get_arg(args::owner) != 0;
    DataflowBuffer partial_out(dfb::partial_out);
    if (!owner) {
        pack_reconfig_data_format(dfb::partial_out);
        pack_init(dfb::partial_out);
    }
#else
    static_assert(k_split == 1, "a K split needs SPLIT_K's rings");
    constexpr bool owner = true;
#endif
    // A resident operand's ring is its whole shard on this cluster (in0: a's sm-row blocks x Kt, row-major; in1:
    // Kt x b's columns, in1_row_tiles a row), waited for once and indexed at the unit's rows / columns of the shard:
    // the cluster's units are its block's, M-fastest (block_m_groups row blocks), one a round (C = 1).
    constexpr uint32_t in0_resident = get_arg(args::in0_resident);
    constexpr uint32_t in1_resident = get_arg(args::in1_resident);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t in1_row = get_arg(args::in1_row_tiles);
    constexpr uint32_t bmg = get_arg(args::block_m_groups);
    static_assert(
        (in0_resident == 0 && in1_resident == 0) || get_arg(args::compute_threads) == 1,
        "resident shards are indexed on one NEO a cluster");
    // The tiles of a stationary strip (0: streamed), its rows of a / columns of b.
    constexpr uint32_t in0_stationary = get_arg(args::in0_stationary);
    constexpr uint32_t in1_stationary = get_arg(args::in1_stationary);
    static_assert(in0_stationary == 0 || in1_stationary == 0, "one stationary strip");
    static_assert((in0_resident == 0 || in0_stationary == 0) && (in1_resident == 0 || in1_stationary == 0),
                  "a resident ring is not a stationary strip");
    constexpr uint32_t strip_rows = in0_stationary != 0 ? in0_stationary / Kt : a_rows;
    constexpr uint32_t strip_cols = in1_stationary != 0 ? in1_stationary / Kt : b_cols;
    static_assert(strip_rows * (in0_stationary != 0 ? Kt : 0) == in0_stationary, "a's strip is whole rows of Kt");
    static_assert(strip_cols * (in1_stationary != 0 ? Kt : 0) == in1_stationary, "b's strip is whole columns of Kt");
#if defined(IN0_HI)
    // a's stationary strip over two rings (one ring caps at 1 MiB - 16 B): K-chunks [0, IN0_HI) in
    // in0_tiles, [IN0_HI, num_k_blocks) in in0_hi, each ring laid out as the one-ring strip from its first chunk. The
    // first round's cumulative wait is per ring (each count <= STATIONARY_MAX_TILES); both rings are popped at the end.
    constexpr uint32_t lo_chunks = IN0_HI;
    static_assert(in0_stationary != 0 && lo_chunks > 0 && lo_chunks < num_k_blocks, "a two-ring stationary a");
    DataflowBuffer in0_hi(dfb::in0_hi);
    constexpr uint32_t lo_tiles = lo_chunks * strip_rows * kb;
    constexpr uint32_t hi_tiles = in0_stationary - lo_tiles;
#define IN0_RING(k) ((k) >= lo_chunks ? static_cast<uint32_t>(dfb::in0_hi) : static_cast<uint32_t>(dfb::in0_tiles))
#define IN0_CHUNK(k) ((k) >= lo_chunks ? (k) - lo_chunks : (k))
#if defined(BLOCK_MATMUL)
#define IN0_REINIT(ring) matmul_block_init(ring, dfb::in1_tiles, transpose_in1, CUR_SN, sm, (in0_resident != 0 ? Kt : kb))
#else
#define IN0_REINIT(ring) matmul_init(ring, dfb::in1_tiles, transpose_in1)
#endif
#else
#define IN0_RING(k) static_cast<uint32_t>(dfb::in0_tiles)
#define IN0_CHUNK(k) (k)
#endif
#if defined(BLOCK_MATMUL)
    constexpr uint32_t in0_row_stride = in0_resident != 0 ? Kt : kb;
    constexpr uint32_t in1_k_stride = in1_resident != 0 ? in1_row : strip_cols;
#define ACCUMULATE_INIT() accumulate_block_init<sm, sn, in0_row_stride>(transpose_in1)
#else
#define ACCUMULATE_INIT() matmul_init(dfb::in0_tiles, dfb::in1_tiles, transpose_in1)
#endif
    if constexpr (in0_resident != 0) {
        in0.wait_front(in0_resident);
    }
    if constexpr (in1_resident != 0) {
        in1.wait_front(in1_resident);
    }
    ACCUMULATE_INIT();
#if defined(UNTILIZE_OUT)
    if (owner) {
        pack_unit_init<sn>();  // the only pack target of an owner: aimed once
    }
#endif

#if defined(TAIL_SPLIT)
    // The host's `tail_split`: the block's last round runs as two rounds of half-width units
    // (sm x sn/2, the left half first), so half as much product and store work is left after the block's last b chunk
    // lands (the call's last DRAM read). The multicast regime with a stationary a and a streamed b only, on the block
    // matmul, with no activation and no K split.
    static_assert(
        in1_stationary == 0 && in1_resident == 0 && in0_resident == 0 && sn % 2 == 0 && k_split == 1 &&
            activation == ACT_NONE && in0_stationary != 0,
        "TAIL_SPLIT: the multicast regime's stationary-a path");
#if !defined(BLOCK_MATMUL)
#error "TAIL_SPLIT: the block matmul"
#endif
    constexpr uint32_t sn_t = sn / 2;
    const uint32_t loop_rounds = num_rounds + 1;
#else
    const uint32_t loop_rounds = num_rounds;
#endif
    for (uint32_t round = 0; round < loop_rounds; ++round) {
#if defined(TAIL_SPLIT)
        const bool tail_round = round + 1 >= num_rounds;  // the last round's two halves
        // the half-width block is aimed by the round's first re-init (k_block 0, round > 0)
        const uint32_t cur_sn = tail_round ? sn_t : sn;
        const uint32_t cur_b_cols = rn * cur_sn;
        const uint32_t cur_col0 = ((neo / rm) % rn) * cur_sn;  // this NEO's first column of b in a (half) chunk
#if !defined(IN0_HI)
        if (round + 1 == num_rounds) {
            // one ring: aim the block unpack at the half-width unit (the two-ring path re-inits at k_block 0)
            matmul_block_init(dfb::in0_tiles, dfb::in1_tiles, transpose_in1, sn_t, sm, in0_row_stride);
        }
#endif
#define CUR_SN cur_sn
#define CUR_B_COLS cur_b_cols
#define CUR_K_STRIDE cur_b_cols
#define CUR_COL0 cur_col0
#define TAIL_ROUND(r) ((r) < num_rounds ? (r) : num_rounds - 1)
#else
#define CUR_SN sn
#define CUR_B_COLS b_cols
#define CUR_K_STRIDE in1_k_stride
#define CUR_COL0 col0
#define TAIL_ROUND(r) (r)
#endif
        if constexpr (activation != ACT_NONE || k_split > 1) {
            if (round > 0) {
                // the SFPU init of the last unit, the combine's eltwise init
                reconfig_data_format<SrcOrder::Reverse>(dfb::in0_tiles, dfb::in1_tiles);
                ACCUMULATE_INIT();
            }
        }
        // Resident shards: the unit's first row of a's shard and first column of b's shard.
        const uint32_t shard_row0 = (round % bmg) * sm;
        const uint32_t shard_col0 = (round / bmg) * sn;
        // A stationary strip: this NEO's first row of a's strip / column of b's strip on this round.
        // TAIL_SPLIT: the extra round is the last round's second half, on the last round's rows of a.
        const uint32_t strip_row0 = (TAIL_ROUND(round) % bmg) * a_rows + row0;
        const uint32_t strip_col0 = (round / bmg) * b_cols + col0;
        tile_regs_acquire();
        // accumulate_k_block, once per K-chunk: DEST[i*sn + j] += sum_k A[i, k] * B[k, j]
        for (uint32_t k_block = 0; k_block < num_k_blocks; ++k_block) {
#if defined(IN0_HI)
            // The matmul unpack's buffer descriptor holds its in0 ring's base (programmed by the init; a call adds
            // only the tile index to the ring's cursor), so a ring switch re-runs the init on the other ring.
            // Helper bypass: no matmul helper takes an operand split over two rings; the bare
            // init is the only way to re-aim the unpack. Without it the second ring's chunks would be multiplied from
            // the first.
            if (k_block == lo_chunks) {
                IN0_REINIT(dfb::in0_hi);
            } else if (k_block == 0 && round > 0) {
                IN0_REINIT(dfb::in0_tiles);
            }
#endif
            if constexpr (in0_stationary != 0) {
                if (round == 0) {
#if defined(IN0_HI)
                    if (k_block >= lo_chunks) {
                        in0_hi.wait_front((k_block - lo_chunks + 1) * strip_rows * kb);
                    } else
#endif
                        in0.wait_front((k_block + 1) * strip_rows * kb);  // chunks 0 .. k_block landed
                }
            } else if constexpr (in0_resident == 0) {
                in0.wait_front(a_rows * kb);
            }
            if constexpr (in1_stationary != 0) {
                if (round == 0) {
                    in1.wait_front((k_block + 1) * kb * strip_cols);
                }
            } else if constexpr (in1_resident == 0) {
                in1.wait_front(kb * CUR_B_COLS);
            }
#if defined(BLOCK_MATMUL)
            {
                // the unit's first tile of the chunk in each ring (s0 == s1 == 1); matmul_block_k steps k along in0's
                // row and down in1's rows
                const uint32_t a_first = in0_resident != 0     ? shard_row0 * Kt + k_block * kb
                                         : in0_stationary != 0 ? (IN0_CHUNK(k_block) * strip_rows + strip_row0) * kb
                                                               : row0 * kb;
                const uint32_t b_first = in1_resident != 0     ? k_block * kb * in1_row + shard_col0
                                         : in1_stationary != 0 ? k_block * kb * strip_cols + strip_col0
                                                               : CUR_COL0;
                for (uint32_t rep = 0; rep < products; ++rep) {
                    matmul_block_k(IN0_RING(k_block), dfb::in1_tiles, a_first, b_first, 0, transpose_in1, CUR_SN, sm,
                                   in0_row_stride, kb, CUR_K_STRIDE);
                }
            }
#else
            for (uint32_t i = 0; i < sm; ++i) {
                for (uint32_t j = 0; j < sn; ++j) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        const uint32_t a_index =
                            in0_resident != 0     ? (shard_row0 + i) * Kt + k_block * kb + k
                            : in0_stationary != 0 ? (IN0_CHUNK(k_block) * strip_rows + strip_row0 + i) * kb + k
                                                  : (row0 + i) * kb + k;
                        const uint32_t b_index = in1_resident != 0
                                                     ? (k_block * kb + k) * in1_row + shard_col0 + j
                                                 : in1_stationary != 0 ? (k_block * kb + k) * strip_cols + strip_col0 + j
                                                                       : k * b_cols + col0 + j;
                        for (uint32_t rep = 0; rep < products; ++rep) {
                            matmul_tiles(IN0_RING(k_block), dfb::in1_tiles, a_index * s0, b_index * s1, i * sn + j);
                        }
                    }
                }
            }
#endif
            if constexpr (in0_resident == 0 && in0_stationary == 0) {
                in0.pop_front(a_rows * kb);
            }
            if constexpr (in1_resident == 0 && in1_stationary == 0) {
                in1.pop_front(kb * CUR_B_COLS);
            }
        }
        if (owner) {
#if defined(SPLIT_K)
            // The partial sums are added by an eltwise unpack, which matmul_init's MXFP4 source format (2x-packed,
            // kept until undone) would misread: undo it first (a no-op for every other format).
            mm_uninit(dfb::in0_tiles, dfb::in1_tiles);
            combine_partials<unit_tiles>(k_split - 1);
#endif
            apply_activation<activation, unit_tiles, act_p0, act_p1, act_p2>();
        }
        tile_regs_commit();

        // pack_unit (a sender's partial sum goes to partial_out instead).
#if defined(SPLIT_K)
        if (!owner) {
            partial_out.reserve_back(unit_tiles);
            tile_regs_wait();
            for (uint32_t d = 0; d < unit_tiles; ++d) {
                pack_tile(d, dfb::partial_out);
            }
            tile_regs_release();
            partial_out.push_back(unit_tiles);
            continue;
        }
#endif
        tile_regs_wait();
#if defined(TAIL_SPLIT)
        if (tail_round) {
            pack_unit<sm, sn_t>(out);
        } else
#endif
        pack_unit<sm, sn>(out);
        tile_regs_release();
    }
    if constexpr (in0_resident != 0) {
        in0.pop_front(in0_resident);
    }
    if constexpr (in1_resident != 0) {
        in1.pop_front(in1_resident);
    }
#if defined(IN0_HI)
    in0.pop_front(lo_tiles);
    in0_hi.pop_front(hi_tiles);
#else
    if constexpr (in0_stationary != 0) {
        in0.pop_front(in0_stationary);  // the strip, after the block's last round
    }
#endif
    if constexpr (in1_stationary != 0) {
        in1.pop_front(in1_stationary);
    }
#undef ACCUMULATE_INIT
#endif
}
