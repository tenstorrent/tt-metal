// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's attention softmax compute kernel
// (ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax.cpp), for the variant
// bert_tiny compiles: NUMERIC_STABLE, EXP_APPROX, a 32-bit Dest, no FUSED_SCALE_MASK, no MASK_PADDED_DATA, Blackhole.
// Every other variant includes the 1.0 kernel (bottom of this file).
//
// Same compile-time args, run-time args, defines and buffers as the 1.0 kernel, and the same CB traffic seen by the
// reader and the writer (RULES R-12). Per tile row of Wt tiles, blocks of ndst (the 1.0 kernel's blk), the last one
// what is left:
//   x      = the row at the front of in0                          (in0_t pages: the reader pushes Wt, then the pad)
//   m      = row max of x  (max_scaler)                           -> max (1 tile), as 1.0 packs it
//   per block: e = exp(x - m), m broadcast by column              -> its place in the row's exps
//   pop x and m
//   r      = 1 / row sum of exps  (sum_scaler)                    -> recip_sum_exps (1 tile)
//   per block: out = exps * r, r broadcast by column              -> out0, pushed per block as the writer waits for it
//   pop exps and r; push the out0 pad pages unwritten, as 1.0
// The scalers are waited for once and popped at the end (peek_front / pop_front), as 1.0.
//
// Bit-for-bit with 1.0, op by op:
//   - max: reduce Max, row (1.0's reduce<MAX, REDUCE_ROW>: GMPOOL; the 32-bit Dest result cut to the BF16 scaler's
//     16 bits, as 1.0's).
//   - x - m: sub with Broadcast::Col (1.0's sub_tiles_bcast<COL>), m read back from the max buffer in its BF16.
//   - exp: 1.0 runs exp_tile<approx = true> with InputClamping::ClampToNegative on the 32-bit Dest: the inputs
//     clamped at -88.5, then Schraudolph's exp rounded to an UNSIGNED 16-bit integer (R-03). llk2 has that exp only
//     without the clamp (VecForm::Fast, clamp_input = false: rounded to a sign-magnitude 16-bit integer, the sign
//     kept), so exps are packed with ReLU. x - m <= 0 always; for A x + (B - C) >= 0 both round the same magnitude
//     and give the same bits; below that 1.0's unsigned rounding gives +0 and llk2 a negative value that the ReLU
//     pack turns into +0. Deliberate difference D-1: the clamp is replaced by the ReLU pack, same outputs.
//   - sum: reduce Sum, row: in a 32-bit Dest a product with the scaler (MVMUL), as 1.0's REDUCE_ROW SUM, tile by tile
//     in the same order (R-02).
//   - 1 / sum: the reciprocal's Exact form on a 32-bit Dest is 1.0's ReciprocalApproxMode::Precise FP32 one
//     (_calculate_reciprocal_fast_24b_5c_). Run on the left faces only: the sums are in column 0; 1.0 runs all four
//     faces and the other columns are never read (only column 0 is broadcast). Deliberate difference D-2.
//   - exps * r: mul with Broadcast::Col (1.0's mul_tiles_bcast_cols) in the kernel's fidelity.
// The exp and the reciprocal run on the pack thread's SFPU (one thread for both, compute_api/vec.h).
//
// R-05: no init / reconfig. R-08: every Dest section reserved is packed and released.

#if defined(ARCH_BLACKHOLE) && defined(NUMERIC_STABLE) && !defined(FUSED_SCALE_MASK) && !defined(MASK_PADDED_DATA) && \
    defined(EXP_APPROX) && (EXP_APPROX) && defined(LLK2_JIT_DEST_FP32) && (LLK2_JIT_DEST_FP32)

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/llk2_kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"

namespace {

using namespace llk;

constexpr std::uint32_t tile_dim = default_tile_dim;

// The in0 buffer's capacity, in tiles: round_up(Wt, blk) on this path (the factory's in0_t), which is also the exps
// buffer's (im0_t). The reader pushes exactly that many pages per row (Wt, then the pad).
constexpr std::uint32_t row_tiles = get_arg(args::in0_t);
// A block: at most a Dest section, and at most the row. The factory's blk is <= 4 with a 32-bit Dest.
constexpr std::uint32_t block_tiles = dest_section_tiles < row_tiles ? dest_section_tiles : row_tiles;

constexpr auto& row_spec = l1_spec<tile_dim, row_tiles * tile_dim, LLK2_CB_ID_FORMAT(dfb::in0)>;
constexpr auto& exps_spec = l1_spec<tile_dim, row_tiles * tile_dim, LLK2_CB_ID_FORMAT(dfb::exps)>;
constexpr auto& max_spec = l1_spec<tile_dim, tile_dim, LLK2_CB_ID_FORMAT(dfb::max)>;
constexpr auto& recip_spec = l1_spec<tile_dim, tile_dim, LLK2_CB_ID_FORMAT(dfb::recip_sum_exps)>;
constexpr auto& max_scaler_spec = l1_spec<tile_dim, tile_dim, LLK2_CB_ID_FORMAT(dfb::max_scaler)>;
constexpr auto& sum_scaler_spec = l1_spec<tile_dim, tile_dim, LLK2_CB_ID_FORMAT(dfb::sum_scaler)>;
constexpr auto& out_spec = runtime_cols<l1_spec<tile_dim, block_tiles * tile_dim, LLK2_CB_ID_FORMAT(dfb::out0)>>;

using BlockRing = DestRing<dst_spec<tile_dim, block_tiles * tile_dim, kernel_dest_format>>;  // a block of a row
using StatRing = DestRing<dst_spec<tile_dim, tile_dim, kernel_dest_format>>;                  // the row's max or 1 / sum

constexpr reduce_modifiers row_max{.kind = ReduceKind::Max};
constexpr reduce_modifiers row_sum{.kind = ReduceKind::Sum};
constexpr sub_modifiers minus_column{.bcast = Broadcast::Col};
constexpr mul_modifiers times_column{.bcast = Broadcast::Col};
// D-1 (file comment): Schraudolph's exp without the clamp, its negatives zeroed by the ReLU pack.
constexpr vec_modifiers fast_exp_on_pack{.form = VecForm::Fast, .clamp_input = false, .thread = Thread::Pack};
constexpr pack_modifiers relu{.relu = true};
// D-2 (file comment): the FP32 reciprocal on the faces that hold column 0.
constexpr vec_modifiers recip_on_pack{.region = VecRegion::LeftFaces, .thread = Thread::Pack};

}  // namespace

void kernel_main() {
    const std::uint32_t NCHt = get_arg(args::num_rows);
    const std::uint32_t Wt = get_arg(args::Wt);
    const std::uint32_t ndst = get_arg(args::blk);
    // Unused on this path, read as 1.0 reads them.
    [[maybe_unused]] const std::uint32_t Ht = get_arg(args::Ht);
    [[maybe_unused]] const std::uint32_t start_ht = get_arg(args::start_ht);

    // The out0 pad pages the writer drains after each row (1.0: out0_t = 2 blk; pushed unwritten).
    const std::uint32_t out0_t = ndst * 2;
    const bool pad_to_fifo_base = Wt > 0 && ndst > 0 && (Wt % ndst) != 0;
    const std::uint32_t out0_pad = pad_to_fifo_base ? ((out0_t - (Wt % out0_t)) % out0_t) : 0;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer out0(dfb::out0);
    DataflowBuffer exps(dfb::exps);
    DataflowBuffer max_buf(dfb::max);
    DataflowBuffer recip_buf(dfb::recip_sum_exps);
    DataflowBuffer max_scaler_buf(dfb::max_scaler);
    DataflowBuffer sum_scaler_buf(dfb::sum_scaler);

    // Waited for once, popped at the end (as 1.0).
    const auto max_scaler = peek_front<max_scaler_spec>(max_scaler_buf);
    const auto sum_scaler = peek_front<sum_scaler_spec>(sum_scaler_buf);

    for (std::uint32_t ncht = 0; ncht < NCHt; ncht++) {
        // exp(x - max(x)) into the row's exps.
        {
            const auto x = wait_front<row_spec>(in0);
            const auto x_row = cols_up_to<row_tiles>(x, 0, Wt);
            {
                const auto acc = reserve_back<StatRing>();
                reduce<row_max>(x_row, max_scaler, acc);
                release(pack(acc, reserve_back<max_spec>(max_buf)));
                release(acc);
            }
            const auto m = wait_front<max_spec>(max_buf);
            const auto e_slot = reserve_back<exps_spec>(exps);
            for (std::uint32_t c0 = 0; c0 < Wt; c0 += ndst) {
                const std::uint32_t n = (Wt - c0) < ndst ? (Wt - c0) : ndst;
                const auto p = vec_exp<fast_exp_on_pack>(
                    sub<minus_column>(cols_up_to<block_tiles>(x, c0, n), m, reserve_back<BlockRing>()));
                pack<relu>(p, cols_up_to<block_tiles>(e_slot, c0, n));
                release(p);
            }
            release(e_slot);  // pushes the whole row's pages: Wt and the pad (1.0's cycle_dfb_pad)
            release(m);
            release(x);  // pops Wt and the pad (1.0's pop and drain_dfb_pad)
        }

        // 1 / sum(exps), then exps * it, a block at a time to out0.
        {
            const auto e = wait_front<exps_spec>(exps);
            {
                const auto acc = reserve_back<StatRing>();
                reduce<row_sum>(cols_up_to<row_tiles>(e, 0, Wt), sum_scaler, acc);
                const auto inv = vec_recip<recip_on_pack>(acc);
                release(pack(inv, reserve_back<recip_spec>(recip_buf)));
                release(inv);
            }
            const auto r = wait_front<recip_spec>(recip_buf);
            for (std::uint32_t c0 = 0; c0 < Wt; c0 += ndst) {
                const std::uint32_t n = (Wt - c0) < ndst ? (Wt - c0) : ndst;
                const auto o = mul<times_column>(cols_up_to<block_tiles>(e, c0, n), r, reserve_back<BlockRing>());
                release(pack(o, reserve_back<out_spec>(out0, n)));
                release(o);
            }
            release(r);
            release(e);
        }

        if (out0_pad > 0) {
            out0.reserve_back(static_cast<uint16_t>(out0_pad));
            out0.push_back(static_cast<uint16_t>(out0_pad));  // the writer drains them, writes nothing
        }
    }

    pop_front<max_scaler_spec>(max_scaler_buf);
    pop_front<sum_scaler_spec>(sum_scaler_buf);
}

#else
// Variants this port does not cover: the LLK 1.0 kernel.
#include "ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax.cpp"
#endif
