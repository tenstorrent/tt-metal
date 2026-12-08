// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker compute. Per (query tile, head) item, all through kernel_lib helpers:
//   qk   : S_j = Q K_{base+j}^T, j = 0..4          matmul_block (transpose B, in1 = resident window row)
//   mask : S += M (first / zero / diag / full), S[5] = this head's sink tile (sink / scale at col 0, -inf else)
//   max  : m = rowmax(S[0..5])                      reduce MAX ROW
//   exp  : P = exp(scale (S - m))                   eltwise_chain Sub(bcast col) -> MulUnary -> Exp
//   sum  : r = 1 / rowsum(P[0..5])                  reduce SUM ROW + recip
//   pv   : O = P[0..4] V_{base..base+4}             matmul_block (in1 = resident window rows)
//   norm : out = O * r                              eltwise_chain Mul(bcast col)
// The window base row of each query tile depends on the chunk (device data): the reader computes it and this
// kernel reads it once with ckernel::read_tile_value (no kernel_lib helper reads a scalar from a CB) before
// compute_kernel_hw_startup, as the sdpa kernels do.
// Caller-owned CB operations around helpers, each allowed by the helper's header:
//   cb_k / cb_v: in1 policy NoWaitNoPop ("caller manages in1 lifecycle"): waited cumulatively, popped at the end;
//   cb_q: in0 policy WaitAndRetainOnLastBlock (5 calls share one Q), popped after the 5th call;
//   cb_p: pv pops the 5 probability tiles; the 6th (sink column, only needed by the row sum) is popped here;
//   cb_mask: held across the heads of a query tile (chain WaitPolicy::Upfront, PopPolicy::None), popped here.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/recip.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"

namespace {
struct RowBase {
    uint32_t off;
    ALWI uint32_t operator()(uint32_t) const { return off; }
};
constexpr uint32_t MAX_BAND = 32;
}  // namespace

void kernel_main() {
    using namespace compute_kernel_lib;
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_mask = get_compile_time_arg_val(3);
    constexpr uint32_t cb_col0 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sink_in = get_compile_time_arg_val(5);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(6);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(7);
    constexpr uint32_t cb_sinkt = get_compile_time_arg_val(8);
    constexpr uint32_t cb_s = get_compile_time_arg_val(9);
    constexpr uint32_t cb_sm = get_compile_time_arg_val(10);
    constexpr uint32_t cb_max = get_compile_time_arg_val(11);
    constexpr uint32_t cb_p = get_compile_time_arg_val(12);
    constexpr uint32_t cb_rsum = get_compile_time_arg_val(13);
    constexpr uint32_t cb_o = get_compile_time_arg_val(14);
    constexpr uint32_t cb_out = get_compile_time_arg_val(15);
    constexpr uint32_t heads_per_core = get_compile_time_arg_val(16);
    constexpr uint32_t d_t = get_compile_time_arg_val(17);
    constexpr uint32_t v_t = get_compile_time_arg_val(18);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(19);
    constexpr uint32_t inv_scale_bits = get_compile_time_arg_val(20);
    constexpr uint32_t win = 5;  // key tiles per query tile: 4 halo rows + the diagonal

    const uint32_t band = get_arg_val<uint32_t>(0);

    // ---- per-query-tile window base rows (device-derived), read before hw startup ----
    uint32_t base[MAX_BAND];
    {
        DataflowBuffer meta(cb_meta);
        meta.wait_front(1);
        for (uint32_t i = 0; i < band; ++i) {
            base[i] = ckernel::read_tile_value(cb_meta, 0, i);
        }
        meta.pop_front(1);
    }

    DataflowBuffer q_buf(cb_q), k_buf(cb_k), v_buf(cb_v), mask_buf(cb_mask), col0_buf(cb_col0);
    DataflowBuffer sink_in_buf(cb_sink_in), scaler_buf(cb_scaler), sinkt_buf(cb_sinkt), s_buf(cb_s);
    DataflowBuffer sm_buf(cb_sm), max_buf(cb_max), p_buf(cb_p), rsum_buf(cb_rsum), o_buf(cb_o), out_buf(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);

    // ---- sink tiles of this core's heads: (col0 mask + sink_h) / scale -> sink at col 0, -inf elsewhere ----
    eltwise_chain(
        IterationShape::tiles(heads_per_core),
        BinaryFpu<
            BinaryFpuOp::Add,
            input(cb_col0, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Scalar),
            input(cb_sink_in, BroadcastDim::Scalar)>{col0_buf, sink_in_buf},
        MulUnary<>{inv_scale_bits},
        PackTile<output(cb_sinkt)>{sinkt_buf});
    sinkt_buf.wait_front(heads_per_core);

    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        k_buf.wait_front((b + win) * d_t);
        v_buf.wait_front((b + win) * v_t);
        for (uint32_t hh = 0; hh < heads_per_core; ++hh) {
            // qk: 5 score tiles, one window row each (in1 = transposed K row, addressed by base offset)
            for (uint32_t j = 0; j < win; ++j) {
                matmul_block<
                    true,
                    false,
                    LastBlockTarget::Out,
                    OutputCBLayout::SubblockMajor,
                    matmul_config::InitMode::Short,
                    InputPolicy::WaitAndRetainOnLastBlock,
                    InputPolicy::NoWaitNoPop,
                    NoPostCompute,
                    NoPreKBlock,
                    NoPostKBlock,
                    0,
                    NoKBlockInnerDimFn,
                    NoIn0Source,
                    RowBase>(
                    q_buf,
                    k_buf,
                    s_buf,
                    s_buf,
                    MatmulBlockShape::of(1, 1, 1, 1, d_t, 1),
                    {},
                    {},
                    1,
                    0,
                    {},
                    {},
                    {},
                    RowBase{(b + j) * d_t});
            }
            q_buf.pop_front(d_t);

            // mask + sink column
            eltwise_chain(
                IterationShape::tiles(win),
                BinaryFpu<
                    BinaryFpuOp::Add,
                    input(cb_s),
                    input(cb_mask, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block)>{s_buf, mask_buf},
                PackTile<output(cb_sm)>{sm_buf});
            eltwise_chain(
                IterationShape::one_tile(),
                CopyTile<input(
                    cb_sinkt,
                    WaitPolicy::None,
                    PopPolicy::None,
                    InputTileMapping::Scalar,
                    DataFormatReconfig::Enabled,
                    TileAddressing::Offset)>{sinkt_buf, hh},
                PackTile<output(cb_sm)>{sm_buf});

            // max
            reduce<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_sm, cb_scaler, cb_max, ReduceInputPolicy::WaitUpfrontNoPop>(
                sm_buf, scaler_buf, max_buf, ReduceInputBlockShape::row(win + 1));

            // exp(scale * (S - m))
            eltwise_chain(
                IterationShape::tiles(win + 1),
                BinaryFpu<
                    BinaryFpuOp::Sub,
                    input(cb_sm, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                    input(cb_max, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Scalar)>{
                    sm_buf, max_buf},
                MulUnary<>{scale_bits},
                Exp<>{},
                PackTile<output(cb_p)>{p_buf});

            // 1 / row sum (the sink column included)
            reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_p, cb_scaler, cb_rsum, ReduceInputPolicy::WaitUpfrontNoPop>(
                p_buf,
                scaler_buf,
                rsum_buf,
                ReduceInputBlockShape::row(win + 1),
                ReduceInputMemoryLayout::contiguous(),
                NoAccumulation{},
                [](uint32_t dst_idx) {
                    recip_tile_init();
                    recip_tile(dst_idx);
                });

            // pv: O = P[0..4] V_window
            matmul_block<
                false,
                false,
                LastBlockTarget::Out,
                OutputCBLayout::SubblockMajor,
                matmul_config::InitMode::Short,
                InputPolicy::WaitAndPopPerKBlock,
                InputPolicy::NoWaitNoPop,
                NoPostCompute,
                NoPreKBlock,
                NoPostKBlock,
                0,
                NoKBlockInnerDimFn,
                NoIn0Source,
                RowBase>(
                p_buf,
                v_buf,
                o_buf,
                o_buf,
                MatmulBlockShape::of(1, 1, 1, v_t, win, 1),
                {},
                {},
                v_t,
                0,
                {},
                {},
                {},
                RowBase{b * v_t});
            p_buf.pop_front(1);  // the sink column tile

            // normalize -> bf16 out
            eltwise_chain(
                IterationShape::tiles(v_t),
                BinaryFpu<
                    BinaryFpuOp::Mul,
                    input(cb_o),
                    input(cb_rsum, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Scalar)>{
                    o_buf, rsum_buf},
                PackTile<output(cb_out)>{out_buf});
        }
        mask_buf.pop_front(win);
    }
    if (band > 0) {
        const uint32_t rows = base[band - 1] + win;
        k_buf.pop_front(rows * d_t);
        v_buf.pop_front(rows * v_t);
    }
    sinkt_buf.pop_front(heads_per_core);
}
