// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker compute. Per query tile and head block (HB heads that share the kv window), all through
// kernel_lib helpers, on [HB x 6] blocks (5 key tiles + the sink column):
//   qk   : S[HB x 5] = Q[HB x 6] K_w^T          one matmul_block (in1 = the resident K rows, stored [dt][row] so
//                                                 the window is a base offset; transposed tiles), TileRowMajor out
//   mask : SM[:, 0..4] = S + M (mask row shared by the heads; first / zero / diag / full -inf)
//          SM[:, 5]    = this head's sink tile (sink / scale at col 0, -inf elsewhere)
//   max  : m = rowmax(SM)                         reduce MAX ROW
//   exp  : P = exp(scale (SM - m))                eltwise_chain Sub(bcast col) -> MulUnary -> Exp; the 5 key
//                                                 columns to cb_p, the sink column to cb_psink
//   sum  : r = 1 / (rowsum(P) + P_sink)           reduce SUM ROW of the sink column, accumulated by the reduce of P
//   pv   : O[HB x 4] = P V_w                      one matmul_block (in1 = the resident V rows, base offset)
//   norm : out = O * r                            eltwise_chain Mul(bcast col)
// The window base row of each query tile depends on the chunk (device data): the reader computes it and this kernel
// reads it once with ckernel::read_tile_value (no kernel_lib helper reads a scalar from a CB) before
// compute_kernel_hw_startup, as the sdpa kernels do.
// Caller-owned CB operations around helpers, each allowed by the helper's header:
//   cb_k / cb_v: in1 policy NoWaitNoPop ("caller manages in1 lifecycle"): waited cumulatively, popped at the end;
//   cb_sm: written by two chains at strided positions (TileAddressing::Strided requires caller reserve / push);
//   cb_sm: read strided by the two exp chains (caller-managed: waited by the max reduce), popped here;
//   cb_sinkt: resident, popped at the end.

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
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
    DeviceZoneScopedN("SWA-COMPUTE");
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
    constexpr uint32_t r_max = get_compile_time_arg_val(21);  // K row stride: K tile (row, dt) at dt * r_max + row
    constexpr uint32_t hb = get_compile_time_arg_val(22);     // heads per block (matmul M)
    constexpr uint32_t cb_psink = get_compile_time_arg_val(23);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(24);
    constexpr uint32_t win = 5;         // key tiles per query tile
    constexpr uint32_t wcol = win + 1;  // + the sink column
    constexpr uint32_t num_blocks = heads_per_core / hb;
    static_assert(heads_per_core % hb == 0, "head blocks tile the core's heads");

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
    DataflowBuffer psink_buf(cb_psink), acc_buf(cb_acc);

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
        {
            MaybeDeviceZoneScope("C-WAIT-KV");
            k_buf.wait_front((b + win) * d_t);
#if !defined(SCF_KFIRST)
            v_buf.wait_front((b + win) * v_t);
#endif
        }
        for (uint32_t blk = 0; blk < num_blocks; ++blk) {
            {
                MaybeDeviceZoneScope("C-WAIT-Q");
                q_buf.wait_front(hb * d_t);
            }
#if defined(SWA_ABL_COMPUTE)
            // ablation: compute payload stubbed, CB protocol kept
            q_buf.pop_front(hb * d_t);
            out_buf.reserve_back(hb * v_t);
            out_buf.push_back(hb * v_t);
            continue;
#endif
            MaybeDeviceZoneScope("C-BLOCK");
            // qk: S[hb x win], one call; in1 tile (kt = dt, nt = key row) at b + dt * r_max + nt
            {
                MaybeDeviceZoneScope("C-QK");
                matmul_block<
                    true,
                    false,
                    LastBlockTarget::Out,
                    OutputCBLayout::TileRowMajor,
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
                    q_buf,
                    k_buf,
                    s_buf,
                    s_buf,
                    MatmulBlockShape::of(1, win, hb, 1, d_t, 1),
                    {},
                    {},
                    r_max,
                    win,
                    {},
                    {},
                    {},
                    RowBase{b});
            }
#if !defined(SWA_ABL_SOFTMAX)
            // mask (the query tile's mask row, shared by the heads) -> SM[:, 0..4]; sink column -> SM[:, 5]
            {
                MaybeDeviceZoneScope("C-MASK");
                sm_buf.reserve_back(hb * wcol);
                eltwise_chain(
                    IterationShape::grid(hb, win),
                    BinaryFpu<
                        BinaryFpuOp::Add,
                        input(cb_s, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                        input(cb_mask, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row)>{s_buf, mask_buf},
                    PackTile<output(
                        cb_sm,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sm_buf, StridedTileRange{0, wcol}});
                eltwise_chain(
                    IterationShape::grid(hb, 1),
                    CopyTile<input(
                        cb_sinkt,
                        WaitPolicy::None,
                        PopPolicy::None,
                        InputTileMapping::Col,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sinkt_buf, StridedTileRange{blk * hb, 1}},
                    PackTile<output(
                        cb_sm,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sm_buf, StridedTileRange{win, wcol}});
                sm_buf.push_back(hb * wcol);
            }

            // max
            {
                MaybeDeviceZoneScope("C-MAX");
                reduce<
                    PoolType::MAX,
                    ReduceDim::REDUCE_ROW,
                    cb_sm,
                    cb_scaler,
                    cb_max,
                    ReduceInputPolicy::WaitUpfrontNoPop>(
                    sm_buf, scaler_buf, max_buf, ReduceInputBlockShape::of(hb, wcol));
            }

            // exp(scale * (SM - m)): the 5 key columns -> cb_p (contiguous [hb x win], the pv in0), the sink
            // column -> cb_psink (only the row sum needs it)
            {
                MaybeDeviceZoneScope("C-EXP");
                eltwise_chain(
                    IterationShape::grid(hb, win),
                    BinaryFpu<
                        BinaryFpuOp::Sub,
                        input(
                            cb_sm,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided),
                        input(cb_max, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col)>{
                        sm_buf, max_buf, StridedTileRange{0, wcol}},
                    MulUnary<>{scale_bits},
#if !defined(SWA_ABL_EXP)
                    Exp<>{},
#endif
                    PackTile<output(cb_p)>{p_buf});
                eltwise_chain(
                    IterationShape::grid(hb, 1),
                    BinaryFpu<
                        BinaryFpuOp::Sub,
                        input(
                            cb_sm,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided),
                        input(cb_max, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col)>{
                        sm_buf, max_buf, StridedTileRange{win, wcol}},
                    MulUnary<>{scale_bits},
#if !defined(SWA_ABL_EXP)
                    Exp<>{},
#endif
                    PackTile<output(cb_psink)>{psink_buf});
                sm_buf.pop_front(hb * wcol);
            }

            // 1 / (row sum of P + the sink term): the sink column seeds the accumulator, P accumulates onto it
            {
                MaybeDeviceZoneScope("C-SUM");
                reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_psink, cb_scaler, cb_acc>(
                    psink_buf, scaler_buf, acc_buf, ReduceInputBlockShape::of(hb, 1));
                reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_ROW,
                    cb_p,
                    cb_scaler,
                    cb_rsum,
                    ReduceInputPolicy::WaitUpfrontNoPop>(
                    p_buf,
                    scaler_buf,
                    rsum_buf,
                    ReduceInputBlockShape::of(hb, win),
                    ReduceInputMemoryLayout::contiguous(),
                    Accumulate(acc_buf, 1),
                    [](uint32_t dst_idx) {
                        recip_tile_init();
                        recip_tile(dst_idx);
                    });
            }
#endif

            // pv: O[hb x v_t] = P V_window
#if defined(SCF_KFIRST)
            {
                // critical-first: V is only needed here (the reader streams it after K, q and the masks)
                MaybeDeviceZoneScope("C-WAIT-V");
                v_buf.wait_front((b + win) * v_t);
            }
#endif
            {
                MaybeDeviceZoneScope("C-PV");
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
#if defined(SWA_ABL_SOFTMAX)
                    s_buf,
#else
                    p_buf,
#endif
                    v_buf,
                    o_buf,
                    o_buf,
                    MatmulBlockShape::of(hb, 1, 1, v_t, win, 1),
                    {},
                    {},
                    v_t,
                    0,
                    {},
                    {},
                    {},
                    RowBase{b * v_t});
            }

            // normalize -> bf16 out, [hb x v_t] in head order
            {
                MaybeDeviceZoneScope("C-RES-OUT");
                out_buf.reserve_back(hb * v_t);
            }
            {
                MaybeDeviceZoneScope("C-NORM");
#if defined(SWA_ABL_SOFTMAX)
                eltwise_chain(
                    IterationShape::tiles(hb * v_t), CopyTile<input(cb_o)>{o_buf}, PackTile<output(cb_out)>{out_buf});
#else
                eltwise_chain(
                    IterationShape::grid(hb, v_t),
                    BinaryFpu<
                        BinaryFpuOp::Mul,
                        input(cb_o),
                        input(
                            cb_rsum, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col)>{
                        o_buf, rsum_buf},
                    PackTile<output(cb_out)>{out_buf});
#endif
            }
        }
        mask_buf.wait_front(win);  // no-op when a mask chain already waited; keeps the ablation stubs' pop legal
        mask_buf.pop_front(win);
    }
    if (band > 0) {
        const uint32_t rows = base[band - 1] + win;
#if defined(SCF_KFIRST)
        v_buf.wait_front(rows * v_t);  // (the ablation stub skips the PV wait)
#endif
        k_buf.pop_front(rows * d_t);
        v_buf.pop_front(rows * v_t);
    }
    sinkt_buf.pop_front(heads_per_core);
}
