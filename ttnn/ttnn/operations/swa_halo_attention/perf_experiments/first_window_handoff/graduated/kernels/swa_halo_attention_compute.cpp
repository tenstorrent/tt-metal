// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker compute. Per query tile and head block (HB heads that share the kv window), on [HB x 5]
// blocks of the 5 key tiles. The per-head sink logit rides in column 0 of key tile 0 (Perf 1, sink_in_dead_col): that
// key (position p0 - 128) is outside the window of every row of the query tile, so the FIRST / FULL mask the reader
// would select for key tile 0 kills column 0 on every path, and the column is free for the sink.
//   qk   : S[HB x 5] = Q[HB x 6] K_w^T          one matmul_block (in1 = the resident K rows, stored [dt][row] so
//                                                 the window is a base offset; transposed tiles), TileRowMajor out
//   mask : SM[:, 1..4] = S + M                    (mask row shared by the heads: zero / diag / full -inf)
//          SM[:, 0]    = S * Z + msink[type][h]   Z zeroes column 0; msink = FIRST0 / FULL0 (col 0 = 0) + sink_h /
//                                                 scale at column 0 (built once per head at startup)
//   max  : m = rowmax(SM)                         reduce MAX ROW (includes the sink)
//   exp  : P = exp(scale (SM - m))                eltwise_chain Sub(bcast col) -> ScaledExpNonPos (one SFPU pass,
//                                                 swa_exp_nonpos.hpp: fp32 scale folded, argument <= 0)
//   sum  : r = 1 / rowsum(P)                      reduce SUM ROW + recip post-op (the sink term is P's column 0)
//   zero : P[:, 0] column 0 -> 0                  so the sink weight does not reach PV (raw LLK, see C-ZERO)
//   pv   : O[HB x 4] = P V_w                      one matmul_block (in1 = the resident V rows, base offset)
//   norm : out = O * r                            eltwise_chain Mul(bcast col)
// The window base row of each query tile depends on the chunk (device data): the reader computes it and this kernel
// reads it once with ckernel::read_tile_value (no kernel_lib helper reads a scalar from a CB) before
// compute_kernel_hw_startup, as the sdpa kernels do.
// Caller-owned CB operations around helpers, each allowed by the helper's header:
//   cb_k / cb_v: in1 policy NoWaitNoPop ("caller manages in1 lifecycle"): waited cumulatively (K before QK, V before
//   PV: the reader streams V last), popped at the end;
//   cb_sm: written by two chains at strided positions (TileAddressing::Strided requires caller reserve / push);
//   cb_col0 / cb_sinkt / cb_psink: resident, popped at the end.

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
#include "swa_exp_nonpos.hpp"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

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
    constexpr uint32_t win = 5;  // key tiles per query tile
    constexpr uint32_t num_blocks = heads_per_core / hb;
    static_assert(heads_per_core % hb == 0, "head blocks tile the core's heads");

    const uint32_t band = get_arg_val<uint32_t>(0);

    // ---- per-query-tile window base rows (device-derived), read before hw startup ----
    uint32_t base[MAX_BAND];
    [[maybe_unused]] uint32_t full0_bits = 0;
    {
        DataflowBuffer meta(cb_meta);
        meta.wait_front(1);
        for (uint32_t i = 0; i < band; ++i) {
            base[i] = ckernel::read_tile_value(cb_meta, 0, i);
            full0_bits |= (base[i] >> 31) << i;  // key tile 0 lies before position 0 (FULL0 instead of FIRST0)
            base[i] &= 0x7FFFFFFFu;
        }
        meta.pop_front(1);
    }

    DataflowBuffer q_buf(cb_q), k_buf(cb_k), v_buf(cb_v), mask_buf(cb_mask), col0_buf(cb_col0);
    DataflowBuffer sink_in_buf(cb_sink_in), scaler_buf(cb_scaler), sinkt_buf(cb_sinkt), s_buf(cb_s);
    DataflowBuffer sm_buf(cb_sm), max_buf(cb_max), p_buf(cb_p), rsum_buf(cb_rsum), o_buf(cb_o), out_buf(cb_out);
    DataflowBuffer psink_buf(cb_psink);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);

    // ---- sink0 tiles: E0 (1 at col 0, 0 elsewhere) * sink_h / scale -> sink/scale at col 0, 0 elsewhere ----
    col0_buf.wait_front(2);  // [E0, Z]: Z (0 at col 0, 1 elsewhere) stays resident
    eltwise_chain(
        IterationShape::tiles(heads_per_core),
        BinaryFpu<
            BinaryFpuOp::Mul,
            input(cb_col0, WaitPolicy::None, PopPolicy::None, InputTileMapping::Scalar),
            input(cb_sink_in, BroadcastDim::Scalar)>{col0_buf, sink_in_buf},
        MulUnary<>{inv_scale_bits},
        PackTile<output(cb_sinkt)>{sinkt_buf});
    sinkt_buf.wait_front(heads_per_core);
    // msink[type][h] = M0_type (FIRST0 / FULL0, col 0 = 0) + sink0_h: key tile 0's whole additive term, per head
    col0_buf.wait_front(4);
    eltwise_chain(
        IterationShape::grid(2, heads_per_core),
        BinaryFpu<
            BinaryFpuOp::Add,
            input(
                cb_col0,
                WaitPolicy::None,
                PopPolicy::None,
                InputTileMapping::Col,
                DataFormatReconfig::Enabled,
                TileAddressing::Offset),
            input(cb_sinkt, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row)>{col0_buf, sinkt_buf, 2u},
        PackTile<output(cb_psink)>{psink_buf});
    psink_buf.wait_front(2 * heads_per_core);

    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        {
            MaybeDeviceZoneScope("C-WAIT-K");
            k_buf.wait_front((b + win) * d_t);  // V is waited right before PV (the reader streams it last)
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
            // ---- variant deadcol: the sink rides in column 0 of key tile 0 (key p0-128, -inf for every row under
            // the FIRST / FULL mask the reader always selects for j = 0) ----
            {
                MaybeDeviceZoneScope("C-MASK");
                s_buf.wait_front(hb * win);
                mask_buf.wait_front(win);
                sm_buf.reserve_back(hb * win);
                // key tiles 1..4: S + M
                eltwise_chain(
                    IterationShape::grid(hb, win - 1),
                    BinaryFpu<
                        BinaryFpuOp::Add,
                        input(
                            cb_s,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided),
                        input(
                            cb_mask,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Row,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset)>{s_buf, mask_buf, StridedTileRange{1, win}, 1u},
                    PackTile<output(
                        cb_sm,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sm_buf, StridedTileRange{1, win}});
                // key tile 0: S * Z (col 0 -> 0) + M0 (col 0 = 0 variant of FIRST / FULL) + sink0_h (sink/scale at col
                // 0)
                eltwise_chain(
                    IterationShape::grid(hb, 1),
                    BinaryFpu<
                        BinaryFpuOp::Mul,
                        input(
                            cb_s,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided),
                        input(
                            cb_col0,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Scalar,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset)>{s_buf, col0_buf, StridedTileRange{0, win}, 1u},
                    DestReuseBinary<
                        BinaryFpuOp::Add,
                        input(
                            cb_psink,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Col,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided),
                        DestReuseType::DEST_TO_SRCA>{
                        psink_buf, StridedTileRange{((full0_bits >> i) & 1u) * heads_per_core + blk * hb, 1}},
                    PackTile<output(
                        cb_sm,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sm_buf, StridedTileRange{0, win}});
                sm_buf.push_back(hb * win);
                s_buf.pop_front(hb * win);
            }
            {
                MaybeDeviceZoneScope("C-MAX");
                reduce<
                    PoolType::MAX,
                    ReduceDim::REDUCE_ROW,
                    cb_sm,
                    cb_scaler,
                    cb_max,
                    ReduceInputPolicy::WaitUpfrontNoPop>(
                    sm_buf, scaler_buf, max_buf, ReduceInputBlockShape::of(hb, win));
            }
            {
                MaybeDeviceZoneScope("C-EXP");
                eltwise_chain(
                    IterationShape::grid(hb, win),
                    BinaryFpu<
                        BinaryFpuOp::Sub,
                        input(cb_sm, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        input(cb_max, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col)>{
                        sm_buf, max_buf},
#if !defined(SWA_ABL_EXP)
                    ScaledExpNonPos<scale_bits>{},  // exp(scale * x), one SFPU pass (swa_exp_nonpos.hpp)
#else
                    MulUnary<>{scale_bits},
#endif
                    PackTile<output(cb_p)>{p_buf});
                sm_buf.pop_front(hb * win);
            }
            {
                MaybeDeviceZoneScope("C-SUM");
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
                    NoAccumulation{},
                    [](uint32_t dst_idx) {
                        recip_tile_init();
                        recip_tile(dst_idx);
                    });
            }
            // RAW LLK (bypasses eltwise_chain): zero column 0 of P's key tile 0 in place, so the sink weight does
            // not reach the PV matmul (it would weight key row p0-128). cb_p holds exactly hb * win pages, so after
            // its push the write pointer is back on the front tile; the pop / reserve / push round trip orders
            // the in-place packs before the PV unpack (the chain has no in-place pack-to-front form).
            {
                MaybeDeviceZoneScope("C-ZERO");
                static_assert(hb <= 4, "the in-place zero holds hb tiles in one fp32 half-sync DEST window");
                reconfig_data_format(cb_p, cb_col0);
                pack_reconfig_data_format(cb_p);
                mul_init(cb_p, cb_col0, false);
                tile_regs_acquire();
                for (uint32_t h = 0; h < hb; ++h) {
                    mul_tiles(cb_p, cb_col0, h * win, 1, h);
                }
                tile_regs_commit();
                p_buf.pop_front(hb * win);
                p_buf.reserve_back(hb * win);
                tile_regs_wait();
                for (uint32_t h = 0; h < hb; ++h) {
                    pack_tile<true>(h, cb_p, h * win);
                }
                tile_regs_release();
                p_buf.push_back(hb * win);
            }
#endif

            {
                MaybeDeviceZoneScope("C-WAIT-V");
                v_buf.wait_front((b + win) * v_t);
            }
            // pv: O[hb x v_t] = P V_window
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
        v_buf.wait_front(rows * v_t);  // no-op after the last PV wait; keeps the compute-ablation stub's pop legal
        k_buf.pop_front(rows * d_t);
        v_buf.pop_front(rows * v_t);
    }
    sinkt_buf.pop_front(heads_per_core);
    psink_buf.pop_front(2 * heads_per_core);
    col0_buf.pop_front(4);
}
