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
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

// ---- softmax_pass_fusion bench variants (perf_experiments/softmax_pass_fusion; never in the real op) ----
//   SPF_SUM_SEED  : the exp'd sink column (value at col 0, 0 elsewhere = already a REDUCE_ROW-shaped tile) is the
//                   Accumulate seed of the P row-sum directly; the separate sink reduce pass is dropped.
//   SPF_SINK_C    : (needs SUM_SEED) the sink chain's MulUnary + Exp run on faces 0 / 2 only (VectorMode::C): only
//                   column 0 of the sink tile is live.
//   SPF_NORM_PV   : the 1/sum normalisation runs in DEST inside the PV matmul (post_compute: dest-reuse multiply
//                   with a column-broadcast rsum tile), the PV packs bf16 straight to cb_out; cb_o pass removed.
//                   RAW LLK (llk_unpack_A / llk_math_eltwise_binary with BroadcastType::COL + DEST_TO_SRCA):
//                   neither the compute API ({add,sub,mul}_reuse_dest_tiles has no broadcast) nor kernel_lib
//                   (DestReuseBinary has no broadcast; matmul_block's PostComputeFn is a raw hook) can express a
//                   dest-reuse multiply by a column-broadcast tile -- a capability gap, not ergonomics.
//   SPF_MASK_QK   : the mask add runs in DEST inside the QK matmul (post_compute: add_reuse_dest_tiles), the QK packs
//                   straight into cb_sm at row stride 6 (sink column copied in before); the S -> SM pass is removed.
//                   Key columns whose mask is all-zero (columns 1..3 unless the reader flags a FULL mask) skip it.
//   SPF_EXP_SCALE : PRECISION-TRADE OPTION ONLY: the scale is folded into exp_tile's SCALE_EN multiply, which takes a
//                   bf16 scale (inexact for 192^-0.5); the MulUnary pass is dropped.

namespace {
struct RowBase {
    uint32_t off;
    ALWI uint32_t operator()(uint32_t) const { return off; }
};
constexpr uint32_t MAX_BAND = 32;

// sink-column elements on faces 0 / 2 only (SPF_SINK_C)
template <compute_kernel_lib::Dst Slot = compute_kernel_lib::Dst::D0>
struct MulUnaryC : compute_kernel_lib::UnaryOp<MulUnaryC<Slot>, Slot> {
    uint32_t scalar;
    static ALWI void init() { binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t, uint32_t slot_offset) const {
        mul_unary_tile(compute_kernel_lib::to_u32(Slot) + slot_offset, scalar, VectorMode::C);
    }
};
template <compute_kernel_lib::Dst Slot = compute_kernel_lib::Dst::D0>
struct ExpC : compute_kernel_lib::UnaryOp<ExpC<Slot>, Slot> {
    static ALWI void init() { exp_tile_init<false>(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        exp_tile<false>(compute_kernel_lib::to_u32(Slot) + slot_offset, VectorMode::C);
    }
};
// exp(scale_bf16 * x) (SPF_EXP_SCALE, precision-trade option)
template <uint32_t ScaleBits, compute_kernel_lib::Dst Slot = compute_kernel_lib::Dst::D0>
struct ExpScaled : compute_kernel_lib::UnaryOp<ExpScaled<ScaleBits, Slot>, Slot> {
    static constexpr uint16_t bf16 = static_cast<uint16_t>((ScaleBits + 0x7FFFu + ((ScaleBits >> 16) & 1u)) >> 16);
    static ALWI void init() { exp_tile_init<false>(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        exp_tile<false, true>(compute_kernel_lib::to_u32(Slot) + slot_offset, VectorMode::RC, bf16);
    }
};

// PV post_compute (SPF_NORM_PV): DEST[0..n) *= rsum[head] (column broadcast), then restore the PV matmul state.
template <uint32_t cb_p, uint32_t cb_v, uint32_t cb_rsum, uint32_t v_t, uint32_t win>
struct NormInDest {
    uint32_t head = 0;
    ALWI void operator()(uint32_t n) {
        reconfig_data_format_srca(cb_v, cb_rsum);  // DEST -> SrcA moves at the fp32 (tf32) SrcA format
        UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0, 0, cb_rsum)));
        MATH((llk_math_eltwise_binary_init<
              EltwiseBinaryType::ELWMUL,
              BroadcastType::COL,
              MATH_FIDELITY,
              EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rsum, cb_rsum, 0)));
        for (uint32_t i = 0; i < n; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rsum, head)));
            MATH((llk_math_eltwise_binary<
                  EltwiseBinaryType::ELWMUL,
                  BroadcastType::COL,
                  DST_ACCUM_MODE,
                  MATH_FIDELITY,
                  EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rsum, cb_rsum, i, true)));
        }
        ++head;
        reconfig_data_format_srca(cb_rsum, cb_v);
        ckernel::matmul_block_init(cb_p, cb_v, false, v_t, 1, win);
    }
};

// QK post_compute (SPF_MASK_QK): DEST[0..hb) (heads at key column n) += mask[n], then restore the QK matmul state.
template <uint32_t cb_q, uint32_t cb_k, uint32_t cb_mask, uint32_t cb_sm, uint32_t hb, uint32_t d_t>
struct MaskInDest {
    uint32_t col = 0;
    uint32_t live = 0x1F;  // bit n: key column n has a non-zero mask
    ALWI void operator()(uint32_t n) {
        if ((live >> col) & 1u) {
            reconfig_data_format_srca(cb_k, cb_sm);  // DEST -> SrcA at the fp32 (tf32) SrcA format
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mask);
            for (uint32_t i = 0; i < n; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mask, col, i);
            }
            reconfig_data_format_srca(cb_sm, cb_k);
            ckernel::matmul_block_init(cb_q, cb_k, true, 1, hb, d_t);
        }
        ++col;
    }
};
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
#if defined(SPF_MASK_QK)
    uint32_t mlive[MAX_BAND];
#endif
    {
        DataflowBuffer meta(cb_meta);
        meta.wait_front(1);
        for (uint32_t i = 0; i < band; ++i) {
            base[i] = ckernel::read_tile_value(cb_meta, 0, i);
#if defined(SPF_MASK_QK)
            mlive[i] = ckernel::read_tile_value(cb_meta, 0, band + i);
#endif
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
            v_buf.wait_front((b + win) * v_t);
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
#if defined(SPF_MASK_QK) && !defined(SWA_ABL_SOFTMAX)
            {
                MaybeDeviceZoneScope("C-QK");
                // sink column first (positions h * wcol + win of the not-yet-pushed SM block), then QK + mask in DEST
                // packed at row stride wcol; the matmul's own row-group reserve / push covers all hb * wcol tiles
                mask_buf.wait_front(win);
                sm_buf.reserve_back(hb * wcol);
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
                using MaskFn = MaskInDest<cb_q, cb_k, cb_mask, cb_sm, hb, d_t>;
                MaskFn mfn{};
                mfn.live = mlive[i];
                matmul_block<
                    true,
                    false,
                    LastBlockTarget::Out,
                    OutputCBLayout::TileRowMajor,
                    matmul_config::InitMode::Short,
                    InputPolicy::WaitAndPopPerKBlock,
                    InputPolicy::NoWaitNoPop,
                    MaskFn,
                    NoPreKBlock,
                    NoPostKBlock,
                    0,
                    NoKBlockInnerDimFn,
                    NoIn0Source,
                    RowBase>(
                    q_buf,
                    k_buf,
                    sm_buf,
                    sm_buf,
                    MatmulBlockShape::of(1, win, hb, 1, d_t, 1),
                    mfn,
                    {},
                    r_max,
                    wcol,
                    {},
                    {},
                    {},
                    RowBase{b});
            }
#else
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
#endif
#if !defined(SWA_ABL_SOFTMAX)
#if !defined(SPF_MASK_QK)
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
#endif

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
#if defined(SPF_EXP_SCALE)
                    ExpScaled<scale_bits>{},
#else
                    MulUnary<>{scale_bits},
#if !defined(SWA_ABL_EXP)
                    Exp<>{},
#endif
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
#if defined(SPF_EXP_SCALE)
                    ExpScaled<scale_bits>{},
#elif defined(SPF_SINK_C)
                    MulUnaryC<>{{}, scale_bits},
                    ExpC<>{},
#else
                    MulUnary<>{scale_bits},
#if !defined(SWA_ABL_EXP)
                    Exp<>{},
#endif
#endif
                    PackTile<output(cb_psink)>{psink_buf});
                sm_buf.pop_front(hb * wcol);
            }

            // 1 / (row sum of P + the sink term): the sink column seeds the accumulator, P accumulates onto it
            {
                MaybeDeviceZoneScope("C-SUM");
#if defined(SPF_SUM_SEED)
                auto& seed_buf = psink_buf;  // exp'd sink column: already col-0 shaped, seeds the row sum directly
#else
                reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_psink, cb_scaler, cb_acc>(
                    psink_buf, scaler_buf, acc_buf, ReduceInputBlockShape::of(hb, 1));
                auto& seed_buf = acc_buf;
#endif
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
                    Accumulate(seed_buf, 1),
                    [](uint32_t dst_idx) {
                        recip_tile_init();
                        recip_tile(dst_idx);
                    });
            }
#endif

#if defined(SPF_NORM_PV) && !defined(SWA_ABL_SOFTMAX)
            // pv + norm in DEST -> bf16 out, [hb x v_t] in head order (SubblockMajor, subblock = one head row)
            {
                MaybeDeviceZoneScope("C-PV");
                rsum_buf.wait_front(hb);
                using NormFn = NormInDest<cb_p, cb_v, cb_rsum, v_t, win>;
                matmul_block<
                    false,
                    false,
                    LastBlockTarget::Out,
                    OutputCBLayout::SubblockMajor,
                    matmul_config::InitMode::Short,
                    InputPolicy::WaitAndPopPerKBlock,
                    InputPolicy::NoWaitNoPop,
                    NormFn,
                    NoPreKBlock,
                    NoPostKBlock,
                    0,
                    NoKBlockInnerDimFn,
                    NoIn0Source,
                    RowBase>(
                    p_buf,
                    v_buf,
                    out_buf,
                    out_buf,
                    MatmulBlockShape::of(hb, 1, 1, v_t, win, 1),
                    NormFn{},
                    {},
                    v_t,
                    0,
                    {},
                    {},
                    {},
                    RowBase{b * v_t});
                rsum_buf.pop_front(hb);
            }
#else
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
#endif
        }
        mask_buf.wait_front(win);  // no-op when a mask chain already waited; keeps the ablation stubs' pop legal
        mask_buf.pop_front(win);
    }
    if (band > 0) {
        const uint32_t rows = base[band - 1] + win;
        k_buf.pop_front(rows * d_t);
        v_buf.pop_front(rows * v_t);
    }
    sinkt_buf.pop_front(heads_per_core);
}
