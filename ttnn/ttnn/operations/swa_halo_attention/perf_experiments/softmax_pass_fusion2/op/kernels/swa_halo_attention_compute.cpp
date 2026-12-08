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
#include "api/compute/matmul.h"

namespace {
struct RowBase {
    uint32_t off;
    ALWI uint32_t operator()(uint32_t) const { return off; }
};
constexpr uint32_t MAX_BAND = 32;

// ---- softmax_pass_fusion2 bench variants (perf_experiments/softmax_pass_fusion2; never in the real op) ----
//   SPF2_MASKQK : the mask add runs in DEST inside the QK matmul (post_compute, dest-reuse add / mul), the QK packs
//                 straight into cb_sm; the S -> SM pass (C-MASK) is gone. Only key columns whose mask is not all
//                 zero are touched: column 0 (sink + FIRST0 / FULL0), column 4 (DIAG), and columns 1..3 only when
//                 key tile 0 lies before position 0 (FULL masks possible).
//   SPF2_KVZERO : the unpack thread zeroes row 0 (key p0-128, the dead sink key) of key tile 0's K and V tiles in
//                 L1 once per query tile (that row is never read again by this core: later windows start past it).
//                 S column 0 is then exactly 0 (key tile 0's mask is a plain add of msink, no S * Z), and the sink
//                 weight in P column 0 multiplies a zero V row (C-ZERO round trip gone).
//   SPF2_SUMMM  : the row sum runs on the matmul engine: rsum = P[h, 0..4] . E0 (E0 = 1 in column 0) accumulated in
//                 DEST, then recip; replaces the REDUCE_ROW SUM pass.
#if defined(SPF2_RECIPC)
#define SPF2_RECIP_MODE VectorMode::C  // faces 0 / 2: columns 0..15, enough for the column-0 broadcast
#else
#define SPF2_RECIP_MODE VectorMode::RC
#endif
#if !defined(SPF2_KVZERO)
constexpr bool SPF2_KVZERO_ON = false;
#endif
#if defined(SPF2_MASKQK)
template <
    uint32_t cb_q,
    uint32_t cb_k,
    uint32_t cb_mask,
    uint32_t cb_col0,
    uint32_t cb_psink,
    uint32_t cb_sm,
    uint32_t hb,
    uint32_t d_t>
struct MaskInDest {
    uint32_t col = 0;
    uint32_t live = 0x11;     // bit n: key column n has a non-zero mask
    uint32_t psink_base = 0;  // cb_psink index of this block's first head
    ALWI void operator()(uint32_t n) {
        if (col == 0) {
            reconfig_data_format_srca(cb_k, cb_sm);  // DEST -> SrcA at the fp32 SrcA format
#if !defined(SPF2_KVZERO)
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_col0);
            for (uint32_t i = 0; i < n; ++i) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_col0, 1, i);  // Z
            }
#endif
            reconfig_data_format_srcb(cb_q, cb_psink);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_psink);
            for (uint32_t i = 0; i < n; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_psink, psink_base + i, i);
            }
            reconfig_data_format_srcb(cb_psink, cb_q);
            reconfig_data_format_srca(cb_sm, cb_k);
            ckernel::matmul_block_init(cb_q, cb_k, true, 1, hb, d_t);
        } else if ((live >> col) & 1u) {
            reconfig_data_format_srca(cb_k, cb_sm);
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
#endif

#if defined(SPF2_KVZERO)
constexpr bool SPF2_KVZERO_ON = true;
// RAW L1 stores on the unpack thread (no API zeroes part of a tile): row 0 of a bf16 32x32 tile = face 0 row 0
// (bytes 0..31) + face 1 row 0 (bytes 512..543). Ordering: the last unpack of this tile (the previous query tile's
// QK / PV) completed before the unpack thread got here (it has since waited on tiles packed from later unpacks);
// the read-back orders the stores before the next unpack.
template <uint32_t cb>
ALWI void zero_tile_row0(uint32_t tile_index) {
    UNPACK({
        volatile uint32_t* t =
            reinterpret_cast<volatile uint32_t*>(ckernel::get_tile_l1_byte_address(get_operand_id(cb), tile_index));
        for (uint32_t j = 0; j < 8; ++j) {
            t[j] = 0;
            t[128 + j] = 0;
        }
        (void)t[128 + 7];
    })
}
#endif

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
    [[maybe_unused]] constexpr uint32_t cb_d = get_compile_time_arg_val(24);
#if defined(SPF2_NORMMM)
    constexpr uint32_t col0_n = 5;  // [E0, Z, FIRST0, FULL0, I]
#else
    constexpr uint32_t col0_n = 4;
#endif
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
    col0_buf.wait_front(col0_n);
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

    [[maybe_unused]] bool k_zeroed = false;  // SPF2_KVEARLY: this query tile's K row 0 was zeroed early
    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        [[maybe_unused]] bool v_zeroed = false;
        {
            MaybeDeviceZoneScope("C-WAIT-K");
            k_buf.wait_front((b + win) * d_t);  // V is waited right before PV (the reader streams it last)
        }
#if defined(SPF2_KVZERO) && !defined(SWA_ABL_COMPUTE)
        if (!k_zeroed) {
            for (uint32_t dt = 0; dt < d_t; ++dt) {
                zero_tile_row0<cb_k>(dt * r_max + b);
            }
        }
        k_zeroed = false;
#endif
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
#if defined(SPF2_MASKQK) && !defined(SWA_ABL_SOFTMAX)
            {
                MaybeDeviceZoneScope("C-QK");
                mask_buf.wait_front(win);
                using MaskFn = MaskInDest<cb_q, cb_k, cb_mask, cb_col0, cb_psink, cb_sm, hb, d_t>;
                MaskFn mfn{};
                mfn.live = ((full0_bits >> i) & 1u) ? 0x1Fu : 0x11u;
                mfn.psink_base = ((full0_bits >> i) & 1u) * heads_per_core + blk * hb;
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
                    win,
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
#if defined(SPF2_MASKIP)
                    sm_buf,
                    sm_buf,
#else
                    s_buf,
                    s_buf,
#endif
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
#if defined(SPF2_MASKIP)
            // RAW compute API (bypasses eltwise_chain: no in-place / pack-to-index form): the QK packed S straight
            // into cb_sm; only the key tiles whose mask is not all zero are fixed up in place: tile 0 (+ msink; K row
            // 0 zeroed, SPF2_KVZERO), tile 4 (+ DIAG), tiles 1..3 only when key tile 0 lies before position 0.
            // cb_sm holds exactly hb * win pages, so after a pop + reserve the pointers are back on the same tiles;
            // a pack to index p only happens after the math consumed p's unpack, so the early pop is safe.
            {
                static_assert(SPF2_KVZERO_ON, "MASKIP needs KVZERO (key tile 0's mask is then a plain add)");
                MaybeDeviceZoneScope("C-MASK");
                const bool full = (full0_bits >> i) & 1u;
                const uint32_t ps = (full ? heads_per_core : 0u) + blk * hb;
                mask_buf.wait_front(win);
                sm_buf.wait_front(hb * win);
                reconfig_data_format(cb_sm, cb_psink);
                pack_reconfig_data_format(cb_sm);
                add_init(cb_sm, cb_psink);
                tile_regs_acquire();
                for (uint32_t h = 0; h < hb; ++h) {
                    add_tiles(cb_sm, cb_psink, h * win, ps + h, h);
                }
                tile_regs_commit();
                sm_buf.pop_front(hb * win);
                sm_buf.reserve_back(hb * win);
                tile_regs_wait();
                for (uint32_t h = 0; h < hb; ++h) {
                    pack_tile<true>(h, cb_sm, h * win);
                }
                tile_regs_release();
                reconfig_data_format_srcb(cb_psink, cb_mask);
                add_init(cb_sm, cb_mask);
                for (uint32_t j = full ? 1u : win - 1; j < win; ++j) {
                    tile_regs_acquire();
                    for (uint32_t h = 0; h < hb; ++h) {
                        add_tiles(cb_sm, cb_mask, h * win + j, j, h);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t h = 0; h < hb; ++h) {
                        pack_tile<true>(h, cb_sm, h * win + j);
                    }
                    tile_regs_release();
                }
                sm_buf.push_back(hb * win);
            }
#elif !defined(SPF2_MASKQK)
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
#if defined(SPF2_KVZERO)
                // key tile 0: S (column 0 exactly 0: K row 0 zeroed) + msink
                eltwise_chain(
                    IterationShape::grid(hb, 1),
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
                            cb_psink,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Col,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided)>{
                        s_buf,
                        psink_buf,
                        StridedTileRange{0, win},
                        StridedTileRange{((full0_bits >> i) & 1u) * heads_per_core + blk * hb, 1}},
                    PackTile<output(
                        cb_sm,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Strided)>{sm_buf, StridedTileRange{0, win}});
#else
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
#endif
                sm_buf.push_back(hb * win);
                s_buf.pop_front(hb * win);
            }
#endif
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
#if defined(SPF2_KVEARLY)
            // The unpack thread zeroes while it waits for the exp output anyway. Safe here: it has passed the exp's
            // wait on cb_max, so every unpack issued before the max (this tile's QK, the previous tile's PV) is done.
            // Only rows already resident: the next tile's key tile 0 when it continues this run (it is this tile's
            // key tile 1), this tile's V row when it continues the previous tile's run.
            if (blk == 0 && i > 0 && b == base[i - 1] + 1) {
                for (uint32_t vt = 0; vt < v_t; ++vt) {
                    zero_tile_row0<cb_v>(b * v_t + vt);
                }
                v_zeroed = true;
            }
            if (blk == num_blocks - 1 && i + 1 < band && base[i + 1] == b + 1) {
                for (uint32_t dt = 0; dt < d_t; ++dt) {
                    zero_tile_row0<cb_k>(dt * r_max + b + 1);
                }
                k_zeroed = true;
            }
#endif
#if defined(SPF2_SUMMM)
            {
                // RAW compute API (bypasses the reduce helper): rsum[h] = sum_k P[h, k] . E0 on the matmul engine
                // (one tile product per key tile, accumulated in DEST), then recip in place.
                MaybeDeviceZoneScope("C-SUM");
                p_buf.wait_front(hb * win);
                rsum_buf.reserve_back(hb);
                reconfig_data_format(cb_col0, cb_p);  // SrcA = in1 (E0), SrcB = in0 (P)
                pack_reconfig_data_format(cb_rsum);
#if defined(SPF2_SUMBLK)
                // one block call per key tile: rt = hb heads (in0 rows at stride win), ct = 1 (E0 reused)
                ckernel::matmul_block_init(cb_p, cb_col0, false, 1, hb, win);
                tile_regs_acquire();
                for (uint32_t k = 0; k < win; ++k) {
                    ckernel::matmul_block(cb_p, cb_col0, k, 0, 0, false, 1, hb, win);
                }
#else
                matmul_init(cb_p, cb_col0, false);
                tile_regs_acquire();
                for (uint32_t h = 0; h < hb; ++h) {
                    for (uint32_t k = 0; k < win; ++k) {
                        matmul_tiles(cb_p, cb_col0, h * win + k, 0, h);
                    }
                }
#endif
                recip_tile_init();
                for (uint32_t h = 0; h < hb; ++h) {
                    recip_tile(h, SPF2_RECIP_MODE);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t h = 0; h < hb; ++h) {
                    pack_tile(h, cb_rsum);
                }
                tile_regs_release();
                rsum_buf.push_back(hb);
            }
#else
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
                        recip_tile(dst_idx, SPF2_RECIP_MODE);  // only column 0 is read (bcast col)
                    });
            }
#endif
            // RAW LLK (bypasses eltwise_chain): zero column 0 of P's key tile 0 in place, so the sink weight does
            // not reach the PV matmul (it would weight key row p0-128). cb_p holds exactly hb * win pages, so after
            // its push the write pointer is back on the front tile; the pop / reserve / push round trip orders
            // the in-place packs before the PV unpack (the chain has no in-place pack-to-front form).
#if !defined(SPF2_KVZERO)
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
#endif

            {
                MaybeDeviceZoneScope("C-WAIT-V");
                v_buf.wait_front((b + win) * v_t);
            }
#if defined(SPF2_KVZERO) && !defined(SWA_ABL_SOFTMAX)
            if (blk == 0 && !v_zeroed) {
                for (uint32_t vt = 0; vt < v_t; ++vt) {
                    zero_tile_row0<cb_v>(b * v_t + vt);
                }
            }
#endif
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
#if defined(SPF2_NORMMM) && !defined(SWA_ABL_SOFTMAX)
                // norm on the matmul engine: out[h] = D_h . O[h, :], D_h = I * (1 / rowsum_h) (column broadcast)
                DataflowBuffer d_buf(cb_d);
                eltwise_chain(
                    IterationShape::tiles(hb),
                    BinaryFpu<
                        BinaryFpuOp::Mul,
                        input(
                            cb_col0,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Scalar,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        input(cb_rsum, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd)>{
                        col0_buf, rsum_buf, 4u},
                    PackTile<output(cb_d)>{d_buf});
                // RAW compute API: per head one block call (rt 1, ct v_t, kt 1), in1 = this head's O row
                d_buf.wait_front(hb);
                o_buf.wait_front(hb * v_t);
                reconfig_data_format(cb_o, cb_d);  // SrcA = in1 (O), SrcB = in0 (D)
                pack_reconfig_data_format(cb_out);
                ckernel::matmul_block_init(cb_d, cb_o, false, v_t, 1, 1);
                for (uint32_t h = 0; h < hb; ++h) {
                    tile_regs_acquire();
                    ckernel::matmul_block(cb_d, cb_o, h, h * v_t, 0, false, v_t, 1, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < v_t; ++t) {
                        pack_tile(t, cb_out);
                    }
                    tile_regs_release();
                }
                out_buf.push_back(hb * v_t);
                d_buf.pop_front(hb);
                o_buf.pop_front(hb * v_t);
#elif defined(SWA_ABL_SOFTMAX)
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
    col0_buf.pop_front(col0_n);
}
