// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker compute. Per query tile and head block (HB heads that share the kv window), on [HB x 5]
// blocks of the 5 key tiles. The per-head sink logit rides in column 0 of key tile 0 (Perf 1, sink_in_dead_col): that
// key (position p0 - 128) is outside the window of every row of the query tile, so the FIRST / FULL mask the reader
// would select for key tile 0 kills column 0 on every path, and the column is free for the sink.
//   kzero: K[p0-128] = 0, V[p0-128] = 0          row 0 of key tile 0's K and V tiles (the dead sink key), zeroed in
//                                                 L1 by the unpack thread once per query tile (see zero_tile_row0):
//                                                 S column 0 is then exactly 0 and the sink weight multiplies a zero V
//                                                 row, so no S * Z and no zeroing of P's column 0
//   qk   : SM[HB x 5] = Q[HB x 6] K_w^T         one matmul_block (in1 = the resident K rows, stored [dt][row] so
//                                                 the window is a base offset; transposed tiles), TileRowMajor out
//   mask : in place on SM, only the key tiles whose mask is not all zero:
//          SM[:, 0] += msink[type][h]            msink = FIRST0 / FULL0 (col 0 = 0) + sink_h / scale at column 0
//          SM[:, 4] += DIAG; SM[:, 1..3] += M    the latter only when key tile 0 lies before position 0 (FULL masks)
//   max  : m = rowmax(SM)                         reduce MAX ROW (includes the sink)
//   exp  : P = exp(scale (SM - m))                eltwise_chain Sub(bcast col) -> ScaledExpNonPos (one SFPU pass,
//                                                 swa_exp_nonpos.hpp: fp32 scale folded, argument <= 0)
//   sum  : r = 1 / rowsum(P)                      reduce SUM ROW + recip post-op (the sink term is P's column 0)
//   pv   : O[HB x 4] = P V_w                      one matmul_block (in1 = the resident V rows, base offset)
//   norm : out = O * r                            eltwise_chain Mul(bcast col)
// The window base row of each query tile depends on the chunk (device data): the reader computes it and this kernel
// reads it once with ckernel::read_tile_value (no kernel_lib helper reads a scalar from a CB) before
// compute_kernel_hw_startup, as the sdpa kernels do.
// Caller-owned CB operations around helpers, each allowed by the helper's header:
//   cb_k / cb_v: in1 policy NoWaitNoPop ("caller manages in1 lifecycle"): waited cumulatively (K before QK, V before
//   PV: the reader streams V last), popped at the end;
//   cb_sm: packed by the QK, then fixed up in place (raw, see C-MASK);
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
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"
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

// RAW L1 stores on the unpack thread (no compute API / kernel_lib helper writes part of a tile in L1): zero row 0 of a
// bf16 32x32 tile = face 0 row 0 (bytes 0..31) + face 1 row 0 (bytes 512..543). The callers guarantee the last unpack
// that reads the tile's old row has executed (the unpack thread has since waited on tiles packed from later unpacks);
// the read-back retires the stores before the next unpack is issued.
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

}  // namespace

void kernel_main() {
    DeviceZoneScopedN("SWA-COMPUTE");
    using namespace compute_kernel_lib;
    using namespace swa_halo_attention;
    constexpr uint32_t cb_q = get_compile_time_arg_val(compute_ct::CB_Q);
    constexpr uint32_t cb_k = get_compile_time_arg_val(compute_ct::CB_K);
    constexpr uint32_t cb_v = get_compile_time_arg_val(compute_ct::CB_V);
    constexpr uint32_t cb_mask = get_compile_time_arg_val(compute_ct::CB_MASK);
    constexpr uint32_t cb_col0 = get_compile_time_arg_val(compute_ct::CB_COL0);
    constexpr uint32_t cb_sink_in = get_compile_time_arg_val(compute_ct::CB_SINK_IN);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(compute_ct::CB_SCALER);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(compute_ct::CB_META);
    constexpr uint32_t cb_sinkt = get_compile_time_arg_val(compute_ct::CB_SINKT);
    // unused: the QK packs into cb_sm
    [[maybe_unused]] constexpr uint32_t cb_s = get_compile_time_arg_val(compute_ct::CB_S);
    constexpr uint32_t cb_sm = get_compile_time_arg_val(compute_ct::CB_SM);
    constexpr uint32_t cb_max = get_compile_time_arg_val(compute_ct::CB_MAX);
    constexpr uint32_t cb_p = get_compile_time_arg_val(compute_ct::CB_P);
    constexpr uint32_t cb_rsum = get_compile_time_arg_val(compute_ct::CB_RSUM);
    constexpr uint32_t cb_o = get_compile_time_arg_val(compute_ct::CB_O);
    constexpr uint32_t cb_out = get_compile_time_arg_val(compute_ct::CB_OUT);
    constexpr uint32_t heads_per_core = get_compile_time_arg_val(compute_ct::HEADS_PER_CORE);
    constexpr uint32_t d_t = get_compile_time_arg_val(compute_ct::D_T);
    constexpr uint32_t v_t = get_compile_time_arg_val(compute_ct::V_T);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(compute_ct::SCALE_BITS);
    constexpr uint32_t inv_scale_bits = get_compile_time_arg_val(compute_ct::INV_SCALE_BITS);
    // K row stride: K tile (row, dt) at dt * r_max + row
    constexpr uint32_t r_max = get_compile_time_arg_val(compute_ct::R_MAX);
    constexpr uint32_t hb = get_compile_time_arg_val(compute_ct::HB);  // heads per block (matmul M)
    constexpr uint32_t cb_psink = get_compile_time_arg_val(compute_ct::CB_PSINK);
    constexpr uint32_t win = WIN_TILES;  // key tiles per query tile
    constexpr uint32_t num_blocks = heads_per_core / hb;
    static_assert(heads_per_core % hb == 0, "head blocks tile the core's heads");

    const uint32_t band = get_arg_val<uint32_t>(compute_rt::BAND);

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
    DataflowBuffer sink_in_buf(cb_sink_in), scaler_buf(cb_scaler), sinkt_buf(cb_sinkt);
    DataflowBuffer sm_buf(cb_sm), max_buf(cb_max), p_buf(cb_p), rsum_buf(cb_rsum), o_buf(cb_o), out_buf(cb_out);
    DataflowBuffer psink_buf(cb_psink);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_sm);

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

    [[maybe_unused]] bool k_zeroed = false;  // this tile's K row 0 was zeroed during the previous tile (same run)
    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        [[maybe_unused]] bool v_zeroed = false;
        {
            MaybeDeviceZoneScope("C-WAIT-K");
            k_buf.wait_front((b + win) * d_t);  // V is waited right before PV (the reader streams it last)
        }
#if !defined(SWA_ABL_COMPUTE)
        // Row b is key tile 0 of this query tile only: later tiles of the band start past it (a run advances one row
        // per tile, a new run reads new rows). The previous tile's QK (row b was its key tile 1) has been unpacked:
        // the unpack thread has since waited on its exp's max tiles. A leader's NoC copy of row b into its follower
        // may read the zeroed row; harmless, the follower zeroes the same row itself after that copy has landed.
        if (!k_zeroed) {
            MaybeDeviceZoneScope("C-KVZERO");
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
                    sm_buf,
                    sm_buf,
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
            // RAW compute API (bypasses eltwise_chain: it has no in-place / pack-to-index form): the QK packed S
            // straight into cb_sm; only the key tiles whose mask is not all zero are fixed up in place: tile 0
            // (+ msink: column 0 of S is exactly 0, K row 0 zeroed), tile 4 (+ DIAG), tiles 1..3 only when key tile 0
            // lies before position 0 (FULL masks possible; the reader's zero masks make the extra adds exact).
            // cb_sm holds exactly hb * win pages, so after a pop + reserve both pointers are back on the same tiles;
            // a pack to index p only follows the math that consumed p's unpack, so the early pop is safe.
            {
                MaybeDeviceZoneScope("C-MASK");
                static_assert(hb <= 4, "one key column of hb tiles per fp32 half-sync DEST window");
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
            // The unpack thread zeroes here while it waits for the exp output anyway. It has passed the exp's wait on
            // cb_max, so every unpack issued before the max (this tile's QK, the previous tile's PV) has executed.
            // Only rows already resident: this tile's V row 0 when the tile continues the previous tile's run (it was
            // that tile's key tile 1), the next tile's K row 0 when it continues this run (it is this key tile 1).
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
                        recip_tile(dst_idx, VectorMode::C);  // faces 0 / 2: the norm reads column 0 only
                    });
            }
#endif

            {
                MaybeDeviceZoneScope("C-WAIT-V");
                v_buf.wait_front((b + win) * v_t);
            }
#if !defined(SWA_ABL_SOFTMAX)
            if (blk == 0 && !v_zeroed) {  // new run (or first tile): row b just arrived; nothing has read it yet
                MaybeDeviceZoneScope("C-KVZERO");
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
                    sm_buf,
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
