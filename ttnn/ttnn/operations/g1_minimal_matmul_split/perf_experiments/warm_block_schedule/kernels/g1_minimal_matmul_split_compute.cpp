// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_minimal_matmul_split compute — block operations `matmul_accumulate_block` + `epilogue_block` of regime R1.
//
// Epilogue none: one compute_kernel_lib::matmul_block call per block of this core's region. The
// helper walks the num_k_blocks K-blocks (waiting / popping cb_act_tiles and cb_weight_tiles per
// K-block), accumulates the partial sums of the whole block in cb_partials with packer L1
// accumulation (TileRowMajor spill, exact one-block capacity), reloads them on the last K-block and
// packs the result row group by row group into cb_output_tiles. With a single K-block there is no
// accumulator: cb_output_tiles is passed as the helper's same-format interm placeholder.
// The ragged last K-block is handled by LastKBlockInnerDim (only last_block_k_tiles FMA steps).
//
// Epilogue != none (op_design.md Block Operation Realization 2', 5a / 5c): the K-walk packs its last
// K-block into cb_partials (the whole block stays fronted there), then ONE epilogue block op reads it and
// packs cb_output_tiles row by row:
//   bias     add_bias_bcast_rows<RowBroadcast, TileRowMajor>
//   swiglu   eltwise_chain over (block_m, block_n/2): gate (Strided base 0) -> D0, up (Strided base
//            block_n/2) -> D1, SwiGluMul (one fused SFPU pass, g1_minimal_matmul_split_swiglu_sfpu.hpp);
//            the reader permuted B so all gate tiles of the N-block precede all up tiles. Under the
//            partner exchange (GM_SWX) the gate and up blocks live on partner cores (swx_epilogue).
// The bias row is waited once before the block's epilogue and popped after it.
//
// SwiGluMul (Perf 2): rewritten as a hand-scheduled SFPLOADMACRO instruction stream -- isolated focus epilogue
// 61.8 -> 46.6 us (bf16 grade), fp32 grade 75.7 -> 54.9 us, same precision; RAW-LLK, justified at the head of
// g1_minimal_matmul_split_swiglu_sfpu.hpp; do NOT "fix" it back. The result now lands in the up slot (D1, out_slot).
// SwiGluMul (Perf 1): the chain library has no silu(a)*b element, so the op declares one through the chain's
// documented BinaryOp CRTP extension point (g1_minimal_matmul_split_swiglu_sfpu.hpp): out = silu(gate) * up in ONE
// raw-SFPI pass (branch-free sigmoid, Newton step folded into the product, rows software-pipelined in pairs). It
// replaced a local Silu element (silu_tile) + MulBinary: isolated focus epilogue 85.3 -> 61.8 us (bf16 grade), fp32
// output 116.9 -> 75.6 us (fp32 grade), with lower error on every measured metric. It is a chain element, not a
// bypass of the chain (the chain still owns init, DEST sync, CB sync and data-format reconfig).
//
// K deliveries (Perf 2 head ramp, g1_minimal_matmul_split_kschedule.hpp): both walks follow the reader's delivery
// schedule (LastKBlockInnerDim -> KS::kv); the raw walk reads A with the delivery's row stride under GM_COMPACT_A.
// K-walk under an epilogue (Perf 1): kw::matmul_accumulate_interm (g1_minimal_matmul_split_kwalk.hpp) replaces
// compute_kernel_lib::matmul_block<..., LastBlockTarget::Interm, ...>. RAW-LLK, justified by measurement
// (PERF FOCUS 1 whole op 466.3 -> 441.5 us, output bit-identical): every matmul_block flavour writes the
// DEST offset (SETC16) before each output tile, ~1 FPU cycle per 16-cycle LoFi tile-K; the raw walk advances
// DEST with an address modifier on the last MVMUL instead, and reserves / pushes cb_partials once per block
// (no per-K-block drain on the unpack thread). Do NOT "fix" it back to the helper.
// Tournament 2 (perf_experiments/t2_raw_kwalk_hxw): the raw walk covers sb_h x sb_w subblocks (sb_w >= sb_h or
// sb_w == 1). RAW-LLK, justified by measurement: isolated K-walk 16x5 block 4 x 1 HiFi2 bf16 x bfp8 35.63 ->
// 33.06 cycles per tile-K, text-encoder MLP gate whole op 404.1 -> 379.3 us; epilogue walks bit-identical to the
// helper's Interm walk. The helper keeps the cases the raw walk cannot express: a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), operand residency, and the epilogue-none walks the host leaves on
// LastBlockTarget::Out (NONE_RAW_WALK gate: data-movement-bound splits).
//
// Operand residency (R1 / R1a one-K-block walks). `weight_resident`: the core's single B
// block (its whole column range) is pushed once and reused by every M-block of the walk -- matmul_block's
// in1 policy WaitAndRetainOnLastBlock (wait, never pop with one K-block) -- and popped here after the
// last block. `act_resident` (the twin): each M-block's A is pushed once and reused by its nb_n N-blocks
// (in0 WaitAndRetainOnLastBlock), popped here after the last one. The header hands those pops to the
// caller under this policy.

#include <cstdint>
#include <type_traits>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/bias_add_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/warm_block_schedule/kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/warm_block_schedule/kernels/g1_minimal_matmul_split_kwalk.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/warm_block_schedule/kernels/g1_minimal_matmul_split_kschedule.hpp"

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead).
// Each is recorded on all three TRISCs and
// is OCCUPANCY: cmp_matmul includes the helper's per-K-block cb_wait_front on A / B (unpack thread) and
// the reserve on cb_partials / cb_output_tiles (pack thread); cmp_epilogue includes the writer's
// back-pressure on cb_output_tiles. Ablate (SKIP_COMPUTE / CKL_ELTWISE_CHAIN_SKIP_COMPUTE) before ranking.
// One execution per block.
//   cmp_matmul     the block's whole K-walk (matmul_block / kw::matmul_accumulate_interm); on the epilogue-none raw
//                  walk it includes the streamed identity copy of the last K-block's row groups
//   cmp_out_tail   (epilogue-none raw walk, inside cmp_matmul) the copy of the block's last row group, after the walk
//   cmp_epilogue   the fused epilogue over the accumulated block (bias / swiglu)

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(1);
constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(2);
constexpr uint32_t cb_partials = get_compile_time_arg_val(3);
constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(4);
constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(5);
constexpr uint32_t sb_h = get_compile_time_arg_val(6);
constexpr uint32_t sb_w = get_compile_time_arg_val(7);
constexpr uint32_t block_k_tiles = get_compile_time_arg_val(8);
constexpr uint32_t num_k_blocks = get_compile_time_arg_val(9);
constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(10);
constexpr uint32_t block_n_tiles = get_compile_time_arg_val(11);
constexpr uint32_t epilogue = get_compile_time_arg_val(12);  // 0 none, 1 bias, 3 swiglu, 4 bias + swiglu
constexpr uint32_t cb_row = get_compile_time_arg_val(13);    // bias N-block row
constexpr uint32_t block_m_tiles = get_compile_time_arg_val(14);
constexpr uint32_t epilogue_block_tiles = get_compile_time_arg_val(15);  // chain DEST lanes per acquire
// 1: silu runs the full-precision (fp32) sigmoid; 0: the bf16-precision sigmoid (host picks 0 only
// for a non-fp32 output, whose own rounding dominates).
constexpr bool silu_fp32_precision = get_compile_time_arg_val(16) != 0;
constexpr bool weight_resident = get_compile_time_arg_val(17) != 0;  // B fronted once, reused per block
constexpr bool act_resident = get_compile_time_arg_val(18) != 0;     // A fronted once per M-block
// Refinement 1: exact GELU (fused_activation (GELU, False)), applied on the PACKER thread at the final pack of the
// accumulated sum (after the bias): the Activation slot of matmul_block (epilogue none, Out target), of
// add_bias_bcast_rows (bias), and the streamed identity copy of the epilogue-none raw walk. Never with swiglu.
constexpr bool gelu = get_compile_time_arg_val(19) != 0;
static_assert(!(weight_resident || act_resident) || num_k_blocks == 1);
static_assert(!(weight_resident && act_resident));

constexpr bool has_epilogue = epilogue != 0;
constexpr bool is_bias = epilogue == 1;                     // bias epilogue (add_bias_bcast_rows)
constexpr bool is_swiglu = epilogue == 3 || epilogue == 4;  // the (gate, up) chain
constexpr bool has_row = epilogue == 1 || epilogue == 4;    // a bias row per block (cb_row)
constexpr bool swiglu_bias = epilogue == 4;
static_assert(!(gelu && is_swiglu), "fuse_swiglu takes no fused_activation");
// The final pack's activation (packer thread). Initialized once at boot (ActivationInitHelper).
using FinalAct = std::conditional_t<gelu, ckl::GeluActivation<0>, ckl::NoneActivation>;
constexpr uint32_t half_n = block_n_tiles / 2;
constexpr uint32_t block_tiles = block_m_tiles * block_n_tiles;

// FMA step count per K-block: the balanced split leaves the last K-block narrower; the reader
// pushes the nominal block_k pages, so the garbage tail must never be summed.
// The K deliveries (Perf 2 head ramp, g1_minimal_matmul_split_kschedule.hpp): the identity [block_k.., last] without
// GM_K_RAMP; with it, the ramp head then whole block_k deliveries then the remainder.
using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
static_assert(!gm_ks::ramp || num_k_blocks > 1, "a one-K-block walk keeps its single DEST accumulation");
// warm_block_schedule: the per-block schedule (block 0 cold = KS, later blocks warm).
using KW = gm_ks::Walk<block_k_tiles, num_k_blocks, last_block_k_tiles>;
struct LastKBlockInnerDim {
    bool warm = false;
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const { return KW::kv(warm, block); }
};

// Epilogue none: no accumulator CB when there is a single K-block; the helper only needs a
// same-format placeholder. Any epilogue always lands the last K-block in cb_partials.
constexpr uint32_t cb_interm = (has_epilogue || num_k_blocks > 1) ? cb_partials : cb_output_tiles;

// The raw K-walk (kw::matmul_accumulate_interm) is the epilogue path's walk wherever it can be expressed: it is
// written for sb_h x sb_w subblocks with a row walk (sb_w >= sb_h) or a one-column walk (sb_w == 1) over a whole
// block, with both operands waited / popped per K-block. Carve-outs (helper): a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), and operand residency (WaitAndRetainOnLastBlock).
constexpr bool kwalk_expressible = (sb_w >= sb_h || sb_w == 1) && !act_resident && !weight_resident &&
                                   block_m_tiles == in0_num_subblocks * sb_h &&
                                   block_n_tiles == in1_num_subblocks * sb_w;
// Refinement 11 (host NONE_RAW_WALK -> GM_NONE_RAW_WALK): an epilogue-none multi-K-block walk takes the raw
// K-walk too -- it accumulates the whole block in cb_partials exactly as under an epilogue, and an identity
// epilogue moves it to cb_output_tiles. That copy replaces the helper's last-K-block reload of the partials, so the
// walk saves the helper's per-tile DEST-offset write. Tournament 2: the copy is streamed inside the walk (stream_out:
// the last K-block pushes cb_partials row group by row group and each is copied one row group behind the walk), so
// the output leaves during the last K-block instead of after it -- bit-identical to the whole-block copy after the
// walk (te MLP gate 386.8 -> 379.3 us; FLUX segments / 4096^3 / 9472x3456x5120 -1..-4%).
#ifndef GM_NONE_RAW_WALK
#define GM_NONE_RAW_WALK 0
#endif
constexpr bool none_raw_walk = GM_NONE_RAW_WALK != 0 && !has_epilogue && num_k_blocks > 1 && kwalk_expressible;
// Refinement 3 (host CLIP_PADDED_COLUMNS -> GM_CLIP_COLS): the epilogue-none raw walk computes only each block's valid
// columns (block_extent of the core's region, as the reader / writer already clip them), so a region whose width the
// N-block does not divide (PERF FOCUS: 29 columns in 15-wide blocks) no longer computes its padded tail column(s).
#ifndef GM_CLIP_COLS
#define GM_CLIP_COLS 0
#endif
// The epilogue-none raw K-walk only (the other walks compute nominal blocks).
constexpr bool clip_cols = GM_CLIP_COLS != 0 && none_raw_walk;
// A compaction (head ramp) needs the raw walk: compute_kernel_lib::matmul_block strides A rows by block_k.
static_assert(
    !gm_ks::compact_a || ((has_epilogue || none_raw_walk) && kwalk_expressible), "GM_COMPACT_A needs the raw K-walk");
// The unpacker strides an sb_h > 1 subblock's A rows by block_k (llk_unpack_AB_matmul kt_dim): no compaction there
// (the host's k_head_ramp only compacts 1 x sb_w walks).
static_assert(!gm_ks::compact_a || sb_h == 1, "GM_COMPACT_A needs 1 x sb_w subblocks");

template <ckl::LastBlockTarget target>
ALWI void run_matmul(
    CircularBuffer& act_buf,
    CircularBuffer& weight_buf,
    CircularBuffer& out_buf,
    CircularBuffer& interm_buf,
    const ckl::MatmulBlockShape& shape,
    bool warm = false) {
    ckl::matmul_block<
        /*transpose=*/false,
        /*packer_l1_acc=*/true,
        target,
        ckl::OutputCBLayout::TileRowMajor,
        ckl::matmul_config::InitMode::Short,
        act_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        weight_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::NoPostCompute,
        ckl::NoPreKBlock,
        ckl::NoPostKBlock,
        /*untilize_block_ct_dim=*/0,
        LastKBlockInnerDim,
        ckl::NoIn0Source,
        ckl::NoIn1BaseOffset,
        /*caller_owns_pack_target=*/false,
        // GELU in the last K-block's pack of the Out target; an Interm walk feeds an epilogue that applies it.
        std::conditional_t<target == ckl::LastBlockTarget::Interm, ckl::NoneActivation, FinalAct>>(
        act_buf,
        weight_buf,
        out_buf,
        interm_buf,
        shape,
        ckl::NoPostCompute{},
        ckl::NoPreKBlock{},
        /*in1_per_core_w=*/block_n_tiles,
        /*out_row_width=*/block_n_tiles,
        ckl::NoPostKBlock{},
        LastKBlockInnerDim{warm});
}

// The swiglu chain's operand load (Refinement 1): the accumulated tile at `range` of cb_src into `slot` (CopyTile),
// or -- bias + swiglu -- its FPU row-broadcast add with the bias tile row_base + c of cb_row (BinaryFpu, Row mapping),
// so the bias rides the swiglu chain's own pass (no second pass over the block). Both lifecycles are caller-managed
// (the block and the bias row are fronted around the chain).
template <uint32_t cb_src, ckl::Dst slot>
ALWI auto swiglu_operand(
    DataflowBuffer& src_dfb, DataflowBuffer& row_dfb, ckl::StridedTileRange range, uint32_t row_base) {
    using namespace ckl;
    constexpr InputSpec src = input(
        cb_src,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        DataFormatReconfig::Enabled,
        TileAddressing::Strided);
    if constexpr (swiglu_bias) {
        return BinaryFpu<
            BinaryFpuOp::Add,
            src,
            input(
                cb_row,
                BroadcastDim::Row,
                WaitPolicy::None,
                PopPolicy::None,
                InputTileMapping::Row,
                DataFormatReconfig::Enabled,
                TileAddressing::Offset),
            slot>{src_dfb, row_dfb, range, row_base};
    } else {
        (void)row_dfb;
        (void)row_base;
        return CopyTile<src, slot>{src_dfb, range};
    }
}

// epilogue_block: cb_partials (one fronted block) -> cb_output_tiles (row by row).
ALWI void run_epilogue(
    CircularBuffer& partials_buf,
    CircularBuffer& row_buf,
    CircularBuffer& out_buf,
    DataflowBuffer& partials_dfb,
    DataflowBuffer& row_dfb,
    DataflowBuffer& out_dfb) {
    using namespace ckl;
    if constexpr (is_bias) {
        // The helper waits / pops cb_partials per row group; the bias row lifecycle is the caller's.
        // GELU (FinalAct) runs on the packer thread after the bias add, before the pack.
        add_bias_bcast_rows<
            BiasBroadcast::RowBroadcast,
            OutputCBLayout::TileRowMajor,
            bias_add_config::NoPostBias,
            FinalAct>(
            partials_buf,
            row_buf,
            out_buf,
            BiasAddShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_n_tiles));
    } else if constexpr (is_swiglu) {
        // Strided addressing requires caller-managed (None, None) lifecycles on cb_partials.
        // SwiGluMul grade: fp32 (degree-4 2^f, two Newton steps) for an fp32 output on 32-bit DEST, else bf16.
        // Gate column c of the block is CB column c, its up partner CB column half_n + c (the reader's permutation);
        // the bias row follows the same column map (bias + swiglu: gate bias tile c, up bias tile half_n + c).
        constexpr bool swiglu_fp32_grade = silu_fp32_precision && DST_ACCUM_MODE;
        partials_buf.wait_front(block_tiles);
        eltwise_chain(
            IterationShape::grid(block_m_tiles, half_n).block_size(epilogue_block_tiles),
            swiglu_operand<cb_partials, Dst::D0>(partials_dfb, row_dfb, StridedTileRange{0, block_n_tiles}, 0),
            swiglu_operand<cb_partials, Dst::D1>(
                partials_dfb, row_dfb, StridedTileRange{half_n, block_n_tiles}, half_n),
            SwiGluMul<swiglu_fp32_grade>{},  // result lands in the up slot (D1)
            PackTile<
                output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter),
                SwiGluMul<swiglu_fp32_grade>::out_slot>{out_dfb});
        partials_buf.pop_front(block_tiles);
    }
}

#ifdef GM_SWX
// Swiglu partner exchange (host BANK_LOCAL_SWIGLU_XCHG): one-column bank units, so a core's block holds only gate
// columns (role 0) or only up columns (role 1). The partner's matching tiles arrive over the NoC in GM_SWX_CB at the
// same block positions, in the partials format. The block's output rows are shared: the gate core runs rows
// [0, GM_SWX_ROWS), the up core rows [GM_SWX_ROWS, block_m) (none when GM_SWX_ROWS == block_m: one-sided exchange).
// out(r, c) = silu(gate(r, c)) * up(r, c), packed row by row.
// Ownership (op_design.md, Inter-Tensix contracts): cb_partials keeps compute as its only consumer. After the K-walk
// compute pushes one page of GM_SWX_TOKEN_CB ("block packed"); the writer exports its partner rows straight from the
// fronted block, flushes, and only then pushes GM_SWX_CB, so compute's wait on GM_SWX_CB orders its pop of
// cb_partials after the export -- also on a core that runs no epilogue rows.
constexpr uint32_t swx_rows = GM_SWX_ROWS;
static_assert(is_swiglu);
static_assert(swx_rows == block_m_tiles || 2 * swx_rows == block_m_tiles);
template <uint32_t cb_gate, uint32_t cb_up>
ALWI void swx_chain(DataflowBuffer& gate_dfb, DataflowBuffer& up_dfb, DataflowBuffer& out_dfb, uint32_t base) {
    using namespace ckl;
    constexpr bool grade = silu_fp32_precision && DST_ACCUM_MODE;
    eltwise_chain(
        IterationShape::grid(swx_rows, block_n_tiles).block_size(epilogue_block_tiles),
        CopyTile<
            input(
                cb_gate,
                WaitPolicy::None,
                PopPolicy::None,
                InputTileMapping::Block,
                DataFormatReconfig::Enabled,
                TileAddressing::Strided),
            Dst::D0>{gate_dfb, StridedTileRange{base, block_n_tiles}},
        CopyTile<
            input(
                cb_up,
                WaitPolicy::None,
                PopPolicy::None,
                InputTileMapping::Block,
                DataFormatReconfig::Enabled,
                TileAddressing::Strided),
            Dst::D1>{up_dfb, StridedTileRange{base, block_n_tiles}},
        SwiGluMul<grade>{},
        PackTile<output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter), SwiGluMul<grade>::out_slot>{
            out_dfb});
}
ALWI void swx_epilogue(uint32_t role) {
    constexpr uint32_t cb_xchg = GM_SWX_CB;
    constexpr uint32_t cb_token = GM_SWX_TOKEN_CB;
    CircularBuffer partials_buf(cb_partials), xchg_buf(cb_xchg), token_buf(cb_token);
    DataflowBuffer partials_dfb(cb_partials), xchg_dfb(cb_xchg), out_dfb(cb_output_tiles);
    const bool up = role == 1;
    const bool runs_rows = role == 0 || (up && swx_rows != block_m_tiles);  // role 2: an idle core
    if constexpr (swiglu_bias) {
        // epilogue_bias_inplace (Refinement 1): each partner biases its OWN columns before exporting them, so both
        // halves of every (gate, up) pair reach the chain biased. One-column units: the bias row is this core's own
        // columns in block order (tile c). In place on the exact-one-block ring: the streamed chain pops each tile
        // before the pack reserves its slot, and with the ring exactly one block the write pointer sits on the popped
        // tile's address, so the block is re-fronted, biased, in the same order.
        using namespace ckl;
        DataflowBuffer row_dfb(cb_row);
        eltwise_chain(
            IterationShape::grid(block_m_tiles, block_n_tiles),
            BinaryFpu<
                BinaryFpuOp::Add,
                input(cb_partials),
                input(cb_row, BroadcastDim::Row, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row),
                Dst::D0>{partials_dfb, row_dfb},
            PackTile<output(cb_partials)>{partials_dfb});
    }
    partials_buf.wait_front(block_tiles);
    token_buf.reserve_back(1);
    token_buf.push_back(1);            // "block packed": the writer may export from cb_partials
    xchg_buf.wait_front(block_tiles);  // the partner rows landed and this core's export is done
    if (runs_rows) {
        if (!up) {
            swx_chain<cb_partials, cb_xchg>(partials_dfb, xchg_dfb, out_dfb, 0);
        } else {
            swx_chain<cb_xchg, cb_partials>(xchg_dfb, partials_dfb, out_dfb, swx_rows * block_n_tiles);
        }
    }
    partials_buf.pop_front(block_tiles);
    xchg_buf.pop_front(block_tiles);
}
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    // A residency: blocks per M-block (N-blocks, n fastest); A is popped after each group.
    [[maybe_unused]] const uint32_t nb_n = (act_resident || clip_cols) ? get_arg_val<uint32_t>(1) : 1;
    // The core region's valid columns (column clip; the reader / writer's cols_valid).
    [[maybe_unused]] const uint32_t cols_valid = clip_cols ? get_arg_val<uint32_t>(2) : 0;
#ifdef GM_SWX
    const uint32_t swx_role = get_arg_val<uint32_t>(3);  // 0 gate, 1 up, 2 idle (no columns)
#endif

    // matmul maps in0 -> SrcB, in1 -> SrcA: Reverse is mandatory.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles);
    if constexpr (gelu) {
        // The packer-thread GELU of the final pack: init once (no other SFPU code runs on this kernel's gelu walks).
        ckl::ActivationInitHelper<FinalAct::activation, FinalAct::param0, FinalAct::param1>::init();
    }

    CircularBuffer act_buf(cb_act_tiles), weight_buf(cb_weight_tiles), out_buf(cb_output_tiles), interm_buf(cb_interm);

    if constexpr (none_raw_walk) {
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            uint32_t n_cols = block_n_tiles;
            if constexpr (clip_cols) {
                const uint32_t c0 = (block_idx % nb_n) * block_n_tiles;  // n fastest
                n_cols = cols_valid <= c0 ? 0 : (cols_valid - c0 < block_n_tiles ? cols_valid - c0 : block_n_tiles);
            }
            // cmp_matmul includes the streamed identity copy (the last K-block's row groups -> cb_output_tiles)
            MaybeDeviceZoneScope("cmp_matmul");
            kw::matmul_accumulate_interm<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k_tiles,
                num_k_blocks,
                last_block_k_tiles,
                /*stream_out=*/true,
                kw::DefaultIn0,
                kw::NoPostKBlock,
                FinalAct>(cb_act_tiles, cb_weight_tiles, cb_partials, cb_output_tiles, {}, {}, n_cols, block_idx != 0);
        }
    } else if constexpr (!has_epilogue) {
        const auto shape0 =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KW::n_of(false));
        const auto shape1 =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KW::n_of(true));
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const bool act_last_use = !act_resident || (block_idx + 1) % nb_n == 0;
            {
                MaybeDeviceZoneScope("cmp_matmul");
                run_matmul<ckl::LastBlockTarget::Out>(
                    act_buf, weight_buf, out_buf, interm_buf, block_idx != 0 ? shape1 : shape0, block_idx != 0);
            }
            if constexpr (act_resident) {
                if (act_last_use) {
                    act_buf.pop_front(block_m_tiles * block_k_tiles);  // the M-block's A, after its last N-block
                }
            }
        }
    } else {
        // cb_partials holds exactly one block: the epilogue drains it before the next block is accumulated.
        const auto shape0 =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KW::n_of(false));
        const auto shape1 =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KW::n_of(true));
        CircularBuffer row_buf(has_row ? cb_row : cb_partials);
        DataflowBuffer partials_dfb(cb_partials), row_dfb(has_row ? cb_row : cb_partials), out_dfb(cb_output_tiles);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            {
                MaybeDeviceZoneScope("cmp_matmul");
                if constexpr (!kwalk_expressible) {
                    run_matmul<ckl::LastBlockTarget::Interm>(
                        act_buf, weight_buf, out_buf, interm_buf, block_idx != 0 ? shape1 : shape0, block_idx != 0);
                } else {
                    kw::matmul_accumulate_interm<
                        sb_h,
                        sb_w,
                        in0_num_subblocks,
                        in1_num_subblocks,
                        block_k_tiles,
                        num_k_blocks,
                        last_block_k_tiles>(
                        cb_act_tiles,
                        cb_weight_tiles,
                        cb_partials,
                        cb_output_tiles,
                        {},
                        {},
                        in1_num_subblocks * sb_w,
                        block_idx != 0);
                }
            }
            // The K-walk leaves packer L1 accumulation on after a multi-K-block walk; the epilogue packs fresh
            // tiles (bias helper prerequisite: caller disables L1_ACC).
            pack_reconfig_l1_acc(0);
            if constexpr (has_row) {
                row_buf.wait_front(block_n_tiles);
            }
            {
                MaybeDeviceZoneScope("cmp_epilogue");
#ifdef GM_SWX
                swx_epilogue(swx_role);
#else
                run_epilogue(interm_buf, row_buf, out_buf, partials_dfb, row_dfb, out_dfb);
#endif
            }
            if constexpr (has_row) {
                row_buf.pop_front(block_n_tiles);
            }
            if constexpr (act_resident) {
                if ((block_idx + 1) % nb_n == 0) {
                    act_buf.pop_front(block_m_tiles * block_k_tiles);  // the M-block's A, after its last N-block
                }
            }
        }
    }
    if constexpr (weight_resident) {
        if (num_blocks != 0) {
            weight_buf.pop_front(block_k_tiles * block_n_tiles);  // the retained B block, after its last use
        }
    }
}
