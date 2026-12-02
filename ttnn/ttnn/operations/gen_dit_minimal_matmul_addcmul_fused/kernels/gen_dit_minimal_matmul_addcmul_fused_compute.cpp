// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_dit_minimal_matmul_addcmul_fused compute — block operations `matmul_accumulate_block` + `epilogue_block`
// (op_design.md, Block Operation Realization).
//
// Identity (no epilogue pass, #2a): one compute_kernel_lib::matmul_block call per block of this core's region. The
// helper walks the K deliveries (waiting / popping cb_act_tiles and cb_weight_tiles per K-block), accumulates the
// partial sums of the whole block in cb_partials with packer L1 accumulation (TileRowMajor spill, exact one-block
// capacity), reloads them on the last K-block and packs the result row group by row group into cb_output_tiles. With
// a single K-block there is no accumulator: cb_output_tiles is passed as the helper's same-format interm placeholder.
// The ragged last K-block is handled by LastKBlockInnerDim (only the delivery's FMA steps).
//
// Epilogue pass (#2b + #3): the K-walk packs its last K-block into cb_partials (the whole block stays fronted there),
// then ONE epilogue block op reads it and packs cb_output_tiles row by row (bias, activation and swiglu fused into it):
//   bias [+ silu | gelu]  add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation> (#3b): the
//                         activation is the helper's packer-thread Activation (SiluActivation / GeluActivation<0>)
//   silu | gelu           (raw K-walk, no bias, #3a) eltwise_chain CopyTile -> SiluExact / GeluExact -> PackTile
//   swiglu [+ bias]       eltwise_chain over (block_m, block_n/2): gate (Strided base 0) -> D0, up (Strided base
//                         block_n/2) -> D1 -- with a bias, BinaryFpu<Add, partials, bias row (Row broadcast)> for each
//                         (bias base 0 / block_n/2: the reader permutes the bias row exactly as B) -- then SwiGluMul
//                         (one fused SFPU pass, gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp); the reader
//                         permuted B so all gate tiles of the N-block precede all up tiles (#3c).
// silu | gelu without bias on the helper walk (operand residency): no epilogue pass -- matmul_block's packer-thread
// Activation runs on the last K-block's pack into cb_output_tiles (#3a).
// The bias row is waited before the epilogue and popped after it.
//
// SwiGluMul (Perf 2): rewritten as a hand-scheduled SFPLOADMACRO instruction stream -- isolated focus epilogue
// 61.8 -> 46.6 us (bf16 grade), fp32 grade 75.7 -> 54.9 us, same precision; RAW-LLK, justified at the head of
// gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp; do NOT "fix" it back. The result now lands in the up slot (D1,
// out_slot). SwiGluMul (Perf 1): the chain library has no silu(a)*b element, so the op declares one through the chain's
// documented BinaryOp CRTP extension point (gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp): out = silu(gate) *
// up in ONE raw-SFPI pass (branch-free sigmoid, Newton step folded into the product, rows software-pipelined in pairs).
// It replaced a local Silu element (silu_tile) + MulBinary: isolated focus epilogue 85.3 -> 61.8 us (bf16 grade), fp32
// output 116.9 -> 75.6 us (fp32 grade), with lower error on every measured metric. It is a chain element, not a
// bypass of the chain (the chain still owns init, DEST sync, CB sync and data-format reconfig).
//
// K deliveries (Perf 2 head ramp, gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp): both walks follow the reader's
// delivery schedule (LastKBlockInnerDim -> KS::kv); the raw walk reads A with the delivery's row stride under
// GM_COMPACT_A. K-walk under an epilogue (Perf 1): kw::matmul_accumulate_interm
// (gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp) replaces compute_kernel_lib::matmul_block<...,
// LastBlockTarget::Interm, ...>. RAW-LLK, justified by measurement (PERF FOCUS 1 whole op 466.3 -> 441.5 us, output
// bit-identical): every matmul_block flavour writes the DEST offset (SETC16) before each output tile, ~1 FPU cycle per
// 16-cycle LoFi tile-K; the raw walk advances DEST with an address modifier on the last MVMUL instead, and reserves /
// pushes cb_partials once per block (no per-K-block drain on the unpack thread). Do NOT "fix" it back to the helper.
// Tournament 2 (perf_experiments/t2_raw_kwalk_hxw): the raw walk covers sb_h x sb_w subblocks (sb_w >= sb_h or
// sb_w == 1). RAW-LLK, justified by measurement: isolated K-walk 16x5 block 4 x 1 HiFi2 bf16 x bfp8 35.63 ->
// 33.06 cycles per tile-K, text-encoder MLP gate whole op 404.1 -> 379.3 us; epilogue walks bit-identical to the
// helper's Interm walk. The helper keeps the cases the raw walk cannot express: a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), operand residency, one-K-block epilogue-none walks, and the R1a fixed-lines
// epilogue-none walks the host's NONE_RAW_WALK cost gate leaves on LastBlockTarget::Out.
//
// Operand residency (Refinement 8, R1 / R1a one-K-block walks). `weight_resident`: the core's single B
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
#include "api/compute/eltwise_unary/gelu.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/bias_add_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/unary_sfpu_act.hpp"

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead).
// One execution per block (per batch slice under an epilogue). Each is recorded on all three TRISCs and
// is OCCUPANCY: cmp_matmul includes the helper's per-K-block cb_wait_front on A / B (unpack thread) and
// the reserve on cb_partials / cb_output_tiles (pack thread); cmp_epilogue includes the writer's
// back-pressure on cb_output_tiles. Ablate (SKIP_COMPUTE / CKL_ELTWISE_CHAIN_SKIP_COMPUTE) before ranking.
//   cmp_matmul     the block's whole K-walk (matmul_block / kw::matmul_accumulate_interm / _chunked); on the
//                  epilogue-none raw walk it includes the chunked finish and its output copies
//   cmp_finish     (epilogue-none raw walk, inside cmp_matmul) the chunked finish over the block's last deliveries
//   cmp_chunk_copy (inside cmp_finish) one final chunk -> output column units; includes the reserve on
//                  cb_output_tiles (writer back-pressure)
//   cmp_out_tail   (the carved-out stream_out walk, R1a fixed lines) the copy of the block's last row group
//   cmp_epilogue   the fused epilogue over the accumulated block (bias / silu / gelu / swiglu)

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
constexpr uint32_t act = get_compile_time_arg_val(12);  // 0 none, 1 silu, 2 gelu (exact erf), 3 swiglu, 4 unary
constexpr bool has_bias = get_compile_time_arg_val(13) != 0;
constexpr uint32_t cb_bias_row = get_compile_time_arg_val(14);
constexpr uint32_t block_m_tiles = get_compile_time_arg_val(15);
constexpr uint32_t epilogue_block_tiles = get_compile_time_arg_val(16);  // chain DEST lanes per acquire
// 1: silu runs the full-precision (fp32) sigmoid; 0: the bf16-precision sigmoid (host picks 0 only
// for a non-fp32 output, whose own rounding dominates).
constexpr bool silu_fp32_precision = get_compile_time_arg_val(17) != 0;
constexpr bool weight_resident = get_compile_time_arg_val(18) != 0;  // B fronted once, reused per block
constexpr bool act_resident = get_compile_time_arg_val(19) != 0;     // A fronted once per M-block
static_assert(!(weight_resident || act_resident) || num_k_blocks == 1);
static_assert(!(weight_resident && act_resident));

constexpr bool is_swiglu = act == 3;
constexpr bool is_unary = act == 1 || act == 2;  // silu / exact gelu
// 4: any other unary the stock API takes (unary_sfpu_act.hpp, host unary_sfpu.py): always an epilogue pass, applied
// on the MATH thread to the accumulated (+ bias) tiles in DEST before their pack -- the chain element below without a
// bias, add_bias_bcast_rows' PostBiasFn with one.
constexpr bool is_generic = act == 4;
static_assert(act <= 4);
static_assert(!is_generic || gen_act::on, "act 4 needs the host's SFPU_OP_*_ACTIVATION defines");
using PostBias = std::conditional_t<is_generic, gen_act::PostHook, ckl::bias_add_config::NoPostBias>;
// The packer-thread activation of the helper packs (matmul_block Out, add_bias_bcast_rows). GELU must be the exact
// (erf) variant: GeluActivation<0> (op_design.md, Mechanism caps).
using PackActivation = std::conditional_t<
    act == 1,
    ckl::SiluActivation,
    std::conditional_t<act == 2, ckl::GeluActivation<0>, ckl::NoneActivation>>;
constexpr uint32_t half_n = block_n_tiles / 2;
constexpr uint32_t block_tiles = block_m_tiles * block_n_tiles;
// The bias row of a block: one N-block row; under the swiglu bank exchange (GM_SWX) the gate bias then the up bias of
// the block's column positions (the reader reads both, 2 x block_n).
#ifdef GM_SWX
constexpr uint32_t bias_row_tiles = 2 * block_n_tiles;
#else
constexpr uint32_t bias_row_tiles = block_n_tiles;
#endif

// FMA step count per K-block: the balanced split leaves the last K-block narrower; the reader
// pushes the nominal block_k pages, so the garbage tail must never be summed.
// The K deliveries (Perf 2 head ramp, gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp): the identity [block_k..,
// last] without GM_K_RAMP; with it, the ramp head then whole block_k deliveries then the remainder.
using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
static_assert(!gm_ks::ramp || num_k_blocks > 1, "a one-K-block walk keeps its single DEST accumulation");
struct LastKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const { return KS::kv(block); }
};

// The raw K-walk (kw::matmul_accumulate_interm) is the epilogue path's walk wherever it can be expressed: it is
// written for sb_h x sb_w subblocks with a row walk (sb_w >= sb_h) or a one-column walk (sb_w == 1) over a whole
// block, with both operands waited / popped per K-block. Carve-outs (helper): a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), and operand residency (WaitAndRetainOnLastBlock).
// Perf 1 round 1 (perf_experiments/ragged_subblock_88core): GM_RAGGED_N lets the raw walk cover a block_n that sb_w
// does not divide with ceil(block_n / sb_w) 1-row subblocks of two widths differing by one (kw::NSplit; RAW-LLK,
// justified at kw::NSplit: Qwen gate_up 157.8 -> 144.3 us on an 88-core split).
#ifndef GM_RAGGED_N
#define GM_RAGGED_N 0
#endif
constexpr bool ragged_n = GM_RAGGED_N != 0;
constexpr bool ragged_ok = ragged_n && sb_h == 1 && block_n_tiles <= in1_num_subblocks * sb_w &&
                           block_n_tiles > (in1_num_subblocks - 1) * sb_w;
constexpr bool kwalk_expressible = (sb_w >= sb_h || sb_w == 1) && !act_resident && !weight_resident &&
                                   block_m_tiles == in0_num_subblocks * sb_h &&
                                   (block_n_tiles == in1_num_subblocks * sb_w || ragged_ok);
static_assert(!ragged_n || kwalk_expressible, "GM_RAGGED_N needs the raw walk");
// 16-bit DEST precision (host DEST16_NO_RELOAD -> GM_DEST16_NO_RELOAD): a multi-K-block walk must not take
// matmul_block<Out>, whose last K-block reloads the partials into DEST and keeps accumulating there. That is
// bit-identical to ONE in-DEST chain over all of K (the DEST16_BLOCK_K_MAX cap is void on that walk), and a 16-bit DEST
// add rounds ties away from zero, so the error grows with the running sum (bf8b 512^3 HiFi2: 0.0094 -> 0.0143 rel-RMS
// vs the quantized-operand matmul, bf16 0.0069 -> 0.0098). Instead every K-block lands in cb_partials by packer L1
// accumulation (one rounding per K-block seam): epilogue none takes the raw walk (chunked finish) where it is
// expressible, else matmul_block<Interm> + an identity copy (none_interm_walk); silu / gelu without bias are not
// folded into the Out pack but run as the epilogue chain's exact unary over the accumulated block.
#ifndef GM_DEST16_NO_RELOAD
#define GM_DEST16_NO_RELOAD 0
#endif
constexpr bool dest16_no_reload = GM_DEST16_NO_RELOAD != 0 && num_k_blocks > 1;
// silu / gelu without bias on the helper walk: folded into matmul_block's last-K-block pack (packer-thread Activation),
// no epilogue pass. On the raw walk the activation is the epilogue chain's exact unary element instead.
constexpr bool unary_folded = is_unary && !has_bias && !kwalk_expressible && !dest16_no_reload;
constexpr bool has_epilogue = has_bias || is_swiglu || is_generic || (is_unary && !unary_folded);
// No epilogue pass: no accumulator CB when there is a single K-block; the helper only needs a
// same-format placeholder. Any epilogue pass always lands the last K-block in cb_partials.
constexpr uint32_t cb_interm = (has_epilogue || num_k_blocks > 1) ? cb_partials : cb_output_tiles;
// epilogue none, no reload, a subblock the raw walk cannot express: helper Interm walk + identity copy.
constexpr bool none_interm_walk = dest16_no_reload && !has_epilogue && !kwalk_expressible;
// Perf 1 round 1 (host GM_CHUNK_FINISH): an epilogue-none multi-K-block walk takes the chunked finish
// (kw::matmul_accumulate_chunked, perf_experiments/out_tail_overlap) wherever the raw walk expresses it: the block
// accumulates in cb_partials (chunk-major) and its last chunk_l deliveries are walked column chunk by column chunk,
// each final chunk copied at once to cb_output_tiles as output column units, so the output leaves under the rest of the
// block's compute instead of after the walk (text-encoder 512x16384x5120 431.9 -> 398.2 us, Qwen M = 1024 in_proj
// 111.7 -> 103.4 us), bit-identical to the row-major walk on the same K schedule.
// Carve-out (R1a fixed lines, measured +4..11% under the chunked finish; host chunk_finish): Refinement 11 (host
// NONE_RAW_WALK -> GM_NONE_RAW_WALK): the raw K-walk with tournament 2's row-group streamed copy (stream_out: the last
// K-block pushes cb_partials row group by row group and each is copied one row group behind the walk), where the host's
// cost gate takes it; else the helper walk.
#ifndef GM_NONE_RAW_WALK
#define GM_NONE_RAW_WALK 0
#endif
#ifdef GM_CHUNK_FINISH
constexpr bool chunk_finish = true;
#else
constexpr bool chunk_finish = false;
#endif
constexpr bool none_raw_walk = (chunk_finish || GM_NONE_RAW_WALK != 0 || dest16_no_reload) && !has_epilogue &&
                               num_k_blocks > 1 && kwalk_expressible;
static_assert(!chunk_finish || none_raw_walk, "GM_CHUNK_FINISH: an epilogue-none multi-K-block raw walk");
#ifndef GM_DEPTH_ACT
#define GM_DEPTH_ACT 2
#endif
#ifndef GM_DEPTH_WEIGHT
#define GM_DEPTH_WEIGHT 2
#endif
// The chunked finish's window: the last 2 deliveries (both must sit in the operand rings at once).
constexpr uint32_t chunk_l = GM_DEPTH_ACT < GM_DEPTH_WEIGHT ? (GM_DEPTH_ACT < 2 ? GM_DEPTH_ACT : 2)
                                                            : (GM_DEPTH_WEIGHT < 2 ? GM_DEPTH_WEIGHT : 2);
static_assert(!ragged_n || none_raw_walk || (has_epilogue && !has_bias), "GM_RAGGED_N: raw walk, no bias helper");
// A compaction (head ramp) needs the raw walk: compute_kernel_lib::matmul_block strides A rows by block_k.
static_assert(!gm_ks::compact_a || (has_epilogue && kwalk_expressible), "GM_COMPACT_A needs the raw K-walk");
// The unpacker strides an sb_h > 1 subblock's A rows by block_k (llk_unpack_AB_matmul kt_dim): no compaction there
// (the host's k_head_ramp only compacts 1 x sb_w walks).
static_assert(!gm_ks::compact_a || sb_h == 1, "GM_COMPACT_A needs 1 x sb_w subblocks");

template <ckl::LastBlockTarget target, typename Activation = ckl::NoneActivation>
ALWI void run_matmul(
    CircularBuffer& act_buf,
    CircularBuffer& weight_buf,
    CircularBuffer& out_buf,
    CircularBuffer& interm_buf,
    const ckl::MatmulBlockShape& shape) {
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
        Activation>(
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
        LastKBlockInnerDim{});
}

namespace compute_kernel_lib {

// Exact unary chain elements for the raw-walk drain (#3a). The chain's Gelu<> calls the FAST gelu_tile() and the
// chain has no SiLU element; TARGET gelu is the exact (erf) GELU (op_design.md, Mechanism caps).
template <Dst Slot = Dst::D0>
struct SiluExact : UnaryOp<SiluExact<Slot>, Slot> {
    static ALWI void init() { silu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { silu_tile(to_u32(Slot) + slot_offset); }
};
template <Dst Slot = Dst::D0>
struct GeluExact : UnaryOp<GeluExact<Slot>, Slot> {
    static ALWI void init() { gelu_tile_init</*fast_and_approx=*/false>(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        gelu_tile</*fast_and_approx=*/false>(to_u32(Slot) + slot_offset);
    }
};

// The generic unary (act 4) as a chain element: one init per chain pass, then the activation per DEST lane.
template <Dst Slot = Dst::D0>
struct GenericUnary : UnaryOp<GenericUnary<Slot>, Slot> {
    static ALWI void init() { gen_act::init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { gen_act::apply(to_u32(Slot) + slot_offset, 1); }
};

}  // namespace compute_kernel_lib

using UnaryExact = std::
    conditional_t<is_generic, ckl::GenericUnary<>, std::conditional_t<act == 1, ckl::SiluExact<>, ckl::GeluExact<>>>;

// epilogue_swiglu_block (#3c): out(r, c) = silu(gate(r, c) [+ bias_g(c)]) * (up(r, c) [+ bias_u(c)]) over a
// (rows, cols) grid, packed row by row into cb_output_tiles. gate / up are Strided ranges of caller-fronted CBs (the
// (None, None) lifecycle Strided needs); with a bias, each operand is loaded by an FPU add against the bias row (Row
// broadcast: one bias tile per column; the gate bias at base 0, the up bias at `up_bias_base`). Shared by the
// in-block pairing and the R1b-bank partner exchange (GM_SWX).
// SwiGluMul grade: fp32 (degree-4 2^f, two Newton steps) for an fp32 output on 32-bit DEST, else bf16.
template <uint32_t cb_gate, uint32_t cb_up>
ALWI void swiglu_chain(
    DataflowBuffer& gate_dfb,
    DataflowBuffer& up_dfb,
    DataflowBuffer& bias_dfb,
    DataflowBuffer& out_dfb,
    uint32_t rows,
    uint32_t cols,
    ckl::StridedTileRange gate_range,
    ckl::StridedTileRange up_range,
    uint32_t up_bias_base) {
    using namespace ckl;
    constexpr bool grade = silu_fp32_precision && DST_ACCUM_MODE;
    constexpr auto in_gate = input(
        cb_gate,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        DataFormatReconfig::Enabled,
        TileAddressing::Strided);
    constexpr auto in_up = input(
        cb_up,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        DataFormatReconfig::Enabled,
        TileAddressing::Strided);
    using Pack =
        PackTile<output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter), SwiGluMul<grade>::out_slot>;
    const auto shape = IterationShape::grid(rows, cols).block_size(epilogue_block_tiles);
    if constexpr (has_bias) {
        constexpr auto in_bias = input(
            cb_bias_row,
            BroadcastDim::Row,
            WaitPolicy::None,
            PopPolicy::None,
            InputTileMapping::Row,
            DataFormatReconfig::Enabled,
            TileAddressing::Offset);
        eltwise_chain(
            shape,
            BinaryFpu<BinaryFpuOp::Add, in_gate, in_bias, Dst::D0>{gate_dfb, bias_dfb, gate_range, 0u},
            BinaryFpu<BinaryFpuOp::Add, in_up, in_bias, Dst::D1>{up_dfb, bias_dfb, up_range, up_bias_base},
            SwiGluMul<grade>{},  // result lands in the up slot (D1)
            Pack{out_dfb});
    } else {
        eltwise_chain(
            shape,
            CopyTile<in_gate, Dst::D0>{gate_dfb, gate_range},
            CopyTile<in_up, Dst::D1>{up_dfb, up_range},
            SwiGluMul<grade>{},  // result lands in the up slot (D1)
            Pack{out_dfb});
    }
}

// epilogue_block: cb_partials (one fronted block) -> cb_output_tiles (row by row).
ALWI void run_epilogue(
    CircularBuffer& partials_buf,
    CircularBuffer& row_buf,
    CircularBuffer& out_buf,
    DataflowBuffer& partials_dfb,
    DataflowBuffer& bias_dfb,
    DataflowBuffer& out_dfb) {
    using namespace ckl;
    if constexpr (is_swiglu) {
        // #3c: Strided addressing requires caller-managed (None, None) lifecycles on cb_partials.
        partials_buf.wait_front(block_tiles);
        swiglu_chain<cb_partials, cb_partials>(
            partials_dfb,
            partials_dfb,
            bias_dfb,
            out_dfb,
            block_m_tiles,
            half_n,
            StridedTileRange{0, block_n_tiles},
            StridedTileRange{half_n, block_n_tiles},
            /*up_bias_base=*/half_n);
        partials_buf.pop_front(block_tiles);
    } else if constexpr (has_bias) {
        // #3b: the helper waits / pops cb_partials per row group; the bias row lifecycle is the caller's. The
        // activation (if any) runs on the packer thread at the post-bias pack.
        add_bias_bcast_rows<BiasBroadcast::RowBroadcast, OutputCBLayout::TileRowMajor, PostBias, PackActivation>(
            partials_buf,
            row_buf,
            out_buf,
            BiasAddShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_n_tiles));
    } else if constexpr (none_interm_walk) {
        // 16-bit DEST, epilogue none, helper walk (GM_DEST16_NO_RELOAD): identity copy of the accumulated block.
        partials_buf.wait_front(block_tiles);
        eltwise_chain(
            IterationShape::grid(block_m_tiles, block_n_tiles).block_size(epilogue_block_tiles),
            CopyTile<
                input(
                    cb_partials,
                    WaitPolicy::None,
                    PopPolicy::None,
                    InputTileMapping::Block,
                    DataFormatReconfig::Enabled,
                    TileAddressing::Direct),
                Dst::D0>{partials_dfb},
            PackTile<output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter), Dst::D0>{out_dfb});
        partials_buf.pop_front(block_tiles);
    } else if constexpr (is_unary || is_generic) {
        // #3a (raw K-walk drain): the whole block fronted, one chain pass packs act(partials) row by row.
        partials_buf.wait_front(block_tiles);
        eltwise_chain(
            IterationShape::grid(block_m_tiles, block_n_tiles).block_size(epilogue_block_tiles),
            CopyTile<
                input(
                    cb_partials,
                    WaitPolicy::None,
                    PopPolicy::None,
                    InputTileMapping::Block,
                    DataFormatReconfig::Enabled,
                    TileAddressing::Direct),
                Dst::D0>{partials_dfb},
            UnaryExact{},
            PackTile<output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter), Dst::D0>{out_dfb});
        partials_buf.pop_front(block_tiles);
    }
}

#ifdef GM_SWX
// t2p2_swiglu_bank_exchange (host BANK_LOCAL_SWIGLU_XCHG): one-column bank units, so a core's block holds only gate
// columns (role 0) or only up columns (role 1). The partner's matching tiles arrive over the NoC in GM_SWX_CB, in the
// partials format (the K-accumulated value the epilogue sees today). The block's output rows are shared: the gate core
// runs rows [0, GM_SWX_ROWS), the up core rows [GM_SWX_ROWS, block_m) (none when GM_SWX_ROWS == block_m: one-sided
// exchange). GM_SWX_CB holds only the receiver's live rows (GM_SWX_ROWS rows, row 0 = the receiver's first kept row).
// out(r, c) = silu(gate(r, c) [+ bias_g(c)]) * (up(r, c) [+ bias_u(c)]), packed row by row; the bias row holds the gate
// bias then the up bias of the block's column positions (bias_row_tiles = 2 x block_n).
constexpr uint32_t swx_rows = GM_SWX_ROWS;
constexpr uint32_t swx_xchg_tiles = swx_rows * block_n_tiles;
static_assert(is_swiglu);
static_assert(swx_rows == block_m_tiles || 2 * swx_rows == block_m_tiles);
ALWI void swx_epilogue(bool up, DataflowBuffer& bias_dfb) {
    using namespace ckl;
    constexpr uint32_t cb_xchg = GM_SWX_CB;
    CircularBuffer partials_buf(cb_partials), xchg_buf(cb_xchg);
    DataflowBuffer partials_dfb(cb_partials), xchg_dfb(cb_xchg), out_dfb(cb_output_tiles);
    partials_buf.wait_front(block_tiles);
    xchg_buf.wait_front(swx_xchg_tiles);
    if (!up) {
        swiglu_chain<cb_partials, cb_xchg>(
            partials_dfb,
            xchg_dfb,
            bias_dfb,
            out_dfb,
            swx_rows,
            block_n_tiles,
            StridedTileRange{0, block_n_tiles},
            StridedTileRange{0, block_n_tiles},
            /*up_bias_base=*/block_n_tiles);
    } else {
        swiglu_chain<cb_xchg, cb_partials>(
            xchg_dfb,
            partials_dfb,
            bias_dfb,
            out_dfb,
            swx_rows,
            block_n_tiles,
            StridedTileRange{0, block_n_tiles},
            StridedTileRange{swx_rows * block_n_tiles, block_n_tiles},
            /*up_bias_base=*/block_n_tiles);
    }
    partials_buf.pop_front(block_tiles);
    xchg_buf.pop_front(swx_xchg_tiles);
}
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    // A residency: blocks per M-block (N-blocks, n fastest); A is popped after each group.
    [[maybe_unused]] const uint32_t nb_n = act_resident ? get_arg_val<uint32_t>(1) : 1;
#ifdef GM_SWX
    // swiglu bank exchange: role 0 = gate core, 1 = up core (swx_epilogue), 2 = idle core.
    const uint32_t swx_role = get_arg_val<uint32_t>(2);  // 2 = idle (no columns): no epilogue
    const bool swx_up = swx_role == 1;
    const bool swx_epi = swx_role == 0 || (swx_up && swx_rows != block_m_tiles);
#endif

    // matmul maps in0 -> SrcB, in1 -> SrcA: Reverse is mandatory.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles);
    // Packer-thread activation (matmul_block's folded pack / add_bias_bcast_rows): its init is the caller's, once.
    if constexpr (is_unary && (has_bias || unary_folded)) {
        ckl::ActivationInitHelper<PackActivation::activation, PackActivation::param0>::init();
    }

    CircularBuffer act_buf(cb_act_tiles), weight_buf(cb_weight_tiles), out_buf(cb_output_tiles), interm_buf(cb_interm);

    if constexpr (none_raw_walk && chunk_finish) {
        uint32_t ring_seq = 0;  // deliveries consumed: the operand rings' read slot (the chunked finish's ring offsets)
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            // cmp_matmul includes the chunked finish (cmp_finish) and its copies (cmp_chunk_copy)
            MaybeDeviceZoneScope("cmp_matmul");
            kw::matmul_accumulate_chunked<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k_tiles,
                num_k_blocks,
                last_block_k_tiles,
                chunk_l,
                GM_DEPTH_ACT,
                GM_DEPTH_WEIGHT,
                ragged_n,
                block_n_tiles>(cb_act_tiles, cb_weight_tiles, cb_partials, cb_output_tiles, ring_seq);
        }
    } else if constexpr (none_raw_walk) {
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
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
                ragged_n,
                block_n_tiles>(cb_act_tiles, cb_weight_tiles, cb_partials, cb_output_tiles);
        }
    } else if constexpr (!has_epilogue && !none_interm_walk) {
        const auto shape =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, 1);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const bool act_last_use = !act_resident || (block_idx + 1) % nb_n == 0;
            {
                MaybeDeviceZoneScope("cmp_matmul");
                // (silu / gelu here: unary_folded -- the activation rides the last K-block's pack)
                run_matmul<ckl::LastBlockTarget::Out, PackActivation>(act_buf, weight_buf, out_buf, interm_buf, shape);
            }
            if constexpr (act_resident) {
                if (act_last_use) {
                    act_buf.pop_front(block_m_tiles * block_k_tiles);  // the M-block's A, after its last N-block
                }
            }
        }
    } else {
        // cb_partials holds exactly one block: the epilogue drains it before the next block is accumulated.
        const auto shape =
            ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, 1);
        CircularBuffer row_buf(has_bias ? cb_bias_row : cb_partials);
        DataflowBuffer partials_dfb(cb_partials), out_dfb(cb_output_tiles),
            bias_dfb(has_bias ? cb_bias_row : cb_partials);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            {
                MaybeDeviceZoneScope("cmp_matmul");
                if constexpr (!kwalk_expressible) {
                    run_matmul<ckl::LastBlockTarget::Interm>(act_buf, weight_buf, out_buf, interm_buf, shape);
                } else {
                    kw::matmul_accumulate_interm<
                        sb_h,
                        sb_w,
                        in0_num_subblocks,
                        in1_num_subblocks,
                        block_k_tiles,
                        num_k_blocks,
                        last_block_k_tiles,
                        /*stream_out=*/false,
                        ragged_n,
                        block_n_tiles>(cb_act_tiles, cb_weight_tiles, cb_partials);
                }
            }
            // The walk leaves packer L1 accumulation on after a multi-K-block walk; the
            // epilogue packs fresh tiles (bias helper prerequisite: caller disables L1_ACC).
            pack_reconfig_l1_acc(0);
            if constexpr (has_bias) {
                row_buf.wait_front(bias_row_tiles);
            }
#ifdef GM_SWX
            // an up core of a one-sided exchange runs no rows: its writer ships and pops the partials
            if (swx_epi) {
                MaybeDeviceZoneScope("cmp_epilogue");
                swx_epilogue(swx_up, bias_dfb);
            }
#else
            {
                MaybeDeviceZoneScope("cmp_epilogue");
                run_epilogue(interm_buf, row_buf, out_buf, partials_dfb, bias_dfb, out_dfb);
            }
#endif
            if constexpr (has_bias) {
                row_buf.pop_front(bias_row_tiles);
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
