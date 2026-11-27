// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_linear compute — block operations `matmul_accumulate_block` + `epilogue_block` (op_design.md, Block
// Operation Realization 3, 4). One compute kernel family for every regime (R1 / R1a / R1b / R1d / R1e / R4).
//
// No bias: one compute_kernel_lib::matmul_block call per block of this core's region. The helper walks the
// num_k_blocks K-blocks (waiting / popping cb_act_tiles and cb_weight_tiles per K-block), accumulates the
// partial sums of the whole block in cb_partials with packer L1 accumulation (TileRowMajor spill, exact
// one-block capacity), reloads them on the last K-block and packs the result row group by row group into
// cb_output_tiles. With a single K-block there is no accumulator: cb_output_tiles is passed as the helper's
// same-format interm placeholder. The ragged last K-block is handled by LastKBlockInnerDim (only
// last_block_k_tiles FMA steps).
//
// Bias (`has_bias`): the K-walk packs its last K-block into cb_partials (LastBlockTarget::Interm: the whole block
// stays fronted there), then ONE epilogue block op, add_bias_bcast_rows<RowBroadcast, TileRowMajor>, reads it with
// the row-broadcast bias (cb_bias_row) and packs cb_output_tiles row group by row group. The bias row is waited
// once before the first batch's epilogue and popped after the last (the helper hands its lifecycle to the caller).
//
// Activation (`activation` CT): none in Phase 0's SUPPORTED. The relu-with-bias arm (PACK_RELU around the bias
// helper) is the seed's bias_relu path; the other cells of the op_design.md Epilogue table are a later
// refinement and static_assert here until they are built.
//
// K deliveries (Perf 2 head ramp, g1_linear_kschedule.hpp): both walks follow the reader's delivery schedule
// (LastKBlockInnerDim -> KS::kv); the raw walk reads A with the delivery's row stride under GM_COMPACT_A.
// K-walk under a bias (Perf 1): kw::matmul_accumulate_interm (g1_linear_kwalk.hpp) replaces
// compute_kernel_lib::matmul_block<..., LastBlockTarget::Interm, ...>. RAW-LLK, justified by measurement
// (PERF FOCUS 1 whole op 466.3 -> 441.5 us, output bit-identical): every matmul_block flavour writes the
// DEST offset (SETC16) before each output tile, ~1 FPU cycle per 16-cycle LoFi tile-K; the raw walk advances
// DEST with an address modifier on the last MVMUL instead, and reserves / pushes cb_partials once per block
// (no per-K-block drain on the unpack thread). Do NOT "fix" it back to the helper.
// Tournament 2 (perf_experiments/t2_raw_kwalk_hxw): the raw walk covers sb_h x sb_w subblocks (sb_w >= sb_h or
// sb_w == 1). RAW-LLK, justified by measurement: isolated K-walk 16x5 block 4 x 1 HiFi2 bf16 x bfp8 35.63 ->
// 33.06 cycles per tile-K, text-encoder MLP gate whole op 404.1 -> 379.3 us; epilogue walks bit-identical to the
// helper's Interm walk. The helper keeps the cases the raw walk cannot express: a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), operand residency, and the bias-free walks the host leaves on
// LastBlockTarget::Out (NONE_RAW_WALK gate: data-movement-bound splits).
//
// Operand residency (Refinement 8, R1 / R1a one-K-block walks). `weight_resident`: the core's single B
// block (its whole column range) is pushed once and reused by every M-block of the walk -- matmul_block's
// in1 policy WaitAndRetainOnLastBlock (wait, never pop with one K-block) -- and popped here after the
// last block. `act_resident` (the twin): each M-block's A is pushed once and reused by its nb_n N-blocks
// (in0 WaitAndRetainOnLastBlock), popped here after the last one. The header hands those pops to the
// caller under this policy.

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/bias_add_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_linear/kernels/g1_linear_kwalk.hpp"
#include "ttnn/ttnn/operations/g1_linear/kernels/g1_linear_kschedule.hpp"

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead).
// One execution per block (per batch slice under a bias). Each is recorded on all three TRISCs and
// is OCCUPANCY: cmp_matmul includes the helper's per-K-block cb_wait_front on A / B (unpack thread) and
// the reserve on cb_partials / cb_output_tiles (pack thread); cmp_epilogue includes the writer's
// back-pressure on cb_output_tiles. Ablate (SKIP_COMPUTE) before ranking.
//   cmp_matmul     the block's whole K-walk (matmul_block / kw::matmul_accumulate_interm); on the bias-free raw
//                  walk it includes the streamed identity copy of the last K-block's row groups
//   cmp_out_tail   (bias-free raw walk, inside cmp_matmul) the copy of the block's last row group, after the walk
//   cmp_epilogue   the bias epilogue over the accumulated block

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(1);
constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(2);
constexpr uint32_t cb_partials = get_compile_time_arg_val(3);
constexpr uint32_t block_batches = get_compile_time_arg_val(4);
constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(5);
constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(6);
constexpr uint32_t sb_h = get_compile_time_arg_val(7);
constexpr uint32_t sb_w = get_compile_time_arg_val(8);
constexpr uint32_t block_k_tiles = get_compile_time_arg_val(9);
constexpr uint32_t num_k_blocks = get_compile_time_arg_val(10);
constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(11);
constexpr uint32_t block_n_tiles = get_compile_time_arg_val(12);
constexpr bool has_bias = get_compile_time_arg_val(13) != 0;
constexpr uint32_t activation = get_compile_time_arg_val(14);  // ACT_* below
constexpr uint32_t cb_bias_row = get_compile_time_arg_val(15);
constexpr uint32_t block_m_tiles = get_compile_time_arg_val(16);
constexpr bool weight_resident = get_compile_time_arg_val(17) != 0;  // B fronted once, reused per block
constexpr bool act_resident = get_compile_time_arg_val(18) != 0;     // A fronted once per M-block
static_assert(!(weight_resident || act_resident) || (num_k_blocks == 1 && block_batches == 1));
static_assert(!(weight_resident && act_resident));

// The activation enum (host ACTIVATIONS, op_design.md Epilogue table).
constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;
static_assert(
    activation == ACT_NONE || (activation == ACT_RELU && has_bias),
    "activations other than bias + relu are a later refinement (op_design.md, Epilogue)");

// FMA step count per K-block: the balanced split leaves the last K-block narrower; the reader
// pushes the nominal block_k pages, so the garbage tail must never be summed.
// The K deliveries (Perf 2 head ramp, g1_linear_kschedule.hpp): the identity [block_k.., last] without
// GM_K_RAMP; with it, the ramp head then whole block_k deliveries then the remainder.
using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
static_assert(!gm_ks::ramp || num_k_blocks > 1, "a one-K-block walk keeps its single DEST accumulation");
struct LastKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const { return KS::kv(block); }
};

// No bias: no accumulator CB when there is a single K-block; the helper only needs a same-format placeholder.
// A bias always lands the last K-block in cb_partials.
constexpr uint32_t cb_interm = (has_bias || num_k_blocks > 1) ? cb_partials : cb_output_tiles;

// The raw K-walk (kw::matmul_accumulate_interm) is the bias path's walk wherever it can be expressed: it is
// written for sb_h x sb_w subblocks with a row walk (sb_w >= sb_h) or a one-column walk (sb_w == 1) over a whole
// block, with both operands waited / popped per K-block. Carve-outs (helper): a multi-column column walk
// (sb_h > sb_w > 1, 16-bit DEST only), and operand residency (WaitAndRetainOnLastBlock).
constexpr bool kwalk_expressible = (sb_w >= sb_h || sb_w == 1) && !act_resident && !weight_resident &&
                                   block_m_tiles == in0_num_subblocks * sb_h &&
                                   block_n_tiles == in1_num_subblocks * sb_w;
// Refinement 11 (host NONE_RAW_WALK -> GM_NONE_RAW_WALK): a bias-free multi-K-block walk takes the raw K-walk
// too -- it accumulates the whole block in cb_partials exactly as under a bias, and an identity copy moves it to
// cb_output_tiles. That copy replaces the helper's last-K-block reload of the partials, so the walk saves the
// helper's per-tile DEST-offset write. Tournament 2: the copy is streamed inside the walk (stream_out: the last
// K-block pushes cb_partials row group by row group and each is copied one row group behind the walk), so the
// output leaves during the last K-block instead of after it.
#ifndef GM_NONE_RAW_WALK
#define GM_NONE_RAW_WALK 0
#endif
constexpr bool none_raw_walk =
    GM_NONE_RAW_WALK != 0 && !has_bias && activation == ACT_NONE && num_k_blocks > 1 && kwalk_expressible;
// A compaction (head ramp) needs the raw walk: compute_kernel_lib::matmul_block strides A rows by block_k.
static_assert(!gm_ks::compact_a || (has_bias && kwalk_expressible), "GM_COMPACT_A needs the raw K-walk");
// The unpacker strides an sb_h > 1 subblock's A rows by block_k (llk_unpack_AB_matmul kt_dim): no compaction there
// (the host's k_head_ramp only compacts 1 x sb_w walks).
static_assert(!gm_ks::compact_a || sb_h == 1, "GM_COMPACT_A needs 1 x sb_w subblocks");

template <ckl::LastBlockTarget target>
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
        LastKBlockInnerDim>(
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

// epilogue_block: cb_partials (one fronted block) + cb_bias_row -> cb_output_tiles (row group by row group).
ALWI void run_bias_epilogue(CircularBuffer& partials_buf, CircularBuffer& bias_buf, CircularBuffer& out_buf) {
    using namespace ckl;
    // The helper waits / pops cb_partials per row group; the bias row lifecycle is the caller's.
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());
    }
    add_bias_bcast_rows<BiasBroadcast::RowBroadcast, OutputCBLayout::TileRowMajor>(
        partials_buf,
        bias_buf,
        out_buf,
        BiasAddShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_n_tiles));
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::none());  // PACK_RELU persists: off before the next block's partial spills
    }
}

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    // A residency: blocks per M-block (N-blocks, n fastest); A is popped after each group. R1 only.
    [[maybe_unused]] const uint32_t nb_n = act_resident ? get_arg_val<uint32_t>(1) : 1;

    // matmul maps in0 -> SrcB, in1 -> SrcA: Reverse is mandatory.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles);

    CircularBuffer act_buf(cb_act_tiles), weight_buf(cb_weight_tiles), out_buf(cb_output_tiles), interm_buf(cb_interm);

    if constexpr (none_raw_walk) {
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
                /*stream_out=*/true>(cb_act_tiles, cb_weight_tiles, cb_partials, cb_output_tiles);
        }
    } else if constexpr (!has_bias) {
        const auto shape = ckl::MatmulBlockShape::of(
            in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, block_batches);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            {
                MaybeDeviceZoneScope("cmp_matmul");
                run_matmul<ckl::LastBlockTarget::Out>(act_buf, weight_buf, out_buf, interm_buf, shape);
            }
            if constexpr (act_resident) {
                if ((block_idx + 1) % nb_n == 0) {
                    act_buf.pop_front(block_m_tiles * block_k_tiles);  // the M-block's A, after its last N-block
                }
            }
        }
    } else {
        // One batch slice per matmul call: cb_partials holds exactly one block, and the epilogue
        // must drain it before the next slice is accumulated.
        const auto shape = ckl::MatmulBlockShape::of(
            in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, /*batch=*/1);
        CircularBuffer bias_buf(cb_bias_row);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            for (uint32_t bi = 0; bi < block_batches; ++bi) {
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
                            last_block_k_tiles>(cb_act_tiles, cb_weight_tiles, cb_partials, cb_output_tiles);
                    }
                }
                // The walk leaves packer L1 accumulation on after a multi-K-block walk; the
                // epilogue packs fresh tiles (bias helper prerequisite: caller disables L1_ACC).
                pack_reconfig_l1_acc(0);
                if (bi == 0) {
                    bias_buf.wait_front(block_n_tiles);
                }
                {
                    MaybeDeviceZoneScope("cmp_epilogue");
                    run_bias_epilogue(interm_buf, bias_buf, out_buf);
                }
            }
            bias_buf.pop_front(block_n_tiles);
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
