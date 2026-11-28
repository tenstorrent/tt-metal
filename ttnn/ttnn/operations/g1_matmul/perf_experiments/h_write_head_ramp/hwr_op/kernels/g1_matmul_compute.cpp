// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_matmul compute — block operations `matmul_accumulate_block` + `activate_and_pack_block` (op_design.md).
//
// Helper walk: one compute_kernel_lib::matmul_block call per block of this core's region. The helper walks the
// K deliveries (waiting / popping cb_act_tiles and cb_weight_tiles per K-block), accumulates the partial sums of
// the whole block in cb_partials with packer L1 accumulation (TileRowMajor spill, exact one-block capacity),
// reloads them on the last K-block and packs the result row group by row group into cb_output_tiles. With a
// single K-block there is no accumulator: cb_output_tiles is passed as the helper's same-format interm
// placeholder. The ragged last K-block is handled by LastKBlockInnerDim (only last_block_k_tiles FMA steps).
// Phase 0 has no activation: the final pack is the plain K-sum (the activation phase rides this pack later).
//
// Raw K-walk (host NONE_RAW_WALK -> GM_NONE_RAW_WALK, kw::matmul_accumulate_interm in g1_matmul_kwalk.hpp):
// RAW-LLK, justified by measurement in that header (DEST advance by address modifier instead of a per-tile
// SETC16; one reserve / push of the partials block; the output streamed row group by row group during the last
// K-block). Text-encoder MLP gate whole op 404.1 -> 379.3 us; bit-identical to the helper walk. The helper keeps
// the cases the raw walk cannot express: a multi-column column walk (sb_h > sb_w > 1, 16-bit DEST only), operand
// residency, one-K-block walks, and the walks the host leaves on the helper (data-movement-bound splits).
//
// K deliveries (Perf 2 head ramp, g1_matmul_kschedule.hpp): both walks follow the reader's delivery schedule
// (LastKBlockInnerDim -> KS::kv).
//
// Regime R3 `block_sharded` (Refinement 5): K-block `own_kb` (this core's grid column) is its own resident
// A shard, pushed by the reader into cb_act_shard (backed on the shard, zero-copy); the helper's
// In0SourceFn selects that CB for the block (same data format as cb_act_tiles: both are A). Under the
// rotating row multicast (`own_round_slot`) the reader also pushes the own round's lockstep slot of
// cb_act_tiles; a PostKBlockFn retires it unread. Every other regime passes own_kb = NO_OWN_KB.
//
// Operand residency (Refinement 8, R1 / R1a one-K-block walks). `weight_resident`: the core's single B
// block (its whole column range) is pushed once and reused by every M-block of the walk -- matmul_block's
// in1 policy WaitAndRetainOnLastBlock (wait, never pop with one K-block) -- and popped here after the
// last block. `act_resident` (the twin): each M-block's A is pushed once and reused by its nb_n N-blocks
// (in0 WaitAndRetainOnLastBlock), popped here after the last one. The header hands those pops to the
// caller under this policy.
//
// Operand transposes (Refinement 4, host defines GM_A_T / GM_B_T, interleaved placement only):
//   transpose_b: matmul_block<transpose=true> -- the unpacker transposes each B tile on its way to SrcA (the reader
//                lands B's stored (N, K) tiles at their logical (k, n) slots).
//   transpose_a: block operation `transpose_a_kblock` (TransposeAKBlock below) as matmul_block's PreKBlockFn: per K
//                delivery, the K-block of stored (K, M) A tiles in cb_act_tiles (landed at their logical (row, k)
//                slots) is transposed tile by tile into cb_act_transposed, which is the matmul's in0; the helper
//                restores matmul state after it (InitMode::ShortAfterPreKBlock). RAW compute API (transpose_init /
//                transpose_block / pack_tile): no helper expresses a 32x32 tile transpose -- matmul_block's own
//                `transpose` acts on in1 only, and no eltwise_chain element issues transpose_init (op_design.md,
//                "Helpers considered and rejected for transpose_a_kblock"); the PreKBlockFn hook is the helper's
//                sanctioned extension point for it. cb_act_transposed is Float16_b for a block-float A (exact).
//   Both keep the helper walk (the raw K-walk multiplies untransposed operands only) and no A residency.
//
// Block operation `activate_and_pack_block` (Refinement 5, host define GM_ACT: 0 none, 1 relu, 2 silu, 3 gelu). The
// activation rides ONLY the final pack of the full K-sum, never a partial (op_design.md "Activation on a partial"):
//   helper walk: relu -> LastBlockTarget::OutWithRelu (PACK_RELU set by the helper at the last K-block); silu / gelu
//                -> the helper's packer-thread Activation slot (SiluActivation / GeluActivation<0>, accurate GELU).
//                The helper never clears PACK_RELU, so the PostKBlockFn (FinishKBlock) clears it after each batch's
//                last K-block, before the next batch / block packs partials; the transpose_a phase (PreKBlockFn, run
//                after the helper armed PACK_RELU) packs its transposed A tiles with PACK_RELU cleared.
//   raw K-walk:  the same activation on its final partials -> cb_output_tiles copy (kw::copy_tiles), never inside the
//                K-walk's partial packs (PACK_RELU armed / cleared around each copy).
// ActivationInitHelper::init() once at boot (silu / gelu): nothing else in this kernel uses the SFPU.

#include <cstdint>
#include <type_traits>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_kwalk.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_kschedule.hpp"

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead).
// One execution per block. Each is recorded on all three TRISCs and is OCCUPANCY: cmp_matmul includes the
// helper's per-K-block cb_wait_front on A / B (unpack thread) and the reserve on cb_partials / cb_output_tiles
// (pack thread). Ablate (SKIP_COMPUTE) before ranking.
//   cmp_matmul     the block's whole K-walk (matmul_block / kw::matmul_accumulate_interm); on the raw walk it
//                  includes the streamed copy of the last K-block's row groups to cb_output_tiles
//   cmp_out_tail   (raw walk, inside cmp_matmul) the copy of the block's last row group, after the walk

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
constexpr uint32_t block_m_tiles = get_compile_time_arg_val(13);
constexpr uint32_t cb_act_shard = get_compile_time_arg_val(14);      // R2 / R3: A's resident shard (zero-copy)
constexpr bool own_round_slot = get_compile_time_arg_val(15) != 0;   // R3a: retire the own round's slot
constexpr bool weight_resident = get_compile_time_arg_val(16) != 0;  // B fronted once, reused per block
constexpr bool act_resident = get_compile_time_arg_val(17) != 0;     // A fronted once per M-block
static_assert(!(weight_resident || act_resident) || (num_k_blocks == 1 && block_batches == 1));
static_assert(!(weight_resident && act_resident));
constexpr uint32_t NO_OWN_KB = 0xFFFFFFFFu;

// Refinement 4 operand transposes (host operand_defines; kernels/g1_matmul_operand.hpp has the reader's page maps).
#ifndef GM_A_T
#define GM_A_T 0
#endif
#ifndef GM_B_T
#define GM_B_T 0
#endif
#ifndef GM_CB_ACT_T
#define GM_CB_ACT_T 8
#endif
constexpr bool transpose_a = GM_A_T != 0;
constexpr bool transpose_b = GM_B_T != 0;
constexpr uint32_t cb_act_transposed = GM_CB_ACT_T;
static_assert(!transpose_a || !act_resident, "the transpose phase consumes A per K-block");
// The matmul's in0: the transposed copy under transpose_a, else the reader's (or the shard's) A.
constexpr uint32_t cb_in0 = transpose_a ? cb_act_transposed : cb_act_tiles;

// Refinement 5: the activation at the final pack (host activation_defines).
#ifndef GM_ACT
#define GM_ACT 0
#endif
static_assert(GM_ACT <= 3, "GM_ACT: 0 none, 1 relu, 2 silu, 3 gelu");
constexpr bool act_relu = GM_ACT == 1;
using FinalActivation = std::conditional_t<
    GM_ACT == 2,
    ckl::SiluActivation,
    std::conditional_t<GM_ACT == 3, ckl::GeluActivation<0>, ckl::NoneActivation>>;
constexpr ckl::LastBlockTarget final_target = act_relu ? ckl::LastBlockTarget::OutWithRelu : ckl::LastBlockTarget::Out;

// FMA step count per K-block: the balanced split leaves the last K-block narrower; the reader
// pushes the nominal block_k pages, so the garbage tail must never be summed.
// The K deliveries (Perf 2 head ramp, g1_matmul_kschedule.hpp): the identity [block_k.., last] without
// GM_K_RAMP; with it, the ramp head then whole block_k deliveries then the remainder.
using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
static_assert(!gm_ks::ramp || num_k_blocks > 1, "a one-K-block walk keeps its single DEST accumulation");
struct LastKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const { return KS::kv(block); }
};

// R3: K-block own_kb reads this core's resident A shard instead of cb_act_tiles.
struct OwnShardSource {
    uint32_t own_kb;
    ALWI uint32_t operator()(uint32_t block, uint32_t in0_cb_id) const {
        return block == own_kb ? cb_act_shard : in0_cb_id;
    }
};

// R3a: the own round's cb_act_tiles slot only kept the row's write pointers in lockstep; retire it.
struct RetireOwnRoundSlot {
    uint32_t own_kb;
    ALWI void operator()(uint32_t block, uint32_t /*num_k_blocks*/, bool /*is_last*/) const {
        if constexpr (own_round_slot) {
            if (block == own_kb) {
                CircularBuffer act_buf(cb_act_tiles);
                act_buf.wait_front(block_m_tiles * block_k_tiles);
                act_buf.pop_front(block_m_tiles * block_k_tiles);
            }
        }
    }
};

// The helper walk's PostKBlockFn: the R3a retire, then (relu) clear PACK_RELU after the batch's final pack -- the
// helper arms it at the last K-block and never clears it, and the next batch / block packs partials.
struct FinishKBlock {
    uint32_t own_kb;
    ALWI void operator()(uint32_t block, uint32_t num_k_blocks, bool is_last) const {
        RetireOwnRoundSlot{own_kb}(block, num_k_blocks, is_last);
        if constexpr (act_relu) {
            if (is_last) {
                PACK((llk_pack_relu_config(ReluConfig::none())));
            }
        }
    }
};

// Block operation `transpose_a_kblock` (transpose_a only): K delivery `block`'s A tiles, cb_act_tiles ->
// cb_act_transposed at the same slot indices (row r's valid K tiles r * block_k + [0, kv)), DEST_AUTO_LIMIT tiles per
// DEST acquire. One transpose_init + format reconfig per K-block, not per tile; matmul state is restored by the
// helper (ShortAfterPreKBlock). The packer's L1 accumulation (left on by the previous K-block's partial pack) is
// turned off first: the transposed tiles overwrite their slots.
struct TransposeAKBlock {
    ALWI void operator()(uint32_t block, uint32_t /*num_k_blocks*/, bool is_last) const {
        if constexpr (transpose_a) {
            if constexpr (act_relu) {
                if (is_last) {
                    PACK((llk_pack_relu_config(ReluConfig::none())));  // the helper armed it for the final pack
                }
            }
            constexpr uint32_t tiles = block_m_tiles * block_k_tiles;
            const uint32_t kv = KS::kv(block);
            CircularBuffer in_buf(cb_act_tiles), out_buf(cb_act_transposed);
            reconfig_data_format_srca(cb_act_tiles);  // the transpose unpacks A on SrcA (the matmul left B there)
            pack_reconfig_data_format(cb_act_transposed);
            PACK((llk_pack_reconfig_l1_acc(0)));
            transpose_init(cb_act_tiles);
            in_buf.wait_front(tiles);
            out_buf.reserve_back(tiles);
            for (uint32_t r = 0; r < block_m_tiles; ++r) {
                for (uint32_t k0 = 0; k0 < kv; k0 += compute_kernel_lib::DEST_AUTO_LIMIT) {
                    const uint32_t n = (kv - k0) < compute_kernel_lib::DEST_AUTO_LIMIT
                                           ? (kv - k0)
                                           : compute_kernel_lib::DEST_AUTO_LIMIT;
                    const uint32_t t0 = r * block_k_tiles + k0;
                    tile_regs_acquire();
                    transpose_block(cb_act_tiles, t0, 0, n);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < n; ++j) {
                        pack_tile<true>(j, cb_act_transposed, t0 + j);
                    }
                    tile_regs_release();
                }
            }
            out_buf.push_back(tiles);
            in_buf.pop_front(tiles);
            if constexpr (act_relu) {
                if (is_last) {
                    PACK((llk_pack_relu_config(ReluConfig::zero())));  // back on for the final pack
                }
            }
        }
    }
};

// No accumulator CB when there is a single K-block: the helper only needs a same-format placeholder.
constexpr uint32_t cb_interm = num_k_blocks > 1 ? cb_partials : cb_output_tiles;

// The raw K-walk is written for sb_h x sb_w subblocks with a row walk (sb_w >= sb_h) or a one-column walk
// (sb_w == 1) over a whole block, with both operands waited / popped per K-block. Carve-outs (helper): a
// multi-column column walk (sb_h > sb_w > 1, 16-bit DEST only), operand residency (WaitAndRetainOnLastBlock).
constexpr bool kwalk_expressible = (sb_w >= sb_h || sb_w == 1) && !act_resident && !weight_resident && !transpose_a &&
                                   !transpose_b && block_m_tiles == in0_num_subblocks * sb_h &&
                                   block_n_tiles == in1_num_subblocks * sb_w;
// Refinement 11 (host NONE_RAW_WALK -> GM_NONE_RAW_WALK): a multi-K-block walk takes the raw K-walk; it
// accumulates the whole block in cb_partials and streams each row group of the last K-block to cb_output_tiles.
#ifndef GM_NONE_RAW_WALK
#define GM_NONE_RAW_WALK 0
#endif
constexpr bool none_raw_walk = GM_NONE_RAW_WALK != 0 && num_k_blocks > 1 && kwalk_expressible;

ALWI void run_matmul(
    CircularBuffer& act_buf,
    CircularBuffer& weight_buf,
    CircularBuffer& out_buf,
    CircularBuffer& interm_buf,
    const ckl::MatmulBlockShape& shape,
    uint32_t own_kb) {
    ckl::matmul_block<
        transpose_b,
        /*packer_l1_acc=*/true,
        final_target,
        ckl::OutputCBLayout::TileRowMajor,
        transpose_a ? ckl::matmul_config::InitMode::ShortAfterPreKBlock : ckl::matmul_config::InitMode::Short,
        act_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        weight_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::NoPostCompute,
        TransposeAKBlock,
        FinishKBlock,
        /*untilize_block_ct_dim=*/0,
        LastKBlockInnerDim,
        OwnShardSource,
        ckl::NoIn1BaseOffset,
        /*caller_owns_pack_target=*/false,
        FinalActivation>(
        act_buf,
        weight_buf,
        out_buf,
        interm_buf,
        shape,
        ckl::NoPostCompute{},
        TransposeAKBlock{},
        /*in1_per_core_w=*/block_n_tiles,
        /*out_row_width=*/block_n_tiles,
        FinishKBlock{own_kb},
        LastKBlockInnerDim{},
        OwnShardSource{own_kb});
}

// h_write_head_ramp (perf experiment, host HWR_ROW_HEAD -> GM_HWR_ROW_HEAD): the first N-block of an A-resident M-block
// consumes A row group by row group (cumulative cb_wait_front), as the reader pushes it, so the first output row group
// is packed once A row group 0 + B have landed instead of the whole resident A block. RAW compute API (the same
// matmul_block_init / matmul_block / pack_tile sequence the helper issues for a one-K-block TileRowMajor walk): the
// helper (compute_kernel_lib::matmul_block) waits the whole in0 block per K-block and has no per-row-group in0 wait.
#ifndef GM_HWR_ROW_HEAD
#define GM_HWR_ROW_HEAD 0
#endif
constexpr bool hwr_row_head = GM_HWR_ROW_HEAD != 0 && act_resident;
static_assert(GM_HWR_ROW_HEAD == 0 || (act_resident && !transpose_a && num_k_blocks == 1 && block_batches == 1));

ALWI void row_head_block(CircularBuffer& act_buf, CircularBuffer& weight_buf, CircularBuffer& out_buf) {
    // The helper's prologue (DataFormatReconfig::INPUT_AND_OUTPUT, InitMode::Short); interm == out (one K-block).
    reconfig_data_format(cb_weight_tiles, cb_in0);
    PACK((pack_reconfig_data_format(cb_output_tiles)));
    ckernel::matmul_block_init(cb_in0, cb_weight_tiles, transpose_b, sb_w, sb_h, block_k_tiles);
    if constexpr (act_relu) {
        PACK((llk_pack_relu_config(ReluConfig::zero())));
    }
    constexpr uint32_t out_num_tiles = sb_h * sb_w;
    constexpr uint32_t row_group_tiles = sb_h * block_n_tiles;
    const uint32_t inner_steps = KS::kv(0);
    weight_buf.wait_front(block_k_tiles * block_n_tiles);
    for (uint32_t g = 0; g < in0_num_subblocks; ++g) {
        act_buf.wait_front((g + 1) * sb_h * block_k_tiles);  // A row groups 0..g (the reader pushes them in order)
        out_buf.reserve_back(row_group_tiles);
        for (uint32_t j = 0; j < in1_num_subblocks; ++j) {
            tile_regs_acquire();
            uint32_t in0_index = g * sb_h * block_k_tiles;
            uint32_t in1_index = j * sb_w;
            for (uint32_t kk = 0; kk < inner_steps; ++kk) {
                ckernel::matmul_block(
                    cb_in0, cb_weight_tiles, in0_index, in1_index, 0, transpose_b, sb_w, sb_h, block_k_tiles);
                ++in0_index;
                in1_index += block_n_tiles;
            }
            tile_regs_commit();
            if constexpr (FinalActivation::activation != KernelActivation::NONE) {
                ckl::apply_activation_from_pack<
                    FinalActivation::activation,
                    FinalActivation::param0,
                    FinalActivation::param1,
                    FinalActivation::param2>(out_num_tiles);
            } else {
                tile_regs_wait();
            }
            PACK((pack_reconfig_data_format(cb_output_tiles)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            ckl::pack_subblock_row_strided(0, cb_output_tiles, j * sb_w, block_n_tiles, sb_h, sb_w);
            tile_regs_release();
        }
        out_buf.push_back(row_group_tiles);
    }
    weight_buf.pop_front(block_k_tiles * block_n_tiles);  // in1 WaitAndPopPerKBlock
    if constexpr (act_relu) {
        PACK((llk_pack_relu_config(ReluConfig::none())));  // FinishKBlock
    }
}

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t own_kb = get_arg_val<uint32_t>(1);  // R3: this core's K shard; NO_OWN_KB elsewhere
    // A residency: blocks per M-block (N-blocks, n fastest); A is popped after each group. R1 only.
    [[maybe_unused]] const uint32_t nb_n = act_resident ? get_arg_val<uint32_t>(2) : 1;

    // matmul maps in0 -> SrcB, in1 -> SrcA: Reverse is mandatory.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_weight_tiles, cb_output_tiles);
    ckl::ActivationInitHelper<FinalActivation::activation, FinalActivation::param0, FinalActivation::param1>::init();

    CircularBuffer act_buf(cb_in0), weight_buf(cb_weight_tiles), out_buf(cb_output_tiles), interm_buf(cb_interm);

    if constexpr (none_raw_walk) {
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            // cmp_matmul includes the streamed copy (the last K-block's row groups -> cb_output_tiles)
            MaybeDeviceZoneScope("cmp_matmul");
            kw::matmul_accumulate_interm<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k_tiles,
                num_k_blocks,
                last_block_k_tiles,
                act_relu,
                FinalActivation>(
                cb_act_tiles,
                cb_weight_tiles,
                cb_partials,
                cb_output_tiles,
                OwnShardSource{own_kb},
                RetireOwnRoundSlot{own_kb});
        }
    } else {
        const auto shape = ckl::MatmulBlockShape::of(
            in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, block_batches);
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            {
                MaybeDeviceZoneScope("cmp_matmul");
#ifdef GM_ABLATE_MM
                // Perf tooling (host ABLATE_DEFINES): the helper walk's CB traffic with no math -- per batch, every
                // K delivery's operand wait (+ pop unless resident), then the block's output pushes in the helper's
                // quanta (one per row group, or per subblock under SubblockMajor). The output is garbage.
                for (uint32_t bi = 0; bi < block_batches; ++bi) {
                    for (uint32_t d = 0; d < KS::n; ++d) {
                        act_buf.wait_front(block_m_tiles * block_k_tiles);
                        weight_buf.wait_front(block_k_tiles * block_n_tiles);
                        if constexpr (!act_resident) {
                            act_buf.pop_front(block_m_tiles * block_k_tiles);
                        }
                        if constexpr (!weight_resident) {
                            weight_buf.pop_front(block_k_tiles * block_n_tiles);
                        }
                    }
                    for (uint32_t g = 0; g < in0_num_subblocks; ++g) {
                        out_buf.reserve_back(sb_h * block_n_tiles);
                        out_buf.push_back(sb_h * block_n_tiles);
                    }
                }
#else
                if (hwr_row_head && block_idx % nb_n == 0) {
                    row_head_block(act_buf, weight_buf, out_buf);
                } else {
                    run_matmul(act_buf, weight_buf, out_buf, interm_buf, shape, own_kb);
                }
#endif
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
