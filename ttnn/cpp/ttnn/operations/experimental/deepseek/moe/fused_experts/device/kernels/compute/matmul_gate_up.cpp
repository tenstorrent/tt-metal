// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#ifdef FE_CUSTOM_MM
#include "api/compute/experimental/custom_mm.h"
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "../persistent.h"

// The shared gate_up's K-split (see the program factory's shared_split): 1 = off.
#ifndef FE_SHARED_SPLIT
#define FE_SHARED_SPLIT 1u
#endif
// The serial path's gate_up K-split (see the program factory's kspl): 1 = off. Core p + s * num_producers multiplies
// K-part s of producer p's [gate | up] slice; parts past the first send it (cb_mm, fp32) into the producer's
// FE_CB_KPART, which the producer adds onto its own before the SwiGLU.
#ifndef FE_KSPLIT
#define FE_KSPLIT 1u
#endif
// The routed gate_up's K-split (see the program factory's routed_split): 1 = off.
#ifndef FE_ROUTED_SPLIT
#define FE_ROUTED_SPLIT 1u
#endif

// Per-core gate_up matmul + SwiGLU gate + down matmul (runs on every compute core).
//
// The B (<= 32) tokens of the batch are the rows of a single tile row, so every matmul below already
// computes all B tokens at once and nothing here loops over tokens: an expert's weights are unpacked
// once and serve every token that selected it. The tokens are separated only at the weighted
// accumulation, by the per-token routing-weight tile (phase 2).
//
// The selected experts are processed in BLOCKS of `experts_block`, and both phases below run once per
// block: only one block's activations are resident in cb_act, which is what allows far more experts
// than L1 could hold at once. The accumulator spans all blocks, so the weighted sum is unaffected --
// only the first expert of the first block starts it and only the last expert of the last block
// finishes it.
//
// PHASE 1 (SwiGLU cores only -- those owning a slice of the I dim):
//   Each SwiGLU core owns a 2-tile (64 column) slice of the SwiGLU output I dimension. Its
//   gate_up weight shard ([K, 128] == [k_tiles, 4] tiles) holds the gate columns (tile cols
//   0,1) and paired up columns (tile cols 2,3) for that slice. For every selected expert:
//       gate = x @ gate_w   (cb_weights tile cols 0,1) -> [32, 64]
//       up   = x @ up_w     (cb_weights tile cols 2,3) -> [32, 64]
//       cb_out = silu(clamp(gate, max=limit)) * clamp(up, -limit, limit) -> [32, 64]
//   where x (cb_input) is resident as Kt == H/32 activation tiles, each holding all B tokens, and is
//   reused by every block. cb_out (this core's 2-tile slice of act[B, I]) is scattered by the writer
//   to core {0,0}, gathered into the block's activations, and broadcast back into every core's cb_act.
//
// PHASE 2 (all cores): the down matmul, scaled by each token's routing weight for the expert and
//   accumulated into a single output tile row. cb_act holds the block's activations, act[B, I] per
//   expert (i_tiles tiles each, K order). For each expert, each core multiplies its down weight shard
//   ([I, H/64] == [i_tiles, 2] tiles) to produce its 2-tile (64 column) slice of down_e[B, H], scales
//   it by the per-token routing-weight tile (cb_rscalar, row b = token b's weight for this expert),
//   and accumulates:
//       down_e = act @ down_w   (cb_down_w tile (k, n) at k*2 + n) -> [32, 64]
//       out   += routing_w[:, e] * down_e   (summed over all active experts)
//   The running sum ping-pongs through cb_acc; the final expert writes cb_down_out, which the
//   writer drains once into the [1, B, H] DRAM output tile row.
//
// Compile-time args:
//   0: num_active   (routing-selected experts to run)
//   1: k_tiles      (H / 32, gate_up contraction)
//   2: i_tiles      (I / 32; SwiGLU output cols AND down contraction (act K-tiles))
//   3: cb_input     (activation tiles)
//   4: cb_weights   (this core's per-expert [K, 128] gate+up slice)
//   5: cb_mm        (gate_up matmul staging: 4 tiles = gate 0,1 | up 2,3; reused for down)
//   6: cb_out       (this core's 2 SwiGLU output tiles per expert)
//   7: limit_bits   (SwiGLU clamp limit as a float bit pattern)
//   8: cb_act       (one block of gathered activations, act[B, I] per expert)
//   9: cb_down_w    (this core's per-expert [I, 64] down slice = i_tiles*2 tiles)
//  10: cb_down_out  (this core's 2 accumulated output tiles, written once)
//  11: cb_rscalar   (routing-weight tiles for the current block; row b = token b's weight)
//  12: cb_acc       (running weighted-sum accumulator, ping-ponged across experts)
//  13: cb_wtmp      (staging for one expert's weighted down output before the accumulate)
//  14: num_producers (number of SwiGLU cores; each owns i_tiles/num_producers of the I dim)
//  15: experts_block (experts per block; the activation block held in cb_act at once)
//  16: gate_up_reserve_tiles (pages one gate_up push occupies in cb_weights: >= the slice itself,
//      or one of slice / reserve K-pieces when below it)
//  17: down_reserve_tiles    (pages a down slice occupies in cb_weights, >= the slice itself)
//  18-22: cores_per_expert, shards_per_core, i_shards_per_core, num_expert_groups, cb_reduce
//  23: shared_i_tiles  (6-expert path's shared expert I-tiles; 0 without one)
//  24: shared_slots    (cb_act tiles each group reserves for its shared tiles)
//  25: cb_shared_gate_up (streamed [shared_chunk_k, 2] gate|up chunks)
//  26: cb_shared_down  (one [shared_slots, 2] slot per H-slice)
//  27: shared_chunk_k
//  28: shared_limit_bits (shared SwiGLU clamp limit as a float bit pattern; +inf = unclamped)
//  29: shared_first_local (local core of a group's first shared tile)
//
// Runtime args:
//   0: core_index (this core's flat grid index, x*GRID_Y + y)
//   1: down_local (6-expert path: 0xFFFFFFFF on a gate_up-only 9th-row core, which skips the down
//      matmul and the reduce)
//
// FE_CUSTOM_MM (Blackhole, input tile {1, 2, 4, 8} x 32): the gate_up and routed down matmuls run
// matmul_decode's custom_mm, one call per output block, which fixes the program at LoFi with a 16-bit
// DEST. The routing-weight multiply is the one FPU op that loses precision at LoFi, so it pins HiFi4.
//
// FE_PERSISTENT (6-expert path): the body runs once per iteration (see persistent.h). Every core then
// takes the input -- its pop, the last CB operation, is what the reader's ready report waits on --
// and only the root chip (FE_REDUCE_ROOT) sums the reduced slots, from the iteration's half of them.

// mul_init / mul_tiles at HiFi4 whatever the program's fidelity.
ALWI void mul_tiles_hifi4_init(uint32_t icb0, uint32_t icb1) {
    mul_init(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(
        icb0, icb1, true)));
}

ALWI void mul_tiles_hifi4(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    UNPACK((llk_unpack_AB(icb0, icb1, itile0, itile1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true)));
}

void kernel_main() {
    constexpr uint32_t num_active = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t i_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t cb_input_id_ct = get_compile_time_arg_val(3);
    constexpr uint32_t cb_weights_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_mm_id_ct = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out_id_ct = get_compile_time_arg_val(6);
    constexpr uint32_t limit_bits = get_compile_time_arg_val(7);
    constexpr uint32_t cb_act_id_ct = get_compile_time_arg_val(8);
    constexpr uint32_t cb_down_w_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_down_out_id_ct = get_compile_time_arg_val(10);
    constexpr uint32_t cb_rscalar_id_ct = get_compile_time_arg_val(11);
    constexpr uint32_t cb_acc_id_ct = get_compile_time_arg_val(12);
    constexpr uint32_t cb_wtmp_id_ct = get_compile_time_arg_val(13);
    constexpr uint32_t num_producers = get_compile_time_arg_val(14);
    constexpr uint32_t experts_block = get_compile_time_arg_val(15);
    constexpr uint32_t gate_up_reserve_tiles = get_compile_time_arg_val(16);
    constexpr uint32_t down_reserve_tiles = get_compile_time_arg_val(17);
    constexpr uint32_t cores_per_expert = get_compile_time_arg_val(18);
    constexpr uint32_t shards_per_core = get_compile_time_arg_val(19);
    constexpr uint32_t i_shards_per_core = get_compile_time_arg_val(20);
    constexpr uint32_t num_expert_groups = get_compile_time_arg_val(21);
    constexpr uint32_t cb_reduce_id_ct = get_compile_time_arg_val(22);
    constexpr uint32_t shared_i_tiles = get_compile_time_arg_val(23);
    constexpr uint32_t shared_slots = get_compile_time_arg_val(24);
    constexpr uint32_t cb_shared_gate_up_id = get_compile_time_arg_val(25);
    constexpr uint32_t cb_shared_down_id = get_compile_time_arg_val(26);
    constexpr uint32_t shared_chunk_k = get_compile_time_arg_val(27);
    constexpr uint32_t shared_limit_bits = get_compile_time_arg_val(28);
    constexpr uint32_t shared_first_local = get_compile_time_arg_val(29);
#ifdef FE_ALL_REDUCE
    constexpr uint32_t cb_ar_scratch_id = get_compile_time_arg_val(30);
    constexpr uint32_t cb_ar_out_id = get_compile_time_arg_val(31);
    constexpr uint32_t ar_ring_size = get_compile_time_arg_val(32);
#endif

    const uint32_t core_index = get_arg_val<uint32_t>(0);
    const uint32_t local_idx = core_index % cores_per_expert;
    const bool swiglu_core = local_idx < num_producers;
    const uint32_t expert_group = core_index / cores_per_expert;
    const bool down_core = get_arg_val<uint32_t>(1) != 0xFFFFFFFFu;
#if FE_GROUP_EXPERTS > 1
    // Several rows: the folder of H-slice expert_group (see the reduce below).
    const bool is_root = down_core && expert_group < shards_per_core;
#else
    const bool is_root = expert_group == 0 && down_core;
#endif
    // 6-expert path's shared expert: the group's I-tiles are expert_group, expert_group + 6, ...,
    // and tile j runs on local core j + shared_first_local (see SharedExpert in fetch_gate_up.h).
    const uint32_t shared_tiles =
        expert_group < shared_i_tiles ? (shared_i_tiles - expert_group + num_expert_groups - 1) / num_expert_groups : 0;
    const bool shared_core = local_idx >= shared_first_local && local_idx < shared_first_local + shared_tiles;
    // FE_SHARED_SPLIT > 1: cores [shared_first_local, + FE_SHARED_SPLIT) each multiply a K-range of the group's one
    // shared tile; part 0 (the shared core itself) adds the others' partials, which its writer lands in cb_wtmp.
    const bool shared_split_core = FE_SHARED_SPLIT > 1u && shared_tiles == 1u && local_idx >= shared_first_local &&
                                   local_idx < shared_first_local + FE_SHARED_SPLIT;
    const uint32_t shared_part = shared_split_core ? local_idx - shared_first_local : 0u;
    // FE_ROUTED_SPLIT > 1: producer c multiplies the first K-half of its gate_up slice, its partner (local core
    // cores_per_expert / 2 + c) the second, whose partial its writer lands in the producer's cb_wtmp.
    const bool routed_partner =
        FE_ROUTED_SPLIT > 1u && local_idx >= FE_PARTNER_BASE && local_idx < FE_PARTNER_BASE + num_producers;
    // Odd groups' readers deliver their K-pieces in reverse (see fetch_gate_up.h): see piece_of below.
    const bool reverse_pieces = FE_ROUTED_SPLIT > 1u && (expert_group & 1u) != 0u;
#if defined(FE_PERSISTENT)
    const bool uses_input = true;
#else
    const bool uses_input = swiglu_core || shared_core || shared_split_core || routed_partner ||
                            (FE_KSPLIT > 1u && core_index < FE_KSPLIT * num_producers);
#endif
    const bool kpart_core = FE_KSPLIT > 1u && num_expert_groups == 1 && core_index < FE_KSPLIT * num_producers;

    constexpr uint32_t kOutTilesPerCore = 2;
    // This core's share of the SwiGLU I dim, and the gate|up tile-column width of its gate_up
    // shard (the first swiglu_tiles cols are gate, the next swiglu_tiles are the paired up).
    // On the 6-expert path each core covers i_shards_per_core of those slices, so the per-matmul
    // width stays one I-tile (DST holds gate+up together).
    constexpr uint32_t swiglu_tiles =
        num_expert_groups > 1 ? (i_tiles / (num_producers * i_shards_per_core)) : (i_tiles / num_producers);
    constexpr uint32_t kShardTileCols = 2 * swiglu_tiles;
    // The gate_up ([K, 128]) and down ([I, 64] == [i_tiles, 2]) weight slots in cb_weights are waited
    // on and popped by their *_reserve_tiles page counts, which the host may have padded past the
    // slice itself so both phases advance the shared CB by the same stride (see the program factory).
    // The matmuls index tiles from the front of a slot, so any pad is simply never read.
    constexpr uint32_t kNumBlocks = (num_active + experts_block - 1) / experts_block;
    // A gate_up reserve below the slice splits it into K-pieces of reserve tiles (the serial path's
    // halves; see fetch_weight_one), whose partial sums accumulate in DST across the pieces.
    constexpr uint32_t kGateUpSliceTiles = k_tiles * kShardTileCols;
    constexpr uint32_t kGateUpPieces =
        gate_up_reserve_tiles < kGateUpSliceTiles ? kGateUpSliceTiles / gate_up_reserve_tiles : 1;
    constexpr uint32_t kPieceK = k_tiles / kGateUpPieces;
    // The K-pieces each of a producer and its partner multiplies (all of them unsplit).
    constexpr uint32_t kMyPieces = kGateUpPieces / FE_ROUTED_SPLIT;
    static_assert(FE_ROUTED_SPLIT == 1u || kMyPieces * FE_ROUTED_SPLIT == kGateUpPieces, "whole K-pieces per part");
    // The K-piece (of this core's half) that its p-th received piece is (an involution: also the CB position of piece
    // p among an expert's pieces). Several rows: from the reader's per-expert flags (persistent.h kFeHdrPieceFlags),
    // read after the pieces' wait_front, by which point the reader has written them; there the pieces are chained in K
    // order whatever the read order, so an expert's activation is the same bits whichever group runs it.
    auto piece_of = [&](uint32_t p, uint32_t j) -> uint32_t {
#if FE_GROUP_EXPERTS > 1
        // The reader's slot s holds piece (s + rotation) % kMyPieces (fetch_gate_up.h rotate_of).
        (void)reverse_pieces;
        invalidate_l1_cache();
        const uint32_t rot = (fe_header(kFeHdrPieceFlags) >> (4u * j)) & 0xFu;
        return (p + kMyPieces - rot) % kMyPieces;
#else
        (void)j;
        return reverse_pieces ? kMyPieces - 1u - p : p;
#endif
    };
    // Gate and up then share one DST acquire: 4 fp32 tiles at half sync.
    static_assert(kGateUpPieces == 1 || kShardTileCols <= 4, "a split gate_up slice holds gate and up in DST at once");
#ifdef FE_CUSTOM_MM
    // custom_mm writes the whole [gate | up] slice in one call: 8 16-bit tiles at half sync.
    static_assert(kShardTileCols <= 8, "custom_mm holds gate and up in DST at once");
#endif

    // 6-expert path: the producers fold the routing weight into the activation they scatter (SwiGLU output times
    // the group's per-token weight tile), so the down cores' matmul output needs no weighting pass. Only where
    // every producer is a down core (it builds the weight tile): 16-core groups, not the 18-core tall ones,
    // whose 9th-row cores run gate_up only; and the weight tile needs a free DST slot after gate | up.
#ifdef FE_CUSTOM_MM
    constexpr uint32_t kDstTiles = 8;
#else
    constexpr uint32_t kDstTiles = 4;
#endif
    constexpr bool kScaledAct = num_expert_groups > 1 && cores_per_expert == 16 && kShardTileCols < kDstTiles;
#if FE_GROUP_EXPERTS > 1
    // Several experts per group (persistent several-row requests): every expert's down slice is chained in DEST,
    // so the activation must arrive weighted, and custom_mm runs the chain.
    static_assert(kScaledAct, "several experts per group take the weighted activation");
#ifndef FE_CUSTOM_MM
    static_assert(FE_GROUP_EXPERTS == 1, "several experts per group chain their down slices with custom_mm");
#endif
#endif

    // gate: clamp(min = -inf, max = limit); up: clamp(min = -limit, max = limit).
    constexpr uint32_t kNegInfBits = 0xFF800000u;
    constexpr uint32_t neg_limit_bits = limit_bits ^ 0x80000000u;

    CircularBuffer w_cb(cb_weights_id);
    CircularBuffer down_w_cb(cb_down_w_id);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_input_id_ct, cb_weights_id, cb_mm_id_ct);
    matmul_init(cb_input_id_ct, cb_weights_id);

    // The persistent op's iteration (the hit count's tag).
    uint32_t fe_iter = 0;
    (void)fe_iter;
    // The tile shape the packer is set up for (FE_NATIVE_ONE_ROW): every CB packed in an iteration has the
    // iteration's tile shape, so a pack init with the tile dims once the shape changes covers the iteration; the
    // unpacker is reconfigured in full before each phase anyway.
    bool pack_one_row = false;
    (void)pack_one_row;
    auto iteration = [&]() {
        // FE_NATIVE_ONE_ROW: a one-row request (persistent.h kFeHdrRows) runs on the tile-shaped CBs' 1x32 aliases.
        const bool one_row = fe_one_row();
        const uint32_t cb_input_id = fe_cb(cb_input_id_ct, one_row);
        const uint32_t cb_mm_id = fe_cb(cb_mm_id_ct, one_row);
        const uint32_t cb_out_id = fe_cb(cb_out_id_ct, one_row);
        const uint32_t cb_act_id = fe_cb(cb_act_id_ct, one_row);
        const uint32_t cb_down_out_id = fe_cb(cb_down_out_id_ct, one_row);
        const uint32_t cb_rscalar_id = fe_cb(cb_rscalar_id_ct, one_row);
        const uint32_t cb_acc_id = fe_cb(cb_acc_id_ct, one_row);
        const uint32_t cb_wtmp_id = fe_cb(cb_wtmp_id_ct, one_row);
        const uint32_t cb_reduce_id = fe_cb(cb_reduce_id_ct, one_row);
#if defined(FE_NATIVE_ONE_ROW)
        if (one_row != pack_one_row) {
            pack_reconfig_data_format<true>(cb_mm_id);
            pack_one_row = one_row;
        }
#endif
        CircularBuffer in_cb(cb_input_id);
        CircularBuffer mm_cb(cb_mm_id);
        CircularBuffer out_cb(cb_out_id);
        CircularBuffer act_cb(cb_act_id);
        CircularBuffer down_out_cb(cb_down_out_id);
        CircularBuffer rscalar_cb(cb_rscalar_id);
        CircularBuffer acc_cb(cb_acc_id);
        CircularBuffer wtmp_cb(cb_wtmp_id);
        // Activation x is broadcast once and reused for every expert's gate_up matmul, in every block.
        if (uses_input) {
            DeviceZoneScopedN("FE_C_IN_WAIT");
            in_cb.wait_front(k_tiles);
        }

        if constexpr (num_expert_groups > 1) {
            CircularBuffer reduce_cb(cb_reduce_id);
            constexpr uint32_t kLocalTiles = shards_per_core * kOutTilesPerCore;
            constexpr uint32_t kRemoteGroups = num_expert_groups - 1;

            // This iteration's experts of the group: hits expert_group, expert_group + 6, ... (FE_GROUP_EXPERTS > 1;
            // read where first needed, so a shared-only core starts its gate_up before the ids).
            uint32_t my_experts = 1u;
            auto read_my_experts = [&]() {
#if FE_GROUP_EXPERTS > 1
                my_experts = fe_group_hits(fe_wait_hits(fe_iter), expert_group, num_expert_groups);
#endif
            };

            // PHASE 1: this group's experts, i_shards_per_core I-slices each (1 at TP I=512, 4 at I=2048).
            if (swiglu_core) {
                read_my_experts();
            }
            for (uint32_t j = 0; swiglu_core && j < my_experts; ++j) {
                for (uint32_t s = 0; s < i_shards_per_core; ++s) {
                    DeviceZoneScopedN("FE_C_GU_MM");
#ifdef FE_CUSTOM_MM
                    // gate -> dst [0, swiglu_tiles), up -> dst [swiglu_tiles, kShardTileCols): the slice's
                    // [K, kShardTileCols] tiles are row-major, so one custom_mm covers both, chained over
                    // the K-pieces (only the last one finalizes).
                    reconfig_full_operand(cb_weights_id, cb_input_id);
                    pack_reconfig_data_format(cb_mm_id);
                    custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                        cb_input_id, cb_weights_id, cb_mm_id, kShardTileCols);
                    mm_cb.reserve_back(kShardTileCols);
                    tile_regs_acquire();
#if FE_GROUP_EXPERTS > 1
                    // Several rows: every piece in, then chained in K order whatever order the reader delivered them
                    // in (piece p sits at CB position piece_of(p, j)), so the bits do not depend on the read order.
                    w_cb.wait_front(kMyPieces * gate_up_reserve_tiles);
                    for (uint32_t p = 0; p < kMyPieces; ++p) {
                        const uint32_t at = piece_of(p, j) * gate_up_reserve_tiles;
                        if (p + 1 == kMyPieces) {
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                                cb_input_id, cb_weights_id, p * kPieceK, at, 0, kPieceK, kShardTileCols);
                        } else {
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                                cb_input_id, cb_weights_id, p * kPieceK, at, 0, kPieceK, kShardTileCols);
                        }
                    }
                    w_cb.pop_front(kMyPieces * gate_up_reserve_tiles);
#else
                    for (uint32_t p = 0; p < kMyPieces; ++p) {
                        w_cb.wait_front(gate_up_reserve_tiles);
                        if (p + 1 == kMyPieces) {
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                                cb_input_id, cb_weights_id, piece_of(p, j) * kPieceK, 0, 0, kPieceK, kShardTileCols);
                        } else {
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                                cb_input_id, cb_weights_id, piece_of(p, j) * kPieceK, 0, 0, kPieceK, kShardTileCols);
                        }
                        w_cb.pop_front(gate_up_reserve_tiles);
                    }
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t n = 0; n < kShardTileCols; ++n) {
                        pack_tile<true>(n, cb_mm_id, n);
                    }
                    tile_regs_release();
#else
                    matmul_init(cb_input_id, cb_weights_id);
                    reconfig_full_operand(cb_weights_id, cb_input_id);
                    pack_reconfig_data_format(cb_mm_id);
                    mm_cb.reserve_back(kShardTileCols);

                    if constexpr (kGateUpPieces > 1) {
                        // gate -> dst n, up -> dst swiglu_tiles + n, summed over the slice's K-pieces as
                        // each one lands.
                        tile_regs_acquire();
                        for (uint32_t p = 0; p < kMyPieces; ++p) {
                            w_cb.wait_front(gate_up_reserve_tiles);
                            for (uint32_t k = 0; k < kPieceK; ++k) {
                                for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                    matmul_tiles(
                                        cb_input_id,
                                        cb_weights_id,
                                        piece_of(p, j) * kPieceK + k,
                                        k * kShardTileCols + n,
                                        n);
                                    matmul_tiles(
                                        cb_input_id,
                                        cb_weights_id,
                                        piece_of(p, j) * kPieceK + k,
                                        k * kShardTileCols + swiglu_tiles + n,
                                        swiglu_tiles + n);
                                }
                            }
                            w_cb.pop_front(gate_up_reserve_tiles);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t n = 0; n < kShardTileCols; ++n) {
                            pack_tile<true>(n, cb_mm_id, n);
                        }
                        tile_regs_release();
                    } else {
                        w_cb.wait_front(gate_up_reserve_tiles);

                        tile_regs_acquire();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            for (uint32_t k = 0; k < k_tiles; ++k) {
                                matmul_tiles(cb_input_id, cb_weights_id, k, k * kShardTileCols + n, n);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            pack_tile<true>(n, cb_mm_id, n);
                        }
                        tile_regs_release();

                        tile_regs_acquire();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            for (uint32_t k = 0; k < k_tiles; ++k) {
                                matmul_tiles(cb_input_id, cb_weights_id, k, k * kShardTileCols + swiglu_tiles + n, n);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            pack_tile<true>(n, cb_mm_id, swiglu_tiles + n);
                        }
                        tile_regs_release();

                        w_cb.pop_front(gate_up_reserve_tiles);
                    }
#endif
                    mm_cb.push_back(kShardTileCols);

                    mm_cb.wait_front(kShardTileCols);
                    copy_init(cb_mm_id);
                    reconfig_full_operand_srca(cb_mm_id);
                    pack_reconfig_data_format(cb_out_id);
                    out_cb.reserve_back(swiglu_tiles);

                    if constexpr (kScaledAct) {
                        rscalar_cb.wait_front(my_experts);
                    }
                    tile_regs_acquire();
                    for (uint32_t n = 0; n < kShardTileCols; ++n) {
                        copy_tile(cb_mm_id, n, n);
                    }
                    if constexpr (FE_ROUTED_SPLIT > 1u) {
                        // The partner's K-half of gate | up, onto ours.
                        wtmp_cb.wait_front(kShardTileCols);
                        reconfig_full_operand_srcb(cb_wtmp_id);
                        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wtmp_id);
                        for (uint32_t n = 0; n < kShardTileCols; ++n) {
                            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wtmp_id, n, n);
                        }
                    }
                    if constexpr (kScaledAct) {
                        // The group's per-token routing weight, row b = token b's in every column.
                        copy_init(cb_rscalar_id);
                        reconfig_data_format_srca(cb_mm_id, cb_rscalar_id);
                        copy_tile(cb_rscalar_id, j, kShardTileCols);
                    }
                    clamp_tile_init();
                    for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                        clamp_tile(n, kNegInfBits, limit_bits);
                    }
                    silu_tile_init();
                    for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                        silu_tile(n);
                    }
                    clamp_tile_init();
                    for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                        clamp_tile(swiglu_tiles + n, neg_limit_bits, limit_bits);
                    }
                    mul_binary_tile_init();
                    for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                        mul_binary_tile(n, swiglu_tiles + n, n);
                        if constexpr (kScaledAct) {
                            mul_binary_tile(n, kShardTileCols, n);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                        pack_tile(n, cb_out_id);
                    }
                    tile_regs_release();

                    mm_cb.pop_front(kShardTileCols);
                    if constexpr (FE_ROUTED_SPLIT > 1u) {
                        wtmp_cb.pop_front(kShardTileCols);
                    }
                    out_cb.push_back(swiglu_tiles);
                }
            }
            // A routed partner: the second K-half of its producer's slice, as a gate | up partial into cb_wtmp, per
            // expert.
            if (routed_partner) {
                read_my_experts();
            }
            for (uint32_t j = 0; routed_partner && j < my_experts; ++j) {
                DeviceZoneScopedN("FE_C_GU_PART");
                CircularBuffer part_cb(cb_wtmp_id);
#ifdef FE_CUSTOM_MM
                reconfig_full_operand(cb_weights_id, cb_input_id);
                pack_reconfig_data_format(cb_wtmp_id);
                custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                    cb_input_id, cb_weights_id, cb_wtmp_id, kShardTileCols);
                part_cb.reserve_back(kShardTileCols);
                tile_regs_acquire();
#if FE_GROUP_EXPERTS > 1
                // As the producer's: every piece in, chained in K order (piece p at CB position piece_of(p, j)).
                w_cb.wait_front(kMyPieces * gate_up_reserve_tiles);
                for (uint32_t p = 0; p < kMyPieces; ++p) {
                    const uint32_t k0 = (kMyPieces + p) * kPieceK;
                    const uint32_t at = piece_of(p, j) * gate_up_reserve_tiles;
                    if (p + 1 == kMyPieces) {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_input_id, cb_weights_id, k0, at, 0, kPieceK, kShardTileCols);
                    } else {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                            cb_input_id, cb_weights_id, k0, at, 0, kPieceK, kShardTileCols);
                    }
                }
                w_cb.pop_front(kMyPieces * gate_up_reserve_tiles);
#else
                for (uint32_t p = 0; p < kMyPieces; ++p) {
                    w_cb.wait_front(gate_up_reserve_tiles);
                    const uint32_t k0 = (kMyPieces + piece_of(p, j)) * kPieceK;
                    if (p + 1 == kMyPieces) {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_input_id, cb_weights_id, k0, 0, 0, kPieceK, kShardTileCols);
                    } else {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                            cb_input_id, cb_weights_id, k0, 0, 0, kPieceK, kShardTileCols);
                    }
                    w_cb.pop_front(gate_up_reserve_tiles);
                }
#endif
#else
                matmul_init(cb_input_id, cb_weights_id);
                reconfig_full_operand(cb_weights_id, cb_input_id);
                pack_reconfig_data_format(cb_wtmp_id);
                part_cb.reserve_back(kShardTileCols);
                tile_regs_acquire();
                for (uint32_t p = 0; p < kMyPieces; ++p) {
                    w_cb.wait_front(gate_up_reserve_tiles);
                    const uint32_t k0 = (kMyPieces + piece_of(p, j)) * kPieceK;
                    for (uint32_t k = 0; k < kPieceK; ++k) {
                        for (uint32_t n = 0; n < kShardTileCols; ++n) {
                            matmul_tiles(cb_input_id, cb_weights_id, k0 + k, k * kShardTileCols + n, n);
                        }
                    }
                    w_cb.pop_front(gate_up_reserve_tiles);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t n = 0; n < kShardTileCols; ++n) {
                    pack_tile<true>(n, cb_wtmp_id, n);
                }
                tile_regs_release();
                part_cb.push_back(kShardTileCols);
            }

            // Shared expert: one I-tile's gate (dst 0) and up (dst 1), accumulated over the streamed
            // K-chunks of its [K, 2] shard, then the same SwiGLU with the shared clamp. The writer
            // scatters the tile behind the group's routed activation.
            if (shared_core || shared_split_core) {
                DeviceZoneScopedN("FE_C_SHARED");
                CircularBuffer shared_w_cb(cb_shared_gate_up_id);
                constexpr uint32_t kChunkTiles = 2 * shared_chunk_k;

                // This core's K-range of the shard (the whole of it unless split), and where its gate | up go: a
                // split part past the first only produces a partial, for the aggregator.
                const uint32_t part_k = shared_split_core ? k_tiles / FE_SHARED_SPLIT : k_tiles;
                const uint32_t k_begin = shared_part * part_k;
                const uint32_t shared_chunks = part_k / shared_chunk_k;
                const bool partial_only = shared_split_core && shared_part > 0u;
                const uint32_t gu_dst_id = partial_only ? cb_wtmp_id : cb_mm_id;
                CircularBuffer gu_dst_cb(gu_dst_id);
#ifdef FE_CUSTOM_MM
                reconfig_full_operand(cb_shared_gate_up_id, cb_input_id);
                pack_reconfig_data_format(gu_dst_id);
                custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                    cb_input_id, cb_shared_gate_up_id, gu_dst_id, 2);
#else
                matmul_init(cb_input_id, cb_shared_gate_up_id);
                reconfig_full_operand(cb_shared_gate_up_id, cb_input_id);
                pack_reconfig_data_format(gu_dst_id);
#endif
                gu_dst_cb.reserve_back(2);

                tile_regs_acquire();
                for (uint32_t c = 0; c < shared_chunks; ++c) {
                    shared_w_cb.wait_front(kChunkTiles);
                    const uint32_t k0 = k_begin + c * shared_chunk_k;
#ifdef FE_CUSTOM_MM
                    // A chunk is [shared_chunk_k, 2] tiles row-major: gate -> dst 0, up -> dst 1, chained over
                    // the chunks (only the last one finalizes).
                    if (c + 1 == shared_chunks) {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_input_id, cb_shared_gate_up_id, k0, 0, 0, shared_chunk_k, 2);
                    } else {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                            cb_input_id, cb_shared_gate_up_id, k0, 0, 0, shared_chunk_k, 2);
                    }
#else
                    for (uint32_t k = 0; k < shared_chunk_k; ++k) {
                        matmul_tiles(cb_input_id, cb_shared_gate_up_id, k0 + k, 2 * k, 0);
                        matmul_tiles(cb_input_id, cb_shared_gate_up_id, k0 + k, 2 * k + 1, 1);
                    }
#endif
                    shared_w_cb.pop_front(kChunkTiles);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, gu_dst_id, 0);
                pack_tile<true>(1, gu_dst_id, 1);
                tile_regs_release();
                gu_dst_cb.push_back(2);
            }
            if (shared_core) {
                // The other parts' partials: (FE_SHARED_SPLIT - 1) [gate | up] pairs in cb_wtmp, part order.
                constexpr uint32_t kPartialTiles = FE_SHARED_SPLIT > 1u ? (FE_SHARED_SPLIT - 1u) * 2u : 0u;
                if (shared_split_core) {
                    wtmp_cb.wait_front(kPartialTiles);
                }
                mm_cb.wait_front(2);
                copy_init(cb_mm_id);
                reconfig_full_operand(cb_mm_id, shared_split_core ? cb_wtmp_id : cb_mm_id);
                pack_reconfig_data_format(cb_out_id);
                out_cb.reserve_back(1);

                tile_regs_acquire();
                copy_tile(cb_mm_id, 0, 0);
                copy_tile(cb_mm_id, 1, 1);
                if (shared_split_core) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wtmp_id);
                    for (uint32_t q = 0; q < kPartialTiles / 2u; ++q) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wtmp_id, 2u * q, 0);
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wtmp_id, 2u * q + 1u, 1);
                    }
                }
                clamp_tile_init();
                clamp_tile(0, kNegInfBits, shared_limit_bits);
                silu_tile_init();
                silu_tile(0);
                clamp_tile_init();
                clamp_tile(1, shared_limit_bits ^ 0x80000000u, shared_limit_bits);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out_id);
                tile_regs_release();

                mm_cb.pop_front(2);
                if (shared_split_core) {
                    wtmp_cb.pop_front(kPartialTiles);
                }
                out_cb.push_back(1);
            }

            // PHASE 2: down matmul for this group's expert, shards_per_core H-slices. No local
            // accumulation across shards (they are different H columns); group 0 then reduces
            // the matching H-slices from the other groups. The block also carries the group's
            // shared-expert tiles after the routed i_tiles, padded to shared_slots.
            // Several experts per group: the block holds FE_GROUP_EXPERTS routed experts' slots, then the shared tiles.
            constexpr uint32_t act_tiles = FE_GROUP_EXPERTS * i_tiles + shared_slots;
            constexpr uint32_t kSharedAct = FE_GROUP_EXPERTS * i_tiles;
            {
                DeviceZoneScopedN("FE_C_ACT_WAIT");
                act_cb.wait_front(act_tiles);
            }
            if (!down_core) {
                // The broadcast still lands here (the group rectangle spans all 9 rows); release it.
                act_cb.pop_front(act_tiles);
                if (uses_input) {
                    in_cb.pop_front(k_tiles);
                }
                return;
            }
            read_my_experts();
            rscalar_cb.wait_front(my_experts);

            const uint32_t mul_dst_id = FE_GROUP_EXPERTS == 1 && is_root ? cb_acc_id : cb_down_out_id;
            CircularBuffer mul_dst_cb(mul_dst_id);
            // With shared tiles, the weighted routed slice is staged in cb_wtmp (free until the root's
            // reduce) and the shared partial is added on its way to mul_dst.
            const uint32_t weighted_id = shared_tiles > 0 ? cb_wtmp_id : mul_dst_id;
            CircularBuffer weighted_cb(weighted_id);
            CircularBuffer shared_down_cb(cb_shared_down_id);

#if FE_GROUP_EXPERTS > 1
            // Several rows, exact per row: each expert's act_j @ down_j[slice] on its own (the reader's entries,
            // slice-major), and the shared expert's act_shared @ down_shared[slice], each finalized and packed into
            // its own place in cb_down_out: slice s at s * kSliceBlock tiles, [shared | expert 0 | expert 1 | ...]
            // (kOutTilesPerCore each). Chaining them in DEST would round a row's experts together with whichever
            // others the union deals to its group; apart, a row's tiles hold only its own experts' terms (zero for the
            // experts it did not pick: their activation rows carry a zero weight), which the slice's folder adds in a
            // fixed order (below).
            constexpr uint32_t kSliceBlock = (1u + FE_GROUP_EXPERTS) * kOutTilesPerCore;
            {
                const bool with_shared = shared_tiles > 0;
                mul_dst_cb.reserve_back(shards_per_core * kSliceBlock);
                for (uint32_t s = 0; s < shards_per_core; ++s) {
                    DeviceZoneScopedN("FE_C_DOWN_SLICE");
                    reconfig_full_operand(cb_down_w_id, cb_act_id);
                    pack_reconfig_data_format(mul_dst_id);
                    custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                        cb_act_id, cb_down_w_id, mul_dst_id, kOutTilesPerCore);
                    for (uint32_t j = 0; j < my_experts; ++j) {
                        down_w_cb.wait_front(down_reserve_tiles);
                        tile_regs_acquire();
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_act_id, cb_down_w_id, j * i_tiles, 0, 0, i_tiles, kOutTilesPerCore);
                        tile_regs_commit();
                        tile_regs_wait();
                        const uint32_t at = s * kSliceBlock + (1u + j) * kOutTilesPerCore;
                        pack_tile<true>(0, mul_dst_id, at);
                        pack_tile<true>(1, mul_dst_id, at + 1u);
                        tile_regs_release();
                        down_w_cb.pop_front(down_reserve_tiles);
                    }
                    if (with_shared) {
                        shared_down_cb.wait_front(shared_slots * kOutTilesPerCore);
                        reconfig_full_operand(cb_shared_down_id, cb_act_id);
                        custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                            cb_act_id, cb_shared_down_id, mul_dst_id, kOutTilesPerCore);
                        tile_regs_acquire();
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_act_id, cb_shared_down_id, kSharedAct, 0, 0, shared_tiles, kOutTilesPerCore);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0, mul_dst_id, s * kSliceBlock);
                        pack_tile<true>(1, mul_dst_id, s * kSliceBlock + 1u);
                        tile_regs_release();
                        shared_down_cb.pop_front(shared_slots * kOutTilesPerCore);
                    }
                    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(mul_dst_id);
                }
                mul_dst_cb.push_back(shards_per_core * kSliceBlock);
            }
#else
            for (uint32_t s = 0; s < shards_per_core; ++s) {
                down_w_cb.wait_front(down_reserve_tiles);

                if constexpr (kScaledAct) {
                    // The activation is already weighted, so the slice is act @ down_w (+ the shared expert's
                    // act_shared @ down_shared, accumulated in the same DST), packed once, straight to mul_dst.
                    const bool with_shared = shared_tiles > 0;
                    if (with_shared) {
                        shared_down_cb.wait_front(shared_slots * kOutTilesPerCore);
                    }
                    mul_dst_cb.reserve_back(kOutTilesPerCore);
#ifdef FE_CUSTOM_MM
                    reconfig_full_operand(cb_down_w_id, cb_act_id);
                    pack_reconfig_data_format(mul_dst_id);
                    custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                        cb_act_id, cb_down_w_id, mul_dst_id, kOutTilesPerCore);
                    tile_regs_acquire();
                    if (with_shared) {
                        // One split accumulation over both: the routed K-tiles, then (in the shared weight's own
                        // format) the shared ones, which finalize it.
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                            cb_act_id, cb_down_w_id, 0, 0, 0, i_tiles, kOutTilesPerCore);
                        reconfig_full_operand(cb_shared_down_id, cb_act_id);
                        custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                            cb_act_id, cb_shared_down_id, mul_dst_id, kOutTilesPerCore);
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_act_id, cb_shared_down_id, kSharedAct, 0, 0, shared_tiles, kOutTilesPerCore);
                    } else {
                        custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                            cb_act_id, cb_down_w_id, 0, 0, 0, i_tiles, kOutTilesPerCore);
                    }
#else
                    matmul_init(cb_act_id, cb_down_w_id);
                    reconfig_full_operand(cb_down_w_id, cb_act_id);
                    pack_reconfig_data_format(mul_dst_id);
                    tile_regs_acquire();
                    for (uint32_t n = 0; n < kOutTilesPerCore; ++n) {
                        for (uint32_t k = 0; k < i_tiles; ++k) {
                            matmul_tiles(cb_act_id, cb_down_w_id, k, k * kOutTilesPerCore + n, n);
                        }
                    }
                    if (with_shared) {
                        matmul_init(cb_act_id, cb_shared_down_id);
                        reconfig_full_operand(cb_shared_down_id, cb_act_id);
                        for (uint32_t n = 0; n < kOutTilesPerCore; ++n) {
                            for (uint32_t j = 0; j < shared_tiles; ++j) {
                                matmul_tiles(cb_act_id, cb_shared_down_id, i_tiles + j, j * kOutTilesPerCore + n, n);
                            }
                        }
                    }
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, mul_dst_id);
                    pack_tile(1, mul_dst_id);
                    tile_regs_release();
#ifdef FE_CUSTOM_MM
                    // Back to the plain packer for what follows (the root's reduce packs with it).
                    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(mul_dst_id);
#endif
                    mul_dst_cb.push_back(kOutTilesPerCore);
                    down_w_cb.pop_front(down_reserve_tiles);
                    if (with_shared) {
                        shared_down_cb.pop_front(shared_slots * kOutTilesPerCore);
                    }
                    continue;
                }

#ifdef FE_CUSTOM_MM
                reconfig_full_operand(cb_down_w_id, cb_act_id);
                pack_reconfig_data_format(cb_mm_id);
                custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                    cb_act_id, cb_down_w_id, cb_mm_id, kOutTilesPerCore);
                mm_cb.reserve_back(kOutTilesPerCore);

                tile_regs_acquire();
                custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                    cb_act_id, cb_down_w_id, 0, 0, 0, i_tiles, kOutTilesPerCore);
#else
                matmul_init(cb_act_id, cb_down_w_id);
                reconfig_full_operand(cb_down_w_id, cb_act_id);
                pack_reconfig_data_format(cb_mm_id);
                mm_cb.reserve_back(kOutTilesPerCore);

                tile_regs_acquire();
                for (uint32_t n = 0; n < kOutTilesPerCore; ++n) {
                    for (uint32_t k = 0; k < i_tiles; ++k) {
                        matmul_tiles(cb_act_id, cb_down_w_id, k, k * kOutTilesPerCore + n, n);
                    }
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_mm_id);
                pack_tile(1, cb_mm_id);
                tile_regs_release();

                mm_cb.push_back(kOutTilesPerCore);
                down_w_cb.pop_front(down_reserve_tiles);

                mm_cb.wait_front(kOutTilesPerCore);
                mul_tiles_hifi4_init(cb_mm_id, cb_rscalar_id);
                reconfig_full_operand(cb_mm_id, cb_rscalar_id);
                pack_reconfig_data_format(weighted_id);
                weighted_cb.reserve_back(kOutTilesPerCore);

                tile_regs_acquire();
                mul_tiles_hifi4(cb_mm_id, cb_rscalar_id, 0, 0, 0);
                mul_tiles_hifi4(cb_mm_id, cb_rscalar_id, 1, 0, 1);
                tile_regs_commit();
                mm_cb.pop_front(kOutTilesPerCore);
                tile_regs_wait();
                pack_tile(0, weighted_id);
                pack_tile(1, weighted_id);
                tile_regs_release();
                weighted_cb.push_back(kOutTilesPerCore);

                if (shared_tiles > 0) {
                    // shared = act_shared @ down_shared rows (this group's I-tiles, this H-slice);
                    // row j of the slot is weight tile (j, n) at j*2 + n.
                    shared_down_cb.wait_front(shared_slots * kOutTilesPerCore);
                    matmul_init(cb_act_id, cb_shared_down_id);
                    reconfig_full_operand(cb_shared_down_id, cb_act_id);
                    pack_reconfig_data_format(cb_mm_id);
                    mm_cb.reserve_back(kOutTilesPerCore);

                    tile_regs_acquire();
                    for (uint32_t n = 0; n < kOutTilesPerCore; ++n) {
                        for (uint32_t j = 0; j < shared_tiles; ++j) {
                            matmul_tiles(cb_act_id, cb_shared_down_id, i_tiles + j, j * kOutTilesPerCore + n, n);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_mm_id);
                    pack_tile(1, cb_mm_id);
                    tile_regs_release();
                    mm_cb.push_back(kOutTilesPerCore);
                    shared_down_cb.pop_front(shared_slots * kOutTilesPerCore);

                    // mul_dst = weighted routed + shared.
                    weighted_cb.wait_front(kOutTilesPerCore);
                    mm_cb.wait_front(kOutTilesPerCore);
                    add_init(cb_wtmp_id, cb_mm_id);
                    reconfig_full_operand(cb_wtmp_id, cb_mm_id);
                    pack_reconfig_data_format(mul_dst_id);
                    mul_dst_cb.reserve_back(kOutTilesPerCore);

                    tile_regs_acquire();
                    add_tiles(cb_wtmp_id, cb_mm_id, 0, 0, 0);
                    add_tiles(cb_wtmp_id, cb_mm_id, 1, 1, 1);
                    tile_regs_commit();
                    weighted_cb.pop_front(kOutTilesPerCore);
                    mm_cb.pop_front(kOutTilesPerCore);
                    tile_regs_wait();
                    pack_tile(0, mul_dst_id);
                    pack_tile(1, mul_dst_id);
                    tile_regs_release();
                    mul_dst_cb.push_back(kOutTilesPerCore);
                }
            }

#endif
            rscalar_cb.pop_front(my_experts);
            act_cb.pop_front(act_tiles);

#if FE_GROUP_EXPERTS > 1
            if (is_root) {
                // H-slice expert_group of this down slot: every group's [shared | expert 0 | ...] block for it, group
                // g's at g * kSliceBlock tiles of cb_reduce. Summed in DEST in one fixed order -- the groups' shared
                // terms in group order, then the experts in hit order (hit h is group h % 6's expert h / 6: ascending
                // ids) -- so a row's sum is its own shared terms and then its own experts in ascending id, every other
                // term an exact zero: the same bits whatever the other rows route to.
                const uint32_t hits = fe_wait_hits(fe_iter);
                // more H-slices than groups: this core folds slices expert_group, + groups, ..., one after another
                for (uint32_t sl = expert_group; sl < shards_per_core; sl += num_expert_groups) {
                    reduce_cb.wait_front(num_expert_groups * kSliceBlock);
                    acc_cb.reserve_back(kOutTilesPerCore);
                    reconfig_full_operand(cb_reduce_id, cb_reduce_id);
                    pack_reconfig_data_format(cb_acc_id);
                    for (uint32_t n = 0; n < kOutTilesPerCore; ++n) {
                        bool first = true;
                        auto take = [&](uint32_t tile) {
                            if (first) {
                                copy_init(cb_reduce_id);
                                copy_tile(cb_reduce_id, tile, 0);
                                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_reduce_id);
                                first = false;
                            } else {
                                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_reduce_id, tile, 0);
                            }
                        };
                        tile_regs_acquire();
                        for (uint32_t g = 0; g < num_expert_groups; ++g) {
                            if (g < shared_i_tiles) {
                                take(g * kSliceBlock + n);
                            }
                        }
                        for (uint32_t j = 0; j < FE_GROUP_EXPERTS; ++j) {
                            for (uint32_t g = 0; g < num_expert_groups; ++g) {
                                if (j < fe_group_hits(hits, g, num_expert_groups)) {
                                    take(g * kSliceBlock + (1u + j) * kOutTilesPerCore + n);
                                }
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, cb_acc_id);
                        tile_regs_release();
                    }
                    acc_cb.push_back(kOutTilesPerCore);
                    reduce_cb.pop_front(num_expert_groups * kSliceBlock);
                }
            }
#else
            if (is_root) {
                acc_cb.wait_front(kLocalTiles);
                reduce_cb.wait_front(kRemoteGroups * kLocalTiles);

                // Each slice's 2 tiles: the root's own, plus every other group's, in group order, in DST, packed
                // once (rather than one pass through the CBs per group).
                {
                    CircularBuffer out_cb2(cb_down_out_id);
                    out_cb2.reserve_back(kLocalTiles);
                    // Full operand reconfig (formats and tile shapes): the down slices last unpacked the shared
                    // expert's full 32x32 weight tiles into SrcB.
                    reconfig_full_operand(cb_acc_id, cb_reduce_id);
                    pack_reconfig_data_format(cb_down_out_id);
                    for (uint32_t p = 0; p < shards_per_core; ++p) {
                        tile_regs_acquire();
                        // The root's own + the first other group's, then the rest added onto DST in place.
                        add_init(cb_acc_id, cb_reduce_id);
                        add_tiles(cb_acc_id, cb_reduce_id, p * 2, p * 2, 0);
                        add_tiles(cb_acc_id, cb_reduce_id, p * 2 + 1, p * 2 + 1, 1);
                        if constexpr (kRemoteGroups > 1) {
                            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_reduce_id);
                            for (uint32_t g = 1; g < kRemoteGroups; ++g) {
                                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                    cb_reduce_id, g * kLocalTiles + p * 2, 0);
                                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                    cb_reduce_id, g * kLocalTiles + p * 2 + 1, 1);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, cb_down_out_id);
                        pack_tile(1, cb_down_out_id);
                        tile_regs_release();
                    }
                    acc_cb.pop_front(kLocalTiles);
                    out_cb2.push_back(kLocalTiles);
                }
                reduce_cb.pop_front(kRemoteGroups * kLocalTiles);
#if defined(FE_ALL_REDUCE) && (!defined(FE_PERSISTENT) || defined(FE_REDUCE_ROOT))
                // Sum the ring's slots in chip order, as width_sharded_all_reduce does, so every chip
                // packs the same bits.
                CircularBuffer ar_in_cb(cb_ar_scratch_id);
                CircularBuffer ar_out_cb(cb_ar_out_id);
                ar_in_cb.wait_front(ar_ring_size * kLocalTiles);
                ar_out_cb.reserve_back(kLocalTiles);
                reconfig_full_operand(cb_ar_scratch_id, cb_ar_scratch_id);
                pack_reconfig_data_format(cb_ar_out_id);
                for (uint32_t t = 0; t < kLocalTiles; ++t) {
                    copy_init(cb_ar_scratch_id);
                    tile_regs_acquire();
                    copy_tile(cb_ar_scratch_id, t, 0);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_ar_scratch_id);
                    for (uint32_t r = 1; r < ar_ring_size; ++r) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_ar_scratch_id, r * kLocalTiles + t, 0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_ar_out_id, t);
                    tile_regs_release();
                }
                ar_out_cb.push_back(kLocalTiles);
                ar_in_cb.pop_front(ar_ring_size * kLocalTiles);
#endif
            }
#endif
        } else {
            for (uint32_t blk = 0; blk < kNumBlocks; ++blk) {
                const uint32_t first_expert = blk * experts_block;
                const uint32_t remaining = num_active - first_expert;
                const uint32_t block_experts = remaining < experts_block ? remaining : experts_block;

                // ===============================================================================
                // PHASE 1: gate_up matmul + SwiGLU for the block's experts (SwiGLU cores only). Each
                // expert's 2-tile activation slice is pushed to cb_out for the writer to scatter to the
                // leader.
                // ===============================================================================
                if (swiglu_core || kpart_core) {
                    for (uint32_t j = 0; j < block_experts; ++j) {
                        {
                            DeviceZoneScopedN("FE_C_S_GU");
#if FE_KSPLIT > 1
                            // This core's K-part of the producer's [gate | up] slice -> cb_mm (fp32).
                            constexpr uint32_t kPartK = k_tiles / FE_KSPLIT;
                            static_assert(kPartK * FE_KSPLIT == k_tiles, "whole K tiles per part");
                            static_assert(
                                kPartK * kShardTileCols <= gate_up_reserve_tiles, "a K-part fits one reserve");
                            const uint32_t k0 = (core_index / num_producers) * kPartK;
                            // a producer keeps its part (cb_mm, for its SwiGLU), a helper sends it (FE_CB_KSEND)
                            const uint32_t part_cb_id = swiglu_core ? cb_mm_id : FE_CB_KSEND;
                            CircularBuffer part_cb(part_cb_id);
                            w_cb.wait_front(gate_up_reserve_tiles);
#ifdef FE_CUSTOM_MM
                            reconfig_full_operand(cb_weights_id, cb_input_id);
                            pack_reconfig_data_format(part_cb_id);
                            custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                                cb_input_id, cb_weights_id, part_cb_id, kShardTileCols);
                            part_cb.reserve_back(kShardTileCols);
                            tile_regs_acquire();
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                                cb_input_id, cb_weights_id, k0, 0, 0, kPartK, kShardTileCols);
#else
#ifdef FE_GU_BLOCK
                            matmul_block_init(cb_input_id, cb_weights_id, 0, kShardTileCols, 1, k_tiles);
#else
                            matmul_init(cb_input_id, cb_weights_id);
#endif
                            reconfig_full_operand(cb_weights_id, cb_input_id);
                            pack_reconfig_data_format(part_cb_id);
                            part_cb.reserve_back(kShardTileCols);
                            tile_regs_acquire();
#ifdef FE_GU_BLOCK
                            matmul_block_k(
                                cb_input_id,
                                cb_weights_id,
                                k0,
                                0,
                                0,
                                false,
                                kShardTileCols,
                                1,
                                k_tiles,
                                kPartK,
                                kShardTileCols);
#else
                            for (uint32_t k = 0; k < kPartK; ++k) {
                                for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                    matmul_tiles(cb_input_id, cb_weights_id, k0 + k, k * kShardTileCols + n, n);
                                }
                            }
#endif
#endif  // FE_CUSTOM_MM
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                pack_tile<true>(n, part_cb_id, n);
                            }
                            tile_regs_release();
                            part_cb.push_back(kShardTileCols);
                            w_cb.pop_front(gate_up_reserve_tiles);
#elif defined(FE_CUSTOM_MM)
                            // gate -> dst [0, swiglu_tiles), up -> dst [swiglu_tiles, kShardTileCols) in one
                            // custom_mm over the row-major slice, chained over the K-pieces.
                            reconfig_full_operand(cb_weights_id, cb_input_id);
                            pack_reconfig_data_format(cb_mm_id);
                            custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                                cb_input_id, cb_weights_id, cb_mm_id, kShardTileCols);
                            mm_cb.reserve_back(kShardTileCols);
                            tile_regs_acquire();
                            for (uint32_t p = 0; p < kGateUpPieces; ++p) {
                                w_cb.wait_front(gate_up_reserve_tiles);
                                if (p + 1 == kGateUpPieces) {
                                    custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                                        cb_input_id, cb_weights_id, p * kPieceK, 0, 0, kPieceK, kShardTileCols);
                                } else {
                                    custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false>(
                                        cb_input_id, cb_weights_id, p * kPieceK, 0, 0, kPieceK, kShardTileCols);
                                }
                                w_cb.pop_front(gate_up_reserve_tiles);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                pack_tile<true>(n, cb_mm_id, n);
                            }
                            tile_regs_release();
                            mm_cb.push_back(kShardTileCols);
#else
                            if constexpr (kGateUpPieces > 1) {
                                // gate -> dst n, up -> dst swiglu_tiles + n, summed over the slice's K-pieces.
#ifdef FE_GU_BLOCK
                                matmul_block_init(cb_input_id, cb_weights_id, 0, kShardTileCols, 1, k_tiles);
#else
                                matmul_init(cb_input_id, cb_weights_id);
#endif
                                reconfig_full_operand(cb_weights_id, cb_input_id);
                                pack_reconfig_data_format(cb_mm_id);
                                mm_cb.reserve_back(kShardTileCols);

                                tile_regs_acquire();
                                for (uint32_t p = 0; p < kGateUpPieces; ++p) {
                                    w_cb.wait_front(gate_up_reserve_tiles);
#ifdef FE_GU_BLOCK
                                    // the piece's [gate | up] tile rows as one block run (dst n gate, swiglu_tiles + n
                                    // up)
                                    matmul_block_k(
                                        cb_input_id,
                                        cb_weights_id,
                                        p * kPieceK,
                                        0,
                                        0,
                                        false,
                                        kShardTileCols,
                                        1,
                                        k_tiles,
                                        kPieceK,
                                        kShardTileCols);
#else
                                    for (uint32_t k = 0; k < kPieceK; ++k) {
                                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                            matmul_tiles(
                                                cb_input_id, cb_weights_id, p * kPieceK + k, k * kShardTileCols + n, n);
                                            matmul_tiles(
                                                cb_input_id,
                                                cb_weights_id,
                                                p * kPieceK + k,
                                                k * kShardTileCols + swiglu_tiles + n,
                                                swiglu_tiles + n);
                                        }
                                    }
#endif
                                    w_cb.pop_front(gate_up_reserve_tiles);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                    pack_tile<true>(n, cb_mm_id, n);
                                }
                                tile_regs_release();
                                mm_cb.push_back(kShardTileCols);
                            } else {
                                w_cb.wait_front(gate_up_reserve_tiles);

                                // ---- gate + up matmul -> cb_mm (gate tiles 0,1; up tiles 2,3). ----
                                matmul_init(cb_input_id, cb_weights_id);
                                // reconfig_full_operand (not reconfig_data_format): iteration j>0 leaves SrcA
                                // configured for cb_mm (face_r_dim = input_tile_h, tiny for tile_h < 16) after
                                // SwiGLU's srca reload, so we must reprogram face geometry AND format when we
                                // put SrcA back on cb_weights (face_r_dim = 16). reconfig_data_format alone
                                // leaves face geometry unchanged and would silently unpack the 32x32 weight
                                // tile as if it were 1x32.
                                reconfig_full_operand(cb_weights_id, cb_input_id);
                                pack_reconfig_data_format(cb_mm_id);
                                mm_cb.reserve_back(kShardTileCols);

#ifdef FE_GU_BLOCK
                                // gate | up of every K step in one block run: dst n gate, dst swiglu_tiles + n up
                                matmul_block_init(cb_input_id, cb_weights_id, 0, kShardTileCols, 1, k_tiles);
                                reconfig_full_operand(cb_weights_id, cb_input_id);
                                tile_regs_acquire();
                                matmul_block_k(
                                    cb_input_id,
                                    cb_weights_id,
                                    0,
                                    0,
                                    0,
                                    false,
                                    kShardTileCols,
                                    1,
                                    k_tiles,
                                    k_tiles,
                                    kShardTileCols);
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                    pack_tile<true>(n, cb_mm_id, n);
                                }
                                tile_regs_release();
#else
                                // gate (weight tile (k, n) at k*kShardTileCols + n) -> dst n -> cb_mm n
                                tile_regs_acquire();
                                for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                    for (uint32_t k = 0; k < k_tiles; ++k) {
                                        matmul_tiles(cb_input_id, cb_weights_id, k, k * kShardTileCols + n, n);
                                    }
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                    pack_tile<true>(n, cb_mm_id, n);
                                }
                                tile_regs_release();

                                // up (weight tile (k, n) at k*kShardTileCols + swiglu_tiles + n) -> dst n
                                //    -> cb_mm swiglu_tiles + n
                                tile_regs_acquire();
                                for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                    for (uint32_t k = 0; k < k_tiles; ++k) {
                                        matmul_tiles(
                                            cb_input_id, cb_weights_id, k, k * kShardTileCols + swiglu_tiles + n, n);
                                    }
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                                    pack_tile<true>(n, cb_mm_id, swiglu_tiles + n);
                                }
                                tile_regs_release();
#endif

                                mm_cb.push_back(kShardTileCols);
                                w_cb.pop_front(gate_up_reserve_tiles);
                            }
#endif
                        }
                        if (!swiglu_core) {
                            continue;  // a K-part helper: its writer sends cb_mm to the producer
                        }
                        DeviceZoneScopedN("FE_C_S_SWIGLU");
                        // ---- SwiGLU: cb_mm (gate | up) -> cb_out (swiglu_tiles tiles). ----
                        mm_cb.wait_front(kShardTileCols);
                        copy_init(cb_mm_id);
                        // reconfig_full_operand_srca: SrcA moves from cb_weights (face_r_dim=16) to
                        // cb_mm (face_r_dim = input_tile_h). The face geometry differs on a tiny input
                        // tile, so plain reconfig_data_format_srca (format-only) would leave the SrcA
                        // unpacker addressing a 16-row face and read garbage.
                        reconfig_full_operand_srca(cb_mm_id);
                        pack_reconfig_data_format(cb_out_id);
                        out_cb.reserve_back(swiglu_tiles);

                        tile_regs_acquire();
                        // gate -> dst [0, swiglu_tiles), up -> dst [swiglu_tiles, 2*swiglu_tiles).
                        for (uint32_t n = 0; n < kShardTileCols; ++n) {
                            copy_tile(cb_mm_id, n, n);
                        }
#if FE_KSPLIT > 1
                        {
                            // The other K-parts' [gate | up] partials, onto this one's.
                            constexpr uint32_t kParts = FE_KSPLIT - 1u;
                            CircularBuffer kpart_cb(FE_CB_KPART);
                            kpart_cb.wait_front(kParts * kShardTileCols);
                            reconfig_full_operand_srcb(FE_CB_KPART);
                            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(FE_CB_KPART);
                            for (uint32_t q = 0; q < kParts; ++q) {
                                for (uint32_t n = 0; n < kShardTileCols; ++n) {
                                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                        FE_CB_KPART, q * kShardTileCols + n, n);
                                }
                            }
                            kpart_cb.pop_front(kParts * kShardTileCols);
                        }
#endif

                        // gate = silu(clamp(gate, max = limit))
                        clamp_tile_init();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            clamp_tile(n, kNegInfBits, limit_bits);
                        }
                        silu_tile_init();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            silu_tile(n);
                        }

                        // up = clamp(up, -limit, limit)
                        clamp_tile_init();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            clamp_tile(swiglu_tiles + n, neg_limit_bits, limit_bits);
                        }

                        // out = gate * up
                        mul_binary_tile_init();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            mul_binary_tile(n, swiglu_tiles + n, n);
                        }

                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t n = 0; n < swiglu_tiles; ++n) {
                            pack_tile(n, cb_out_id);
                        }
                        tile_regs_release();

                        mm_cb.pop_front(kShardTileCols);
                        out_cb.push_back(swiglu_tiles);
                    }
                }

                // ===============================================================================
                // PHASE 2: down matmul for the block's experts (all cores), each scaled by the tokens'
                // routing weights for that expert and accumulated into a single output tile row. The block's
                // gather + broadcast has made its activations resident in cb_act; the block's expert j
                // activation for all B tokens occupies tiles [j*i_tiles, (j+1)*i_tiles). For each expert:
                //     down_e = act_e @ down_w_e                      -> cb_mm staging (2 tiles, fp32)
                //     out   += routing_w[:, e] * down_e              (per-token multiply + add)
                // The loop is over distinct experts only (num_active is the size of the union of the tokens'
                // selections), so a shared expert's down weights are unpacked and multiplied once for the
                // batch. The running sum ping-pongs through cb_acc ACROSS blocks; the last expert of the last
                // block writes cb_down_out, which the writer drains once into the [1, B, H] DRAM output.
                // ===============================================================================
                // A narrow grid gives a core shards_per_core ADJACENT [I, 64] down shards, read back to back into one
                // slot: its block is kSerialOut = 2S output tiles, weight tile (k, n) of shard n / 2 at
                // (n / 2) * (2 * i_tiles) + 2k + n % 2 (== 2k + n at S == 1). The 2S tiles share one DEST acquire.
                constexpr uint32_t kSerialOut = shards_per_core * kOutTilesPerCore;
                const uint32_t block_act_tiles = block_experts * i_tiles;
                {
                    DeviceZoneScopedN("FE_C_S_ACT_WAIT");
                    act_cb.wait_front(block_act_tiles);
                    rscalar_cb.wait_front(block_experts);
                }

                for (uint32_t j = 0; j < block_experts; ++j) {
                    const uint32_t act_base = j * i_tiles;  // first activation tile of this block's expert j
                    {
                        DeviceZoneScopedN("FE_C_S_DW_WAIT");
                        down_w_cb.wait_front(down_reserve_tiles);
                    }
                    {
                        DeviceZoneScopedN("FE_C_S_DOWN");

                        // ---- down matmul -> cb_mm staging (reuses the dead Phase-1 gate_up staging buffer). ----
#ifdef FE_CUSTOM_MM
                        reconfig_full_operand(cb_down_w_id, cb_act_id);
                        pack_reconfig_data_format(cb_mm_id);
                        custom_mm_block_init_short<false, CustomMmDestLayout::DefaultSplitAcc>(
                            cb_act_id, cb_down_w_id, cb_mm_id, kOutTilesPerCore);
                        mm_cb.reserve_back(kSerialOut);

                        tile_regs_acquire();
                        // One block per down shard of this core: shard s's [I, 64] tiles from s * i_tiles * 2, its two
                        // output tiles at DEST 2s.
                        for (uint32_t sh = 0; sh < shards_per_core; ++sh) {
                            custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true>(
                                cb_act_id,
                                cb_down_w_id,
                                act_base,
                                sh * i_tiles * kOutTilesPerCore,
                                sh * kOutTilesPerCore,
                                i_tiles,
                                kOutTilesPerCore);
                        }
#else
                        matmul_init(cb_act_id, cb_down_w_id);
                        // reconfig_full_operand: SrcA moves from cb_mm (face_r_dim = input_tile_h) back to
                        // cb_down_w (face_r_dim=16). SrcB stays face_r_dim = input_tile_h (cb_input ->
                        // cb_act, same tile shape). SrcA's face geometry changes, so plain
                        // reconfig_data_format would keep the old face_r_dim in the unpacker.
                        reconfig_full_operand(cb_down_w_id, cb_act_id);
                        pack_reconfig_data_format(cb_mm_id);
                        mm_cb.reserve_back(kSerialOut);

                        tile_regs_acquire();
                        for (uint32_t n = 0; n < kSerialOut; ++n) {
                            const uint32_t w_base =
                                (n / kOutTilesPerCore) * (i_tiles * kOutTilesPerCore) + n % kOutTilesPerCore;
                            for (uint32_t k = 0; k < i_tiles; ++k) {
                                matmul_tiles(cb_act_id, cb_down_w_id, act_base + k, w_base + k * kOutTilesPerCore, n);
                            }
                        }
#endif
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t n = 0; n < kSerialOut; ++n) {
                            pack_tile(n, cb_mm_id);
                        }
                        tile_regs_release();

                        mm_cb.push_back(kSerialOut);
                        down_w_cb.pop_front(down_reserve_tiles);
                    }
                    DeviceZoneScopedN("FE_C_S_WACC");

                    // The accumulation spans every block, so what matters is an expert's position in the whole
                    // selection, not in its block.
                    const bool first = (first_expert + j == 0);
                    const bool last = (first_expert + j == num_active - 1);

                    // ---- multiply: weighted_e = routing_w[:, e] * down_e (per-token, elementwise). ----
                    // cb_rscalar tile j holds this block's expert j routing weight for token b in tile row b
                    // (splatted across the row), so one elementwise multiply scales every token of the tile row
                    // by its own weight -- and scales away the tokens that did not select this expert, whose
                    // weight is 0. This is why the shared fetch + shared matmul above are legal for a batch.
                    //
                    // For the very first expert there is nothing to accumulate yet, so the product goes
                    // straight to the running accumulator (or the final output if it is the only expert).
                    // Otherwise it is staged in cb_wtmp and added to the accumulator below.
                    const uint32_t mul_dst_id = first ? (last ? cb_down_out_id : cb_acc_id) : cb_wtmp_id;
                    CircularBuffer mul_dst_cb(mul_dst_id);
                    mm_cb.wait_front(kSerialOut);
                    mul_tiles_hifi4_init(cb_mm_id, cb_rscalar_id);
                    // reconfig_full_operand: SrcA moves from cb_down_w (face_r_dim=16) to cb_mm
                    // (face_r_dim = input_tile_h). Face geometry changes on tiny inputs.
                    reconfig_full_operand(cb_mm_id, cb_rscalar_id);
                    pack_reconfig_data_format(mul_dst_id);
                    mul_dst_cb.reserve_back(kSerialOut);

                    tile_regs_acquire();
                    for (uint32_t n = 0; n < kSerialOut; ++n) {
                        mul_tiles_hifi4(cb_mm_id, cb_rscalar_id, n, j, n);
                    }
                    tile_regs_commit();
                    mm_cb.pop_front(kSerialOut);
                    tile_regs_wait();
                    for (uint32_t n = 0; n < kSerialOut; ++n) {
                        pack_tile(n, mul_dst_id);
                    }
                    tile_regs_release();
                    mul_dst_cb.push_back(kSerialOut);

                    // ---- accumulate: out = acc + weighted_e (only once there is a prior partial sum). ----
                    if (!first) {
                        const uint32_t add_dst_id = last ? cb_down_out_id : cb_acc_id;
                        CircularBuffer add_dst_cb(add_dst_id);
                        acc_cb.wait_front(kSerialOut);
                        wtmp_cb.wait_front(kSerialOut);
                        add_init(cb_acc_id, cb_wtmp_id);
                        // Both cb_acc and cb_wtmp share the input tile shape, so face geometry does
                        // not change here; reconfig_full_operand costs a couple of extra register
                        // writes over reconfig_data_format but keeps the whole tiny-tile pipeline
                        // consistent (defensive against later CB shape changes).
                        reconfig_full_operand(cb_acc_id, cb_wtmp_id);
                        pack_reconfig_data_format(add_dst_id);
                        add_dst_cb.reserve_back(kSerialOut);

                        tile_regs_acquire();
                        for (uint32_t n = 0; n < kSerialOut; ++n) {
                            add_tiles(cb_acc_id, cb_wtmp_id, n, n, n);
                        }
                        tile_regs_commit();
                        acc_cb.pop_front(kSerialOut);
                        wtmp_cb.pop_front(kSerialOut);
                        tile_regs_wait();
                        for (uint32_t n = 0; n < kSerialOut; ++n) {
                            pack_tile(n, add_dst_id);
                        }
                        tile_regs_release();
                        add_dst_cb.push_back(kSerialOut);
                    }
                }

                // Release the block's activations and routing tiles. On the leader this is what frees the
                // slot the next block will be gathered into, so it must happen before that block's sync.
                rscalar_cb.pop_front(block_experts);
                act_cb.pop_front(block_act_tiles);
            }
        }  // num_expert_groups == 1

        if (uses_input) {
            in_cb.pop_front(k_tiles);
        }
    };

#if defined(FE_PERSISTENT)
    for (; fe_wait_go(fe_iter); ++fe_iter) {
        fe_rewind_cbs();
        iteration();
    }
#else
    iteration();
#endif
}
