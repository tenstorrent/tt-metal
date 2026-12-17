// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// The recipe compute kernels' build configuration: named compile-time arguments the host sets on every recipe compute
// kernel (append_recipe_compute_args, sdpa_recipe.hpp). Kernels select behavior with if constexpr on these.
namespace recipe {
// BALANCED and ACCURATE: FP32 DEST and FP32 online-softmax state.
constexpr bool fp32 = get_named_compile_time_arg_val("recipe_fp32") != 0;
// ACCURATE (one of the FP32 recipes).
constexpr bool accurate = get_named_compile_time_arg_val("recipe_accurate") != 0;
// FAST: LoFi matmuls.
constexpr bool lofi = get_named_compile_time_arg_val("recipe_lofi") != 0;
// Fused K chunks (STANDARD and FAST, when their CBs fit L1).
constexpr bool fused = get_named_compile_time_arg_val("recipe_fused") != 0;
// Dense additive attn_mask.
constexpr bool mask = get_named_compile_time_arg_val("recipe_mask") != 0;
// The attn_mask's factor 1 / scale (FP32 bits; 0: none): the exps scale masked scores by `scale`, so each mask tile is
// multiplied by its inverse (in FP32, on the pack thread) before the L1 add, and the mask enters softmax unscaled.
constexpr uint32_t mask_scale = get_named_compile_time_arg_val("recipe_mask_scale");
// Dense key-range calls (causal, sliding window, chunked, windowed): the reader's per-Q-chunk key range and edge
// chunk masks.
constexpr bool krange = get_named_compile_time_arg_val("recipe_krange") != 0;
// Attention sink: its page CB (0: no sink), and whether the sink tensor is BF16 (else FP32).
constexpr uint32_t sink_cb = get_named_compile_time_arg_val("recipe_sink_cb");
constexpr bool sink_bf16 = get_named_compile_time_arg_val("recipe_sink_bf16") != 0;
// Per-row sinks (sparse SDPA, whose Q rows are heads): the sink CB holds one tile per Q tile row, each row's logit in
// column 0, fronted for the whole kernel (recipe_sink_row_base names a Q chunk's first tile).
constexpr bool sink_rows = get_named_compile_time_arg_val("recipe_sink_rows") != 0;
// Ring and exp ring kernels: per-chunk key masks (recipe_tail.hpp: RecipeRingMask) and the ring continuation.
constexpr bool ring = get_named_compile_time_arg_val("recipe_ring") != 0;
// Ring positional masks (recipe_tail.hpp): 0 none (only key padding), 1 causal in the device's shard frame (Q and K
// tiles both counted from the shard's start), 2 the sequence frame (chunked prefill, sliding windows, KV-pad rotation:
// absolute positions, a local K tile mapped through the chunk groups' regions), 3 a block mask (sparse ring: the
// wrapper gives each K tile of the chunk its valid columns, recipe_ring_tile_valid).
constexpr uint32_t ring_mask = get_named_compile_time_arg_val("recipe_ring_mask");
// Block mask rows (recipe::ring_mask == 3): K tiles per block. Each Q tile row has its own kept blocks
// (recipe_ring_row_blocks), so one step can stack several Q blocks that keep different blocks of the chunk.
constexpr uint32_t ring_block_tiles = get_named_compile_time_arg_val("recipe_ring_block_tiles");
// Causal sliding window in keys (0: none): key k is visible to query q iff q - window < k <= q.
constexpr uint32_t ring_window = get_named_compile_time_arg_val("recipe_ring_window");
// KV-pad rotation: Q rows map to the sequence through the slab's wrap segments; K tiles past the cache or the logical
// length are masked.
constexpr bool ring_rotation = get_named_compile_time_arg_val("recipe_ring_rotation") != 0;
// Circular sliding KV cache: a K chunk's sequence position is given whole (several chunk groups alias a slab).
constexpr bool ring_circular = get_named_compile_time_arg_val("recipe_ring_circular") != 0;
// Streamed ring checkpoints (the writer serves both protocols); only with fused chunks.
constexpr bool ring_stream_state_requested = get_named_compile_time_arg_val("recipe_ring_stream_state") != 0;
// The attn_mask applies to the K chunks the wrapper flags (recipe_edge_chunk), not to every chunk: the sparse ring's
// pooled entries carry a column bias, its exact pieces none, so those stay fused.
constexpr bool mask_flagged = get_named_compile_time_arg_val("recipe_mask_flagged") != 0;
// The attn_mask is one row of K-chunk tiles for the whole Q chunk, of which only row 0 counts (a per-key column bias,
// added to every score row by row broadcast: the sparse ring's pooled entries). The wrapper pops it after the step.
constexpr bool mask_row_bcast = get_named_compile_time_arg_val("recipe_mask_row_bcast") != 0;
// K and V stay in their CBs after a step (the wrapper pops them): the sparse ring runs several Q blocks over one piece.
constexpr bool kv_hold = get_named_compile_time_arg_val("recipe_kv_hold") != 0;
// Joint dense recipes with unaligned key lengths: valid primary and joint key rows (0: no key tail masking).
constexpr uint32_t k_primary_rows = get_named_compile_time_arg_val("recipe_k_primary_rows");
constexpr uint32_t k_joint_rows = get_named_compile_time_arg_val("recipe_k_joint_rows");
// BF16-state recipes: the CB that takes a changed group's chunk PV before it is folded into O (0: plane 1 of O's row in
// CB 9, which then holds two planes per Q tile row). A wrapper with many resident states (the sparse ring's slots) sets
// a separate step-sized CB, so CB 9 holds one plane per row.
constexpr uint32_t pv_scratch_cb = get_named_compile_time_arg_val("recipe_pv_scratch_cb");
// Wormhole: the CB whose L1 holds the unpack and pack threads' block-mask tables (recipe_tail.hpp RecipeRingTables),
// one 2 KB slice per thread (0: the tables stay in the threads' local memory). The sparse ring on Wormhole sets it.
constexpr uint32_t ring_tables_cb = get_named_compile_time_arg_val("recipe_ring_tables_cb");
// QK and PV matmul subblock widths: the largest of 4, 2 and 1 dividing the K chunk and the head dim.
constexpr uint32_t qk_w = get_named_compile_time_arg_val("recipe_qk_w");
constexpr uint32_t pv_w = get_named_compile_time_arg_val("recipe_pv_w");
// STANDARD, FAST: the most K tiles a PV accumulates in DEST before the packer adds it to O in FP32 (the policy's
// pv_fold_tiles; 0: no limit).
constexpr uint32_t pv_fold = get_named_compile_time_arg_val("recipe_pv_fold");
// srcA operands with no low mantissa bits (dequantized power-of-two-scaled FP8: at most four significant bits). The
// fidelity phases that multiply srcA's low bits (1 and 3) then add exactly zero, so dropping them leaves every result
// bit-identical: BALANCED's QK runs phases 0 and 2 (not 0, 1, 2) on its first qk_short_srca_tiles inner tiles (K's
// dequantized latent; the RoPE tiles after them keep all three), STANDARD's fused QK phase 0 (not 0, 1), and PV (V =
// the latent) runs phase 0 of its HiFi2.
constexpr uint32_t qk_short_srca_tiles = get_named_compile_time_arg_val("recipe_qk_short_srca_tiles");
constexpr bool pv_short_srca = get_named_compile_time_arg_val("recipe_pv_short_srca") != 0;
// A power of two (FP32 bits; 0: none) every normalized output row is multiplied by, folded into the normalization's
// reciprocal 1 / l (exact): the sparse fused dequant's 2^-OFFSET, whose V carries 2^OFFSET.
constexpr uint32_t output_scale = get_named_compile_time_arg_val("recipe_output_scale");
// BF16-state recipes: a row-major CB the normalization packs its rows into straight from DEST (pack untilize), in place
// of the tile CB (0: tiles). Each normalized Q tile row pushes head-dim pages, rows in order.
constexpr uint32_t untilize_out_cb = get_named_compile_time_arg_val("recipe_untilize_out_cb");
static_assert(untilize_out_cb == 0 || !fp32, "the FP32-state normalization packs tiles");
// K^T's inner tiles from k_rope_d0 on (the sparse scaled-FP8 RoPE field) in their own CB, in K's layout (tile (d, kt)
// at (d - k_rope_d0) * K chunk + kt), so K's CB holds the first k_rope_d0 (the BFP8 latent, also V) in another format
// (0: every inner tile in K's CB). The CB is never pushed: K's CB orders it, and both threads address it from its base.
// The QK unpacks the two fields with srcA reconfigured between them.
constexpr uint32_t k_rope_cb = get_named_compile_time_arg_val("recipe_k_rope_cb");
constexpr uint32_t k_rope_d0 = get_named_compile_time_arg_val("recipe_k_rope_d0");
// K^T inner tiles in K's CB.
constexpr uint32_t k_cb_d(uint32_t d_tiles) { return k_rope_cb != 0 ? k_rope_d0 : d_tiles; }

constexpr bool k_tail = k_primary_rows > 0;
constexpr bool sink = sink_cb != 0;
constexpr bool pv_scratch = pv_scratch_cb != 0;
static_assert(!pv_scratch || !fp32, "the PV scratch replaces the BF16-state recipes' second O plane");
// Fused chunks run without an attn_mask (a masked build keeps every chunk on the reduce path); key-range calls mask
// only their edge K chunks, so their full chunks stay fused.
constexpr bool fused_active = fused && (!mask || krange || mask_flagged);
// Streamed ring checkpoints rely on every restored block's first chunk being a fused chunk (it waits for each
// group's O rows); without fused chunks compute keeps the synchronous protocol.
constexpr bool ring_stream_state = ring_stream_state_requested && fused_active;

// This build's TRISC (the compute API's UNPACK/MATH/PACK macros keep only their own thread's code).
constexpr bool unpack_thread = UNPACK(true ||) false;
constexpr bool pack_thread = PACK(true ||) false;

// The architecture: the JIT build's ARCH_* define, read here once so the recipe code selects with if constexpr.
#ifdef ARCH_WORMHOLE
constexpr bool wormhole = true;
#else
constexpr bool wormhole = false;
#endif
static_assert(k_rope_cb == 0 || (!fp32 && !wormhole), "the split K: the BF16-state recipes on Blackhole");
}  // namespace recipe
