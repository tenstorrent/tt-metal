// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace ttnn::operations::transformer {

struct SDPAProgramConfig {
    tt::tt_metal::CoreCoord compute_with_storage_grid_size;
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
    std::size_t q_chunk_size;
    std::size_t k_chunk_size;
    std::optional<bool> exp_approx_mode;
    uint32_t max_cores_per_head_batch = 16;
    // Ring joint chunked prefill only (ignored where Q is as long as the local K/V): bands of cores that split each
    // (head, Q chunk) unit along K; 1 disables. The op refuses a count it cannot apply and names the most it can.
    uint32_t k_splits = 1;
    // Ring joint streaming compute only (not with streaming_fp32_dest): fidelity of the QK^T and softmax @ V matmuls;
    // the rest of the kernel keeps the compute kernel config's.
    std::optional<tt::tt_metal::MathFidelity> matmul_math_fidelity;
    // Ring joint chunked prefill only (ignored where Q is as long as the local K/V): per-ring-iteration accumulation,
    // so no bf16 running sum spans the whole prefix. Refused with a K split, a sliding window, or several Q chunks
    // per core (raise q_chunk_size).
    bool segmented_accumulation = false;
    // sdpa, ring joint and exp ring joint SDPA, streaming compute only (fp32_dest_acc_en off, or streaming_fp32_dest;
    // ignored otherwise): the narrowest pack, in tiles, that goes out as one block rather than tile by tile. Unset
    // keeps the architecture default, 8 on Wormhole and 2 on Blackhole.
    std::optional<uint32_t> min_blocked_pack_tiles;
    // Ring joint only, requires fp32_dest_acc_en: take the streaming compute path (fp32 dest; the score block and the
    // running sums are packed as bf16) instead of compute_common.hpp. Not bit-identical to it. Non-causal,
    // unbalanced MHA self-attention only: no joint inputs, latent V, cross attention, sliding window, KV cache,
    // dynamic_local_n, K splits, segmented accumulation or matmul_math_fidelity.
    bool streaming_fp32_dest = false;
    // Ring joint only: also run SDPA on the cores (x .. grid.x - 1, grid.y) of the CCL row below the grid that the
    // fused all-gather does not use (it takes num_links * 2 cores from ccl_core_grid_offset, row-major on that row;
    // every CCL-row core must be in the op's sub-device). Only the core a (head, Q chunk) unit runs on changes: outputs
    // are byte-identical to the rectangle. Non-causal, unbalanced MHA self-attention only: no joint inputs, K splits,
    // GQA / shared-K multicast, cross attention, sliding window, dynamic_local_n or KV cache.
    std::optional<uint32_t> ccl_row_sdpa_start_x = std::nullopt;
    // Ring joint SDPA, non-causal, Blackhole: a bound B with |scale * q.k| <= B for every score, in (0, 40], lets the
    // softmax skip the running row max. A score past B gives wrong results without an error. Leave it unset (online
    // softmax) without such a bound, e.g. without q/k norms.
    std::optional<float> score_bound;
    // Ring joint SDPA with score_bound only: run each row group's softmax @ V inside the QK^T phase, one row group
    // behind, so the pack thread's exp overlaps those matmuls. Byte-identical outputs; faster where the pack thread
    // limits the QK^T phase (low math fidelity).
    bool interleave_pv = false;
    // Ring joint SDPA with interleave_pv only: the score block is a FIFO of a few row groups instead of the whole Q
    // chunk (each softmax @ V row group frees its rows), which leaves L1 for larger Q / K chunks, e.g. one Q chunk
    // per core. Byte-identical outputs.
    bool stream_scores = false;
    // Ring joint SDPA with score_bound only: the softmax row sums come from a matmul of P with a column of ones on the
    // math thread, next to softmax @ V, instead of packs of every exp tile on the pack thread. Faster where the pack
    // thread limits the op (low math fidelity); the sums round differently (the matmul's DEST accumulation).
    bool matmul_row_sums = false;
    // Ring joint SDPA with score_bound only: the math thread runs the exp of the first math_exp_tiles tiles of each
    // Q@K^T DEST block (after its matmul), the pack thread the rest; the two take turns on the SFPU (its mutex).
    // Faster where the pack thread limits the op and the math thread has room (low math fidelity). 0 leaves every
    // exp on the pack thread; at most 16, and a block's whole tile count puts all of it on the math thread.
    // Byte-identical outputs: the same SFPU sequence runs on either thread.
    uint32_t math_exp_tiles = 0;
    // Ring joint SDPA with score_bound only (single Q chunk per core; the multi-chunk paths ignore it): each K chunk's
    // softmax @ V and row sums are L1-accumulated straight onto the running output and sums instead of into a second
    // buffer that a separate pass then adds the previous one to. Faster (one copy and pack pass less per K chunk) and
    // frees that second buffer's work; the packer adds the same two values either way.
    bool accumulate_in_place = false;
};

// Paired geometry for an HMA-shared paged K/V cache (chunked prefill SDPA and
// paged decode SDPA). When the physical buffer was allocated for a different layer's
// (num_kv_heads, block_size, head_dim) view — e.g. vLLM hybrid kv-cache-groups — the
// reader must address it with this call's block_size / num_kv_heads (Q drives head_dim).
// Presence of the override is the outer std::optional on the op API; both fields are
// required plain values whenever the struct is provided. Default {0, 0} means inactive
// after the optional is collapsed into operation attributes.
struct PagedCacheGeometryOverride {
    uint32_t block_size = 0;
    uint32_t num_kv_heads = 0;

    [[nodiscard]] bool active() const { return block_size != 0 || num_kv_heads != 0; }
};

}  // namespace ttnn::operations::transformer
