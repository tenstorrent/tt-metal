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
    // are byte-identical to the rectangle. Non-causal, unbalanced MHA self-attention only: no joint inputs, attention
    // sink, K / V dtype other than Q's, K splits, GQA / shared-K multicast, cross attention, sliding window,
    // dynamic_local_n or KV cache.
    std::optional<uint32_t> ccl_row_sdpa_start_x = std::nullopt;
    // Chunked (paged) causal prefill SDPA on Blackhole only, ignored elsewhere; 0 builds today's program. Every bit
    // only moves data or work between cores: each Q row still meets its K chunks in the same order, so outputs stay
    // bit-identical.
    //   1: size the K/V read batches by the cores that actually read DRAM (more tiles in flight per barrier).
    //   2: K/V prefix chains: the cores whose Q chunks read the same (batch, KV head) K/V take each chunk from the
    //      previous core of their chain (only the first core reads DRAM), across Q chunks and the KV head's Q heads.
    //   4: one Q chunk per core when there are no more Q chunks than cores (no causal light/heavy pairs).
    //   bits 8-15: most cores per chain (below 2: 8).
    uint32_t prefix_reuse = 0;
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
