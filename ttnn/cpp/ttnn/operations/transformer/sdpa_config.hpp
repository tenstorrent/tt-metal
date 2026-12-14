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
    // Ring joint streaming compute only: fidelity of the QK^T and softmax @ V matmuls; the rest of the kernel keeps
    // the compute kernel config's.
    std::optional<tt::tt_metal::MathFidelity> matmul_math_fidelity;
    // Ring joint chunked prefill only (ignored where Q is as long as the local K/V): per-ring-iteration accumulation,
    // so no bf16 running sum spans the whole prefix. Refused with a K split, a sliding window, or several Q chunks
    // per core (raise q_chunk_size).
    bool segmented_accumulation = false;
    // sdpa, ring joint and exp ring joint SDPA, streaming compute only (fp32_dest_acc_en off; ignored otherwise): the
    // narrowest pack, in tiles, that goes out as one block rather than tile by tile. Unset keeps the architecture
    // default, 8 on Wormhole and 2 on Blackhole.
    std::optional<uint32_t> min_blocked_pack_tiles;
    // Ring joint SDPA only, for diagnosis: run the compute path that fp32_dest_acc_en selects while storage stays
    // bf16, so the streaming compute path and bf16 storage can be told apart. Accepted for full non-causal prefill
    // with a separate V and no joint tokens; every other op refuses it.
    bool force_legacy_compute = false;
    // Ring joint SDPA only, for diagnosis: keep the carried softmax sum (its buffers and the saved stats tensor) in
    // fp32 instead of bf16; the max stays bf16 and fp32_dest_acc_en stays off. Streaming compute only; accepted for
    // full non-causal prefill with a separate V and no joint tokens; every other op refuses it.
    //   0  off (default).
    //   1  storage only: Float32 sum pages, every operation on them as before (16-bit DEST, FPU).
    //   2  1 with the rescale of the carried sum as an SFPU multiply in a 32-bit DEST, added to the page by a
    //      Float32 packer; the denominator is packed to bf16 once and reduced and inverted as before.
    //   3  2 with the denominator reduced by an SFPU row sum and inverted in fp32 before its pack to bf16.
    uint32_t carried_stats_fp32 = 0;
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
