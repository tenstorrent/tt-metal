// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Performance knobs of the sparse SDPA reader / writer and their KV staging (kv_stage in sparse_sdpa_common.hpp).
// Tuned on GLM-5.3 captures on Blackhole (160 queries x 2048 picks per chip, 80 cores, k_chunk 256).
namespace sparse_sdpa::tuning {

// K gather: reads in flight per data-movement RISC (transaction-id ring, at most 15).
constexpr uint32_t K_TRID_RING = 4;         // unscaled KV: raw tiled rows favor a shallow ring
constexpr uint32_t SCALED_K_TRID_RING = 8;  // scaled FP8 KV: smaller rows, scale expansion to overlap
// Landed rows whose scales the staged gather expands per fence (the fence drains the RISC's earlier stores).
constexpr uint32_t LANDED_BATCH = 8;

// KV staging. Every SAMPLER_STRIDE-th core sends SAMPLES evenly spaced picks of one token to core 0
// (kv_stage::sample_row, from kv_stage::sample_offset). Fewer samplers with more picks each rank blocks better at the
// same sample count.
constexpr uint32_t SAMPLER_STRIDE = 8;
constexpr uint32_t SAMPLES = 32;
// Staged unit: 2^BLOCK_SHIFT logical rows (more for caches that would overflow the block table). Smaller blocks get
// fewer samples each, so the plan overrates them.
constexpr uint32_t BLOCK_SHIFT = 10;
// The plan stages the hottest blocks minimizing, in 0.1 us: COPY_COST_PER_1K_CORE / cores * rows / 1024 + MISS_COST *
// max(0, KNEE_PCT - sampled coverage %) (kv_stage::copy_cost_per_1k). The copy runs before attention, each core
// copying its share of every block, so it costs less on more cores. Misses slow attention only while the sampled
// coverage is below KNEE_PCT; above that compute paces it. Measured op alone on Blackhole (forced block counts,
// 2048-row blocks): the copy takes 3.1-3.5 us per block on 80 cores (GLM-5.3) and 1.7 us on 120 (Kimi K3.1), and the
// op turns compute-bound at 45-50% hits (GLM-5.3) and 40% (K3.1). Sampled coverage overrates the hits, because the
// same samples choose the blocks and score them. On the owner's real prompts (16-chip mesh, GLM-5.3 and K3.1,
// 128K-256K) a set at 50% sampled coverage hits 40-46% on the median chip and 31-40% on the lowest; at 65% (with the
// rotated sample starts) it hits 55-68% and 50-61% (replica). The mesh presumably waits for its slowest chip (per-chip
// times were not measured).
constexpr uint32_t COPY_COST_PER_1K_CORE = 1200;
constexpr uint32_t MISS_COST = 30;
constexpr uint32_t KNEE_PCT = 65;
// Copy: rows of one DRAM bank per read (fewer when a block-cyclic chunk is small).
constexpr uint32_t MAX_RUN_ROWS = 8;

}  // namespace sparse_sdpa::tuning
