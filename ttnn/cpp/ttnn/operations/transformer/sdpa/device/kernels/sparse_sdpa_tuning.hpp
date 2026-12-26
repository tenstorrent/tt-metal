// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Performance knobs of the sparse SDPA reader / writer and their KV staging (kv_stage in sparse_sdpa_common.hpp).
// Tuned on GLM-5.3 captures on Blackhole (160 queries x 2048 picks per chip, 80 cores, k_chunk 256).
// The factory sets it on helper cores' programs (see k_helper in sparse_sdpa_common.hpp).
#ifndef SPARSE_SDPA_K_RING
#define SPARSE_SDPA_K_RING 4
#endif

namespace sparse_sdpa::tuning {

// K gather: reads in flight per data-movement RISC (transaction-id ring, at most 15).
constexpr uint32_t K_TRID_RING = SPARSE_SDPA_K_RING;  // unscaled KV: raw tiled rows favor a shallow ring
constexpr uint32_t SCALED_K_TRID_RING = 8;            // scaled FP8 KV: smaller rows, scale expansion to overlap
// Landed rows whose scales the staged gather expands per fence (the fence drains the RISC's earlier stores).
constexpr uint32_t LANDED_BATCH = 8;

// KV staging. Every SAMPLER_STRIDE-th core sends SAMPLES evenly spaced picks of its first token to core 0. Fewer
// samplers with more picks each rank blocks better at the same sample count.
constexpr uint32_t SAMPLER_STRIDE = 8;
constexpr uint32_t SAMPLES = 32;
// Staged unit: 2^BLOCK_SHIFT logical rows (more for caches that would overflow the block table). Smaller blocks get
// fewer samples each, so the plan overrates them.
constexpr uint32_t BLOCK_SHIFT = 10;
// The plan stages the hottest blocks minimizing, in 0.1 us: COPY_COST_PER_1K * rows / 1024 + MISS_COST *
// max(0, KNEE_PCT - sampled coverage %). The copy runs before attention; misses slow attention only while fewer than
// about KNEE_PCT of the sampled picks hit (above that the data-movement RISCs pace it).
constexpr uint32_t COPY_COST_PER_1K = 25;
constexpr uint32_t MISS_COST = 30;
constexpr uint32_t KNEE_PCT = 65;
constexpr uint32_t PLAN_LEVELS = 64;  // sample counts the plan tells apart (hotter blocks rank with the top one)
// Copy: rows of one DRAM bank per read (fewer when a block-cyclic chunk is small).
constexpr uint32_t MAX_RUN_ROWS = 8;

}  // namespace sparse_sdpa::tuning
