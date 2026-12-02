// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Performance knobs of the sparse SDPA reader / writer and their KV staging (kv_stage in sparse_sdpa_common.hpp).
// Tuned on GLM-5.3 captures on Blackhole (160 queries x 2048 picks per chip, 80 cores, k_chunk 256).
namespace sparse_sdpa::tuning {

// K gather: reads in flight per data-movement RISC (transaction-id ring, at most 15).
constexpr uint32_t K_TRID_RING = 4;         // unscaled KV
constexpr uint32_t SCALED_K_TRID_RING = 8;  // scaled FP8 KV
// Landed rows whose scales the staged gather expands per fence (the fence drains the RISC's earlier stores).
constexpr uint32_t LANDED_BATCH = 8;

// KV staging. Every core samples SAMPLES evenly spaced picks, half of each of its (first two) tokens.
constexpr uint32_t SAMPLES = 32;
constexpr uint32_t SAMPLES_WIDE = 96;  // above WIDE_CORES: the 120-core plan stages ~4x the blocks, and 32 samples
                                       // misranked them on some chips (fbc_L58_26 chip 10: reader hits 0.81 vs 0.85)
// Staged unit: 2^BLOCK_SHIFT logical rows (kv_stage::MAX_BLOCKS sizes the block table for a 512K-row cache).
constexpr uint32_t BLOCK_SHIFT = 8;
// The plan stages the hottest blocks minimizing, in 0.1 us: COPY_COST_PER_1K * rows / 1024 + MISS_COST *
// max(0, KNEE_PCT - sampled coverage %). The copy runs before attention; misses slow attention only while fewer than
// about KNEE_PCT of the sampled picks hit (above that the data-movement RISCs pace it).
constexpr uint32_t COPY_COST_PER_1K = 15;
constexpr uint32_t MISS_COST = 30;
constexpr uint32_t KNEE_PCT = 65;
// Wider grids (> WIDE_CORES): more staging L1 per block of attention work, so staging more pays.
constexpr uint32_t WIDE_CORES = 96;
constexpr uint32_t KNEE_PCT_WIDE = 75;
constexpr uint32_t PLAN_LEVELS = 64;  // sample counts the plan tells apart (hotter blocks rank with the top one)
constexpr uint32_t PLAN_OWNERS = 16;  // cores that count and plan a share of the blocks (see PlanLayout)
// Copy: rows of one DRAM bank per read (fewer when a block-cyclic chunk is small), and reads in flight per RISC.
constexpr uint32_t MAX_RUN_ROWS = 8;
constexpr uint32_t RUN_COPY_RING = 1;

}  // namespace sparse_sdpa::tuning
