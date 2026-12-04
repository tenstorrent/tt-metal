// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <tt_stl/assert.hpp>

#include <tt-metalium/workload/specification/compute_modes.hpp>

namespace ttnn::operations::transformer::sdpa::detail {

// Recipe B-E is SDPAPrecision STANDARD, BALANCED, ACCURATE, FAST.
enum class Recipe : uint8_t { B, C, D, E };
enum class KVStorage : uint8_t { BF16, BFP8, BFP4 };

struct RecipeSelection {
    Recipe recipe;
    KVStorage kv_storage = KVStorage::BF16;
    auto operator<=>(const RecipeSelection&) const = default;
};

// The numerical choices the host passes to the recipe kernels. QK fidelity, exp and
// normalization are fixed per recipe inside the kernels: STANDARD and FAST take their score exp at one
// SFPLOADMACRO per 32 scores (kernels/compute/recipe/recipe_sfpu.hpp, init_sdpa_score_exp), BALANCED and
// ACCURATE the refined FP32 grid exp; see tech_reports/FlashAttention/SDPAPrecisionRecipes.md.
struct PrecisionPolicy {
    RecipeSelection selection;
    tt::tt_metal::MathFidelity pv_fidelity;  // compute-config fidelity; C runs QK at HiFi3 in-kernel
    // False (STANDARD, FAST): BF16 scores against a reference row max, O and l accumulated in FP32 in L1. True
    // (BALANCED, ACCURATE): FP32 state on an FP32 DEST.
    bool fp32_destination;
    // STANDARD, FAST: the most K tiles whose PV products accumulate in the 16-bit DEST before the packer adds them
    // to O in FP32 (the fused chunks split a longer K chunk's PV into pieces), so the O error does not depend on the
    // K chunk the planner picks. The intervals are the hand-tuned Blackhole SDPA loop's, measured there (one core,
    // Q512 x K8192, randn): STANDARD folding every 8 blocks of 64 keys lost 0.22 points of rel-L2 to the 16-bit O
    // accumulation against every 4 (2.50% vs 2.28%), FAST at 8 blocks matched the FAST recipe (3.06% vs 3.00%).
    // 0: FP32 DEST, no limit.
    uint32_t pv_fold_tiles;
    // STANDARD, FAST on a 32-bit DEST (with_fp32_dest): the same BF16 scores and P against the reference max and the
    // same FP32 O and l in L1, but QK, PV and the row sums accumulate in FP32 DEST, and DEST holds half the tiles
    // (recipe_dest_tiles). The sparse family takes it for fp8 inputs: tt-metal rejects an fp8 CB beside a 16-bit DEST.
    bool bf16_state_fp32_dest = false;
    auto operator<=>(const PrecisionPolicy&) const = default;
};

// Whether the recipe runs on a 32-bit DEST (the compute config's fp32_dest_acc_en).
constexpr bool recipe_fp32_dest(const PrecisionPolicy& policy) {
    return policy.fp32_destination || policy.bf16_state_fp32_dest;
}

// Tiles of the recipes' half-sync DEST (dst_full_sync_en is off): 4 in FP32 mode, 8 in 16-bit mode.
constexpr uint32_t recipe_dest_tiles(const PrecisionPolicy& policy) { return recipe_fp32_dest(policy) ? 4 : 8; }

// `policy` on a 32-bit DEST: the FP32-state recipes as they are; the BF16-state recipes keep their state and
// arithmetic and accumulate PV in FP32 DEST, so they need no fold interval (pv_fold_tiles 0).
constexpr PrecisionPolicy with_fp32_dest(PrecisionPolicy policy) {
    if (!policy.fp32_destination) {
        policy.bf16_state_fp32_dest = true;
        policy.pv_fold_tiles = 0;
    }
    return policy;
}

// Every recipe takes BF16, BFP8 or BFP4 K/V: the unpacker expands packed K/V into the recipe's BF16 source
// registers, so K/V storage changes the inputs (and the CB formats), not the recipe's arithmetic.
constexpr PrecisionPolicy resolve_precision_policy(RecipeSelection selection) {
    using Fidelity = tt::tt_metal::MathFidelity;
    switch (selection.recipe) {
        case Recipe::B: return {selection, Fidelity::HiFi2, false, 8, false};
        case Recipe::C: return {selection, Fidelity::HiFi2, true, 0, false};
        case Recipe::D: return {selection, Fidelity::HiFi4, true, 0, false};
        case Recipe::E: return {selection, Fidelity::LoFi, false, 16, false};
    }
    TT_THROW("Unknown SDPA precision recipe");
}

}  // namespace ttnn::operations::transformer::sdpa::detail
