// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Every attribute and input set the op deals in: the unified half it carries, plus its own.
//
// Declared in dependency order -- the worker grid first, then the unified half, then the op --
// because the half takes its rectangle and its activation from what precedes it.
// RoutedExpertActivation itself is NOT redeclared here: it is included from the op the unified
// half was carried from, so there is exactly one such C++ type. A second declaration compiles
// but produces a distinct type with no nanobind caster, which fails at `import ttnn` rather than
// at the call.

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/sram_arena/sram_arena.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {
// The worker rectangle the op runs on. Rows 0-1 are reserved for the combine op and one
// column goes to dispatch, so 11x8 starting at y=2 is the whole grid this op may take.
inline constexpr uint32_t kOriginY = 2;
inline constexpr uint32_t kGridX = 11;
inline constexpr uint32_t kGridY = 8;
}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn::unified {

// The worker rectangle this op always runs on, independent of the device grid. Fixed rather than
// derived: the K-axis split, the activated L1 multicast pattern and the padded per_core_N all
// assume it, and the program factory asserts the device is at least this large.

// Maximum number of global experts the op supports.
//
// The reader fetches the per-global-expert `counts` vector (and the
// local->global `global_expert_idx_table`) into an L1 scratch CB with a
// single noc_async_read_page, then indexes counts[global_expert_id] for
// global_expert_id in [0, num_global_experts). The L1 scratch is sized to
// hold this many UINT32 entries — 1024 entries = 4 KB ("4 tiles" of 1 KB) —
// which covers DeepSeek V3 (256 experts), Kimi (384 experts) and any model up
// to 1024 routed experts with headroom. A single ROW_MAJOR DRAM page already
// holds the whole vector, so the read stays a single page fetch; bumping this
// past TILE_HW would additionally require widening the device-op validation
// below and re-checking the per-core L1 budget.
inline constexpr uint32_t MAX_GLOBAL_EXPERTS = tt::constants::TILE_HW;  // 1024

// The activation enum is the op this half was carried from's own type, not a copy: it is bound
// to Python once, as ttnn.RoutedExpertActivation, and a redeclaration here would be a distinct C++
// type that no nanobind caster knows -- which fails at module import, not at call time.
using ttnn::operations::experimental::quasar::deepseek_prefill::unified_routed_expert_ffn::RoutedExpertActivation;

// Attributes (the constants known at host time).
struct UnifiedRoutedExpertFfnParams {
    // Per-expert M dimension in tiles — the row count the matmul grid, chunk
    // loop, and CB sizes are built for. Every local expert shares this value
    // (= max_dispatched_tokens_per_expert / TILE), and x is the shared
    // dispatched buffer wider than one expert's region: the reader/writer index
    // into it at each expert's region offset while the op sizes its per-expert
    // work to this M.
    uint32_t m_tiles = 0;

    // Number of local experts this chip owns. The reader/compute/writer kernels
    // loop over local_expert in [0, experts_per_chip).
    uint32_t experts_per_chip = 1;

    // When true, x is a ROW_MAJOR bf16 buffer: the reader streams row-major
    // sticks and the compute kernel tilizes them (bf16 -> bf8_b) before the
    // gate/up matmul, fusing the standalone to_layout. False => x is already
    // TILE bf8_b (the reader reads tile pages directly).
    bool x_is_row_major = false;

    // Per-expert FFN activation variant. Baked into the compute kernel as a
    // compile-time define, so each variant caches as a distinct program — hence
    // it is part of the program-cache key below.
    RoutedExpertActivation activation = RoutedExpertActivation::Silu;

    // Whether the (optional) gate/up/down expert biases are fused. Derived from
    // the presence of the bias tensors in the inputs. Drives a compile-time
    // FUSE_BIAS define in the compute/reader kernels, so a bias vs no-bias
    // program caches distinctly — hence it is part of the program-cache key.
    // (gpt-oss experts have gate/up/down biases; DeepSeek / MiniMax-M3 do not.)
    bool fuse_bias = false;

    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config;

    // Active-token band this op owns. An expert whose count falls outside it is dropped
    // like a zero count, which is how a hybrid dispatch splits the experts between this op
    // and moe_fused_swiglu over ONE shared counts vector -- no masked tensors, no host sync.
    // Compile-time in the kernels, so it belongs to the program-cache key.
    uint32_t min_active_tokens = 0;
    uint32_t max_active_tokens = std::numeric_limits<uint32_t>::max();

    // The worker rectangle this half runs on. Defaults to the whole grid at
    // the grid origin, which is what a standalone dispatch uses; the hybrid op starts it at kOriginY.
    uint32_t grid_x = kGridX;
    uint32_t grid_y = kGridY;
    uint32_t origin_y = 0;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "m_tiles",
        "experts_per_chip",
        "x_is_row_major",
        "activation",
        "fuse_bias",
        "min_active_tokens",
        "max_active_tokens",
        "grid_x",
        "grid_y",
        "origin_y");
    auto attribute_values() const {
        return std::forward_as_tuple(
            m_tiles,
            experts_per_chip,
            x_is_row_major,
            activation,
            fuse_bias,
            min_active_tokens,
            max_active_tokens,
            grid_x,
            grid_y,
            origin_y);
    }
};

// Tensors fed into the op.
//
// x is the (M_max, K=emb) shared dispatched buffer holding every local
// expert's tokens back to back. Expert `local_expert`'s rows begin at
// expert_region_offsets[global_id] and only its first counts[global_id] rows
// are valid; the kernels read each expert's slice at its region offset.
//
// gate_projs/up_projs/down_projs are per-local-expert weight lists (one entry
// per expert, all identical shape): (K=emb, N=hidden), (K=emb, N=hidden), and
// (K=hidden, N=emb). Each expert has its own DRAM buffer; the program factory
// passes every buffer's base address as a runtime-arg array and the kernels
// build a fresh accessor per expert from one shared layout descriptor.
//
// counts / global_expert_idx_table / expert_region_offsets are the device-side
// per-global-expert vectors; the kernels index them per local expert at
// runtime to size each expert's chunk loop and place its output.
//
// output is the shared destination buffer; each expert's result is written
// directly into its region at expert_region_offsets[global_id]/TILE tile-rows.
struct UnifiedRoutedExpertFfnInputs {
    Tensor x;
    std::vector<Tensor> gate_projs;
    std::vector<Tensor> up_projs;
    std::vector<Tensor> down_projs;
    Tensor counts;
    Tensor global_expert_idx_table;
    // Caller-provided shared destination buffer (always provided). Each expert
    // writes its region at expert_region_offsets[global_id]. Whether it aliases
    // x (in-place) is the caller's choice — the op just writes into it.
    Tensor output;
    // Per-global-expert region start offsets (UINT32, the same `start` tensor
    // deepseek_prefill::insert consumes). Required: the reader offsets
    // each expert's x reads and the writer places each expert's output at start[global_id]/TILE.
    std::optional<Tensor> expert_region_offsets;
    // Optional per-local-expert projection biases (gpt-oss). Either all three
    // lists are populated (one bias per local expert, same length/order as the
    // weight lists) or all three are empty. gate/up bias: (1, N=hidden); down
    // bias: (1, N=emb). When set, the fused kernel adds gate/up bias before the
    // activation and down bias after the down matmul. Empty for the bias-free
    // DeepSeek / MiniMax-M3 path (byte-identical).
    std::vector<Tensor> gate_biases;
    std::vector<Tensor> up_biases;
    std::vector<Tensor> down_biases;
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn::unified

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {

using unified::RoutedExpertActivation;

struct HybridRoutedExpertFfnParams {
    // x is the wider shared dispatched buffer and each expert is placed at its region offset,
    // exactly as in the unified op alone.
    uint32_t m_tiles = 0;
    uint32_t experts_per_chip = 1;
    bool x_is_row_major = false;
    RoutedExpertActivation activation = RoutedExpertActivation::Silu;
    bool fuse_bias = false;
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config;
    // The model's measured split, applied per expert against the device-resident token counts: at or below it an
    // expert runs on moe_fused_swiglu, above it on the unified implementation. Zero leaves every expert on the
    // unified one.
    uint32_t hybrid_token_threshold = 0;
    // Per call, not part of the program: the L1 both passes' DFBs are laid over when the fused pass runs. Its size is
    // the device's, so a cache hit is handed an arena of the same shape.
    const tt::tt_metal::experimental::SRAMArena* l1_arena = nullptr;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "m_tiles",
        "experts_per_chip",
        "x_is_row_major",
        "activation",
        "fuse_bias",
        "compute_kernel_config",
        "hybrid_token_threshold");

    auto attribute_values() const {
        return std::forward_as_tuple(
            m_tiles,
            experts_per_chip,
            x_is_row_major,
            activation,
            fuse_bias,
            compute_kernel_config,
            hybrid_token_threshold);
    }
};

// The unified half's inputs.
struct HybridRoutedExpertFfnInputs {
    Tensor x;
    std::vector<Tensor> gate_projs;
    std::vector<Tensor> up_projs;
    std::vector<Tensor> down_projs;
    Tensor counts;
    Tensor global_expert_idx_table;
    Tensor output;
    std::optional<Tensor> expert_region_offsets;
    std::vector<Tensor> gate_biases;
    std::vector<Tensor> up_biases;
    std::vector<Tensor> down_biases;
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn
