// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn {

// The worker rectangle this op always runs on, independent of the device grid. Fixed rather than
// derived: the K-axis split, the activated L1 multicast pattern and the padded per_core_N all
// assume it, and the program factory asserts the device is at least this large.
//
// Exported because a hybrid routed-expert forward has to hand moe_fused_swiglu the SAME grid --
// that op defaults to the full device grid instead -- or the two halves block differently and the
// measured token-count crossover between them stops applying. Read it, do not restate it.
inline constexpr uint32_t kCoreGridX = 11;
inline constexpr uint32_t kCoreGridY = 8;
// weights_from_pages expert groups (program factory: EXPERT_GROUPS): 4-row groups from this many token tiles per
// call, 2-row groups below.
inline constexpr uint32_t kGroupTallFromMTiles = 128;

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
// Local experts per chip: the kernels keep local expert ids in uint8_t run-order arrays on the RISC stack
// (adaptive_chunk::kMaxLocalExperts); wider ids would double those arrays on the small RISC stacks.
inline constexpr uint32_t MAX_LOCAL_EXPERTS = 256;

// Per-expert FFN activation variant. Selected at the op boundary and baked into
// the compute kernel via a compile-time define, so each variant caches as a
// distinct program. For SwiGluOai the alpha/limit are baked to the M3/gpt-oss
// values (1.702 / 7.0, SwiGLUConfigGPTOSS) in the kernel — no extra params.
// Likewise SituGlu bakes the Kimi K3 betas (beta_gate=4.0, beta_up=25.0,
// SituGluConfigKimi) and ClampedSiluGlu the DeepSeek-V4 limit (10.0,
// ClampedSiluGluConfigDsV4).
enum class RoutedExpertActivation : uint8_t {
    Silu = 0,  // plain SiLU SwiGLU: silu(gate) * up                      (DeepSeek default)
    SwiGluOai =
        1,  // clamped swigluoai: (clamp(up,±L)+1)·clamp(gate,max=L)·σ(α·clamp(gate,max=L))  (MiniMax-M3 / gpt-oss)
    // SiTU-GLU: (beta_gate*tanh(gate/beta_gate)*sigmoid(gate)) * (beta_up*tanh(up/beta_up))  (Kimi K3)
    SituGlu = 2,
    // clamped SiLU-GLU: silu(min(gate,L)) * clamp(up,±L)  (DeepSeek V4)
    ClampedSiluGlu = 3,
};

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

    // L1 address the circular buffers must end below (0: the whole L1). A caller that keeps
    // buffers resident in L1 passes the lowest such address so the CB blocking is fitted to the
    // L1 left free instead of clashing with them. It sizes the CBs, so it is part of the
    // program-cache key: a program fitted under one L1 layout is never replayed under another.
    uint32_t l1_end = 0;

    // x_row_index given (row-major x only): x is the token-ordered input and buffer row r of an expert region reads
    // x row x_row_index[r] instead of x row r, so no dispatch gather has to build the [rows, emb] buffer first.
    // Changes the reader program, so it is part of the program-cache key.
    bool x_indexed = false;

    // Output written ROW_MAJOR bf16 (row-major x only): the down matmul's final pack untilizes each output tile-row
    // in the compute kernel and the writer stores it as 32 row segments, so a consumer that gathers rows needs no
    // separate untilize of the whole buffer. Changes the compute and writer programs (part of the cache key).
    bool output_row_major = false;

    // Row-major output only: one output row the writer sets to zeros (UINT32_MAX: none). Rows outside every expert
    // region are left uninitialized; a caller whose combine reads such a row (gpt-oss: the spare row its non-local
    // pairs point at) names it here instead of zeroing it with a separate op.
    uint32_t zero_output_row = std::numeric_limits<uint32_t>::max();

    // The weights are stored in transposed tiles (set by the prim from gate_projs[0]'s ttnn.Tile, or from weights_tile
    // with weight_pages): the compute kernel transposes each weight tile back as it unpacks it (matmul transpose flag).
    // The tile grid, its sharding and the reader are unchanged. A block-float weight then shares one exponent per 16
    // consecutive input rows of one output column (gpt-oss: GPTQ weights rounded on that grid). Changes the compute
    // program (part of the cache key).
    bool weights_tile_transposed = false;

    // Table-addressed weights: the kernels read every gate / up / down weight tile through the weight_pages table
    // (one (dram_bank_id, byte_offset) entry per expert column) from gate_up_weight_source (and up_weight_source, if
    // given) / down_weight_source instead of from per-expert weight tensors. The shapes and the tile format come from
    // the fields below, which are all 0 / unused when the mode is off. Changes the reader and writer programs (part
    // of the cache key).
    bool weights_from_pages = false;
    uint32_t gate_up_k_stride = 0;   // bytes between tile k and k + 1 of one gate / up column
    uint32_t down_k_stride = 0;      // bytes between tile k and k + 1 of one down column
    uint32_t weights_n_gate_up = 0;  // gate (= up) tile columns per expert
    uint32_t weights_n_down = 0;     // down tile columns per expert
    uint32_t weights_k_gate_up = 0;  // gate / up K tiles
    uint32_t weights_k_down = 0;     // down K tiles
    tt::tt_metal::DataType weights_dtype = tt::tt_metal::DataType::BFLOAT8_B;  // format of every weight tile

    static constexpr auto attribute_names = std::forward_as_tuple(
        "m_tiles",
        "experts_per_chip",
        "x_is_row_major",
        "activation",
        "fuse_bias",
        "min_active_tokens",
        "max_active_tokens",
        "l1_end",
        "x_indexed",
        "output_row_major",
        "zero_output_row",
        "weights_tile_transposed",
        "weights_from_pages",
        "gate_up_k_stride",
        "down_k_stride",
        "weights_n_gate_up",
        "weights_n_down",
        "weights_k_gate_up",
        "weights_k_down",
        "weights_dtype");
    auto attribute_values() const {
        return std::forward_as_tuple(
            m_tiles,
            experts_per_chip,
            x_is_row_major,
            activation,
            fuse_bias,
            min_active_tokens,
            max_active_tokens,
            l1_end,
            x_indexed,
            output_row_major,
            zero_output_row,
            weights_tile_transposed,
            weights_from_pages,
            gate_up_k_stride,
            down_k_stride,
            weights_n_gate_up,
            weights_n_down,
            weights_k_gate_up,
            weights_k_down,
            weights_dtype);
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
    // ttnn::insert consumes). Required: the reader offsets each expert's x reads
    // and the writer places each expert's output at start[global_id]/TILE.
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
    // Optional dispatch row index (x_indexed): UINT32 ROW_MAJOR, one page, one entry per buffer row (the output's
    // row count): the x row each buffer row holds. Rows no pair writes may hold any valid x row; they are never read.
    std::optional<Tensor> x_row_index;
    // Table-addressed weights (weights_from_pages; gate_projs / up_projs / down_projs are then empty).
    // weight_pages: UINT32 ROW_MAJOR, one page (row) per local expert e of 2 * (2 * n_gu + n_d) words: the gate
    // columns' entries, then up's, then down's, each entry (dram_bank_id, byte_offset) of the column's tile k = 0;
    // tile k is at byte_offset + k * k_stride in the same bank. byte_offset is relative to the source tensor's
    // buffer address (gate: gate_up_weight_source; up: up_weight_source when given, else gate_up_weight_source;
    // down: down_weight_source), and every read must end inside that source's allocation per bank. The op reads
    // only the sources' buffer addresses; holding them here keeps them alive.
    // up_weight_source (optional, table mode only): up's tiles in their own allocation (gpt-oss TP prefill: gate and
    // up are separate tensors). Absent: up entries are relative to gate_up_weight_source, as gate's are. Being an
    // optional tensor arg, its presence (and spec) is in the default program hash.
    std::optional<Tensor> weight_pages;
    std::optional<Tensor> gate_up_weight_source;
    std::optional<Tensor> up_weight_source;
    std::optional<Tensor> down_weight_source;
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn
