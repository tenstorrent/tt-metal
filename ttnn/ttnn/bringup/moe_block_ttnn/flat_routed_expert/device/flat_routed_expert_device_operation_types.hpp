// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::bringup::moe_block::flat_routed_expert {

// Each relay's words: the gate/up cores' freed words (4 B each), which the relays zero.
constexpr uint32_t kRelayWordsBytes = 496;

// The layout / program choices a caller makes for the flat routed expert: part of the plan cache key and of every
// program hash. -1: unset (the plan's own choice). The plan itself is fixed: every gate/up core reads its own weight
// blocks on NOC0 (two reads in flight, pieces of at least 6 KB), even gate/up and down splits, x read once by one
// helper relay a rectangle and fed along unicast snakes; an expert is pinned only at 8 x the next one's rows.
struct FlatLayoutOptions {
    // the arena's L1 budget, bytes a core (-1: the L1 bank). The plan fits it: 128-row sub-blocks with 3 down-core h
    // buffers, then 2 h buffers, then fewer sub-block rows (the MoE block: the combine's arena)
    int32_t arena_bytes = -1;
    // x's data format after the tilize (the relays' tilize / landing slots, the gate/up cores' x CB): bf16 (else
    // bfp8, the default). Doubles x's L1 a slot.
    bool x_bf16 = false;
    // h's data format after gate/up (h_local on the gate/up cores, the down cores' h CB, the h chain between them):
    // bf16 (else bfp8, the default). Doubles h's L1 a buffer.
    bool h_bf16 = false;
    // (bring-up, DeepSeek-V4.1) the weights laid out from nn.Linear's [N, K] matrices: every weight tile the transpose
    // of the x @ W tile at its place, and every weight matmul transposes its in1 tile back (SE_W_NK). A bfp tile then
    // shares its exponents along K (e2m1 x ue8m0 experts: bfp8 exact, bfp4 in the checkpoint's groups). Default off
    // (= the source's program).
    bool weights_nk = false;
    // (bring-up, DeepSeek-V4.1 P.59) the x snake's cut-through pieces: 0 = the source's choice (4 when x_bytes splits
    // into 4 16-byte-aligned pieces, else 2, else 1); > 0 = the most of 4 / 2 / 1 whose pieces hold at least this
    // many bytes (8192: Marko Staletovic's 1e2ab798da1). Same math, only the forwarding granularity changes. Default 0
    // (= the source's program).
    uint32_t x_min_piece_bytes = 0;
    // (bring-up, pone share track: P reads rel7's routed experts in place) the routed weights are rel7's moe_compute
    // ring tensors of this many ring cores (MOE_COMPUTE_RING; ttnn.experimental.prepare_w0_w1 /
    // w2_tensor_for_moe_compute
    // + get_weight_mem_configs: bfp4 [K32, N32] tiles, HEIGHT_SHARDED over the DRAM banks, shard s = ring cores
    // [s C / banks, (s + 1) C / banks)), not the plan's own bank layout. One gate/up core a ring core (its whole
    // gate / up tile pairs: 2 or 1), its weight blocks read in place (expert stride + K-block stride); C / 2 down cores
    // of two ring cores' w2 streams each, their h tiles through a per-stream K table (the ring-rotated K order). 0: off
    // (the plan's own layout, the source's program). Ring 40 at DeepSeek-V4.1-Flash dims only.
    uint32_t ring_source = 0;

    // the tile bytes of x / h in these formats
    uint32_t x_tile() const { return x_bf16 ? 2048u : 1088u; }
    uint32_t h_tile() const { return h_bf16 ? 2048u : 1088u; }

    // every field, for the plan cache key and the program hashes
    std::vector<uint32_t> key() const;
    // one line for the logs
    std::string str() const;
    bool operator==(const FlatLayoutOptions&) const = default;
};

// What the flat routed expert is built for: the device operation's attributes (every field is in the program hash).
struct FlatRoutedExpertParams {
    uint32_t hidden = 0;              // H (x / y width)
    uint32_t intermediate = 0;        // I (per device: I / TP)
    uint32_t experts_per_chip = 0;    // E
    uint32_t num_global_experts = 0;  // NG: the counts / regions rows' length
    uint32_t max_tokens = 0;          // m: tokens per expert the program is built for (dispatch capacity)
    bool weights_bf8 = false;         // weight tiles bfp8 (else bfp4)
    uint32_t activation = 0;          // expert_activation::Kind: 0 SiLU, 1 SwiGLU-OAI, 2 SiTU, 3 clamped SiLU
    uint32_t pin = 1;          // pinning: the hot expert's chunk in sub-blocks (expert_schedule.hpp; 0: no pinning)
    bool y_row_major = false;  // y as row-major bf16 [rows, H] (else bfp8 tiles); no effect on the plan
    // down projection accumulated in fp32 DEST in a full-sync DST (else bf16 DEST, whose ties-away rounding over
    // K = I inflates y by ~3-4% with bfp4 weights); no effect on the plan
    bool down_fp32 = false;
    // the expert matmuls' fidelity (MathFidelity: 0 LoFi, 2 HiFi2, 3 HiFi3, 4 HiFi4): LoFi is exact for bfp4 weights,
    // bfp8 weights need HiFi2; no effect on the plan
    uint32_t math_fidelity = 0;
    // combine overlap (flat_program.hpp): the y writers report each local expert to the combine's collector once its
    // rows have landed; the 4 report args sit at this runtime-arg index (0: off)
    uint32_t cmb_rt = 0;
    // combine overlap: the y writers' L1 hand-off args after the report args (y_row_major.hpp combine_handoff)
    bool y_l1 = false;
    FlatLayoutOptions layout;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "hidden",
        "intermediate",
        "experts_per_chip",
        "num_global_experts",
        "max_tokens",
        "weights_bf8",
        "activation",
        "pin",
        "y_row_major",
        "down_fp32",
        "math_fidelity",
        "cmb_rt",
        "y_l1",
        "layout");
    auto attribute_values() const {
        return std::make_tuple(
            hidden,
            intermediate,
            experts_per_chip,
            num_global_experts,
            max_tokens,
            weights_bf8,
            activation,
            pin,
            y_row_major,
            down_fp32,
            math_fidelity,
            cmb_rt,
            y_l1,
            layout);
    }
};

// The plan's name for the same struct (what the program is built for).
using FlatRoutedExpertConfig = FlatRoutedExpertParams;

struct FlatRoutedExpertInputs {
    Tensor x;                  // row-major bf16 dispatch buffer [rows * P, H / P], DRAM interleaved
    Tensor counts;             // [1, NG] uint32 row major, DRAM interleaved: tokens per global expert
    Tensor regions;            // [1, NG] uint32: each global expert's first row in x
    Tensor global_expert_ids;  // [E] uint32 row major, DRAM: this device's local experts' global ids
    Tensor gate_up_weights;    // per-weight-slot bank regions (the plan's layout)
    Tensor down_weights;       // per-down-core bank regions
    Tensor done_words;         // persistent L1 words on the down coordinators (zero; the op leaves them zero)
    Tensor arena;              // L1 scratch on every role core (FlatRoutedExpertPlan::arena_tiles x 32 rows a core)
    Tensor words;              // L1 words on the x relays
    Tensor output;             // y [rows, H], DRAM interleaved (only active experts' rows written)
    // indexed mode: [1, rows] uint32 row-major DRAM; flat row r reads x row token_index[r] (x = e.g. all-gathered
    // tokens instead of a dispatch buffer)
    std::optional<Tensor> token_index;
};

}  // namespace ttnn::operations::bringup::moe_block::flat_routed_expert
