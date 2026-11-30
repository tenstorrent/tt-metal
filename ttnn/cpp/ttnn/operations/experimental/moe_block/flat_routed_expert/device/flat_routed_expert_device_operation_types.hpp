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

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

// Each relay's words: its snake's freed word at offset 0 (x_injector_writer zeroes it every launch, the snake head
// counts the freed x slots into it - gate_up_x_forwarder), in one 16 B slot.
constexpr uint32_t kRelayWordsBytes = 16;

// The layout / program choices a caller makes for the flat routed expert: part of the plan cache key and of every
// program hash. -1: unset (the plan's own choice). The plan itself is fixed: every gate/up core reads its own weight
// blocks on NOC0 (one read in flight at 16+ local experts with whole-tile gate / up, else two; pieces of at least 6
// KB), even gate/up and down splits, x read once by one helper relay a rectangle and fed along unicast snakes; an
// expert is pinned only at 8 x the next one's rows.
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
    // Let the planner grow the gate/up cores' x ring into the arena's spare L1 (plans with row passes and whole-tile
    // gate/up only): more x can then arrive ahead of the compute. Off keeps the ring the planner first picked, leaving
    // that L1 free - the combine turns it off for its landing pool.
    bool x_ring_fill = true;
    // PRELOAD (one launch of the op fills the weight rings, a later launch on the same arena starts with them full):
    // preload_loads = n > 0: this launch finds the weights of the first min(n, ring regions) expert loads (gate/up;
    // the down rings: as many as they hold) already in the arena's rings, put there by a preload_only launch of the
    // same op, shape and routing on the same persistent arena (flat_routed_expert's `arena`), and does not read them.
    // preload_only: this launch only reads those weights into the rings (every other kernel returns at once), for
    // the first preload_loads loads. The preload is a launch of its own so that it can run while another op (the MoE
    // block's dispatch) does not use the arena; nothing here checks that the arena was left alone in between.
    uint32_t preload_loads = 0;
    bool preload_only = false;
    // PINNING (expert_schedule.hpp), applies when pin != 0: the hot expert is time-sliced between the cold experts only
    // if its sub-blocks are at least pin_min_ratio x the mean of the others'; an expert of at most pin_cold_sub_blocks
    // sub-blocks counts as cold (weight-bound: worth hiding under a hot chunk); 0: chosen per call (1 when a quarter of
    // the active experts are of one sub-block, else 2). 8 / 2 were the fixed values and stay the defaults. On one p150,
    // over 364 stage x routing cases (zipf, lognormal, dirichlet, hot-k, sparse, bimodal, uniform; GLM-5.3,
    // GLM-5.3-Flash, Kimi K3 / K2.7 stages) ratio 4 / auto cold is -1.4% on average (-3.4% on zipf, -2.7% dirichlet,
    // -2% with one hot expert), never worse than +3.2%; ratio 4 / cold 1 is -0.8% but up to +18% with one expert
    // holding half the tokens.
    uint32_t pin_min_ratio = 8;
    uint32_t pin_cold_sub_blocks = 2;
    // how many hot experts may be sliced (1 or 2): the second, if it is itself pin_min_ratio x the mean of the rest and
    // not cold, is sliced after the first one, against its share of the cold experts, in the ring region the first
    // phase's last cold load frees (no extra ring space). With pin_min_ratio 4 and pin_cold_sub_blocks 0 over 364 stage
    // x routing cases on one p150: 2 is -1.9% on average vs the default (1 hot expert: -1.3%), worst +1.3%; with two
    // hot experts holding half the tokens -5.7% (1: -1.5%).
    uint32_t pin_hot_experts = 1;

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

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
