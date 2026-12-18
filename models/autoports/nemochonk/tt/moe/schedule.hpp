// SPDX-License-Identifier: Apache-2.0
#pragma once

// Alternatives are compile-time constants to avoid introducing any branches
// in the streaming loops. Use a separate counter per pair so arrivals from a
// fast producer cannot be mistaken for a delayed predecessor.
constexpr bool early_gate = NEMO_MOE_SCHEDULE & 1;
constexpr bool pairs = NEMO_MOE_SCHEDULE & 2;
constexpr bool gate_before_shared = NEMO_MOE_SCHEDULE & 4;
constexpr bool shared_on_input = NEMO_MOE_SCHEDULE & 8;
constexpr bool latent_on_input = NEMO_MOE_SCHEDULE & 16;
constexpr bool early_weights = NEMO_MOE_SCHEDULE & 32;
// Bits 6-9 select workers whose DRAM NoC is reversed, by role.
constexpr bool rotate_vc = NEMO_MOE_SCHEDULE & 1024;
constexpr bool split_decision = NEMO_MOE_SCHEDULE & 2048;
constexpr uint32_t gate_reduce = (NEMO_MOE_SCHEDULE >> 12) & 3;
static_assert(gate_reduce < 3);

// Bit 14 prioritizes the gate. Bit 15 lets it read the original
// activation on the shortcut worker. With both set split the readers.
constexpr uint32_t gate_input = (NEMO_MOE_SCHEDULE >> 14) & 3;

// Bits 16-19 specify independent single-token weight lookahead for
// W1 and W2. Bit 20 selects the wider packet on both projections.
constexpr uint32_t up_ahead = (NEMO_MOE_SCHEDULE >> 16) & 3;
constexpr uint32_t down_ahead = (NEMO_MOE_SCHEDULE >> 18) & 3;
constexpr uint32_t expert_packet = (NEMO_MOE_SCHEDULE & (1 << 20) ? 8 : 4) * 1088;

// Publish once to both RISCs (1), via a local leader per projection
// per bank (2), or one W1 leader for the entire bank (3).
constexpr uint32_t decision_tree = (NEMO_MOE_SCHEDULE >> 25) & 3;
static_assert(!decision_tree || !(early_weights || split_decision));

// Bit i of the mask starts shared projection i on every bank in
// parallel with the gate. All other readers wait for gate completion.
constexpr uint32_t eager_shared = (NEMO_MOE_SCHEDULE >> 27) & 15;
