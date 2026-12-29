// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace kda_relay::config {

inline constexpr uint32_t cb_e = 0;
inline constexpr uint32_t cb_b = 1;
inline constexpr uint32_t cb_ein = 2;
inline constexpr uint32_t cb_eout = 3;
inline constexpr uint32_t cb_chron = 4;
inline constexpr uint32_t cb_stage = 5;
// cb_ein's landing slot again, which compute unpacks straight to DST to add the entry state exactly.
inline constexpr uint32_t cb_ein_exact = 6;
// One BF16 identity tile: compute adds B as I @ B in the matmul, exactly (B in srcA, 1.0 in srcB).
inline constexpr uint32_t cb_identity = 7;
// The final carry, on the relay cores: the final transition's FP32 E and B, the relayed final states (the landing
// buffer's final slots) in their matmul and exact views, and the reader's flags for compute.
inline constexpr uint32_t cb_fe = 8;
inline constexpr uint32_t cb_fb = 9;
inline constexpr uint32_t cb_p = 10;
inline constexpr uint32_t cb_p_exact = 11;
inline constexpr uint32_t cb_ctl = 12;
// The entry correction, on every correction core of a head: the seeds its chunks start from (the entry state, and P for
// a separated tail), the chunk terms F(0) and F(I), their differences and the chunk outputs.
inline constexpr uint32_t cb_seed = 13;
inline constexpr uint32_t cb_tail = 14;
inline constexpr uint32_t cb_terms = 15;
inline constexpr uint32_t cb_diff = 16;
inline constexpr uint32_t cb_out = 17;
// The gated output norm, on every core of a head: the squares of a chunk row, the mean's scaler, 1 / rms, the gate
// rows, the weight and its rows broadcast down a tile, and the normalized rows the writer writes.
inline constexpr uint32_t cb_square = 18;
inline constexpr uint32_t cb_scaler = 19;
inline constexpr uint32_t cb_inv_rms = 20;
inline constexpr uint32_t cb_gate = 21;
inline constexpr uint32_t cb_weight = 22;
inline constexpr uint32_t cb_weight_rows = 23;
inline constexpr uint32_t cb_norm = 24;
inline constexpr uint32_t cb_gate_factor = 25;
// The output gate's operands, a K block each of x and of W, on the cores that form it.
inline constexpr uint32_t cb_gin0 = 26;
inline constexpr uint32_t cb_gin1 = 27;
// Each receiver's count of the K block slots it has taken, on its leader (gate_matmul_dataflow.hpp): x's words, then
// W's.
inline constexpr uint32_t cb_progress = 28;
inline constexpr uint32_t gate_progress_words = 32;
// On the relay cores, ids 0, 1, ...: per head slot, the senders' releases of the head.
inline constexpr uint32_t first_ack_semaphore_id = 0;
// On the sender cores, ids 0, 1, ...: per head the sender serves, the head's finished columns.
inline constexpr uint32_t first_notify_semaphore_id = 0;
// On the correction cores: the seeds the head's relay core has written there, then the output gate's x and W blocks
// their leaders have sent there (gate_matmul_dataflow.hpp).
inline constexpr uint32_t landed_semaphore_id = 0;
inline constexpr uint32_t x_valid_semaphore_id = 1;
inline constexpr uint32_t w_valid_semaphore_id = 2;

}  // namespace kda_relay::config
