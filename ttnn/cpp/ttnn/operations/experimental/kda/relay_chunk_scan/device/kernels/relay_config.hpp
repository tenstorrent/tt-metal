// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace kda_relay::config {

inline constexpr uint32_t senders_per_link = 2;  // successor and predecessor
// Heads one sender serves: each needs its own count semaphore on the sender core, and the fabric connection takes
// two more of the core's 16 (tt::tt_metal::NUM_SEMAPHORES, which no public header exposes).
inline constexpr uint32_t relay_chunk_scan_sender_semaphores = 16;
inline constexpr uint32_t relay_chunk_scan_connection_semaphores = 2;
inline constexpr uint32_t relay_chunk_scan_max_heads_per_link =
    relay_chunk_scan_sender_semaphores - relay_chunk_scan_connection_semaphores;
// The fabric connections a sender may open (the fewest RoutingPlaneConnectionManager::MaxConnections allows).
inline constexpr uint32_t relay_chunk_scan_max_connections = 4;

// Runtime records consist of whole words, shared by the legacy program descriptor and the dataflow kernels.
template <typename Record>
inline constexpr uint32_t words = sizeof(Record) / sizeof(uint32_t);

struct NocXY {
    uint16_t x;
    uint16_t y;
};
static_assert(sizeof(NocXY) == sizeof(uint32_t));

// A sender's runtime arguments are the header, its heads, the unicast routes and then the fabric connections.
struct SenderArgs {
    uint32_t mesh;
    uint32_t chip;
    uint32_t arrival_semaphore;
    uint32_t final_semaphore;
    uint32_t sp_rank;
    uint32_t successor_hops;
    uint32_t num_heads;
    uint32_t direction;
    uint32_t carry_range;
    uint32_t connections;
    uint32_t routes;
};
struct SenderHead {
    NocXY relay;
    uint32_t slot;
    uint32_t index;
    uint32_t carry_mask;
};
struct Route {
    uint32_t step;  // (destination rank - source rank) modulo the SP size
    uint32_t connection;
    uint32_t chip;
    uint32_t mesh;
    uint32_t hops;
};

// A relay's reader and writer take the same count and head order. Each reader index is followed
// by the NoC coordinates of that head's correction cores. Each writer record names its senders.
struct HeadList {
    uint32_t count;
};
template <uint32_t Cores>
struct ReaderHead {
    uint32_t index;
    NocXY correction[Cores];
};
struct WriterHead {
    uint32_t index;
    uint32_t notify;
    NocXY senders[senders_per_link];
    uint32_t carry_mask;
};

// Each gate operand's sharing groups are encoded as a header followed by multicast rectangles.
struct GateGroup {
    NocXY leader;
    uint32_t receivers;
    uint32_t rectangles;
};
struct GateRectangle {
    NocXY low;
    NocXY high;
    uint32_t cores;

    uint32_t width() const { return high.x - low.x + 1; }
    uint32_t nodes() const { return width() * (high.y - low.y + 1); }
    bool contains(NocXY p) const { return p.x >= low.x && p.x <= high.x && p.y >= low.y && p.y <= high.y; }
    uint32_t index(NocXY p) const { return (p.y - low.y) * width() + p.x - low.x; }
};

// Reader-to-compute messages in cb_ctl.
struct RelayControl {
    enum Word : uint32_t { holder, split, heads };
};
struct CorrectionControl {
    enum Word : uint32_t { chunks, group_chunks };
};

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
