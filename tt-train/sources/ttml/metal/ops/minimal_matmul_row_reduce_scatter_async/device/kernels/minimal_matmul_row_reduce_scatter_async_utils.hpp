// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace mmrs {
// Ring directions: a running sum travelling forward goes to the next device (ring index + 1), backward to the previous
// one.
inline constexpr uint32_t kForward = 0;
inline constexpr uint32_t kBackward = 1;
// Compile-time args of the data movers and of send_on_grid.cpp before their tensor accessors (and the sender's route).
inline constexpr uint32_t kDmScalarCtArgs = 31;
inline constexpr uint32_t kSendScalarCtArgs = 18;
// Devices use different Ethernet cores for the same link, so the layout is per device.
// DST tiles every compute config has (fp32 accumulation, half sync).
inline constexpr uint32_t kMinDstTiles = 4;

// The circular buffers.
inline constexpr uint32_t kIn0Cb = 0;
inline constexpr uint32_t kIn1Cb = 1;
inline constexpr uint32_t kOutCb = 2;              // finished blocks, in the output format
inline constexpr uint32_t kPartialsCb = 3;         // a block's partials, in the accumulation format
inline constexpr uint32_t kSendSlotsCb = 4;        // sender: its packet slots
inline constexpr uint32_t kIncomingCb = 5;         // the previous device's running sum for a block
inline constexpr uint32_t kReadyTableCb = 6;       // sender: one ProducerRecord per producer
inline constexpr uint32_t kIn0TransposedCb = 7;    // transpose_a, in0 injectors: the in0 block compute transposed
inline constexpr uint32_t kTransposedReadyCb = 8;  // transpose_a, in0 injectors: one token per transposed block

// A producer's entry in its sender's ready table. A producer is a matmul core that hands its running sums to the
// sender.
//   ready: blocks the producer has staged so far. The producer bumps it over the NOC.
//   out_base: where the producer's output CB starts (L1 staging). The producer writes it once.
//   taken: blocks the sender has read out of that CB (L1 staging). The sender copies it into the producer's `taken`
//          semaphore with a NOC write.
// The NOC reads and writes L1 on 16-byte boundaries (L1_ALIGNMENT), where semaphores sit, so `taken`, the source of
// that write, starts on one too. A producer keeps its block until the count arrives: a write that went wrong would
// leave it waiting for ever. A record's address is also the address of its `ready` counter.
struct ProducerRecord {
    uint32_t ready;
    uint32_t out_base;
    uint32_t reserved0[2];  // padding: `taken` starts at byte 16
    uint32_t taken;
    uint32_t reserved1[3];  // padding: a record is 32 bytes, so `taken` is aligned in every record of the table
};
static_assert(sizeof(ProducerRecord) == 32);
static_assert(offsetof(ProducerRecord, ready) == 0 && offsetof(ProducerRecord, taken) % 16 == 0);

struct Span {
    uint32_t start = 0;
    uint32_t size = 0;
};

// Part i of `total` tiles split into `parts` as evenly as possible - the first total % parts parts get one extra tile.
constexpr Span balanced_span(uint32_t i, uint32_t total, uint32_t parts) {
    const uint32_t base = total / parts;
    const uint32_t rem = total % parts;
    return {(i * base) + (i < rem ? i : rem), base + (i < rem ? 1u : 0u)};
}

// A block of the widest piece cut down to a piece that is piece_width wide. Past the piece's end it is empty.
constexpr Span clip(Span block, uint32_t piece_width) {
    if (block.start >= piece_width) {
        return {block.start, 0};
    }
    const uint32_t left = piece_width - block.start;
    return {block.start, block.size < left ? block.size : left};
}

// N block nb of a core whose n piece is `width` wide.
constexpr Span n_block(uint32_t nb, uint32_t width, uint32_t N_blocks) {
    return balanced_span(nb, width, N_blocks);
}

// The stripe a device works on in a ring step. A stripe's running sum moves one device on per step and reaches the
// stripe's owner in the last step: forward sums start on the device after the owner, backward ones on the device
// before it.
constexpr uint32_t step_stripe(uint32_t step, uint32_t ring_index, uint32_t ring_size, uint32_t dir) {
    return dir == kForward ? (ring_index + (2 * ring_size) - 1 - step) % ring_size
                           : (ring_index + 1 + step) % ring_size;
}

// With two directions the N blocks alternate: even ones travel forward, odd ones backward.
constexpr uint32_t block_direction(uint32_t nb, uint32_t num_dirs) {
    return num_dirs == 2 ? nb % 2 : kForward;
}

// How many of a core's N blocks travel in `dir` direction.
constexpr uint32_t blocks_in_direction(uint32_t N_blocks, uint32_t num_dirs, uint32_t dir) {
    if (num_dirs == 1) {
        return dir == kForward ? N_blocks : 0;
    }
    return dir == kForward ? (N_blocks + 1) / 2 : N_blocks / 2;
}

constexpr uint32_t nth_block_in_direction(uint32_t i, uint32_t num_dirs, uint32_t dir) {
    return num_dirs == 2 ? (2 * i) + dir : i;
}

// Every device keeps a part of each batch entry of the product. The kernels count the product's rows device after
// device, while in0 holds them batch entry after batch entry. Returns in0's row for the kernels' row `row`.
template <uint32_t stripe_tiles, uint32_t batch, uint32_t ring_size>
constexpr uint32_t input_row(uint32_t row) {
    constexpr uint32_t entry_stripe_tiles = stripe_tiles / batch;  // a device's rows of one entry
    const uint32_t in_stripe = row % stripe_tiles;
    return ((in_stripe / entry_stripe_tiles) * entry_stripe_tiles * ring_size) +
           ((row / stripe_tiles) * entry_stripe_tiles) + (in_stripe % entry_stripe_tiles);
}

// Page of tile (m, k) of the first operand, stored [M, K] or, with transpose_a, [K, M].
template <bool transpose_a>
inline uint32_t input_page(uint32_t m, uint32_t k, uint32_t M_tiles, uint32_t K_tiles) {
    if constexpr (transpose_a) {
        return (k * M_tiles) + m;
    } else {
        return (m * K_tiles) + k;
    }
}

// Page of tile (n, k) of the second operand, stored [K, N] or, with transpose_b, [N, K].
template <bool transpose_b>
inline uint32_t weight_page(uint32_t n, uint32_t k, uint32_t K_tiles, uint32_t N_tiles) {
    if constexpr (transpose_b) {
        return (n * K_tiles) + k;
    } else {
        return (k * N_tiles) + n;
    }
}
}  // namespace mmrs
