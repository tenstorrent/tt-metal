// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"

// The output owner reads the down matrix in panels, one per source rank
// and group. Keep K in checkpoint order so accumulation is unchanged.
namespace moe_head_owner {
// The owner schedule releases two equal prefixes before the tail.
constexpr uint32_t logits_prefix_parts(bool owner_down) { return owner_down ? 2 : 1; }

constexpr uint32_t ranks = 4, banks = 8, columns = 11, rows = 10;
constexpr uint32_t output_tiles = 56, input_tiles = 48, k_step = 8;
constexpr uint32_t groups = input_tiles / k_step, visits = groups * ranks;
constexpr uint32_t stripe_rows = 2, stripes = k_step / stripe_rows;
constexpr uint32_t weight_pages_per_bank = visits * output_tiles * k_step / banks;
constexpr uint32_t max_width = (output_tiles + columns - 1) / columns, slot_tiles = k_step * max_width, slots = 4;
constexpr uint32_t first_column(uint32_t x) {
    return (output_tiles / columns) * x + (x < output_tiles % columns ? x : output_tiles % columns);
}
constexpr uint32_t width(uint32_t x) { return first_column(x + 1) - first_column(x); }
// Begin with the local contribution. Interleave the remaining three ranks
// by group to consume each incoming activation before reusing its slot.
constexpr uint32_t group(uint32_t visit) { return visit < groups ? visit : (visit - groups) / (ranks - 1); }
constexpr uint32_t source(uint32_t rank, uint32_t visit) {
    constexpr uint32_t order[] = {1, 3, 2};
    return visit < groups ? rank : rank ^ order[(visit - groups) % (ranks - 1)];
}
constexpr uint32_t bank(uint32_t x, uint32_t visit, uint32_t stripe) { return (x + stripes * visit + stripe) % banks; }
constexpr uint32_t page(uint32_t x, uint32_t visit) {
    return (visit / (banks / stripes) * output_tiles + first_column(x)) * stripe_rows;
}
constexpr uint32_t tile_rows = 2, lanes = rows / 2, group_tiles = k_step * tile_rows;
constexpr uint32_t pair_bytes = tile_rows * moe_block_tiles::kBf16TileBytes, group_bytes = k_step * pair_bytes;
constexpr uint32_t output_batch = 4;  // FP32 DEST tiles per final add
constexpr uint32_t group_ready = 4, pass_ready = group_ready;
constexpr uint32_t credit = group_ready + groups, ready = credit + 1, sem_end = ready + 1;
constexpr const char* cb_base = "owner_cb_base";
enum Buffer : uint32_t { Weights, Scratch, Held, Packed, Relay, Output };
constexpr const char* enabled = "output_owner_down";
constexpr const char* separate = "separate_down_weights";
constexpr const char* local_delta = "owner_hidden_before_latent";
constexpr const char* remote_delta = "owner_arrival_before_latent";

// Interleave the last two shards so the first half of H is available
// while the second half of the final gate/up matmul is still running.
struct Visit {
    uint32_t shard, begin, end;
};
constexpr Visit gate_visit(uint32_t i, uint32_t passes, bool interleave) {
    if (!interleave || i < 2) {
        return {i, 0, passes};
    }
    return {2 + i % 2, i < 4 ? 0u : passes / 2, i < 4 ? passes / 2 : passes};
}

// Four columns produce five pairs, the other seven start on pass two
// and produce four. Enumerate their results in pass-major order.
constexpr uint32_t narrow = input_tiles / columns, wide = narrow + 1;
constexpr uint32_t wide_columns = input_tiles % columns, wide_tiles = wide * wide_columns;
constexpr uint32_t first_pass(uint32_t x) { return x < wide_columns ? 0 : groups - narrow; }
constexpr uint32_t producer(uint32_t index) {
    return index < wide_tiles ? index / wide : wide_columns + (index - wide_tiles) / narrow;
}
constexpr uint32_t local_index(uint32_t index) {
    return index < wide_tiles ? index % wide : (index - wide_tiles) % narrow;
}
constexpr bool produces(uint32_t x, uint32_t pass) {
    const uint32_t count = x < wide_columns ? wide : narrow;
    return pass >= first_pass(x) && pass < first_pass(x) + count;
}
// The busier port carries three latent transfers per column. Resume at the
// measured overlap point for each port, before the final latent transfer.
constexpr uint32_t resume_hidden(uint32_t transfers) { return transfers == 3 * columns ? 18 : 9; }

struct PairOrder {
    uint32_t by_k[input_tiles]{}, by_column[input_tiles]{}, producers[groups]{};
    constexpr PairOrder() {
        uint32_t k = 0;
        for (uint32_t pass = 0; pass < groups; ++pass) {
            for (uint32_t i = 0; i < input_tiles; ++i) {
                if (first_pass(producer(i)) + local_index(i) == pass) {
                    ++producers[pass];
                    by_k[k] = i;
                    by_column[i] = k++;
                }
            }
        }
    }
};
constexpr PairOrder pairs{};
static_assert(
    [] {
        for (uint32_t k = 0; k < input_tiles; ++k) {
            if (pairs.by_column[pairs.by_k[k]] != k) {
                return false;
            }
        }
        return true;
    }(),
    "Each gate/up pair must be consumed in its original down K position");
constexpr uint32_t receiver(uint32_t src, uint32_t g) { return 2 * src + g % 2; }

// Each TP rank owns five tile rows. Each source contributes two full
// core rows and half of a third. Reflect within a half and/or exchange
// halves so every core prepares two tiles, including the two centers.
// Each permutation is its own inverse for the receiver's lookup.
constexpr uint32_t prep_row(uint32_t row, uint32_t slot) {
    const uint32_t half = row / lanes;
    const uint32_t lane = row % lanes;
    return (slot == 0 ? half : 1 - half) * lanes + (slot == 1 ? lane : lanes - 1 - lane);
}
static_assert(rows == 2 * lanes && ranks == 4);
static_assert(
    [] {
        constexpr uint32_t rows_per_rank = rows * tile_rows / ranks;
        for (uint32_t row = 0; row < rows; ++row) {
            uint32_t work[ranks] = {};
            for (uint32_t slot = 0; slot < ranks; ++slot) {
                const uint32_t sender = slot == ranks - 1 ? row : prep_row(row, slot);
                if (slot != ranks - 1 && prep_row(sender, slot) != row) {
                    return false;
                }
                for (uint32_t i = 0; i < tile_rows; ++i) {
                    ++work[(sender * tile_rows + i) / rows_per_rank];
                }
            }
            for (auto count : work) {
                if (count != tile_rows) {
                    return false;
                }
            }
        }
        return true;
    }(),
    "Latent prep must be reversible and balanced on every rank");
constexpr uint32_t slot(uint32_t g) { return group_bytes * (g / 2); }
static_assert(first_column(columns) == output_tiles && banks == 2 * stripes);
}  // namespace moe_head_owner
