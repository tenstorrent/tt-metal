// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Chunk plan shared by the reader, writer and compute kernels. Every kernel derives it from the
// same runtime lengths, so all three agree on which chunks a core attends and on the tree shape.
namespace flash_mqa_decode {

struct Lengths {
    std::uint32_t ring;
    std::uint32_t selected;
};

struct Chunk {
    // 0: kv (ring), 1: selected_kv.
    std::uint32_t segment;
    // First row of the chunk within its segment.
    std::uint32_t first_row;
    std::uint32_t valid_rows;
};

inline std::uint32_t div_up(std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; }
inline std::uint32_t min_u32(std::uint32_t a, std::uint32_t b) { return a < b ? a : b; }

inline Lengths clamp_lengths(
    std::uint32_t ring, std::uint32_t selected, std::uint32_t ring_capacity, std::uint32_t selected_capacity) {
    return {min_u32(ring, ring_capacity), min_u32(selected, selected_capacity)};
}

// kv_rows: a token's rows are its picks, whose first word (in every core's L1) counts them.
inline Lengths picked_lengths(std::uint32_t picks_addr, std::uint32_t first_word, std::uint32_t ring_capacity) {
    return clamp_lengths(reinterpret_cast<volatile std::uint32_t*>(picks_addr)[first_word], 0, ring_capacity, 0);
}

inline std::uint32_t num_chunks(const Lengths& lengths, std::uint32_t k_chunk_size) {
    return div_up(lengths.ring, k_chunk_size) + div_up(lengths.selected, k_chunk_size);
}

// Chunks are numbered ring first, then selected; S-block b attends chunks b, b + num_s_blocks, ...
inline Chunk chunk_at(std::uint32_t v, const Lengths& lengths, std::uint32_t k_chunk_size) {
    const std::uint32_t ring_chunks = div_up(lengths.ring, k_chunk_size);
    if (v < ring_chunks) {
        const std::uint32_t first_row = v * k_chunk_size;
        return {0, first_row, min_u32(k_chunk_size, lengths.ring - first_row)};
    }
    const std::uint32_t first_row = (v - ring_chunks) * k_chunk_size;
    return {1, first_row, min_u32(k_chunk_size, lengths.selected - first_row)};
}

inline std::uint32_t num_block_chunks(std::uint32_t s_block, std::uint32_t total_chunks, std::uint32_t num_s_blocks) {
    return s_block < total_chunks ? div_up(total_chunks - s_block, num_s_blocks) : 0;
}

// Binomial reduction tree over the active S-blocks [0, num_active). At step s, block b receives from
// b + 2^s when b is a multiple of 2^(s+1); otherwise b sends to b - 2^s and leaves the tree. Active
// blocks are a prefix, so a receiver's partners are always steps 0, 1, ..., num_received - 1.
inline std::uint32_t num_received(std::uint32_t s_block, std::uint32_t num_active, std::uint32_t num_steps) {
    std::uint32_t received = 0;
    for (std::uint32_t step = 0; step < num_steps; ++step) {
        const std::uint32_t span = 1u << step;
        if ((s_block & ((span << 1) - 1)) != 0) {
            break;
        }
        if (s_block + span < num_active) {
            ++received;
        }
    }
    return received;
}

// Step at which block b (> 0) sends its partial to b - 2^step.
inline std::uint32_t send_step(std::uint32_t s_block) {
    std::uint32_t step = 0;
    while (((s_block >> step) & 1u) == 0) {
        ++step;
    }
    return step;
}

// Token rows' output: [1, heads, num_tokens, vD] in (num_tokens, 32) tiles; head h's row of the [heads_per_core, 32]
// tile (its 32 B in each of the two faces) goes to row `token` of page h * vDHt + t. Tiles [t0, t1): the root's two
// data-movement RISCs take half each (the writes are issue bound).
// set_state(dst) aims the following write(src, dst's L1 address) calls at dst's core, row_bytes each.
template <
    std::uint32_t vDHt,
    std::uint32_t heads_per_core,
    std::uint32_t num_tokens,
    typename Accessor,
    typename SetState,
    typename Write>
inline void write_token_rows(
    std::uint32_t src_l1,
    const Accessor& out,
    std::uint32_t first_head,
    std::uint32_t token,
    std::uint32_t t0,
    std::uint32_t t1,
    const SetState& set_state,
    const Write& write) {
    constexpr std::uint32_t row_bytes = 16 * 2;
    constexpr std::uint32_t in_face_bytes = heads_per_core * row_bytes;
    constexpr std::uint32_t out_face_bytes = num_tokens * row_bytes;
    for (std::uint32_t t = t0; t < t1; ++t) {
        // the heads' tiles of one column usually sit at a fixed stride in one (width) shard: two lookups for all then
        const std::uint32_t page = first_head * vDHt + t;
        auto dst = out.get_noc_addr(page, token * row_bytes);
        const auto last = out.get_noc_addr(page + (heads_per_core - 1) * vDHt, token * row_bytes);
        const std::uint32_t stride =
            static_cast<std::uint32_t>(last - dst) / (heads_per_core > 1 ? heads_per_core - 1 : 1);
        const bool one_run = heads_per_core == 1 || (last >> 32 == dst >> 32 && last > dst &&
                                                     out.get_noc_addr(page + vDHt, token * row_bytes) == dst + stride);
        set_state(dst);
        std::uint32_t src = src_l1 + t * 2 * in_face_bytes;
        for (std::uint32_t h = 0; h < heads_per_core; ++h) {
            if (!one_run && h > 0) {
                dst = out.get_noc_addr(page + h * vDHt, token * row_bytes);
                set_state(dst);
            }
            write(src, static_cast<std::uint32_t>(dst));
            write(src + in_face_bytes, static_cast<std::uint32_t>(dst) + out_face_bytes);
            src += row_bytes;
            dst += one_run ? stride : 0;
        }
    }
}

}  // namespace flash_mqa_decode
