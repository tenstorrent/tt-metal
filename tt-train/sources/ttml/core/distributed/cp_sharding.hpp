// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>
#include <tt_stl/assert.hpp>
#include <vector>

namespace ttml::core::distributed {

// How the sequence is split over the CP axis. With N CP devices, Contiguous gives device d global block d of N;
// ZigZag gives it blocks d and 2N-1-d of 2N, which balances causal attention across the ring.
enum class CpSharding : uint8_t { Contiguous = 0, ZigZag = 1 };

// Global position of the token at `device_order_pos` when the sequence is laid out over the CP devices in order.
inline uint32_t cp_global_position(CpSharding sharding, uint32_t device_order_pos, uint32_t seq_len, uint32_t cp_size) {
    switch (sharding) {
        case CpSharding::Contiguous: return device_order_pos;
        case CpSharding::ZigZag: {
            const uint32_t block = seq_len / (2U * cp_size);
            const uint32_t slot = device_order_pos / block;
            const uint32_t rank = slot / 2U;
            const uint32_t global_block = (slot % 2U == 0U) ? rank : 2U * cp_size - 1U - rank;
            return global_block * block + device_order_pos % block;
        }
    }
    TT_THROW("Unknown CP sharding {}", static_cast<int>(sharding));
}

// cp_global_position is a permutation of the sequence only for lengths the sharding can split evenly.
inline void validate_cp_sequence_length(CpSharding sharding, uint32_t seq_len, uint32_t cp_size) {
    switch (sharding) {
        case CpSharding::Contiguous: return;
        case CpSharding::ZigZag:
            TT_FATAL(
                seq_len % (2U * cp_size) == 0U,
                "Zig-zag CP sharding needs sequence_length ({}) divisible by 2 * cp_size ({})",
                seq_len,
                2U * cp_size);
            return;
    }
    TT_THROW("Unknown CP sharding {}", static_cast<int>(sharding));
}

// Global position of each token in device order: x[order] lays a naturally ordered sequence out for a contiguous
// split over the CP devices.
inline std::vector<uint32_t> cp_token_order(CpSharding sharding, uint32_t seq_len, uint32_t cp_size) {
    validate_cp_sequence_length(sharding, seq_len, cp_size);
    std::vector<uint32_t> order(seq_len);
    for (uint32_t pos = 0; pos < seq_len; ++pos) {
        order[pos] = cp_global_position(sharding, pos, seq_len, cp_size);
    }
    return order;
}

inline CpSharding read_cp_sharding(std::string_view name) {
    if (name == "contiguous") {
        return CpSharding::Contiguous;
    }
    if (name == "zigzag") {
        return CpSharding::ZigZag;
    }
    TT_THROW("Unknown CP sharding '{}'. Supported: contiguous, zigzag", name);
}

}  // namespace ttml::core::distributed
