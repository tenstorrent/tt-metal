// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace ink::attn {
constexpr uint32_t workers = 72;
constexpr uint32_t max_users = 16;
constexpr uint32_t hidden = 128;
constexpr uint32_t page_tokens = 128;
constexpr uint32_t input_cb = 19;
constexpr uint32_t result_cb = 26;

struct alignas(32) Inputs {
    float x[max_users][hidden];
    uint16_t history[max_users][3][hidden];
    uint16_t scale[4][hidden];
    float dynamic[max_users][16];
    uint32_t positions[max_users];
    uint32_t pages[max_users][16];  // aligned group of eight page IDs plus previous group
    uint32_t tau[max_users];
};
static_assert(sizeof(Inputs) <= 6 * 4096);

struct alignas(32) Output {
    uint16_t y[max_users][hidden];
    uint16_t raw[max_users][hidden];
    uint32_t positions[max_users];
    uint32_t pages[max_users];
};
static_assert(sizeof(Output) <= 5 * 2048);

inline uint32_t state_row(uint32_t page, uint32_t head, uint32_t offset) {
    return (page * 4 + head) * 3 + (offset % 128) % 3;
}
inline uint32_t kv_tile(uint32_t page, uint32_t head, uint32_t offset) {
    return (page * 4 + head) * 16 + (offset % 128 / 32) * 4;
}
inline uint32_t tile_offset(uint32_t row, uint32_t half) {
    return ((row % 32) / 16 * 2 + half) * 256 + (row % 16) * 16;
}
}  // namespace ink::attn
