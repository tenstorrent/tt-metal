// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_prompt_plan.hpp"

namespace prompt_moe {
// A wave has up to six gate vectors. Only rows with nonzero gates enter
// a down product. Cover each active span in a face with one pair of
// writes, and use an entire tile for dense destinations.
inline void send_part(uint32_t core, uint32_t src, uint32_t dest, uint32_t first, uint32_t peers, Halves values) {
    uint32_t start[2], bytes[2];
    for (uint32_t face = 0; face < 2; face++) {
        uint32_t lo = 16, hi = 0;
        for (uint32_t r = 0; r < 16; r++) {
            if (values[face * 16 + r]) {
                lo = lo > r ? r : lo;
                hi = r + 1;
            }
        }
        start[face] = face * 1024 + 32 * lo;
        bytes[face] = hi > lo ? (hi - lo) * 32 : 0;
    }
    uint32_t peer = core % peers;
    const auto target = dest + core * 2048;
    const bool dense = bytes[0] + bytes[1] >= 768;
    for (uint32_t i = 0; i < peers; i++) {
        const uint64_t address = peer_addr(first + peer, target);
        if (dense) {
            noc_async_write(src, address, 2048);
        } else {
            for (uint32_t f = 0; f < 2; f++) {
                if (bytes[f]) {
                    const auto pos = start[f];
                    noc_async_write(src + pos, address + pos, bytes[f]);
                    noc_async_write(src + pos + 512, address + pos + 512, bytes[f]);
                }
            }
        }
        if (++peer == peers) {
            peer = 0;
        }
    }
}
inline void send_input(uint32_t core, Words wave) {
    auto count = wave[0];
    for (uint32_t j = 0; j < count; j++) {
        const auto slice = (core + j) % count;
        auto gates = reinterpret_cast<Halves>(wave + 40) + slice * 32;
        send_part(core, get_write_ptr(22), get_write_ptr(2), slice * 15, 15, gates);
    }
}
inline void send_activation(uint32_t core, Words wave) {
    auto gates = reinterpret_cast<Halves>(wave + 40) + (core / 15) * 32;
    send_part(core, get_read_ptr(21), get_write_ptr(5), 0, 84, gates);
}
}  // namespace prompt_moe
