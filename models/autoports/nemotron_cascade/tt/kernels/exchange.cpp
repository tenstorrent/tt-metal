// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#define PROJECTION_ONLY 1
#include "fabric.hpp"
#include "redistribute.hpp"

// One source tile from each active worker to the same grid of consumers.
// Payload values do not affect latency. Each destination has one producer.
template <uint32_t mode, bool split>
inline void send(uint32_t core, uint32_t width, uint32_t src, uint32_t dst, uint32_t bytes) {
    if constexpr (mode == 0) {
        for (uint32_t i = 0; i < width; i++) {
            auto peer = i + core;
            if (peer >= width) {
                peer -= width;
            }
            noc_async_read(peer_addr(peer, src), dst + 2048 * peer, bytes);
            if constexpr (split) {
                noc_async_read(peer_addr(peer, src + 512), dst + 2048 * peer + 512, bytes);
            }
        }
        noc_async_read_barrier();
    } else if constexpr (mode == 1) {
        for (uint32_t i = 0; i < width; i++) {
            auto peer = i + core;
            if (peer >= width) {
                peer -= width;
            }
            noc_async_write(src, peer_addr(peer, dst + 2048 * core), bytes);
            if constexpr (split) {
                noc_async_write(src + 512, peer_addr(peer, dst + 2048 * core + 512), bytes);
            }
        }
    } else {
        exchange(core, src, dst + 2048 * core, bytes);
        if constexpr (split) {
            exchange(core, src + 512, dst + 2048 * core + 512, bytes);
        }
    }
}

void kernel_main() {
    auto core = get_arg_val<uint32_t>(0);
    auto width = get_arg_val<uint32_t>(1);
    auto mode = get_arg_val<uint32_t>(2);
    auto bytes = get_arg_val<uint32_t>(3);
    auto src = get_write_ptr(0);
    auto dst = src + 2048;
    for (uint32_t n = 0; n < 20; n++) {
        barrier(core);
        if (mode == 3) {
            redistribute<true, true>(core, width, src, dst);
        } else if (mode == 4) {
            redistribute<false, true>(core, width, src, dst);
        } else if (mode == 5) {
            redistribute<true, false>(core, width, src, dst);
        } else if (mode == 6) {
            relay_tiles<false>(core, width, src, dst);
        } else if (mode == 7) {
            relay_tiles<true>(core, width, src, dst);
        } else if (mode == 8) {
            relay_tiles<false, true>(core, width, src, dst);
        } else if (core < width && bytes) {
            if (mode == 0) {
                if (bytes == 32) {
                    send<0, true>(core, width, src, dst, bytes);
                } else {
                    send<0, false>(core, width, src, dst, bytes);
                }
            } else if (mode == 1) {
                if (bytes == 32) {
                    send<1, true>(core, width, src, dst, bytes);
                } else {
                    send<1, false>(core, width, src, dst, bytes);
                }
            } else {
                if (bytes == 32) {
                    send<2, true>(core, width, src, dst, bytes);
                } else {
                    send<2, false>(core, width, src, dst, bytes);
                }
            }
        }
        barrier(core);
    }
}
