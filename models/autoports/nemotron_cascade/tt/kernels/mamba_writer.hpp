// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mamba_lanes.hpp"

template <bool contiguous = false>
inline void mamba_pull(uint32_t peer, uint32_t src, uint32_t dst) {
    if constexpr (contiguous && BATCH_SIZE == 1) {
        // The two live 32-byte faces are 512 bytes apart. Only the
        // first row is consumed. Trade extra payload for one issue.
        noc_async_read_one_packet(peer_addr(peer, src), dst, 544);
    } else if constexpr (BATCH_SIZE == 16) {
        noc_async_read(peer_addr(peer, src), dst, 1024);
    } else {
        constexpr uint32_t size = 32 * BATCH_SIZE;
#if MAMBA_PROBE & 2048
        noc_async_read_one_packet_set_state(peer_addr(peer, src), size);
        noc_async_read_one_packet_with_state(src, dst);
        noc_async_read_one_packet_with_state(src + 512, dst + 512);
#elif MAMBA_PROBE & 1024
        const uint64_t addr = peer_addr(peer, src);
        noc_async_read_one_packet(addr, dst, size);
        noc_async_read_one_packet(addr + 512, dst + 512, size);
#else
        noc_async_read(peer_addr(peer, src), dst, size);
        noc_async_read(peer_addr(peer, src + 512), dst + 512, size);
#endif
    }
}

// The mixer consumes one XBC tile per convolution worker, one gate
// tile per recurrent worker, and the final dt tile on worker 48.
inline void mamba_collect(uint32_t core, uint32_t base) {
    cb_reserve_back(4, 2);
    if (core < 81) {
        cb_wait_front(6, 1);
    }
    // CB4 has not been touched in this program. Its first two
    // destinations are distinct, so a producer may publish immediately.
    const uint32_t dst = get_write_ptr(4);
    auto send = [&](uint32_t peer, uint32_t target) {
        if constexpr (BATCH_SIZE == 16) {
            noc_async_write(base, peer_addr(peer, target), 1024);
        } else {
            noc_async_write(base, peer_addr(peer, target), BATCH_SIZE * 32);
            noc_async_write(base + 512, peer_addr(peer, target + 512), BATCH_SIZE * 32);
        }
    };
    if (core < 32) {
        for (uint32_t peer = core; peer < ssm_workers; peer += 32) {
            send(peer, dst);
        }
    } else if (core < 81) {
        send(core - 32, dst + 2048);
    }
    barrier(core);
    if (core < 81) {
        cb_pop_front(6, 1);
    }
    cb_push_back(4, 2);
}

template <bool row_to_col>
inline void mamba_transpose(uint32_t src, uint32_t dst) {
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    // Pack/unpack two BF16 lanes per access. A column value occupies
    // the low half-word, and neither consumer reads the other columns.
    for (uint32_t face = 0; face < 2; ++face) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t row = face * 128 + i;
            const uint32_t col = face * 256 + i * 16;
            if constexpr (row_to_col) {
                const uint32_t v = s[row];
                d[col] = v;
                d[col + 8] = v >> 16;
            } else {
                d[row] = (s[col] & 0xffffu) | (s[col + 8] << 16);
            }
        }
    }
}

// Compare one multicast per face with staggered point-to-point fanout.
template <uint32_t receivers>
inline void mamba_send_row(uint32_t core, uint32_t src, uint32_t dst) {
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 2)
    exchange(core, src, dst, 32);
    exchange(core, src + 512, dst + 512, 32);
#else
    for (uint32_t i = 0; i < receivers; ++i) {
        const uint32_t peer = (receivers == 16 ? (core & 16) : 0) + (core + i) % receivers;
        noc_async_write(src, peer_addr(peer, dst), 32);
        noc_async_write(src + 512, peer_addr(peer, dst + 512), 32);
    }
#endif
}
inline void mixer(uint32_t core) {
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 6) && BATCH_SIZE == 1
    constexpr bool publish = true;
#else
    constexpr bool publish = false;
#endif
#ifdef MAMBA_PROBE
    constexpr bool wide_group = (MAMBA_PROBE & (1 << 18)) != 0;
    constexpr bool wide_down = (MAMBA_PROBE & (1 << 19)) != 0;
#else
    constexpr bool wide_group = false, wide_down = false;
#endif
    const uint32_t projected = get_write_ptr(4);  // exactly one CB cycle was pushed
    const InterleavedAddrGen<true> history = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 192};
    const InterleavedAddrGen<true> state = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 4096};
    cb_reserve_back(17, 2);
    if (core < 48) {
        cb_wait_front(24, 2);
        const uint32_t buf = get_read_ptr(24);
        auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
#ifndef MAMBA_READER_HISTORY
        cb_reserve_back(12, 3);
#endif
        for (uint32_t j = 0; j < BATCH_SIZE; ++j) {
            const uint32_t start = buf + 128 + j * 192;
#ifndef MAMBA_READER_HISTORY
            for (uint32_t t = 0; t < 3; ++t) {
                uint32_t src = start + t * 64;
                uint32_t dst = get_write_ptr(12) + t * 2048 + j * 32;
                noc_async_read(get_noc_addr(src), dst, 32);
                noc_async_read(get_noc_addr(src + 32), dst + 512, 32);
            }
#endif
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
                auto dest = get_noc_addr((slots[2 * j] + 1) * 48 + core, history);
                const uint32_t now = projected + 2048 + j * 32;
                noc_async_write(start + 64, dest, 128);
                noc_async_write(now, dest + 128, 32);
                noc_async_write(now + 512, dest + 160, 32);
            }
        }
#ifndef MAMBA_READER_HISTORY
        noc_async_read_barrier();
        cb_push_back(12, 3);
#endif
        cb_wait_front(14, 1);
    } else if (core == 48) {
        cb_wait_front(16, 2);
#ifdef MAMBA_DT_BROADCAST
        // Only the first 16 columns contain dt/decay. One full face
        // supplies a 16-row batch, and CB17 has a single generation.
        for (uint32_t t = 0; t < 2; ++t) {
            exchange(core, get_read_ptr(16) + t * 4096, get_write_ptr(17) + t * 4096, BATCH_SIZE * 64);
        }
#endif
    }
    // The workers publish single-use CBs, all occupying exactly one cycle.
    // A consumer fetches only its B/C rows, with no all-to-all multicast.
    stamp(15);
    barrier(core);
    stamp(10);
    const uint32_t lane = core % 32;
    const uint32_t x = core < 32 ? get_read_ptr(14) : get_write_ptr(15);
    if (core < ssm_workers) {
        if (core >= 32) {
            mamba_pull(lane, get_read_ptr(14), x);
            if (core >= 48) {
                cb_wait_front(24, 2);
            }
        }
#ifndef MAMBA_DT_BROADCAST
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read(peer_addr(48, get_read_ptr(16) + t * 4096), get_write_ptr(17) + t * 4096, BATCH_SIZE * 64);
        }
#endif
        noc_async_read_barrier();
    }
    cb_push_back(17, 2);
    const uint32_t conv = get_read_ptr(14);
#ifdef MAMBA_DEFER_STATE
    uint32_t save = 0;
#endif
    cb_reserve_back(21, 32);
    if (core < ssm_workers) {
#ifndef MAMBA_READER_DRAIN
        const uint32_t buf = get_read_ptr(24);
        auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
#endif
        const uint32_t local = get_write_ptr(28);
        auto gather_vectors = [&](uint32_t j) {
            cb_reserve_back(18, 10);
            const uint32_t base = get_write_ptr(18);
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t idx = 32 + (t / 4) * 8 + (lane / 16) * 4 + (t % 4);
                uint32_t src = conv + j * 32;
                uint32_t dst = base + (t + 2) * 2048;
#if BATCH_SIZE == 1 && (MAMBA_PROBE & (3 << 16))
                mamba_pull<((MAMBA_PROBE >> 16) & 2) != 0>(idx, src, dst);
#else
                noc_async_read(peer_addr(idx, src), dst, 32);
                noc_async_read(peer_addr(idx, src + 512), dst + 512, 32);
#endif
            }
            mamba_transpose<true>(x + j * 32, base);
            mamba_transpose<true>(projected + j * 32, base + 2048);
            noc_async_read_barrier();
            cb_push_back(18, 10);
            if (j == mamba_first_user(core)) {
                stamp(11);
            }
        };
        gather_vectors(mamba_first_user(core));
        for (uint32_t j = mamba_first_user(core); j < BATCH_SIZE; j += ssm_slices) {
            if (j + ssm_slices < BATCH_SIZE) {
                gather_vectors(j + ssm_slices);
            }
#ifndef MAMBA_READER_DRAIN
#if (MAMBA_PROBE & 8192) && BATCH_SIZE == 16
            // Keep the previous four-page write in flight while the
            // compute engine fills the second half of CB11. Never
            // release a page until every DRAM write using it is done.
            if (j >= ssm_slices) {
                cb_wait_front(11, 8);
                noc_async_write_barrier();
                cb_pop_front(11, 4);
            }
#endif
            cb_wait_front(11, 4);
            if (j == mamba_first_user(core)) {
                stamp(12);
            }
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
#ifdef MAMBA_DEFER_STATE
                save = slots[2 * j] + 1;
#else
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t t = mamba_bank_order(core, k, true);
                    noc_async_write_page(((slots[2 * j] + 1) * 32 + lane) * 4 + t, state, get_read_ptr(11) + 4096 * t);
                }
#endif
            }
#endif
#ifdef MAMBA_STATE_WINDOW
            mamba_drain_item<false>(core, j);
#endif
            cb_wait_front(20, 1);
#ifdef MAMBA_READER_DRAIN
            if (j == mamba_first_user(core)) {
                stamp(12);
            }
#endif
#if BATCH_SIZE == 16
            stamp(20 + j / ssm_slices);
#endif
            mamba_transpose<false>(get_read_ptr(20), local + j * 32);
            cb_pop_front(20, 1);
            if constexpr (publish) {
                mamba_send_row<16>(core, local, get_write_ptr(21) + core * 2048);
            }
            // Assemble strided user rows into the primary worker's tile.
            if (core >= 32) {
                const uint32_t y = local + j * 32;
                noc_async_write(y, peer_addr(lane, y), 32);
                noc_async_write(y + 512, peer_addr(lane, y + 512), 32);
            }
#if !defined(MAMBA_DEFER_STATE) && !defined(MAMBA_READER_DRAIN)
#if (MAMBA_PROBE & 8192) && BATCH_SIZE == 16
            if (j + ssm_slices >= BATCH_SIZE)
#endif
            {
                noc_async_write_barrier();
                cb_pop_front(11, 4);
            }
#endif
        }
    }
#ifndef MAMBA_READER_DRAIN
    if (core < 48 || core < ssm_workers) {
        cb_pop_front(24, 2);
    }
#endif
    if (core < 48) {
        cb_pop_front(14, 1);
    } else if (core == 48) {
        cb_pop_front(16, 2);
    }
    stamp(16);
    barrier(core);
    stamp(17);
#ifdef MAMBA_DEFER_STATE
    // Only one B1 carry per worker. Hold the source through the next
    // grid barrier, letting its DRAM write run alongside the activation
    // reads and grouped RMS. Slot zero remains reserved and immutable.
    if (save) {
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_write_page((save * 32 + lane) * 4 + t, state, get_read_ptr(11) + 4096 * t);
        }
    }
#endif
    if (!publish && core < 32) {
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t i = (core & 16) + ((core + k) & 15);
            mamba_pull<wide_group>(i, get_write_ptr(28), get_write_ptr(21) + i * 2048);
        }
        noc_async_read_barrier();
    }
    cb_push_back(21, 32);
    stamp(13);
    cb_reserve_back(5, 32);
    if (core < 32) {
        cb_wait_front(27, 1);
        stamp(14);
        if constexpr (publish) {
            mamba_send_row<84>(core, get_read_ptr(27), get_write_ptr(5) + core * 2048);
        }
    }
#ifdef MAMBA_OUTPUT_RELAY
    // Each producer owns one stable 16-row payload. Start the column
    // scatter immediately. The relay barrier protects source lifetime.
    stamp(18);
    relay_tiles<false, true, 1024>(core, 32, get_read_ptr(27), get_write_ptr(5));
#else
    barrier(core);
    stamp(18);
    if (!publish && core < 84) {
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t i = (core + k) & 31;
            mamba_pull<wide_down>(i, get_read_ptr(27), get_write_ptr(5) + i * 2048);
        }
        noc_async_read_barrier();
    }
#endif
    if (core < 32) {
#ifdef MAMBA_DEFER_STATE
        cb_pop_front(11, 4);
#endif
        cb_pop_front(27, 1);
    }
    cb_push_back(5, 32);
}
