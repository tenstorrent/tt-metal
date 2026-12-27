// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mamba_lanes.hpp"

// Keep projection, convolution and recurrent readout in FP32. A half
// face row occupies 64 bytes, aligned on every user and state slot.
inline void mamba_collect(uint32_t core, uint32_t) {
    cb_reserve_back(4, 2);
    if (core < 81) {
        cb_wait_front(8, 1);
        const uint32_t src = get_read_ptr(8);
        const uint32_t dst = get_write_ptr(4);
        auto send = [&](uint32_t worker, uint32_t col) {
#if WIDE_WINDOW & 8
            noc_async_write(src, peer_addr(worker, col), 2048);
#else
            noc_async_write(src, peer_addr(worker, col), 64 * BATCH_SIZE);
            noc_async_write(src + 1024, peer_addr(worker, col + 1024), 64 * BATCH_SIZE);
#endif
        };
        if (core < 32) {
            for (uint32_t p = core; p < ssm_workers; p += 32) {
                send(p, dst);
            }
        } else {
            send(core - 32, dst + 4096);
        }
    }
    // After this barrier all prologue operands have retired. CB2
    // aliases CB5, and CB60 aliases the FP32 norm scratch at CB21.
    barrier(core);
    cb_push_back(4, 2);
}

template <bool to_col>
inline void wide_transpose(uint32_t src, uint32_t dst) {
    const auto* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* y = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t face = 0; face < 2; ++face) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t row = face * 256 + j;
            const uint32_t col = face * 512 + 16 * j;
            if constexpr (to_col) {
                y[col] = x[row];
            } else {
                y[row] = x[col];
            }
        }
    }
}

inline void wide_pull(uint32_t peer, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_read(peer_addr(peer, src), dst, bytes);
    noc_async_read(peer_addr(peer, src + 1024), dst + 1024, bytes);
}

inline void mixer(uint32_t core) {
    const uint32_t projected = get_write_ptr(4);
    const InterleavedAddrGen<true> history = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 384};
    const InterleavedAddrGen<true> state = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 4096};
    const uint32_t meta = get_read_ptr(24);
    const auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(meta);
    if (core < 48 || core < ssm_workers) {
        cb_wait_front(24, 2);
    }
    cb_reserve_back(17, 2);
#if WIDE_WINDOW & 8
    if (core == 48) {
        cb_wait_front(16, 2);
        for (uint32_t t = 0; t < 2; ++t) {
            exchange(core, get_read_ptr(16) + t * 4096, get_write_ptr(17) + t * 4096, 1024);
        }
    }
#endif
    if (core < 48) {
#ifndef MAMBA_READER_HISTORY
        cb_reserve_back(12, 3);
#endif
        for (uint32_t j = 0; j < BATCH_SIZE; ++j) {
            const uint32_t start = meta + 128 + j * 384;
#ifndef MAMBA_READER_HISTORY
            for (uint32_t t = 0; t < 3; ++t) {
                const uint32_t dst = get_write_ptr(12) + t * 4096 + j * 64;
                noc_async_read(get_noc_addr(start + t * 128), dst, 64);
                noc_async_read(get_noc_addr(start + t * 128 + 64), dst + 1024, 64);
            }
#endif
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
                const auto dest = get_noc_addr((slots[2 * j] + 1) * 48 + core, history);
                const uint32_t now = projected + 4096 + j * 64;
                noc_async_write(start + 128, dest, 256);
                noc_async_write(now, dest + 256, 64);
                noc_async_write(now + 1024, dest + 320, 64);
            }
        }
#ifndef MAMBA_READER_HISTORY
        noc_async_read_barrier();
        cb_push_back(12, 3);
#endif
        cb_wait_front(14, 1);
    } else if (core == 48) {
        cb_wait_front(16, 2);
    }
    barrier(core);
    const uint32_t lane = core % 32;
    const uint32_t conv = get_read_ptr(14);
    const uint32_t x = core < 32 ? conv : get_write_ptr(15);
    if (core < ssm_workers) {
        if (core >= 32) {
#if WIDE_WINDOW & 8
            noc_async_read(peer_addr(lane, conv), x, 2048);
#else
            wide_pull(lane, conv, x, 64 * BATCH_SIZE);
#endif
        }
#if !(WIDE_WINDOW & 8)
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read(peer_addr(48, get_read_ptr(16) + t * 4096), get_write_ptr(17) + t * 4096, BATCH_SIZE * 64);
        }
#endif
        noc_async_read_barrier();
    }
    cb_push_back(17, 2);
    const uint32_t local = get_write_ptr(28);
    if (core < ssm_workers) {
        const auto gather = [&](uint32_t j) {
            cb_reserve_back(18, mamba_vectors);
            const uint32_t base = get_write_ptr(18);
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t idx = 32 + (t / 4) * 8 + (lane / 16) * 4 + t % 4;
                wide_pull(idx, conv + j * 64, base + (t + 2) * 4096, 64);
            }
            wide_transpose<true>(x + j * 64, base);
            wide_transpose<true>(projected + j * 64, base + 4096);
            noc_async_read_barrier();
            cb_push_back(18, mamba_vectors);
        };
        const uint32_t first = mamba_first_user(core);
#if WIDE_PIPE & 1
        gather(first);
#endif
        for (uint32_t j = first; j < BATCH_SIZE; j += ssm_slices) {
#if WIDE_PIPE & 1
            // The current state's SFPU work can begin immediately.
            // Publish the next user before waiting on this one.
            if (j + ssm_slices < BATCH_SIZE) {
                gather(j + ssm_slices);
            }
#else
            gather(j);
#endif
#ifdef MAMBA_STATE_WINDOW
            // The 24-page state buffers share storage. Each input
            // page is consumed before its corresponding write. Neither
            // processor recycles a completed page during the program.
            mamba_drain_item<false>(core, j);
#else
            cb_wait_front(11, 4);
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
                for (uint32_t t = 0; t < 4; ++t) {
                    const uint32_t page = ((slots[2 * j] + 1) * 32 + lane) * 4 + t;
                    noc_async_write_page(page, state, get_read_ptr(11) + 4096 * t);
                }
            }
#endif
            cb_wait_front(20, 1);
            wide_transpose<false>(get_read_ptr(20), local + j * 64);
            cb_pop_front(20, 1);
#if WIDE_WINDOW & 2
            // All users of a channel occupy distinct rows in CB28 of
            // its first worker. The gather barrier publishes the rows.
            if (core >= 32) {
                const uint32_t row = local + j * 64;
                noc_async_write(row, peer_addr(lane, row), 64);
                noc_async_write(row + 1024, peer_addr(lane, row + 1024), 64);
            }
#endif
#ifndef MAMBA_STATE_WINDOW
            noc_async_write_barrier();
            cb_pop_front(11, 4);
#endif
        }
    }
    cb_reserve_back(21, 32);
    barrier(core);
    if (core < 32) {
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t channel = (core / 16) * 16 + (i + core) % 16;
#if WIDE_WINDOW & 2
            noc_async_read(peer_addr(channel, local), get_write_ptr(21) + channel * 4096, 2048);
#else
            for (uint32_t j = 0; j < BATCH_SIZE; ++j) {
                wide_pull(
                    channel + 32 * (j % ssm_slices), local + j * 64, get_write_ptr(21) + channel * 4096 + j * 64, 64);
            }
#endif
        }
        noc_async_read_barrier();
    }
    cb_push_back(21, 32);
    cb_reserve_back(5, 64);
    if (core < 32) {
        cb_wait_front(27, 2);
#if WIDE_WINDOW & 4
        for (uint32_t j = 0; j < 2; ++j) {
            exchange(core, get_read_ptr(27) + 2048 * j, get_write_ptr(5) + (core + 32 * j) * 2048, 1024);
        }
#endif
    }
    barrier(core);
#if !(WIDE_WINDOW & 4)
    if (core < 84) {
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t peer = (i + core) % 32;
            for (uint32_t j = 0; j < 2; ++j) {
                const auto addr = peer_addr(peer, get_read_ptr(27) + j * 2048);
                const auto dst = get_write_ptr(5) + (peer + j * 32) * 2048;
#if WIDE_PIPE & 2
                static_assert(BATCH_SIZE == 16);
                noc_async_read(addr, dst, 1024);
#else
                noc_async_read(addr, dst, 32 * BATCH_SIZE);
                noc_async_read(addr + 512, dst + 512, 32 * BATCH_SIZE);
#endif
            }
        }
        noc_async_read_barrier();
    }
#endif
    cb_push_back(5, 64);
}

#include "wide_gather.hpp"
