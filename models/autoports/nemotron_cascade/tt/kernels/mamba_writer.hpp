// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

inline void mamba_send(uint32_t core, uint32_t src, uint32_t dst) {
    // Only the first BATCH_SIZE rows carry live users.
    constexpr uint32_t size = 32 * BATCH_SIZE;
    exchange(core, src, dst, size);
    exchange(core, src + 512, dst + 512, size);
}

inline auto mamba_lanes(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr); }

inline void mamba_transpose(uint32_t src, uint32_t dst, bool row_to_col) {
    auto* s = mamba_lanes(src);
    auto* d = mamba_lanes(dst);
    for (uint32_t i = 0; i < 32; ++i) {
        uint32_t row = (i & 15) + (i / 16) * 256;
        uint32_t col = (i & 15) * 16 + (i / 16) * 512;
        d[row_to_col ? col : row] = s[row_to_col ? row : col];
    }
}

inline void mixer(uint32_t core) {
    const uint32_t projected = get_write_ptr(4);  // exactly one CB cycle was pushed
    const InterleavedAddrGen<true> history = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 192};
    const InterleavedAddrGen<true> state = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 4096};
    cb_reserve_back(17, 2);
    if (core < 48) {
        cb_wait_front(24, 2);
        const uint32_t buf = get_read_ptr(24);
        auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
        cb_reserve_back(12, 3);
        for (uint32_t j = 0; j < BATCH_SIZE; ++j) {
            const uint32_t start = buf + 128 + j * 192;
            for (uint32_t t = 0; t < 3; ++t) {
                uint32_t src = start + t * 64;
                uint32_t dst = get_write_ptr(12) + t * 2048 + j * 32;
                noc_async_read(get_noc_addr(src), dst, 32);
                noc_async_read(get_noc_addr(src + 32), dst + 512, 32);
            }
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
                auto dest = get_noc_addr((slots[2 * j] + 1) * 48 + core, history);
                const uint32_t now = projected + (32 + core) * 2048 + j * 32;
                noc_async_write(start + 64, dest, 128);
                noc_async_write(now, dest + 128, 32);
                noc_async_write(now + 512, dest + 160, 32);
            }
        }
        noc_async_read_barrier();
        cb_push_back(12, 3);
        cb_wait_front(14, 1);
        mamba_send(core, get_read_ptr(14), get_write_ptr(15) + core * 2048);
    } else if (core == 48) {
        cb_wait_front(16, 2);
        for (uint32_t t = 0; t < 2; ++t) {
            exchange(core, get_read_ptr(16) + t * 4096, get_write_ptr(17) + t * 4096, BATCH_SIZE * 64);
        }
    }
    barrier(core);
    if (core < 48) {
        cb_pop_front(14, 1);
    }
    if (core == 48) {
        cb_pop_front(16, 2);
    }
    cb_push_back(17, 2);
    // Scratch 15 is private to this writer after the all-core barrier.
    const uint32_t conv = get_write_ptr(15);
    cb_reserve_back(21, 32);
    if (core < 32) {
        const uint32_t buf = get_read_ptr(24);
        auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
        const uint32_t local = get_write_ptr(28);
        for (uint32_t j = 0; j < BATCH_SIZE; ++j) {
            cb_reserve_back(18, 10);
            const uint32_t base = get_write_ptr(18);
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t idx = 32 + (t / 4) * 8 + (core / 16) * 4 + (t % 4);
                uint32_t src = conv + idx * 2048 + j * 32;
                uint32_t dst = base + (t + 2) * 2048;
                noc_async_read(get_noc_addr(src), dst, 32);
                noc_async_read(get_noc_addr(src + 512), dst + 512, 32);
            }
            mamba_transpose(conv + core * 2048 + j * 32, base, true);
            mamba_transpose(projected + core * 2048 + j * 32, base + 2048, true);
            noc_async_read_barrier();
            cb_push_back(18, 10);
            cb_wait_front(11, 4);
            if (slots[2 * j] >= 0 && slots[2 * j + 1] >= 0) {
                for (uint32_t t = 0; t < 4; ++t) {
                    noc_async_write_page(((slots[2 * j] + 1) * 32 + core) * 4 + t, state, get_read_ptr(11) + 4096 * t);
                }
            }
            cb_wait_front(20, 1);
            mamba_transpose(get_read_ptr(20), local + j * 32, false);
            cb_pop_front(20, 1);
            noc_async_write_barrier();
            cb_pop_front(11, 4);
        }
        mamba_send(core, local, get_write_ptr(21) + core * 2048);
    }
    if (core < 48) {
        cb_pop_front(24, 2);
    }
    barrier(core);
    cb_push_back(21, 32);
    cb_reserve_back(5, 32);
    if (core < 32) {
        cb_wait_front(27, 1);
        mamba_send(core, get_read_ptr(27), get_write_ptr(5) + core * 2048);
    }
    barrier(core);
    if (core < 32) {
        cb_pop_front(27, 1);
    }
    if (core == 0) {
        const InterleavedAddrGen<true> dump = {.bank_base_address = get_arg_val<uint32_t>(20), .page_size = 2048};
        const InterleavedAddrGen<true> dt = {.bank_base_address = get_arg_val<uint32_t>(21), .page_size = 4096};
        for (uint32_t i = 0; i < 81; ++i) {
            noc_async_write_page(i, dump, projected + i * 2048);
            if (i < 48) {
                noc_async_write_page(81 + i, dump, conv + i * 2048);
            }
            if (i < 32) {
                noc_async_write_page(129 + i, dump, get_write_ptr(21) + i * 2048);
                noc_async_write_page(161 + i, dump, get_write_ptr(5) + i * 2048);
            }
        }
        noc_async_write_page(0, dt, get_write_ptr(17));
        noc_async_write_page(1, dt, get_write_ptr(17) + 4096);
        noc_async_write_barrier();
    }
    cb_push_back(5, 32);
}
