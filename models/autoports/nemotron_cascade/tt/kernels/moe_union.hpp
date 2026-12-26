// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// One router per row. Exchange disjoint dense 130-way gate vectors and
// membership bitsets. The root issues groups of eight unique expert slices.
inline void expert_exchange(uint32_t core) {
    if (core < BATCH_SIZE) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + i * 4096);
        }
        noc_async_read_barrier();
    }
    if (core < 4) {
        cb_wait_front(10, 1);
        exchange(core, get_read_ptr(10), get_write_ptr(12) + 4096 * core, 4096);
        noc_async_write_barrier();
        cb_pop_front(10, 1);
    }
    barrier(core);
    stamp(3);
    const uint32_t scratch = get_write_ptr(9);
    const uint32_t gates = get_write_ptr(17);
    if (core < BATCH_SIZE) {
        select_experts(core, get_write_ptr(12), get_write_ptr(11), scratch);
        const auto* routes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        auto* values = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + 64);
        auto* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64 + 288);
        for (uint32_t i = 0; i < 160; i++) {
            values[i] = 0;
        }
        for (uint32_t j = 0; j < 8; j++) {
            const uint32_t idx = routes[j];
            values[idx] = routes[8 + j];
            bits[idx / 32] |= 1u << (idx % 32);
        }
        exchange(core, scratch + 64, gates + 320 * core, 320);
    }
    barrier(core);
    cb_reserve_back(14, 1);
    const uint32_t schedule = get_write_ptr(14);
    if (core == 0) {
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        uint32_t count = 0;
        for (uint32_t word = 0; word < 5; word++) {
            uint32_t mask = 0;
            for (uint32_t row = 0; row < BATCH_SIZE; row++) {
                mask |= reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gates + 320 * row + 288)[word];
            }
            while (mask) {
                uint32_t bit = 31 - __builtin_clz(mask);
                out[++count] = word * 32 + bit;
                mask ^= 1u << bit;
            }
        }
        out[0] = (count + 7) / 8;
        while (count % 8) {
            out[++count] = 130;
        }
        exchange(core, scratch, schedule, 576);
    }
    barrier(core);
    stamp(4);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule);
    cb_push_back(14, 1);
    cb_reserve_back(18, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18)) = plan[0];
    cb_push_back(18, 1);
    for (uint32_t group = 0; group < plan[0]; group++) {
        cb_reserve_back(5, 120);
        if (group > 0) {
            barrier(core);
        }
        for (uint32_t col = core; col < 120; col += 100) {
            uint32_t id = plan[1 + group * 8 + col / 15];
            cb_reserve_back(13, 1);
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(13));
            for (uint32_t row = 0; row < BATCH_SIZE; row++) {
                gate[row % 16 * 16 + row / 16 * 512] =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gates + 320 * row)[id];
            }
            cb_push_back(13, 1);
            cb_wait_front(6, 1);
            exchange(core, get_read_ptr(6), get_write_ptr(5) + col * 2048, 2048);
            noc_async_write_barrier();
            cb_pop_front(6, 1);
        }
        barrier(core);
        if (core < 84) {
            cb_push_back(5, 120);
        }
    }
    stamp(5);
    if (core < 84) {
        cb_wait_front(6, 1);
    }
    stamp(6);
}
