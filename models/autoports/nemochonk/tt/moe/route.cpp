// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#ifdef NEMO_B1_SCALE
#include "../kernels/b1_scale.hpp"
#endif
#include "timeline.hpp"
#include "schedule.hpp"

void notify(uint32_t worker, uint32_t sem) {
    uint32_t xy = get_arg_val<uint32_t>(8 + worker);
    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), 1);
}

#include "topk.hpp"
void kernel_main() {
    Timeline<28, 8> tape;
    tape.mark(0);
    const uint32_t bx = get_arg_val<uint32_t>(0);
    const uint32_t by = get_arg_val<uint32_t>(1);
#ifndef NEMO_PRIOR_INPUT
    auto addr = [&](uint32_t arg) { return get_noc_addr(bx, by, get_arg_val<uint32_t>(arg)); };
    constexpr auto gargs = TensorAccessorArgs<0>();
    constexpr auto bargs = TensorAccessorArgs<gargs.next_compile_time_args_offset()>();
    const auto gamma = TensorAccessor(gargs, get_arg_val<uint32_t>(6), 6144);
    const auto bias = TensorAccessor(bargs, get_arg_val<uint32_t>(7), 2048);
    cb_reserve_back(3, 9);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    cb_reserve_back(14, 3);
    noc_async_read(addr(2), get_write_ptr(3), 9 * get_tile_size(3));
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto buffer = get_write_ptr(14);
    noc_async_read(bias.get_noc_addr(0), buffer, 2048);
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
#ifdef NEMO_B1_SCALE
    fill_b1_scale(scaler);
#else
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
#endif
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9);
    cb_push_back(5, 3);
#ifdef NEMO_GATE_FRACTION
    constexpr uint32_t cols = 9;
#elif defined(NEMO_GATE_CORRECTION)
    constexpr uint32_t cols = 6;
#else
    constexpr uint32_t cols = 3;
#endif
    cb_wait_front(10, cols);
    tape.mark(1);
    const uint32_t local = get_read_ptr(10);
    noc_async_write(local, addr(3), cols * 2048);
    constexpr uint32_t direct = gate_input == 2 ? 16 : gate_input == 3 ? 8 : 0;
    // The initial semaphore is zero. A direct reader gets the CB
    // address as the value of its sole notification. Keep the buffer
    // live until every reader has returned its gate result.
    for (uint32_t i = 0; i < direct; ++i) {
        const auto xy = get_arg_val<uint32_t>(8 + 24 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), local);
    }
    noc_async_write_barrier();
    if constexpr (!direct) {
        cb_pop_front(10, cols);
    }
    if constexpr (gate_input) {
        for (uint32_t i = direct; i < 16; ++i) {
            notify(24 + i, 1);
        }
    }
    for (uint32_t i = 0; i < (gate_input ? 24 : 40); ++i) {
        notify(i, 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), early_gate ? 16 : 40);
    if constexpr (direct) {
        cb_pop_front(10, cols);
    }
    tape.mark(2);
    noc_async_read(addr(gate_reduce ? 80 : 4), buffer + 2048, 2048);
    noc_async_read_barrier();
    // Expert IDs and mixture weights occupy different cache lines. Let
    // the weight RISCs proceed using only the first line as soon as known.
    select_experts<gate_reduce>(buffer, [&]() {
        if constexpr (split_decision) {
            asm volatile("fence" ::: "memory");
            noc_async_write(buffer + 4096, addr(5), 64);
            noc_async_write_barrier();
            tape.mark(11);
            for (uint32_t i = 0; i < 72; ++i) {
                if (i < 24 || i >= 40) {
                    notify(i, 3);
                }
            }
            noc_async_atomic_barrier();
        }
    });
    tape.mark(3);
    constexpr uint32_t sent = split_decision ? 64 : 0;
    noc_async_write(buffer + 4096 + sent, addr(5) + sent, 128 - sent);
    noc_async_write_barrier();
#ifdef NEMO_PRIOR_OUTPUT
    // The program boundary waits for all latent writers. Only the gate
    // workers notify this leader, so it can rank during the latent GEMVs.
    static_assert(early_gate && !gate_reduce && !gate_input && !split_decision);
    return;
#endif
    if constexpr (early_weights && !split_decision) {
        // Selection is ready. Weights may be read while waiting for the
        // last projection column to publish its activation.
        for (uint32_t i = 0; i < 72; ++i) {
            if (i < 24 || i >= 40) {
                notify(i, 3);
            }
        }
        noc_async_atomic_barrier();
    }
    if constexpr (early_gate) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 24);
        tape.mark(5);
    }
    if constexpr (decision_tree >= 2) {
        for (uint32_t i = 0; i < 8; ++i) {
            notify(40 + 4 * i, 3);
            if constexpr (decision_tree == 2) {
                notify(3 * i, 3);
            }
        }
    } else {
        for (uint32_t i = 0; i < 72; ++i) {
            if (!early_weights && !split_decision && (i < 24 || i >= 40)) {
                notify(i, 3);
            }
            if (!decision_tree && i >= 40) {
                notify(i, 4);
            }
        }
    }
    noc_async_atomic_barrier();
#endif
    for (uint32_t wave = 0; wave < (pairs ? 5u : 1u); ++wave) {
        auto* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5 + wave / 4));
        if constexpr (pairs) {
            while (((*counter >> (8 * (wave % 4))) & 255) != 32) {
                invalidate_l1_cache();
            }
        } else {
            noc_semaphore_wait(counter, 320);
        }
        tape.mark(6 + wave);
        for (uint32_t i = 0; i < 24; ++i) {
            notify(i, 5);
        }
    }
    tape.mark(4);
    noc_async_atomic_barrier();
    tape.mark(15);
    tape.finish(bx, by, 0);
}
