// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "schedule.hpp"
#include "topk.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);
#include "decode_projection.hpp"
constexpr uint32_t bx_arg = 0, by_arg = 1, slot_arg = 2;
void wait_for(uint32_t id, uint32_t n) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), n);
}
void signal(uint32_t xy, uint32_t sem) { noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), 1); }
template <uint32_t cb, uint32_t n>
void get(uint32_t src) {
    constexpr uint32_t tilebytes = role == expert && cb == 0 ? latent_bytes : 64;
    cb_reserve_back(cb, n);
    noc_async_read(
        get_noc_addr(get_arg_val<uint32_t>(bx_arg), get_arg_val<uint32_t>(by_arg), src),
        get_write_ptr(cb),
        tilebytes * n);
    noc_async_read_barrier();
    cb_push_back(cb, n);
}
template <uint32_t cb, uint32_t n, uint32_t tilebytes = 64>
void put(uint32_t dst) {
    cb_wait_front(cb, n);
    noc_async_write(
        get_read_ptr(cb),
        get_noc_addr(get_arg_val<uint32_t>(bx_arg), get_arg_val<uint32_t>(by_arg), dst),
        n * tilebytes);
    noc_async_write_barrier();
    cb_pop_front(cb, n);
}

void kernel_main() {
    Timeline<29, 4 + role> tape;
    tape.mark(0);
    const auto bx = get_arg_val<uint32_t>(bx_arg);
    const auto by = get_arg_val<uint32_t>(by_arg);
    const uint32_t slot = get_arg_val<uint32_t>(slot_arg);
    const uint32_t input = get_arg_val<uint32_t>(3);
    const uint32_t partial = get_arg_val<uint32_t>(4);
    const uint32_t shortcut = get_arg_val<uint32_t>(5);
    const uint32_t activations = get_arg_val<uint32_t>(6);
#ifdef NEMO_PRIOR_INPUT
    if constexpr (role == shared) {
#else
    if constexpr (role != expert) {
#endif
        constexpr uint32_t tiles = reader_tiles;
#ifdef NEMO_GATE_FRACTION
        constexpr uint32_t gate_offset = split_projection ? 6144 : 0;
#else
        constexpr uint32_t gate_offset = 0;
#endif
        constexpr uint32_t direct = gate_input == 2 ? 16 : gate_input == 3 ? 8 : 0;
        if (role == gate && slot < direct) {
            auto* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait_min(counter, 1);
            cb_reserve_back(0, tiles);
            noc_async_read(
                get_noc_addr(shortcut >> 16, shortcut & 65535, *counter + gate_offset), get_write_ptr(0), 64 * tiles);
            noc_async_read_barrier();
            cb_push_back(0, tiles);
        } else {
            wait_for(1, 1);
            get<0, tiles>(input + gate_offset);
        }
        tape.mark(1);
    }
    if constexpr (role == shared) {
        // All shared workers have the same CB offsets. Each owns 32 intermediate channels.
        cb_reserve_back(2, 32);
        cb_wait_front(16, 1);
        tape.mark(2);
        for (uint32_t i = 0; i < 32; ++i) {
            auto xy = get_arg_val<uint32_t>(9 + i);
            noc_async_write(
                get_read_ptr(16),
                get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(2) + slot * shared_bytes),
                shared_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        for (uint32_t i = 0; i < 32; ++i) {
            signal(get_arg_val<uint32_t>(9 + i), 2);
        }
        noc_async_atomic_barrier();
        wait_for(2, 32);
        tape.mark(3);
        cb_push_back(2, 32);
        put<17, 3>(partial + slot * 192);
        tape.mark(4);
        signal((bx << 16) | by, 0);
        noc_async_atomic_barrier();
        wait_for(6, 1);
        tape.mark(5);
        get<4, 24>(get_arg_val<uint32_t>(7));
        put<18, 3>(get_arg_val<uint32_t>(8) + slot * 192);
        tape.mark(6);
        signal((bx << 16) | by, 7);
    }
    if constexpr (role == gate) {
        if constexpr (gate_reduce) {
            cb_reserve_back(7, 1);
            cb_wait_front(16, 1);
            auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(16));
            auto local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));
            noc_async_write(get_read_ptr(16), get_noc_addr(bx, by, get_arg_val<uint32_t>(7) + slot * 128), 128);
            invalidate_l1_cache();
            BestTen list;
            for (uint32_t i = 0; i < 32; ++i) {
                int32_t adjusted = static_cast<int32_t>(fixed(scores[i]) + get_arg_val<uint32_t>(9 + i));
                if constexpr (gate_reduce == 1) {
                    local[i] = adjusted;
                } else {
                    list.insert(slot * 32 + i, adjusted);
                }
            }
            if constexpr (gate_reduce == 2) {
                for (uint32_t i = 0; i < 10; ++i) {
                    local[i] = list.best[i];
                    local[16 + i] = list.top[i];
                }
            }
            // W1 cannot overwrite this region until selection has finished.
            asm volatile("fence" ::: "memory");
            noc_async_write(get_write_ptr(7), get_noc_addr(bx, by, activations + slot * 128), 128);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        } else {
            put<16, 1, 128>(get_arg_val<uint32_t>(7) + slot * 128);
        }
        tape.mark(2);
        signal(shortcut, 2);
    }
    if constexpr (role == latent) {
#ifndef NEMO_PRIOR_INPUT
        put<16, 1, latent_bytes>(get_arg_val<uint32_t>(7) + slot * latent_bytes);
        tape.mark(2);
        signal(shortcut, early_gate ? 4 : 2);
        noc_async_atomic_barrier();
#endif
        for (uint32_t e = 0; e < 10; ++e) {
            if (e == 0 || (pairs && e % 2 == 0)) {
                wait_for(5, pairs ? 1 + e / 2 : 1);
                tape.mark(3);
            }
            get<2, 32>(activations + e * 2048);
            tape.mark(4 + e);
        }
        put<17, 1>(partial + 6144 + slot * 64);
        tape.mark(14);
        signal((bx << 16) | by, 0);
    }
    if constexpr (role == expert) {
#ifndef NEMO_PRIOR_INPUT
        wait_for(decision_tree ? 3 : 4, 1);
#endif
        tape.mark(1);
        get<0, 24>(input);
        tape.mark(2);
        cb_reserve_back(7, 1);
        noc_async_read(get_noc_addr(bx, by, get_arg_val<uint32_t>(7) + 64), get_write_ptr(7), 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));
        for (uint32_t e = 0; e < 10; ++e) {
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, scores[e]);
            put<16, 1>(activations + e * 2048 + slot * 64);
            tape.mark(4 + e);
            if constexpr (pairs) {
                if (e % 2 == 1) {
                    noc_semaphore_inc(
                        get_noc_addr(shortcut >> 16, shortcut & 65535, get_semaphore(5 + e / 8)),
                        1u << (8 * ((e / 2) % 4)));
                }
            } else {
                signal(shortcut, 5);
            }
        }
    }
    noc_async_atomic_barrier();
    tape.mark(15);
    tape.finish(bx, by, slot);
}
