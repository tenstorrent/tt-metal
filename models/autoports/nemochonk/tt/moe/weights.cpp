// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "schedule.hpp"

constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);
template <uint32_t cb, uint32_t tiles, uint32_t bytes>
void pull(uint64_t src) {
    constexpr uint32_t packet = bytes == 2048 ? 4 * 2048 : 4 * 1088;
    cb_reserve_back(cb, tiles);
    const uint32_t dest = get_write_ptr(cb);
    uint32_t vc = (get_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1) + role) & 3;
    for (uint32_t offset = 0; offset < tiles * bytes; offset += packet) {
        if constexpr (rotate_vc) {
            noc_async_read_one_packet(src + offset, dest + offset, packet, noc_index, vc);
        } else {
            noc_async_read_one_packet(src + offset, dest + offset, packet);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, tiles);
}

void kernel_main() {
    Timeline<28, role> tape;
    tape.mark(0);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t offset = get_arg_val<uint32_t>(1);
    const uint32_t w = get_arg_val<uint32_t>(2);
    if constexpr (role != expert) {
        constexpr uint32_t count = role == shared ? 264 : 96;
        uint64_t src = get_noc_addr_from_bank_id<true>(bank, w) + offset * count * 2048;
        if constexpr ((role == shared && shared_on_input) || (role == latent && latent_on_input)) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
        }
        if constexpr (role == shared && gate_before_shared) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
        }
        pull<1, 96, 2048>(src);
        if constexpr (role == gate && gate_before_shared) {
            for (uint32_t j = 0; j < 2; ++j) {
                const auto xy = get_arg_val<uint32_t>(7 + j);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(5)), 1);
            }
            noc_async_atomic_barrier();
        }
        tape.mark(1);
        if constexpr (role == shared) {
            for (uint32_t i = 0; i < 3; ++i) {
                pull<3, 32, 2048>(src + (96 + 32 * i) * 2048);
                tape.mark(2);
            }
            for (uint32_t i = 0; i < 3; ++i) {
                pull<5, 24, 2048>(src + (192 + 24 * i) * 2048);
                tape.mark(3);
            }
        }
    }
    if constexpr (role == expert || role == latent) {
        constexpr uint32_t kt = role == expert ? 24 : 32;
        constexpr uint32_t n = role == expert ? 4 : 3;
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
        tape.mark(2);
        cb_reserve_back(6, 1);
        noc_async_read(
            get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6)),
            get_write_ptr(6),
            split_decision ? 64 : 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        tape.mark(3);
        for (uint32_t i = 0; i < 10; ++i) {
            auto base = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(7 + ids[i] / 64));
            uint64_t src = base + (n * (ids[i] % 64) + offset) * kt * 1088;
            pull<role == expert ? 1 : 3, kt, 1088>(src);
            tape.mark(4 + i);
        }
    }
    tape.mark(15);
    tape.finish(
        get_arg_val<uint32_t>(4),
        get_arg_val<uint32_t>(5),
        bank * (role == gate     ? 2
                : role == latent ? 3
                                 : 4) +
            offset);
}
