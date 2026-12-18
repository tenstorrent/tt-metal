// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "lanes.hpp"

namespace {
void clear_tiles(uint32_t base, uint32_t size) {
    for (uint32_t i = 0; i < size; i += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base + i, MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto params_args = TensorAccessorArgs<1>();
    constexpr auto hist_args = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(params_args, get_arg_val<uint32_t>(1), 5984);
    const auto hist = TensorAccessor(hist_args, get_arg_val<uint32_t>(2), 4224);
    const auto states = TensorAccessor(state_args, get_arg_val<uint32_t>(3), 4096);
    uint32_t head = get_arg_val<uint32_t>(0);
    auto projected = get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(4));
    cb_reserve_back(20, 3);  // Parameter staging, private to this RISC
    uint32_t base = get_write_ptr(20);
    cb_reserve_back(21, 4);
    uint32_t taps = get_write_ptr(21);
    cb_reserve_back(36, 1);
    uint32_t scale = get_write_ptr(36);
    noc_async_read(params.get_noc_addr(head), base, 5984);
    clear_tiles(taps, 8192);
    clear_tiles(scale, 2048);
    noc_async_read_barrier();
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read(get_noc_addr(base + 1408 * t), taps + 2048 * t, 1408);
    }
    auto ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale);
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            ones[face * 128 + i] = 0x3f803f80;
        }
    }
    cb_push_back(36, 1);
    // Gate has no temporal filtering. Apply its SiLU together with q,k,v.
    auto gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(taps + 3 * 2048 + 708 * 2);
    for (uint32_t i = 0; i < 32; ++i) {
        gate[i] = 0x3f803f80;
    }
    noc_async_read_barrier();
    cb_push_back(21, 4);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    auto w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
    load_lanes<40, 7>();
    for (uint32_t u = 0; u < rows; ++u) {
        uint32_t item = 6 * u + head;
        const auto lane = lane_for<40>(item / 6, head);
        cb_reserve_back(22, 4);
        cb_reserve_back(24, 26);
        cb_reserve_back(39, 26);
        cb_reserve_back(25, 6);
        cb_reserve_back(27, 8);
        uint32_t src = get_write_ptr(22);
        uint32_t vec = get_write_ptr(24);
        uint32_t scalar = get_write_ptr(25);
        if (!u) {
            clear_tiles(src, 8192);
            clear_tiles(scalar, 6 * 2048);
            clear_tiles(vec, 26 * 4096);
            noc_async_read_barrier();
        }
        if (lane.position <= 0) {
            clear_tiles(get_write_ptr(27), 8 * 4096);
            clear_tiles(src, 6144);
        } else {
            for (uint32_t i = 0; i < 8; ++i) {
                noc_async_read(states.get_noc_addr(lane.id * 8 + i), get_write_ptr(27) + i * 4096, 4096);
            }
            for (uint32_t t = 0; t < 3; ++t) {
                noc_async_read(hist.get_noc_addr(lane.id) + 1408 * t, src + 2048 * t, 1408);
            }
        }
        noc_async_read_barrier();
        cb_push_back(27, 8);
        if (!u) {
            noc_semaphore_wait(ready, 1);
            noc_semaphore_set(ready, 0);
        }
        noc_async_read(projected + item * 1568, src + 3 * 2048, 1568);
        noc_async_read_barrier();
        cb_push_back(22, 4);
        auto x = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src + 3 * 2048);
        for (uint32_t i = 0; i < 6; ++i) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scalar + i * 2048) = i < 4 ? x[704 + i] : w[2880 + i - 4];
        }
        cb_push_back(25, 6);
        for (uint32_t t = 0; t < 3; ++t) {
            if (lane.position >= 0) {
                noc_async_write(src + (t + 1) * 2048, hist.get_noc_addr(lane.id) + 1408 * t, 1408);
            }
        }
        // Gamma and each activated vector occupy just the first row per tile.
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t off = (24 + i / 32) * 4096 + (i / 16 % 2) * 1024 + (i % 16) * 4;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vec + off) = uint32_t(w[2816 + i]) << 16;
        }
        noc_async_write_barrier();
        cb_wait_front(23, 1);
        uint32_t act = get_read_ptr(23);
        for (uint32_t i = 0; i < 48; ++i) {
            uint32_t from = act + i * 64 + (i >= 44 ? 16 : 0);
            noc_async_read(get_noc_addr(from), vec + (i / 2) * 4096 + (i % 2) * 1024, 64);
        }
        noc_async_read_barrier();
        cb_pop_front(23, 1);
        cb_push_back(24, 26);
        cb_push_back(39, 26);
    }
}
