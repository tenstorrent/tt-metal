// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#include "../projection/sync.hpp"

namespace {
void zeros(uint32_t p, uint32_t bytes) {
    for (uint32_t j = 0; j < bytes; j += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + j, MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr auto pa = TensorAccessorArgs<1>();
    constexpr auto ha = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(0), 5984);
    const auto hist = TensorAccessor(ha, get_arg_val<uint32_t>(1), 4224);
    const auto projected = TensorAccessor(xa, get_arg_val<uint32_t>(2), 1568);
    const auto masks = TensorAccessor(ma, get_arg_val<uint32_t>(3), 2048);
    uint32_t head = get_arg_val<uint32_t>(4);
    uint32_t first = get_arg_val<uint32_t>(5);
    uint32_t rows = get_arg_val<uint32_t>(6);
    const auto meta = read_prompt<41, 7>(head, rows);
    const uint32_t slot = meta.slot;
    const bool fresh = meta.fresh;
    cb_reserve_back(23, 3);
    cb_reserve_back(24, 4);
    cb_reserve_back(29, 10);
    cb_reserve_back(30, 1);
    uint32_t p = get_write_ptr(23);
    uint32_t t = get_write_ptr(24);
    noc_async_read(params.get_noc_addr(head), p, 5984);
    zeros(t, 8192);
    for (uint32_t i = 0; i < 10; ++i) {
        noc_async_read(masks.get_noc_addr(i), get_write_ptr(29) + i * 2048, 2048);
    }
    zeros(get_write_ptr(30), 2048);
    noc_async_read_barrier();
    cb_push_back(29, 10);
    auto scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(30));
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 8; ++j) {
            scale[128 * i + j] = 0x3f803f80;
        }
    }
    cb_push_back(30, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(get_noc_addr(p + 1408 * i), t + 2048 * i, 1408);
    }
    auto gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 3 * 2048 + 708 * 2);
    for (uint32_t i = 0; i < 32; ++i) {
        gate[i] = 0x3f803f80;
    }
    noc_async_read_barrier();
    cb_push_back(24, 4);
    auto w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p);
#ifdef FUSED_PROJ
    await_input(9);
#endif
    for (uint32_t start = first * 8; start < rows; start += groups * 8) {
        const uint32_t left = meta.count > start ? meta.count - start : 0;
        const uint32_t valid = left < 8 ? left : 8;
        cb_reserve_back(25, 11);
        cb_reserve_back(27, 8);
        cb_reserve_back(28, 5);
        uint32_t raw = get_write_ptr(25), vec = get_write_ptr(27), control = get_write_ptr(28);
        if (start == first * 8 || valid < 8) {
            zeros(raw, 11 * 2048);
            zeros(vec, 8 * 4096);
            zeros(control, 5 * 2048);
            noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < 3; ++i) {
            if (fresh && start == 0) {
                continue;
            }
            auto addr = start ? projected.get_noc_addr((start - 3 + i) * 6 + head) : hist.get_noc_addr(slot) + i * 1408;
            noc_async_read(addr, raw + i * 2048, 1408);
        }
        for (uint32_t i = 0; i < valid; ++i) {
            noc_async_read(projected.get_noc_addr((start + i) * 6 + head), raw + (i + 3) * 2048, 1568);
        }
        noc_async_read_barrier();
        cb_push_back(25, 11);
        // Each key row gets its own beta. The query's coefficient is sigmoid(80)=1.
        // dt occupies one slot per token, so a row times a lower-triangular mask
        // sums the decays between any two positions without cancellation.
        auto x = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw + 3 * 2048);
        auto c = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(control);
        for (uint32_t r = 0; r < 32; ++r) {
            uint16_t b = (r % 4 == 3) ? 0x42a0 : x[(r / 4) * 1024 + 704 + r % 4];
            for (uint32_t j = 0; j < 32; ++j) {
                uint32_t at = ((r / 16) * 2 + j / 16) * 256 + (r % 16) * 16 + j % 16;
                uint16_t rate = (j % 4 == 0 && j / 4 < valid) ? x[(j / 4) * 1024 + 707] : 0xc480;
                c[at] = b;
                c[1024 + at] = j <= r ? rate : 0xc480;
                c[2048 + at] = rate;
            }
        }
        c[3072] = w[2880];
        c[4096] = w[2881];
        cb_push_back(28, 5);
        cb_wait_front(26, 8);
        uint32_t act = get_read_ptr(26);
        for (uint32_t n = 0; n < valid; ++n) {
            for (uint32_t i = 0; i < 48; ++i) {
                uint32_t row = n * 4 + (i < 32 ? ((i / 8 + 3) % 4) : i < 44 ? (i - 32) / 4 : 3);
                uint32_t tile = i < 32 ? (i % 8) / 2 : (i < 44 ? 4 : 6) + (i % 4) / 2;
                uint32_t dest = vec + tile * 4096 + (row / 16) * 2048 + (i % 2) * 1024 + (row % 16) * 64;
                noc_async_read(get_noc_addr(act + n * 4096 + i * 64 + (i >= 44 ? 16 : 0)), dest, 64);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(26, 8);
        cb_push_back(27, 8);
    }
}
