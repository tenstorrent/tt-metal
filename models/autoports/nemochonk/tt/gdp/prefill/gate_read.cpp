// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto pa = TensorAccessorArgs<0>();
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(0), 5984);
    const uint32_t first = get_arg_val<uint32_t>(1);
    cb_reserve_back(27, 6);
    cb_reserve_back(30, 1);
    const auto gamma = get_write_ptr(27), ones = get_write_ptr(30);
    for (uint32_t j = 0; j < 2048; j += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ones + j, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    // Stage each head's 128 bytes at a DRAM-aligned offset before
    // filling the 32 identical rows of its two BF16 tiles.
    for (uint32_t h = 0; h < 3; ++h) {
        noc_async_read(params.get_noc_addr(first + h) + 2816 * 2, ones + 64 + 128 * h, 128);
    }
    noc_async_read_barrier();
    for (uint32_t h = 0; h < 3; ++h) {
        for (uint32_t row = 0; row < 32; ++row) {
            for (uint32_t i = 0; i < 4; ++i) {
                const auto dst =
                    gamma + h * 4096 + (i / 2) * 2048 + (i % 2) * 512 + (row / 16) * 1024 + (row % 16) * 32;
                noc_async_read(get_noc_addr(ones + 64 + 128 * h + 32 * i), dst, 32);
            }
        }
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ones + 64, 384);
    noc_async_read_barrier();
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t i = 0; i < 8; ++i) {
            s[f * 128 + i] = 0x3f803f80;
        }
    }
    cb_push_back(27, 6);
    cb_push_back(30, 1);

    constexpr uint32_t tiles = 2 * NEMO_REMOTE_GATE;
    for (uint32_t page = 0; page < 128; ++page) {
        for (uint32_t h = 0; h < 3; ++h) {
            cb_reserve_back(43, tiles);
            auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 + h));
            noc_semaphore_wait_min(ready, page + 1);
            cb_push_back(43, tiles);
        }
    }
}
