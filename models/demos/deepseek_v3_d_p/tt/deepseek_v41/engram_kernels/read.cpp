// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

// The second data mover owns table reads and the request cache. One entry
// per (wave, requester, group), even on empty lists or a request timeout.
constexpr uint32_t PKT = get_compile_time_arg_val(0);
constexpr uint32_t REGION = get_compile_time_arg_val(1);
constexpr auto t0_args = TensorAccessorArgs<2>();
constexpr auto t1_args = TensorAccessorArgs<t0_args.next_compile_time_args_offset()>();
constexpr auto ib_args = TensorAccessorArgs<t1_args.next_compile_time_args_offset()>();
void kernel_main() {
    const auto T0 = TensorAccessor(t0_args, get_arg_val<uint32_t>(0), ROW_PAGE);
    const auto T1 = TensorAccessor(t1_args, get_arg_val<uint32_t>(1), ROW_PAGE);
    const auto IB = TensorAccessor(ib_args, get_arg_val<uint32_t>(2), PKT);
    const uint32_t n = get_arg_val<uint32_t>(3);
    cb_reserve_back(3, 1);
    const uint32_t meta = (get_write_ptr(3) + 63) & ~63u;
    uint64_t bases[2][NUM_DRAM_BANKS];
    for (uint32_t b = 0; b < NUM_DRAM_BANKS; ++b) {
        bases[0][b] = T0.get_noc_addr(b);
        bases[1][b] = T1.get_noc_addr(b);
    }
    const uint32_t ready = get_semaphore(0);
    const bool received = wait_min(ready, 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 0);
    for (uint32_t m = 0; m < n; ++m) {
        const uint32_t d = get_arg_val<uint32_t>(4 + m);
        noc_async_read(IB.get_noc_addr(d * REGION), meta + m * 4 * REQUEST_BYTES, 4 * REQUEST_BYTES);
    }
    noc_async_read_barrier();
    for (uint32_t wave = 0; wave < 2; ++wave) {
        for (uint32_t m = 0; m < n; ++m) {
            for (uint32_t g = 0; g < 4; ++g) {
                const auto list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + (4 * m + g) * REQUEST_BYTES);
                const uint32_t total = received && list[0] <= TOKEN_COUNT ? list[0] : 0;
                const uint32_t prefix = total ? list[PREFIX_COUNT] : 0;
                const uint32_t count = wave ? total - prefix : prefix;
                // Two groups per read fence. Each pair starts on an even slot, so it cannot wrap.
                if (!(g & 1)) {
                    cb_reserve_back(2, 2);
                }
                const uint32_t head = ((get_write_ptr(2) + 63) & ~63u) + (g & 1) * (PREFIX_TOKENS * STAGE_BYTES + 128);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(head) = count;
                for (uint32_t j = 0; j < count; ++j) {
                    const uint32_t address = list[1 + j + (wave ? prefix : 0)];
                    const uint64_t src = bases[g / 2][address & 63u] + (address & ~63u);
                    noc_async_read<STAGE_BYTES>(src, head + 64 + j * STAGE_BYTES, STAGE_BYTES);
                }
                if (g & 1) {
                    noc_async_read_barrier();
                    cb_push_back(2, 2);
                }
            }
        }
    }
}
