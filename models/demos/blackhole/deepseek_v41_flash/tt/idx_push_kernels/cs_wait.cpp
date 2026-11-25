// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_IDX_CS_PUSH: consumer half of a push-gather (tt/idx_push.Push, page = packed candidates [K bf16 vals][K u32
// gids] of one row, PB = 6K bytes, one page per fabric packet): waits for the 8 per-source flags, then assembles
// exactly like the two all_gather(dim=3) of the stock merge: cv [R,1,1,8K] bf16 and ci [R,1,1,8K] u32 (source c at slot
// c). One core per row. Landing page c*NP + s (NP = R). Flags are monotonic; each core keeps its launch counter in a
// global semaphore.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t NP = get_compile_time_arg_val(2);
    constexpr auto l_args = TensorAccessorArgs<3>();
    constexpr auto v_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr auto i_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr uint32_t PB = K * 6;
    const uint32_t s = get_arg_val<uint32_t>(0);
    const uint32_t fx = get_arg_val<uint32_t>(1), fy = get_arg_val<uint32_t>(2);
    // args 3..10: the 8 flag addresses, 11: launch counter address
    const uint32_t a_l = get_common_arg_val<uint32_t>(0), a_v = get_common_arg_val<uint32_t>(1),
                   a_i = get_common_arg_val<uint32_t>(2);
    Noc noc;
    const auto l_acc = TensorAccessor(l_args, a_l, PB);
    const auto v_acc = TensorAccessor(v_args, a_v, 8 * K * 2);
    const auto i_acc = TensorAccessor(i_args, a_i, 8 * K * 4);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();  // [8 x PB][flag scratch 8 x 16 B]
    const uint32_t scr = base + 8 * PB;
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(11));
    const uint32_t target = *cnt + NP;
    *cnt = target;
    bool done;
    do {
        for (uint32_t c = 0; c < 8; ++c) {
            noc_async_read(get_noc_addr(fx, fy, get_arg_val<uint32_t>(3 + c)), scr + 16 * c, 4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        done = true;
        for (uint32_t c = 0; c < 8; ++c) {
            done &= ((int32_t)(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 16 * c) - target) >= 0);
        }
    } while (!done);
    for (uint32_t c = 0; c < 8; ++c) {
        noc.async_read(l_acc, cb, PB, {.page_id = c * NP + s, .offset_bytes = 0}, {.offset_bytes = c * PB});
    }
    noc.async_read_barrier();
    for (uint32_t c = 0; c < 8; ++c) {
        noc.async_write(cb, v_acc, K * 2, {.offset_bytes = c * PB}, {.page_id = s, .offset_bytes = c * K * 2});
        noc.async_write(cb, i_acc, K * 4, {.offset_bytes = c * PB + K * 2}, {.page_id = s, .offset_bytes = c * K * 4});
    }
    noc.async_write_barrier();
}
