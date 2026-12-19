// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
#ifdef NEMO_DECODE_CLOCK
    const uint32_t begin = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t distributed = get_compile_time_arg_val(1);
    constexpr uint32_t stride = distributed ? 6144 : 18432;
    constexpr uint32_t bytes = 1536;
    constexpr auto t_args = TensorAccessorArgs<2>();
    constexpr auto w_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    const auto tokens = TensorAccessor(t_args, get_arg_val<uint32_t>(0), 128);
    const auto res = get_arg_val<uint32_t>(1);
    const auto gather = distributed ? get_write_ptr(8) : res;
    const auto offset = get_arg_val<uint32_t>(2) * bytes;
    const auto scratch = get_write_ptr(0);
    noc_async_read(tokens.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
#ifdef NEMO_DECODE_CLOCK
    // The previous read has completed. This chip's single reader owns
    // the unused last 32 bytes until its final write barrier below.
    static_assert(batch <= 16);
    ids[24] = 0x4e454d4f;
    ids[25] = begin;
    ids[26] = batch;
    ids[27] = ~begin;
    ids[28] = 0;
    ids[29] = 0;
    noc_async_write(scratch + 96, tokens.get_noc_addr(0) + 96, 32);
#endif
    for (uint32_t r = 0; r < batch; ++r) {
        const uint32_t token = ids[r] < 262144 ? ids[r] : 0;
        const auto table = TensorAccessor(w_args, get_arg_val<uint32_t>(4 + (token >> 14)), bytes);
        noc_async_read(table.get_noc_addr(token & 16383), gather + stride * r + offset, bytes);
    }
    noc_async_read_barrier();
    noc_semaphore_inc(get_noc_addr(get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    auto done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    noc_semaphore_wait(done, 3);
    noc_semaphore_set(done, 0);
    for (uint32_t r = 0; r < batch; ++r) {
        const auto src = gather + stride * r;
        if constexpr (distributed) {
            const auto xy = get_arg_val<uint32_t>(20 + r);
            for (uint32_t stream = 0; stream < 3; ++stream) {
                noc_async_write(src, get_noc_addr(xy >> 16, xy & 65535, res + stream * 6144), 6144);
            }
        } else {
            noc_async_write(src, get_noc_addr(src + 6144), 6144);
            noc_async_write(src, get_noc_addr(src + 12288), 6144);
        }
    }
    noc_async_write_barrier();
}
