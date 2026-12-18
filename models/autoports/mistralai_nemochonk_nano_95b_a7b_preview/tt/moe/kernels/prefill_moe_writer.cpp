// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts v2, writer (BRISC): weighted expert outputs, row-major bf16 pieces of 32 rows x 32*W2W latent
// (one n-block) from cb_yrm, to ys row s*T + t (row-major bf16 [10*T, 768]) at byte offset nb*W2W*64.
// CT: cb_list, cb_yrm, MT_MAX, TensorAccessorArgs(ys). RT: ys_addr, T, (unused). Runs chunk list pages until {0}.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#ifndef PF_W2W
#define PF_W2W 2  // latent tiles per n-block (prefill_moe_compute.cpp)
#endif

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_yrm = get_compile_time_arg_val(1);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(2);
    constexpr uint32_t PIECE = PF_W2W * 64;  // bytes of one row of an n-block (32 * W2W bf16)
    constexpr auto ya = TensorAccessorArgs<3>();
    const auto ys = TensorAccessor(ya, get_arg_val<uint32_t>(0));
    const uint32_t T = get_arg_val<uint32_t>(1);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(3);  // 0: off; else compute ticks -> dbg row g words 16..23
    const uint32_t g = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_tk = get_compile_time_arg_val(ya.next_compile_time_args_offset());
    // one list page per chunk: word 0 = rows (0 ends), entries (t*16+s, weight bits) from word 16
    while (true) {
        cb_wait_front(cb_list, 1);
        auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_list));
        const uint32_t rows = list[0];
        if (rows == 0) {
            cb_pop_front(cb_list, 1);
            break;
        }
        auto* ent = list + 16;
        const uint32_t mt = (rows + 31) / 32;
        for (uint32_t nb = 0; nb < 24 / PF_W2W; ++nb) {
            for (uint32_t m = 0; m < mt; ++m) {
                cb_wait_front(cb_yrm, 1);
                const uint32_t src = get_read_ptr(cb_yrm);
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t j = m * 32 + r;
                    if (j < rows) {
                        const uint32_t ts = ent[2 * j];
                        noc_async_write(src + r * PIECE, ys.get_noc_addr((ts & 15) * T + (ts >> 4), nb * PIECE), PIECE);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_yrm, 1);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_list, 1);
    }
    cb_wait_front(cb_tk, 1);
    if (dbg_addr) {
        noc_async_write(get_read_ptr(cb_tk), get_noc_addr_from_bank_id<true>(g % 8, dbg_addr + (g / 8) * 128 + 64), 32);
        noc_async_write_barrier();
    }
    cb_pop_front(cb_tk, 1);
}
