// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker NCRISC of the fused LM head: raise the exchange core's `ready` once at start, then stream this core's run of
// column groups from its DRAM bank from program start (under the exchange, bounded by the weight CB's depth).  The
// weight is bank-blocked: in a bank shard, group g's k_tiles x nc tiles are contiguous ([group][k][column]), so each
// push of kb K tiles is one read of kb x nc tiles. Compile-time args: 0 weight cb, 1 k_tiles, 2 kb, 3 nc, 4 tile bytes,
// 5 ready sem id. Runtime args: 0 bank id, 1 first group (in the bank), 2 groups, 3 weight addr, 4-5 exchange core NoC
// (x, y).

#include "../../halfprog/kernels/halfprog.h"

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
constexpr uint32_t kb = get_compile_time_arg_val(2);
constexpr uint32_t nc = get_compile_time_arg_val(3);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
constexpr uint32_t ready_sem = get_compile_time_arg_val(5);
constexpr uint32_t push_bytes = kb * nc * tile_bytes;

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);
    const uint32_t groups = get_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    halfprog::Ready::arrive(ready_sem, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
    uint32_t offset = g0 * k_tiles * nc * tile_bytes;
    for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            cb_reserve_back(cb_w, kb * nc);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, w_addr + offset), get_write_ptr(cb_w), push_bytes);
            offset += push_bytes;
            noc_async_read_barrier();
            cb_push_back(cb_w, kb * nc);
        }
    }
    noc_async_atomic_barrier();
}
