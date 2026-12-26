// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows, in the program before it (gr_span): this core's units of a guess straight into the L1 of CB_W (NCRISC,
// after the core's router run) and CB_WD (BRISC).  Both programs read the same guess page: it is rewritten only in this
// layer's attention half and in expert_rows itself.  That program's own small reads must not queue behind these: the
// weights wait until most of them are over (EXPERT_LOAD_AFTER cycles, the router run EXPERT_ROUTER_AFTER) and go a few
// at a time. Compile-time args: 0 gate/up bank rows per expert, then TensorAccessorArgs guess.  Common runtime args: 0
// guess page, 1 gate/up, 2 down weight addresses, 3 CB_W's, 4 CB_WD's L1.  Runtime args: entry, first unit, units, then
// for NCRISC the router run: bytes (0: none), bank, address in the bank, L1.
#include "expert_rows.h"

void kernel_main() {
    const uint32_t start = get_timestamp_32b();
    constexpr auto guess_args = TensorAccessorArgs<1>();
    const uint32_t first = get_arg_val<uint32_t>(ARG_FIRST), units = get_arg_val<uint32_t>(ARG_UNITS);
    const uint32_t core = get_absolute_logical_y() * RECT_X + get_absolute_logical_x();
    // the page lands in this RISC's buffer before its weights do
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t to = get_common_arg_val<uint32_t>(3);
    if (const uint32_t bytes = get_arg_val<uint32_t>(3); bytes != 0) {
        while (get_timestamp_32b() - start < EXPERT_ROUTER_AFTER) {
        }
        const uint64_t run = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
        noc_async_read(run, get_arg_val<uint32_t>(6), bytes);
    }
#else
    const uint32_t to = get_common_arg_val<uint32_t>(4);
#endif
    noc_async_read(TensorAccessor(guess_args, get_common_arg_val<uint32_t>(0)).get_noc_addr(0), to, GUESS_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t expert = words(to)[get_arg_val<uint32_t>(ARG_ENTRY)];
    while (get_timestamp_32b() - start < EXPERT_LOAD_AFTER) {
    }
#if defined(COMPILE_FOR_NCRISC)
    for (uint32_t u = 0; u < units; ++u) {
        read_gate_up<get_compile_time_arg_val(0), 4>(
            get_common_arg_val<uint32_t>(1), expert, first + u, to + u * GU_CHUNK * TILE_BF4, core);
    }
#else
    for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
        read_down(get_common_arg_val<uint32_t>(2), expert, first, units, c, to);
        noc_async_read_barrier();
    }
#endif
    noc_async_read_barrier();
}
