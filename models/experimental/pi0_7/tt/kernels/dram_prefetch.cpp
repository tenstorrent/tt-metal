// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reads PF_TILES tiles (contiguous in one DRAM bank) into a landing CB on cores that have no other work in this
// program, for a later program to find at the same L1 address (fused_down / fused_mm64; see ugg_writer.cpp).
// Compile-time args: PF_TILES, DST_TILE (first CB tile to fill), CB. Runtime args: pf_addr, pf_bank, pf_offset
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t PF_TILES = get_compile_time_arg_val(0);
    constexpr uint32_t DST_TILE = get_compile_time_arg_val(1);
    constexpr uint32_t cb_pf = get_compile_time_arg_val(2);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(2)),
        get_write_ptr(cb_pf) + DST_TILE * get_tile_size(cb_pf),
        PF_TILES * get_tile_size(cb_pf));
    noc_async_read_barrier();
}
