// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef STAGE_TIMES
inline void stamp(uint32_t stage) {
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(36));
    out[stage] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
inline void flush_stamps(uint32_t core) {
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(15), .page_size = 128};
    noc_async_write_page(core, out, get_write_ptr(36));
    noc_async_write_barrier();
}
#else
inline void stamp(uint32_t) {}
inline void flush_stamps(uint32_t) {}
#endif
