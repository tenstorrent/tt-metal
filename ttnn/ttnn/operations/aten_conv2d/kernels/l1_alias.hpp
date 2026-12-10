// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// l1_alias (perf tournament T3, aten_conv2d NCHW entry): the phase CBs (cb_phase_in / _out / _rm / _g: live in phases A
// and C only) are allocated by the host as extra indices of cb_weight_tiles' allocation (written in phase B only), so
// their firmware-initialized interface spans the whole weight CB from its base. Every RISC that touches such a CB calls
// l1_alias_rebase once at kernel start, before any reserve / push / wait / pop of it, to re-point it at
// [base + off, base + off + pages * page_bytes): the CB then runs its HEAD ring exactly (same size, same pages), only
// at a new address. The tiles_received / tiles_acked counters are untouched (still 0 at kernel start).
//
// Raw CB-interface write (no helper exists for re-basing a CB): the same fields the firmware's
// setup_local_cb_read_write_interfaces writes (and deepseek_moe_gate's reconfig_cbs_for_mask re-writes), in the RISC's
// cb_addr_shift units (bytes on BRISC / NCRISC, 16 B words on the TRISCs). In a compute kernel call it under UNPACK(())
// and PACK(()) (MATH has no CB interface).
// Measured win that authorizes the bypass (Perf 1, perf_experiments/l1_alias, chip 2, same session; the freed ~208 KB
// re-spent by the extent solve): unet_l1_3x3 916.9 -> 654.5 us, unet_up1_cat960_3x3 1549.8 -> 1290.6, float32
// unet_l2_3x3 3019.2 -> 2609.1, unet_l0_3x3 793.2 -> 732.4, unet_up0_cat2560_3x3 1711.9 -> 1611.2; bit-identical.
#pragma once

#include <cstdint>

namespace l1_alias {

constexpr uint32_t NONE = 0xFFFFFFFFu;

FORCE_INLINE void rebase(uint32_t cb, uint32_t off_bytes, uint32_t pages, uint32_t page_bytes) {
    LocalCBInterface& c = get_local_cb_interface(cb);
    const uint32_t base = c.fifo_limit - c.fifo_size;  // the host allocation's start (shared with cb_weight_tiles)
    const uint32_t start = base + (off_bytes >> cb_addr_shift);
    const uint32_t size = (pages * page_bytes) >> cb_addr_shift;
    c.fifo_rd_ptr = start;
    c.fifo_wr_ptr = start;
    c.fifo_size = size;
    c.fifo_limit = start + size;
    c.fifo_num_pages = pages;
}

template <uint32_t off_bytes>
FORCE_INLINE void maybe_rebase(uint32_t cb, uint32_t pages, uint32_t page_bytes) {
    if constexpr (off_bytes != NONE) {
        rebase(cb, off_bytes, pages, page_bytes);
    }
}

}  // namespace l1_alias
