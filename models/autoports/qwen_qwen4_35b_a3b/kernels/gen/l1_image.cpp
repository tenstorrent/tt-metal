// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Park / restore of one L1-sharded tensor's raw shard bytes (tt/decode.py _l1_image, QWEN4_PARK_DEV): each core of
// the shard grid copies its nbytes at l1 to / from row i (= logical y * gx + x) of a DRAM image (page = pg bytes).
// No circular buffers: it runs while the decode stack's L1 tensors are being re-placed (a static CB region could
// clash with them). common args: l1, image address, nbytes, pg, dir (0: L1 -> DRAM, 1: DRAM -> L1, 2: zero the
// shard from the hardware zero region, no image; QWEN4_RESTORE_DEVZERO), gx
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t l1 = get_common_arg_val<uint32_t>(0), img = get_common_arg_val<uint32_t>(1);
    const uint32_t nb = get_common_arg_val<uint32_t>(2), pg = get_common_arg_val<uint32_t>(3);
    const uint32_t dir = get_common_arg_val<uint32_t>(4), gx = get_common_arg_val<uint32_t>(5);
    const uint32_t i = (uint32_t)get_absolute_logical_y() * gx + (uint32_t)get_absolute_logical_x();
    if (dir == 2) {
        const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < nb; o += MEM_ZEROS_SIZE) {
            noc_async_read(z, l1 + o, nb - o < MEM_ZEROS_SIZE ? nb - o : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        return;
    }
    const uint64_t d = get_noc_addr_from_bank_id<true>(i % NUM_DRAM_BANKS, img + (i / NUM_DRAM_BANKS) * pg);
    if (dir == 0) {
        noc_async_write(l1, d, nb);
        noc_async_write_barrier();
    } else {
        noc_async_read(d, l1, nb);
        noc_async_read_barrier();
    }
}
