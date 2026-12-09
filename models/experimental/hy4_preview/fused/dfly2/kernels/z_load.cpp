// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// z into the root site's F, on each of its K site cores (fused/dfly2/correction.py Correction; spec
// hy4_specs/dfly2_device_spec.md 3.4 row "step": c = z + D m). The z tensor (fused/dfly2/section.py EndsZ: kernels/
// z_hub.cpp wrote it on the root, one DRAM page a [8, 32] BF16 row tile, the hub's x layout) holds the bytes of the
// site's rows layout in column order: core k's F shard is the bytes of the [8, C / K] slice as [8, 32] row tiles back
// to back (fused/ihc_site layout.rows_to_pages), i.e. pages k T .. k T + T - 1 of z, T = C / 32 / K. Each core reads
// its T pages into its own F shard. The site's post-mix that runs next (MlpLayer.post_program, on the coefficient
// page "post = 1 on stream 0" the step's spread left) then makes stream 0 = z, bit for bit (BF16 widened).
//
// Data movement only: DRAM reads into this core's L1 and a read barrier; no wait on any other core.
//
// compile-time args: [<the z tensor's accessor args>, T (pages a core), page bytes]
// runtime args: 0 the z tensor's address, 1 this core's first page, 2 F's L1 address (the same on every site core)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto z_args = TensorAccessorArgs<0>();
    constexpr uint32_t pages = get_compile_time_arg_val(z_args.next_compile_time_args_offset());
    constexpr uint32_t page_bytes = get_compile_time_arg_val(z_args.next_compile_time_args_offset() + 1);

    const auto z = TensorAccessor(z_args, get_arg_val<uint32_t>(0), page_bytes);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t f = get_arg_val<uint32_t>(2);
    for (uint32_t p = 0; p < pages; ++p) {
        noc_async_read(z.get_noc_addr(first + p), f + p * page_bytes, page_bytes);
    }
    noc_async_read_barrier();
}
