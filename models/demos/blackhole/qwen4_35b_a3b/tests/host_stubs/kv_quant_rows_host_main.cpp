// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Driver of tests/test_kv_quant_rows_host_trace_no_device.py: reads cases "lo hi t_real lane cb own nan_row n_id_pages"
// from stdin, runs the kernel's kernel_main() once per case and prints its events. KERNEL_PATH is the kernel source (or
// a mutated copy), -DKQ_KS / -DKQ_NAN_FLAG as on the device.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "kv_quant.h"
#include KERNEL_PATH

int main() {
    uint32_t lo, hi, t_real, lane, cb, own, nan_row, npages;
    while (scanf("%u %u %u %u %u %u %u %u", &lo, &hi, &t_real, &lane, &cb, &own, &nan_row, &npages) == 8) {
        for (uint32_t p = 0; p < 4096; ++p) {
            for (uint32_t i = 0; i < 256; ++i) {
                DRAM_IDS[p * 256 + i] = own ? 1000 + p * 256 + i : (i % 128);
            }
        }
        memset(L1, 0xEE, sizeof L1);
        ARGS[0] = 0x100000;
        ARGS[1] = 0x200000;
        ARGS[2] = 0x300000;
        ARGS[3] = 0x400000;
        ARGS[4] = lo;
        ARGS[5] = hi;
        ARGS[6] = npages;
        ARGS[7] = t_real;
        ARGS[8] = lane;
        CB_PTR = cb;
        NAN_ROW = nan_row;
        ev("CASE %u %u %u %u %u %u %u", lo, hi, t_real, lane, cb, own, nan_row);
        kernel_main();
        ev("END");
    }
    return 0;
}
