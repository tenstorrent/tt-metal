// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// DIAGNOSTIC ONLY (landing_order experiment, AGRLO_DIAG=1): passive observer on the hub core's RISCV_1.
// Polls every stats core's landing counters by NoC reads and records, per (row t, slice q != p), the wall-clock time
// the counter first reached `need` (all links delivered the row) and the time the reader re-armed it (finished reading
// the row). Results go into the hub core's own scratch words (unused by the op):
//   [0] t0 (low 32 bits of the wall clock at observer start), [1] / [2] hub GO fwd / bwd times (written by the hub),
//   [4 + 2*(t*G+q)] landing - t0, [5 + 2*(t*G+q)] re-arm - t0; the poll buffer follows.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    size_t a = 0;
    const uint32_t counters = get_arg_val<uint32_t>(a++);
    const uint32_t G = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t Mt = get_arg_val<uint32_t>(a++);
    const uint32_t rps = get_arg_val<uint32_t>(a++);
    const uint32_t n_stats = get_arg_val<uint32_t>(a++);
    const uint32_t need = get_arg_val<uint32_t>(a++);
    const uint32_t stats_idx = a;

    volatile tt_l1_ptr uint32_t* outw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters);
    const uint32_t nent = Mt * G;
    const uint32_t buf = counters + (4 + 2 * nent) * 4;
    volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    const uint32_t t0 = static_cast<uint32_t>(get_timestamp());
    outw[0] = t0;
    for (uint32_t i = 0; i < nent; ++i) {
        outw[4 + 2 * i] = 0xffffffffu;
        outw[5 + 2 * i] = 0xffffffffu;
    }
    uint32_t left = 2 * Mt * (G - 1);
    uint32_t guard = 0;
    while (left > 0 && ++guard < 2000000u) {
        for (uint32_t s = 0; s < n_stats; ++s) {
            const uint32_t e = get_arg_val<uint32_t>(stats_idx + s);
            const uint32_t nrows = (s + 1) * rps <= Mt ? rps : Mt - s * rps;
            noc_async_read(get_noc_addr(e >> 16, e & 0xffff, counters), buf + s * rps * G * 4, nrows * G * 4);
        }
        noc_async_read_barrier();
        const uint32_t now = static_cast<uint32_t>(get_timestamp()) - t0;
        for (uint32_t t = 0; t < Mt; ++t) {
            for (uint32_t q = 0; q < G; ++q) {
                if (q == p) {
                    continue;
                }
                const uint32_t i = t * G + q;
                const uint32_t v = bw[i];
                if (outw[4 + 2 * i] == 0xffffffffu) {
                    if (v >= need) {
                        outw[4 + 2 * i] = now;
                        --left;
                    }
                } else if (outw[5 + 2 * i] == 0xffffffffu && v < need) {
                    outw[5 + 2 * i] = now;
                    --left;
                }
            }
        }
    }
}
