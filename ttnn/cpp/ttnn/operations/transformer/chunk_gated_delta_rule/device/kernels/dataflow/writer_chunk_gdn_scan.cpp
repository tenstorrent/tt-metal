// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Phase B (scan) writer, value-parallel. This core produced ONE V-block (vb) of head h:
// columns [vb*Vt, vb*Vt+Vt) of the full V dimension. It writes that slice back into the full
// tensors o [BH, NC, C, V] and final_state [BH, K, V] using DRAM row stride Vt_full.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);            // per-core V-block width (tiles)
    constexpr uint32_t Vt_full = get_arg(args::Vt_full);  // full V (tiles) for row stride

    // The output row of this head: its head index plus the program's row offset (the fused program's head_offset
    // when it writes into the caller's full-size outputs, else 0).
    const uint32_t h = get_arg(args::h) + get_arg(args::out_row_offset);
    const uint32_t vb = get_arg(args::vb);
    const uint32_t NC = get_arg(args::NC);

    DataflowBuffer out(dfb::out), final_s(dfb::final_s);

    // Each write MUST use its own buffer's tile size (o and the final state may differ in format).
    const uint32_t tb_o = out.get_tile_size();
    const uint32_t tb_fs = final_s.get_tile_size();
    const auto o_acc = TensorAccessor(tensor::o);
    const auto fs_acc = TensorAccessor(tensor::final_state);

    constexpr uint32_t cv = Ct * Vt;  // per-core [C, Vt] output slab
    constexpr uint32_t kv = Kt * Vt;  // per-core [K, Vt] final-state slab

    Noc noc;

    // o [BH, NC, C, V]: scatter this V-block back — row stride Vt_full, column offset vb*Vt.
    for (uint32_t c = 0; c < NC; c++) {
        {
            DeviceZoneScopedN("ow_wait_cb");
            out.wait_front(cv);
        }
        DeviceZoneScopedN("ow_write");
        const uint32_t row_base = (h * NC + c) * Ct * Vt_full;
        for (uint32_t r = 0; r < Ct; r++) {
            const uint32_t dst = row_base + r * Vt_full + vb * Vt;
            for (uint32_t vt = 0; vt < Vt; vt++) {
                noc.async_write(out, o_acc, tb_o, {.offset_bytes = (r * Vt + vt) * tb_o}, {.page_id = dst + vt});
            }
        }
        noc.async_write_barrier();
        out.pop_front(cv);
    }

    // final_state [BH, K, V]: same V-block slicing (row stride Vt_full over K rows).
    final_s.wait_front(kv);
    const uint32_t row_base = h * Kt * Vt_full;
    for (uint32_t r = 0; r < Kt; r++) {
        const uint32_t dst = row_base + r * Vt_full + vb * Vt;
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_write(final_s, fs_acc, tb_fs, {.offset_bytes = (r * Vt + vt) * tb_fs}, {.page_id = dst + vt});
        }
    }
    noc.async_write_barrier();
    final_s.pop_front(kv);
}
