// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer: o [C,V] per chunk, then final_state [K,V] once. Device 2.0 API.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);

    const uint32_t h = get_arg(args::h);
    const uint32_t NC = get_arg(args::NC);

    DataflowBuffer out(dfb::out), final_s(dfb::final_s);

    // Mixed precision: o is bf16 (out), the final state is fp32 (final_s). Each write MUST use
    // its own tile size, else the fp32 state written at the bf16 stride is garbage (and vice versa).
    const uint32_t tb_o = out.get_tile_size();
    const uint32_t tb_fs = final_s.get_tile_size();
    const auto o_acc = TensorAccessor(tensor::o);
    const auto fs_acc = TensorAccessor(tensor::final_state);

    constexpr uint32_t cv = Ct * Vt;
    constexpr uint32_t kv = Kt * Vt;

    Noc noc;

    for (uint32_t c = 0; c < NC; c++) {
        out.wait_front(cv);
        const uint32_t base = (h * NC + c) * cv;
        for (uint32_t t = 0; t < cv; t++) {
            noc.async_write(out, o_acc, tb_o, {.offset_bytes = t * tb_o}, {.page_id = base + t});
        }
        noc.async_write_barrier();
        out.pop_front(cv);
    }

    // final_state
    final_s.wait_front(kv);
    const uint32_t base = h * kv;
    for (uint32_t t = 0; t < kv; t++) {
        noc.async_write(final_s, fs_acc, tb_fs, {.offset_bytes = t * tb_fs}, {.page_id = base + t});
    }
    noc.async_write_barrier();
    final_s.pop_front(kv);
}
