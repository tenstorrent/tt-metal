// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gated projection writer (as tt/kernels/mm_row/writer.cpp): per panel and owned row, pw
// output tiles at columns p * pw.
// CTAs: Nt, pw, n_panels, TensorAccessorArgs(y), NA, AHD, RMAX, TensorAccessorArgs(attn). RTAs: y_addr, row0,
// nrows, attn_addr.
// NA > 0 -> this kernel (NOC 1) reads the owned rows' attn tiles per panel (cb 2, NA panels deep, NA - 1 ahead)
// instead of the reader, whose per-panel attn read (all cores at once, DRAM-contended) sat between the weight
// handshakes. Compute pops panel p's attn
// right after its last output push, so reading attn(p + NA) after draining out(p) cannot deadlock.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t n_panels = get_compile_time_arg_val(2);
    constexpr auto y_args = TensorAccessorArgs<3>();
    constexpr uint32_t NA = get_compile_time_arg_val(y_args.next_compile_time_args_offset());
    constexpr uint32_t AHD = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t RMAX = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 2);
    constexpr auto a_args = TensorAccessorArgs<y_args.next_compile_time_args_offset() + 3>();
    constexpr uint32_t NtA = AHD ? Nt + Nt / (AHD ? AHD : 1) : Nt;
    // FO = 1 (o projection fused): no gated writes; afterwards per o panel q and owned row, pw2 tiles of y (cb 17,
    // Nt2 tiles per row) at columns q * pw2
    constexpr uint32_t FO = get_compile_time_arg_val(a_args.next_compile_time_args_offset());
    constexpr uint32_t Nt2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t pw2 = get_compile_time_arg_val(a_args.next_compile_time_args_offset() + 2);
    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    CircularBuffer cb_a(tt::CBIndex::c_2);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const uint32_t ab = get_tile_size(tt::CBIndex::c_2);
    const auto ya = TensorAccessor(y_args, y_addr);
    const auto aa = TensorAccessor(a_args, get_arg_val<uint32_t>(3));
    auto read_attn = [&](uint32_t p) {
        cb_a.reserve_back(RMAX * pw);
        for (uint32_t r = 0; r < nrows; ++r) {
            for (uint32_t c = 0; c < pw; ++c) {
                const uint32_t j = p * pw + c;
                noc.async_read(aa, cb_a, ab, {.page_id = (row0 + r) * NtA + j + (AHD ? j / (AHD ? AHD : 1) : 0)},
                               {.offset_bytes = (r * pw + c) * ab});
            }
        }
        noc.async_read_barrier();
        cb_a.push_back(RMAX * pw);
    };
    if constexpr (NA > 0) {
        if (nrows > 0) {
            for (uint32_t p = 0; p < (NA < n_panels ? NA : n_panels); ++p) {
                read_attn(p);
            }
        }
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        for (uint32_t r = 0; r < (FO ? 0 : nrows); ++r) {
            cb_y.wait_front(pw);
            for (uint32_t c = 0; c < pw; ++c) {
                noc.async_write(cb_y, ya, yb, {.offset_bytes = c * yb}, {.page_id = (row0 + r) * Nt + p * pw + c});
            }
            noc.async_writes_flushed();
            cb_y.pop_front(pw);
        }
        if constexpr (NA > 0) {
            if (nrows > 0 && p + NA < n_panels) {
                read_attn(p + NA);
            }
        }
    }
    if constexpr (FO) {
        CircularBuffer cb_o(tt::CBIndex::c_17);
        const uint32_t obt = get_tile_size(tt::CBIndex::c_17);
        for (uint32_t q = 0; q < Nt2 / pw2; ++q) {
            for (uint32_t r = 0; r < nrows; ++r) {
                cb_o.wait_front(pw2);
                for (uint32_t c = 0; c < pw2; ++c) {
                    noc.async_write(cb_o, ya, obt, {.offset_bytes = c * obt}, {.page_id = (row0 + r) * Nt2 + q * pw2 + c});
                }
                noc.async_writes_flushed();
                cb_o.pop_front(pw2);
            }
        }
    }
    noc.async_write_barrier();
}
