// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold reader, regime ChannelsLastRuns: a channels-last input [N, H, W, C] regrouped by
// data movement alone. No compute engine takes part.
//
//   assemble_result_rows  per unit u = (n, i, jb): one entry of cb_cl_rows holding the unit's jc <= j_block result
//                         rows of C' = sh * sw * Cp elements side by side. Row jj (j = jb * j_block + jj) is
//                           for b < sh, a < sw: padded position (y, x) = (i * sh + b, j * sw + a), Cp channels at
//                           ((b * sw + a) * Cp) * elem, the data channels at c_front.
//                         When the unit holds any padded element (a pad row or column, or padded channels) the
//                         entry is zeroed first by one iDMA write (noc.async_write_zeros, no source buffer), and the
//                         data is read over it. Data: per data row b and per position j, the data positions
//                         a0 <= a < a1 are input pages ((n * H + y - top) * W + x - left); with unpadded channels and
//                         pages contiguous in one shard (page = C * elem) one read carries the run, else one read a
//                         page.
//
// Dealing: thread p of R takes this cluster's units p, p + R, ... (one entry each); R = W, so on the STRIDED ring
// every entry of reader p goes to writer p, which takes the same units.
//
// Explicit sync (the host lists cb_cl_rows in disable_dfb_implicit_sync_for): an entry is assembled from many
// transfers, at most max_in_flight of them outstanding (the simulator's cap on waiting NoC commands).
// Every read carries this hart's user transaction id; the zeros are overlay iDMA transfers on Quasar
// (no alignment, the write command buffer borrowed until write_zeros_l1_barrier: this kernel issues no NoC write).
//
// Raw dataflow API: no kernel-library helper reads pages at element offsets into an assembled row block.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t R = get_arg(args::reader_threads);

    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t in_c = get_arg(args::in_channels);
    constexpr uint32_t top = get_arg(args::pad_top);
    constexpr uint32_t left = get_arg(args::pad_left);
    constexpr uint32_t cp = get_arg(args::cp);
    constexpr uint32_t c_front = get_arg(args::c_front);
    constexpr uint32_t sh = get_arg(args::stride_h);
    constexpr uint32_t sw = get_arg(args::stride_w);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr uint32_t row_bytes = get_arg(args::out_row_bytes);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    constexpr uint32_t j_block = get_arg(args::j_block);
    constexpr uint32_t num_jb = get_arg(args::num_j_blocks);
    constexpr uint32_t page_data = in_c * elem;  // the bytes of one input page that hold data
    constexpr bool channels_padded = cp > in_c;
    constexpr uint32_t max_in_flight = get_arg(args::max_in_flight);  // reads before a barrier (simulator NIU cap)

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::reader_trid_base) + thread};
    DataflowBuffer ring(dfb::rows);
    Noc noc;
    const auto acc = TensorAccessor(tensor::input);
    // Runs of pages are read whole only where pages sit back to back (a shard of pages of exactly C elements).
    const bool runs = !channels_padded && acc.contiguous_page_stride() == 1 && acc.get_aligned_page_size() == page_data;

    uint32_t in_flight = 0;
    for (uint32_t local = thread; local < num_units; local += R) {
        const uint32_t u = unit_start + local;
        const uint32_t jb = u % num_jb;
        const uint32_t rest = u / num_jb;
        const uint32_t i = rest % out_h;
        const uint32_t n = rest / out_h;
        const uint32_t j0 = jb * j_block;
        const uint32_t jc = min_u32(j_block, out_w - j0);
        const uint32_t y0 = i * sh;

        bool pad = channels_padded || j0 * sw < left || (j0 + jc) * sw > left + in_w;
        for (uint32_t b = 0; b < sh; ++b) {
            pad = pad || y0 + b < top || y0 + b >= top + in_h;
        }

        ring.reserve_back(1);
        if (pad) {
            noc.async_write_zeros(ring, jc * row_bytes);
            noc.write_zeros_l1_barrier();
        }
        for (uint32_t b = 0; b < sh; ++b) {
            const uint32_t y = y0 + b;
            if (y < top || y >= top + in_h) {
                continue;  // a pad row: zeros
            }
            const uint32_t page_row = (n * in_h + (y - top)) * in_w;
            for (uint32_t jj = 0; jj < jc; ++jj) {
                const uint32_t x0 = (j0 + jj) * sw;
                const uint32_t a0 = x0 < left ? min_u32(sw, left - x0) : 0;
                const uint32_t a1 = left + in_w > x0 ? min_u32(sw, left + in_w - x0) : 0;
                uint32_t a = a0;
                while (a < a1) {
                    const uint32_t page = page_row + x0 + a - left;
                    const uint32_t cnt = runs ? min_u32(a1 - a, acc.num_contiguous_pages(page, page + (a1 - a))) : 1;
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{}, ring, cnt * page_data, {.noc_addr = acc.get_noc_addr(page)},
                        {.offset_bytes = jj * row_bytes + ((b * sw + a) * cp + c_front) * elem}, txn);
                    a += cnt;
                    if (++in_flight == max_in_flight) {
                        noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                        in_flight = 0;
                    }
                }
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(txn);
        in_flight = 0;
        ring.push_back(1);
    }
    // Hand the hart back with the user id in its tag registers.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
