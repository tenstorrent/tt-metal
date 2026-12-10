// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold reader, regime TripleTranspose: it loads the stripes the NEOs regroup.
//
//   load_stripe     per (unit, real channel): one stripe entry of 32 rows x stripe_tiles * 32 padded columns.
//                   Stripe row rr is padded row y_p = ib * I_u * sh + rr, stripe column x is padded column
//                   x0 + x (x0 = jb * stripe_cols). For rr < Y_valid:
//                     pad row (y_p < top or >= top + H)  one zero write of the row
//                     data row                           one remote read of the input row's data columns through
//                                                        the input accessor (page (n * C + c) * H + y_p - top),
//                                                        placed at stripe column left - x0 (1-B NoC alignment on
//                                                        Quasar), and with several j-blocks the row's pad columns
//                                                        zeroed by one zero write on each side
//                   With one j-block the pad columns never change, so the whole slot is zeroed on its first
//                   STRIPE_DEPTH laps and only data and pad rows are written after. Rows >= Y_valid and columns
//                   >= Wp keep stale bytes: they become result rows i >= H' or positions j >= W', never written.
//
// Dealing (STRIDED ring, R harts, C NEOs): hart p feeds NEOs p, p + R, ... one stripe each in strict rotation.
// Every NEO runs `rounds` units; a NEO left without a unit in the last round gets the round's first unit again
// (its result is written twice, the same bytes), as the compute kernel and the writer assume.
//
// Explicit sync (the host lists both rings in disable_dfb_implicit_sync_for): an entry is assembled from many
// transfers. Every NoC read carries this hart's user transaction id (reader_trid_base + p). The zeros are overlay
// iDMA transfers on Quasar (api/dataflow/noc.h, async_write_zeros: no alignment required, the write command buffer
// borrowed until write_zeros_l1_barrier; this kernel issues no NoC write, so nothing else uses it).
//
// Raw dataflow API: no kernel-library helper reads row pieces at a column offset into an assembled stripe.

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
constexpr uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }
}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    // The plan's counts, not get_num_threads(): were a thread not to run, its units would be missing.
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / R;  // NEOs this hart feeds
    static_assert(group >= 1 && group * R == C, "R must divide C");

    constexpr uint32_t in_channels = get_arg(args::in_channels);
    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t top = get_arg(args::pad_top);
    constexpr uint32_t left = get_arg(args::pad_left);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t sh = get_arg(args::stride_h);
    constexpr uint32_t sw = get_arg(args::stride_w);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    constexpr uint32_t num_jb = get_arg(args::num_j_blocks);
    constexpr uint32_t stripe_tiles = get_arg(args::stripe_tiles);
    constexpr uint32_t stripe_row_bytes = get_arg(args::stripe_row_bytes);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t stripe_depth = get_arg(args::stripe_depth);
    constexpr bool zero_cols_per_row = get_arg(args::zero_cols_per_row);
    constexpr uint32_t stripe_cols = stripe_tiles * tile_rows;  // padded columns of one stripe
    constexpr uint32_t stripe_bytes = stripe_tiles * tile_bytes;
    constexpr uint32_t padded_w = get_arg(args::padded_w);  // Wp = W' * sw
    static_assert(I_u * sh <= tile_rows, "a stripe is at most one tile height of padded rows");

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::reader_trid_base) + thread};
    DataflowBuffer stripe(dfb::stripe_rows);
    Noc noc;
    const auto acc = TensorAccessor(tensor::input);
    const uint32_t page_bytes = acc.get_aligned_page_size();
    static_assert(in_w * elem <= NOC_MAX_BURST_SIZE, "an input row is one NoC packet (stateful one-packet reads)");

    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster
    uint32_t lap = 0;                                 // stripes pushed to each NEO of this hart so far
    for (uint32_t round = 0; round < rounds; ++round) {
        uint32_t page_base[group], y0[group], y_valid[group], x0[group];
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t local = round * C + thread + j * R;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            const uint32_t jb = u % num_jb;
            const uint32_t rest = u / num_jb;
            const uint32_t ib = rest % num_ib;
            const uint32_t n = rest / num_ib;
            const uint32_t i0 = ib * I_u;
            page_base[j] = n * in_channels * in_h;
            y0[j] = i0 * sh;
            y_valid[j] = min_u32(I_u, out_h - i0) * sh;
            x0[j] = jb * stripe_cols;
        }
        for (uint32_t c = 0; c < in_channels; ++c) {
            for (uint32_t j = 0; j < group; ++j) {
                // The data columns of this stripe, as padded columns, and the pad columns around them.
                const uint32_t xs = max_u32(left, x0[j]);
                const uint32_t xe = min_u32(left + in_w, x0[j] + stripe_cols);
                const uint32_t data_bytes = xs < xe ? (xe - xs) * elem : 0;
                const uint32_t zl_bytes = (min_u32(left, x0[j] + stripe_cols) > x0[j])
                                              ? (min_u32(left, x0[j] + stripe_cols) - x0[j]) * elem
                                              : 0;
                const uint32_t zr_from = max_u32(left + in_w, x0[j]);
                const uint32_t zr_to = min_u32(padded_w, x0[j] + stripe_cols);
                const uint32_t zr_bytes = zr_to > zr_from ? (zr_to - zr_from) * elem : 0;
                const uint32_t page_c = page_base[j] + c * in_h;

                stripe.reserve_back(1);
                if constexpr (!zero_cols_per_row) {
                    if (lap < stripe_depth) {  // first lap of the slot: its pad columns, once
                        noc.async_write_zeros(stripe, stripe_bytes);
                        noc.write_zeros_l1_barrier();
                    }
                }
                bool zeros = false;
                uint32_t run_left = 0;  // input rows left in the current run of contiguous pages
                uint64_t src = 0;       // NoC address of the next data row's first data column
                for (uint32_t rr = 0; rr < y_valid[j]; ++rr) {
                    const uint32_t yp = y0[j] + rr;
                    const uint32_t row = rr * stripe_row_bytes;
                    if (yp < top || yp >= top + in_h) {
                        noc.async_write_zeros(stripe, stripe_row_bytes, {.offset_bytes = row});
                        zeros = true;
                        continue;
                    }
                    if (data_bytes) {
                        // Rows of one channel are consecutive pages: within a run of pages contiguous in one
                        // shard, the address steps by the page and the read reuses the command state (same
                        // core, same size); one accessor lookup and one state setup a run.
                        if (run_left == 0) {
                            const uint32_t page = page_c + (yp - top);
                            const uint32_t data_end = y0[j] + y_valid[j] < top + in_h ? y0[j] + y_valid[j] : top + in_h;
                            run_left = acc.contiguous_page_stride() == 1
                                           ? acc.num_contiguous_pages(page, page_c + (data_end - top))
                                           : 1;
                            src = acc.get_noc_addr(page, (xs - left) * elem);
                            noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                                PrecomposedUnicastEndpoint{}, data_bytes, {.noc_addr = src}, txn);
                        }
                        noc.async_read_with_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                            PrecomposedUnicastEndpoint{}, stripe, data_bytes, {.noc_addr = src},
                            {.offset_bytes = row + (xs - x0[j]) * elem}, txn);
                        src += page_bytes;
                        --run_left;
                    }
                    if constexpr (zero_cols_per_row) {
                        if (zl_bytes) {
                            noc.async_write_zeros(stripe, zl_bytes, {.offset_bytes = row});
                            zeros = true;
                        }
                        if (zr_bytes) {
                            noc.async_write_zeros(stripe, zr_bytes, {.offset_bytes = row + (zr_from - x0[j]) * elem});
                            zeros = true;
                        }
                    }
                }
                if (zeros) {
                    noc.write_zeros_l1_barrier();
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                stripe.push_back(1);
            }
            ++lap;
        }
    }
    // Hand the hart back with the user id in its tag registers.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
