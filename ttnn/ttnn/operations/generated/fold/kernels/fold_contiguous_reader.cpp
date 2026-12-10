// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold reader, regimes ContiguousStripe and LocalStripes: TripleTranspose's
// reader with each stripe read as whole runs of input rows.
//
//   load_stripe     per (unit, real channel): one stripe entry of 32 rows x W elements at the input's own row pitch
//                   (W * elem; W % 32 = 0, so the entry is W / 32 tiles), in input x coordinates: no pad columns
//                   (stage A packs X_c at x-row offset `left`, stage B's pad x-rows are zero). Stripe row rr is
//                   padded row y_p = ib * I_u * sh + rr, rr < Y_valid:
//                     pad rows [0, rs) and [re, Y_valid)  one zero write each run (iDMA)
//                     data rows [rs, re)                  one read per run of input pages contiguous in one shard
//                                                         (one, or two where the stripe straddles a shard), landing
//                                                         row for row since page pitch = stripe pitch; one read a row
//                                                         when the input's pages are not contiguous (interleaved)
//                   Rows >= Y_valid keep stale bytes: they become result rows i >= H', never written.
//   LocalStripes    a stripe whose Y_valid rows are all data rows (no pad row), all in this core's shard, pages
//                   [shard_first, shard_first + shard_pages) (runtime args from the host's shard geometry), with its
//                   32-row tile window inside the shard's allocation, is read in place by the NEO (fold_compute.cpp):
//                   this hart pushes a TOKEN entry for it (reserve + push, no transfer), so the STRIDED dealing of
//                   cb_stripe_rows stays aligned. Per NEO the tokens go first, then the copies, channels ascending in
//                   each; the NEO consumes them in that order after its in-place channels.
//
// Dealing, explicit sync, transaction ids and the tag hand-back: as fold_reader.cpp. No zero tile: the NEO makes its
// own in DEST, so the hart's first transfer is its first stripe.
//
// One read a run where TripleTranspose's reader issues one a row: on ResNet-50's stem at batch 16 the busiest reader
// hart issues about 12 transfers instead of 196.
//
// Raw dataflow API: no kernel-library helper reads runs of rows into an assembled stripe.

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
    [[maybe_unused]] const uint32_t shard_first = get_arg(args::shard_first);  // LocalStripes: this core's shard
    [[maybe_unused]] const uint32_t shard_pages = get_arg(args::shard_pages);  // (0: no in-place stripe here)
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / R;  // NEOs this hart feeds
    static_assert(group >= 1 && group * R == C, "R must divide C");

    constexpr uint32_t in_channels = get_arg(args::in_channels);
    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t top = get_arg(args::pad_top);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t sh = get_arg(args::stride_h);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    constexpr uint32_t row_bytes = get_arg(args::in_row_bytes);  // stripe row pitch = input row
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    static_assert(I_u * sh <= tile_rows, "a stripe is at most one tile height of padded rows");
    static_assert(get_arg(args::num_j_blocks) == 1, "ContiguousStripe reads whole input rows: one j-block");
    constexpr bool in_place = get_arg(args::in_place) != 0;                  // LocalStripes
    [[maybe_unused]] constexpr uint32_t shard_alloc = get_arg(args::shard_alloc_rows);  // rows a shard's allocation
    // Pad rows in place: a stripe with pad rows is in place too, its window up to pad_margin rows below
    [[maybe_unused]] constexpr bool pad_in_place = get_arg(args::pad_in_place) != 0;
    [[maybe_unused]] constexpr uint32_t pad_margin = get_arg(args::pad_margin_rows);
    static_assert(!in_place || in_channels <= 32, "LocalStripes: a channel mask is 32 bits");

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::reader_trid_base) + thread};
    DataflowBuffer stripe(dfb::stripe_rows);
    Noc noc;
    const auto acc = TensorAccessor(tensor::input);
    // A run of pages lands as one transfer only when consecutive page ids are consecutive at the stripe's pitch.
    const bool runs = acc.contiguous_page_stride() == 1 && acc.get_aligned_page_size() == row_bytes;

    const uint32_t rounds = (num_units + C - 1) / C;
    for (uint32_t round = 0; round < rounds; ++round) {
        uint32_t page_base[group], y0[group], y_valid[group];
        [[maybe_unused]] uint32_t order[group][in_channels];  // LocalStripes: the channel of each of the NEO's entries
        [[maybe_unused]] uint32_t local_mask[group];          // LocalStripes: bit c, channel c read in place (a token)
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t local = round * C + thread + j * R;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            const uint32_t ib = u % num_ib;
            const uint32_t n = u / num_ib;
            const uint32_t i0 = ib * I_u;
            page_base[j] = n * in_channels * in_h;
            y0[j] = i0 * sh;
            y_valid[j] = min_u32(I_u, out_h - i0) * sh;
            if constexpr (in_place) {
                // the compute kernel's own test: the data rows [rs, re) inside this core's shard, the 32-row tile
                // window (from rs rows before the first data row) at most pad_margin rows below the shard and inside
                // its allocation (rows past Y_valid are read and never become a result element); without
                // pad_in_place a stripe with a pad row is copied
                local_mask[j] = 0;
                const uint32_t rs = pad_in_place && y0[j] < top ? min_u32(top - y0[j], y_valid[j]) : 0;
                const uint32_t re_data = top + in_h > y0[j] ? min_u32(top + in_h - y0[j], y_valid[j]) : 0;
                const uint32_t re = !pad_in_place ? y_valid[j] : max_u32(re_data, rs);
                if ((pad_in_place || (y0[j] >= top && y0[j] + y_valid[j] <= top + in_h)) && re > rs) {
                    for (uint32_t c = 0; c < in_channels; ++c) {
                        const uint32_t first = page_base[j] + c * in_h + (y0[j] + rs - top);
                        const int32_t w = static_cast<int32_t>(first - rs) - static_cast<int32_t>(shard_first);
                        if (first >= shard_first && first + (re - rs) <= shard_first + shard_pages &&
                            w + static_cast<int32_t>(pad_margin) >= 0 &&
                            w + static_cast<int32_t>(tile_rows) <= static_cast<int32_t>(shard_alloc)) {
                            local_mask[j] |= 1u << c;
                        }
                    }
                }
                uint32_t k = 0;  // the tokens first, then the copies; channels ascending in each
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    const uint32_t kind = 1 - pass;  // 1: in place (a token)
                    for (uint32_t c = 0; c < in_channels; ++c) {
                        if (((local_mask[j] >> c) & 1u) == kind) {
                            order[j][k++] = c;
                        }
                    }
                }
            }
        }
        for (uint32_t e = 0; e < in_channels; ++e) {
            for (uint32_t j = 0; j < group; ++j) {
                uint32_t c = e;
                if constexpr (in_place) {
                    c = order[j][e];
                    if (local_mask[j] & (1u << c)) {
                        stripe.reserve_back(1);
                        stripe.push_back(1);  // token: the NEO reads this stripe in place
                        continue;
                    }
                }
                // Data rows [rs, re) of the stripe; pad rows [0, rs) and [re, y_valid).
                const uint32_t rs = min_u32(top > y0[j] ? top - y0[j] : 0, y_valid[j]);
                const uint32_t re = max_u32(rs, min_u32(top + in_h > y0[j] ? top + in_h - y0[j] : 0, y_valid[j]));
                const uint32_t page_c = page_base[j] + c * in_h;

                stripe.reserve_back(1);
                bool zeros = false;
                if (rs) {
                    noc.async_write_zeros(stripe, rs * row_bytes);
                    zeros = true;
                }
                if (re < y_valid[j]) {
                    noc.async_write_zeros(stripe, (y_valid[j] - re) * row_bytes, {.offset_bytes = re * row_bytes});
                    zeros = true;
                }
                uint32_t r = rs;
                const uint32_t page_end = page_c + (y0[j] + re - top);
                while (r < re) {
                    const uint32_t page = page_c + (y0[j] + r - top);
                    const uint32_t cnt = runs ? acc.num_contiguous_pages(page, page_end) : 1;
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{}, stripe, cnt * row_bytes, {.noc_addr = acc.get_noc_addr(page)},
                        {.offset_bytes = r * row_bytes}, txn);
                    r += cnt;
                }
                if (zeros) {
                    noc.write_zeros_l1_barrier();
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                stripe.push_back(1);
            }
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
