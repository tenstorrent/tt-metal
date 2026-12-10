// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold writer, regime ChannelsLastSlots. Hart w serves NEO w alone (W = C), so each of its
// waits depends on one NEO only.
//
//   compact_channel_rows  per unit (n, i-block), per region (y_local, a): the NEO's cb_st entry holds channel c of
//                         the region's positions as row c (F * 32 positions, F * 64 B), rows 0..C-1 valid: one local
//                         NoC write of those C rows (C * F * 64 B, contiguous) into the unit's cb_b_rows entry at row
//                         f = (y_local * sw + a) * Cp + c_front. Regions past the image (y >= Hp) are not copied
//                         (their rows f become output row-groups i >= H'). One barrier, then the B entry is pushed.
//   store_output_rows     per output row-group i_local < I_u and position tile t = e * Wq + q: one cb_out entry of 32
//                         result rows j = q * 32 V + V * jh + e (jh < 32) of C' elements. Pages p = (n H' + i) W' + j
//                         step by V = the DRAM bank count, so the entry's valid rows (j < W') are consecutive pages of
//                         one bank: one write of the run. Rows i >= H' are not written.
//
// Explicit sync (cb_st, cb_b_rows and cb_out in disable_dfb_implicit_sync_for): every transfer carries this hart's
// user transaction id; a flush before each pop, a barrier before the B entry is pushed and at the kernel's end.
//
// Raw dataflow API: no kernel-library helper copies rows between two rings or writes a bank run from a ring.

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
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    static_assert(W == C, "one writer hart per NEO");

    constexpr uint32_t sh = get_arg(args::stride_h);
    constexpr uint32_t sw = get_arg(args::stride_w);
    constexpr uint32_t in_c = get_arg(args::in_channels);
    constexpr uint32_t cp = get_arg(args::cp);
    constexpr uint32_t c_front = get_arg(args::c_front);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    constexpr uint32_t Y = I_u * sh;
    constexpr uint32_t V = get_arg(args::deinterleave);
    constexpr uint32_t Wq = get_arg(args::chunks);
    constexpr uint32_t F = get_arg(args::region_tiles);
    constexpr uint32_t row_bytes = get_arg(args::out_row_bytes);  // C' * elem: one result row, one page
    constexpr uint32_t st_row_bytes = get_arg(args::st_row_bytes);  // F * 32 * elem: one row of a cb_st entry
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t padded_h = out_h * sh;

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::writer_trid_base) + thread};
    DataflowBuffer st_rows(dfb::st_rows);
    DataflowBuffer b_rows(dfb::b_rows);
    DataflowBuffer out(dfb::out);
    Noc noc;
    const auto acc = TensorAccessor(tensor::output);
    const uint32_t me_x = my_x[noc.get_noc_id()];
    const uint32_t me_y = my_y[noc.get_noc_id()];

    const uint32_t rounds = (num_units + C - 1) / C;
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t local = round * C + thread;
        const uint32_t u = unit_start + (local < num_units ? local : round * C);
        const uint32_t n = u / num_ib;
        const uint32_t ib = u % num_ib;
        const uint32_t y0 = ib * I_u * sh;

        // compact_channel_rows
        b_rows.reserve_back(1);
        const uint32_t b_base = b_rows.get_write_ptr();
        for (uint32_t y_local = 0; y_local < Y; ++y_local) {
            for (uint32_t a = 0; a < sw; ++a) {
                st_rows.wait_front(1);
                if (y0 + y_local < padded_h) {
                    const uint32_t f = (y_local * sw + a) * cp + c_front;
                    noc.async_write<NocOptions::TXN_ID>(
                        st_rows, UnicastEndpoint{}, in_c * st_row_bytes, {.offset_bytes = 0},
                        {.noc_x = me_x, .noc_y = me_y, .addr = b_base + f * st_row_bytes}, txn);
                    noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
                }
                st_rows.pop_front(1);
            }
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // the B entry's rows have landed
        b_rows.push_back(1);

        // store_output_rows
        for (uint32_t i_local = 0; i_local < I_u; ++i_local) {
            const uint32_t i = ib * I_u + i_local;
            for (uint32_t t = 0; t < F; ++t) {
                const uint32_t e = t / Wq, q = t % Wq;
                const uint32_t j0 = q * tile_rows * V + e;
                out.wait_front(1);
                if (i < out_h && j0 < out_w) {
                    const uint32_t cnt = min_u32(tile_rows, (out_w - j0 + V - 1) / V);
                    const uint32_t p0 = (n * out_h + i) * out_w + j0;
                    noc.async_write<NocOptions::TXN_ID>(
                        out, PrecomposedUnicastEndpoint{}, cnt * row_bytes, {.offset_bytes = 0},
                        {.noc_addr = acc.get_noc_addr(p0)}, txn);
                    noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
                }
                out.pop_front(1);
            }
        }
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // every write landed before the kernel ends
    noc_async_write_set_trid(0, noc.get_noc_id());
}
