// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold reader, regime ChannelsLastSlots: a channels-last input [N, H, W, C] interleaved in
// DRAM over nb banks, each page (one position, C elements) in a 64-B slot, and sw = nb.
//
//   load_rows    per unit (n, i-block) and block of k padded rows (y_local = y_b * k ... + k - 1): one cb_slots entry
//                of k * sw regions (row y_local, stride column a), region rho = row * sw + a of F * 32 slot rows of
//                64 B, row j holding padded position (y, x) = (i0 * sh + y_local, j * sw + a). The input pages of
//                image row y with x = j * sw + a are x_in = x - left = r, r + nb, r + 2 nb, ...
//                (r = (a - left) mod sw): every nb-th page of the row, so all in one bank and back to back there.
//                One read of the bank run lands them as rows j_first, j_first + 1, ... (one transfer an
//                (image row, bank)); the entry's k * sw reads are in flight together, one barrier before the push.
//                A pad region (y < top or y >= top + H) is one iDMA zero write. Rows j of pad positions
//                (x < left, x >= left + W) are the same rows of every entry (region rho always holds the same a), so
//                they are zeroed once, by zeroing the whole entry on its first lap. Rows past W' and regions past Hp
//                keep stale bytes: they become result rows j >= W' or i >= H', never written.
//
// Dealing (STRIDED ring, R harts, C NEOs): hart p feeds NEOs p, p + R, ... one region each in strict rotation;
// every NEO runs `rounds` units; a NEO without a unit in the last round recomputes the round's first unit.
//
// Explicit sync (cb_slots in disable_dfb_implicit_sync_for): an entry is k * sw reads plus zero writes. Every read
// carries this hart's user transaction id; the zeros are overlay iDMA transfers on Quasar (this kernel issues no
// NoC write, so nothing else uses the write command buffer they borrow).
//
// Raw dataflow API: no kernel-library helper reads a bank run of pages into rows of a ring entry.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / R;  // NEOs this hart feeds
    static_assert(group >= 1 && group * R == C, "R must divide C");

    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t top = get_arg(args::pad_top);
    constexpr uint32_t left = get_arg(args::pad_left);
    constexpr uint32_t sh = get_arg(args::stride_h);
    constexpr uint32_t sw = get_arg(args::stride_w);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    constexpr uint32_t Y = I_u * sh;
    constexpr uint32_t slot_bytes = get_arg(args::slot_bytes);  // one slot row: the input's aligned page
    constexpr uint32_t region_bytes = get_arg(args::region_bytes);
    constexpr uint32_t k = get_arg(args::rows_per_entry);  // padded rows a cb_slots entry
    constexpr uint32_t depth = get_arg(args::slot_depth);  // cb_slots entries per NEO
    static_assert(Y % k == 0, "a unit is whole entries");
    constexpr uint32_t entry_bytes = k * sw * region_bytes;

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::reader_trid_base) + thread};
    DataflowBuffer slots(dfb::slots);
    Noc noc;
    const auto acc = TensorAccessor(tensor::input);
    const uint32_t nb = acc.contiguous_page_stride();  // the bank count: every nb-th page is the next of its bank

    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster
    uint32_t lap = 0;                                 // entries pushed to each NEO of this hart so far
    for (uint32_t round = 0; round < rounds; ++round) {
        uint32_t n_of[group], y0_of[group];
        for (uint32_t g = 0; g < group; ++g) {
            const uint32_t local = round * C + thread + g * R;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            n_of[g] = u / num_ib;
            y0_of[g] = (u % num_ib) * I_u * sh;
        }
        for (uint32_t yb = 0; yb < Y; yb += k) {
            for (uint32_t g = 0; g < group; ++g) {
                slots.reserve_back(1);
                if (lap < depth) {  // first lap of the entry: its pad-position rows
                    noc.async_write_zeros(slots, entry_bytes);
                    noc.write_zeros_l1_barrier();
                }
                bool zeros = false;
                for (uint32_t row = 0; row < k; ++row) {
                    const uint32_t y = y0_of[g] + yb + row;
                    const bool pad_row = y < top || (y >= top + in_h && y < out_h * sh);
                    for (uint32_t a = 0; a < sw; ++a) {
                        const uint32_t base = (row * sw + a) * region_bytes;
                        if (pad_row) {
                            noc.async_write_zeros(slots, region_bytes, {.offset_bytes = base});
                            zeros = true;
                            continue;
                        }
                        // The bank run of this stride column: x_in = r, r + nb, ...; its first position j_first.
                        const uint32_t r = (a + sw * left - left) % sw;  // (a - left) mod sw, sw = nb
                        const uint32_t count = r < in_w ? (in_w - r + nb - 1) / nb : 0;
                        if (y < top + in_h && count) {
                            const uint32_t j_first = (r + left) / sw;
                            const uint32_t page = (n_of[g] * in_h + (y - top)) * in_w + r;
                            noc.async_read<NocOptions::TXN_ID>(
                                PrecomposedUnicastEndpoint{}, slots, count * slot_bytes,
                                {.noc_addr = acc.get_noc_addr(page)}, {.offset_bytes = base + j_first * slot_bytes},
                                txn);
                        }
                    }
                }
                if (zeros) {
                    noc.write_zeros_l1_barrier();
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                slots.push_back(1);
            }
            ++lap;
        }
    }
    // Hand the hart back with the user id in its tag registers.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
