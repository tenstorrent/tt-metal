// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute writer, TileTransposeInPlace. NEO n's k-th output entry is the transposed tile of slot s = n + C k
// of this cluster's bank b (runtime arg, the host's map of L1 banks to clusters): input page g = b + NB s, a page
// while s < ceil((num_pages - b) / NB); the bank's unused last slot is popped and never written.
//
// W = r C harts: hart w drains every r-th block of NEO w mod C (permute_common.hpp, InPlaceSchedule), NEO n posting
// its blocks to its r tile counters in turn, block j to hart n + C (j mod r). The ring's runtime steps a STRIDED
// producer with fewer threads than its consumer to its next tile counter after each push, as it steps a reader hart
// over its NEOs' counters (permute_common.hpp, Lanes). Two harts a NEO measured faster than one: the writes are the
// call's critical part once nothing is read.
//
// An op is a NEO's block: wait, its writes on the hart's own transaction id, pop. No flush before the pop: the
// output ring holds every block of the cluster (in_place_layout), so no slot is packed twice (a flush before every
// pop measured slower). One barrier at the end.
//   whole (TileTranspose's calls, p[2] = 3): the tile to output page sum_d g_d os_d of g = (g0, g1, g2, g3) over the
//         input page grid.
//   scatter (p[2] != 3: TileSlabTranspose's whole-read calls): TileSlabTranspose's store_m_tiles, 2 face-row writes
//         per valid column, the unit (b1, b2, wt, qt) being the input tile (b1, b2, qt, wt).
//
// Raw dataflow API: no kernel-lib helper expresses a page-index remap or a face-row scatter.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "permute_common.hpp"

void kernel_main() {
    const uint32_t bank = get_arg(args::bank);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t per_neo = get_arg(args::per_neo);
    constexpr uint32_t extra_neos = get_arg(args::extra_neos);
    constexpr uint32_t block = get_arg(args::transpose_block_tiles);
    constexpr uint32_t nb = get_arg(args::num_banks);
    constexpr uint32_t num_pages = get_arg(args::num_pages);
    constexpr uint32_t g1 = get_arg(args::g1), g2 = get_arg(args::g2), g3 = get_arg(args::g3);
    constexpr uint32_t os0 = get_arg(args::os0), os1 = get_arg(args::os1);
    constexpr uint32_t os2 = get_arg(args::os2), os3 = get_arg(args::os3);
    constexpr bool scatter = get_arg(args::scatter);
    // scatter: TileSlabTranspose's writer geometry (permute_program_artifacts.plan_call); unused otherwise.
    constexpr uint32_t ob1 = get_arg(args::ob1), ob2 = get_arg(args::ob2), ow = get_arg(args::ow);
    constexpr uint32_t oshb1 = get_arg(args::oshb1), oshb2 = get_arg(args::oshb2);
    constexpr uint32_t out_row_src = get_arg(args::out_row_src), s_w = get_arg(args::s_w);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t faces_per_row = get_arg(args::faces_per_row);
    constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
    constexpr auto face_off = permute::face_row_offset<
        get_arg(args::face_rows), faces_per_row, get_arg(args::face_bytes), face_row_bytes>;
    static_assert(W % C == 0, "TileTransposeInPlace: the writer harts are a multiple of the NEOs");
    constexpr uint32_t r = W / C;

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::writer_trid_base) + thread};
    DataflowBuffer ring(dfb::writer_in);
    Noc noc;
    const auto acc = TensorAccessor(tensor::output);
    const uint32_t entry = ring.get_entry_size();
    const uint32_t stride = ring.get_stride_size();
    const uint32_t count = (num_pages - bank + nb - 1) / nb;  // this bank's pages

    // Entry i of the current op holds the transposed tile of this bank's slot s.
    auto put = [&](uint32_t i, uint32_t s) {
        if (s >= count) {
            return;  // the bank's unused last slot
        }
        uint32_t g = bank + s * nb;
        const uint32_t c3 = g % g3;
        g /= g3;
        const uint32_t c2 = g % g2;
        g /= g2;
        const uint32_t c1 = g % g1;
        const uint32_t c0 = g / g1;
        if constexpr (scatter) {
            // Unit (b1, b2, wt, qt) = (c0, c1, c3, c2); transposed row c is output row w = 32 wt + c, at row
            // (H coordinate % 32) of its output tile.
            const uint32_t base = (c0 >> oshb1) * ob1 + (c1 >> oshb2) * ob2 + c2;
            const uint32_t row_out = (out_row_src == 1 ? c0 : c1) % tile_rows;
            const uint32_t w0 = c3 * tile_rows;
            const uint32_t valid = permute::min_u32(tile_rows, s_w - w0);
            for (uint32_t c = 0; c < valid; ++c) {
                for (uint32_t f = 0; f < faces_per_row; ++f) {
                    noc.async_write<NocOptions::TXN_ID>(
                        ring, acc, face_row_bytes, {.offset_bytes = i * stride + face_off(c, f)},
                        {.page_id = base + (w0 + c) * ow, .offset_bytes = face_off(row_out, f)}, txn);
                }
            }
        } else {
            noc.async_write<NocOptions::TXN_ID>(
                ring, acc, entry, {.offset_bytes = i * stride}, {.page_id = c0 * os0 + c1 * os1 + c2 * os2 + c3 * os3},
                txn);
        }
    };

    const uint32_t n = thread % C;
    const permute::InPlaceSchedule<per_neo, extra_neos, block> sched(n);
    for (uint32_t j = thread / C; j < sched.blocks; j += r) {
        const uint32_t m = sched.size(j);
        ring.wait_front(m);
        for (uint32_t i = 0; i < m; ++i) {
            put(i, n + C * (j * block + i));
        }
        ring.pop_front(m);
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // every write landed before the kernel ends
    noc_async_write_set_trid(0, noc.get_noc_id());  // hand the hart back with the user id in its tag register
}
