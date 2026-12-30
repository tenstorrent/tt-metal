// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar softmax reader: R DM harts feed C NEOs through the STRIDED dfb::in ring.
//
// Ring geometry (host): dfb::in has R producers and C consumers, so producer hart p owns entries p, p+R, ...
// and its k-th push lands with consumer (p + (k mod C/R) * R). Hart p therefore feeds NEOs p, p+R, ... in
// strict rotation, one tile each, and keeps those NEOs' streams in lock-step. The host deals rows in groups of
// C, so NCHt is a multiple of C and NEO t's round-k row is row_start + k*C + t.
//
// Per row: tiles 0..Nt-1, streamed `passes` times: once per compute stage that consumes the input (see the
// compute kernels: 3 or 2 for the streamed kernel, 2 or 1 for the staged one).
// SOFTMAX_DIM_H (softmax over dim -2): a "row" is one tile-column instead: row u is column u % Wt of the
// u / Wt-th [Ht, Wt] matrix, and its Nt = Ht tiles are Wt pages apart. The pad mask then marks padded rows.
// MASK_PADDED_DATA (softmax dim not tile-aligned): the padded tile Nt-1 is streamed first in every pass, then
// tiles 0..Nt-2, so the compute can mask it before a pass's reduction starts. One pad-mask tile per NEO goes
// through dfb::mask (explicit sync, like the scaler).
//
// dfb::in uses DFB implicit sync (noc.async_read<TXN_ID>, DM0 ISR posts credits in half-window batches);
// the reduce-scaler and pad-mask tiles are filled by the RISC and pushed explicitly, so the host opts them out
// of implicit sync.
//
// Compile-time args: Nt, Wt, compute_threads, num_pad, passes   Runtime args: row_start, NCHt
// Defines: MASK_PADDED_DATA, SOFTMAX_DIM_H

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if defined(MASK_PADDED_DATA) && !defined(SOFTMAX_DIM_H)
#include "ttnn/operations/normalization/softmax/device/kernels/attention/dataflow/mask_padded_tile.hpp"
#endif

// Reduce scaler for a 32x32 bf16 tile: row 0 of every 16x16 face = 1.0, everything else 0 (the layout the
// reduce LLK reads for REDUCE_ROW). The tile is 512 u32 words; a face is 128 words, its row 0 is 8 words.
template <typename DFB>
FORCE_INLINE void generate_reduce_scaler_one(DFB& dfb) {
    dfb.reserve_back(1);
    // Zero the tile with memset, not a store loop through the volatile pointer: a DM hart's single-word L1
    // stores are slow, and nothing computes until this tile is pushed.
    __builtin_memset(reinterpret_cast<void*>(dfb.get_write_ptr()), 0, 512 * sizeof(uint32_t));
    volatile tt_l1_ptr uint32_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb.get_write_ptr());
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t j = 0; j < 8; ++j) {
            ptr[face * 128 + j] = 0x3f803f80u;
        }
    }
    dfb.push_back(1);
}

#if defined(MASK_PADDED_DATA) && defined(SOFTMAX_DIM_H)
// Pad mask for dim -2: column 0 of faces 0 and 2 (the column a column broadcast reads) is 0 on the real rows and
// bf16 -inf on the last num_pad_rows rows; the rest of the tile is left unwritten. Each face row is 8 u32 words,
// and column 0 is the low half of its first word.
template <uint32_t num_pad_rows, typename DFB>
FORCE_INLINE void push_row_pad_mask(DFB& dfb) {
    constexpr uint32_t neg_inf_bf16 = 0xFF80;
    constexpr uint32_t num_real_rows = 32 - num_pad_rows;
    constexpr uint32_t face_words = 16 * 16 / 2;
    dfb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb.get_write_ptr());
    for (uint32_t r = 0; r < 32; ++r) {
        ptr[(r / 16) * 2 * face_words + (r % 16) * 8] = r >= num_real_rows ? neg_inf_bf16 : 0;
    }
    // Read back the last word written so the stores reach L1 before the push.
    (void)ptr[3 * face_words - 8];
    dfb.push_back(1);
}
#endif

void kernel_main() {
    const uint32_t row_start = get_arg(args::row_start);
    const uint32_t NCHt = get_arg(args::NCHt);
    constexpr uint32_t Nt = get_arg(args::Nt);
    constexpr uint32_t C = get_arg(args::compute_threads);
#ifdef SOFTMAX_DIM_H
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t tile_stride = Wt;
    auto first_page = [](uint32_t row) __attribute__((always_inline)) { return (row / Wt) * Nt * Wt + row % Wt; };
#else
    constexpr uint32_t tile_stride = 1;
    auto first_page = [](uint32_t row) __attribute__((always_inline)) { return row * Nt; };
#endif
    constexpr uint32_t passes = get_arg(args::passes);

    const uint32_t p = get_my_thread_id();
    const uint32_t R = get_num_threads();
    const uint32_t group = C / R;  // NEOs fed by this hart: p, p+R, ...
    // Every NEO has a row of its own in every round (NCHt is a multiple of C).
    const uint32_t rounds = NCHt / C;

    Noc noc;
    const auto in_acc = TensorAccessor(tensor::input);
    DataflowBuffer in(dfb::in);
    DataflowBuffer scaler(dfb::scaler);

    // Row of NEO t in round k.
    auto row_of = [&](uint32_t t, uint32_t k) __attribute__((always_inline)) { return row_start + k * C + t; };

    // One scaler tile per NEO in this hart's group (explicit sync, pushed in rotation order).
    for (uint32_t j = 0; j < group; ++j) {
        generate_reduce_scaler_one(scaler);
    }
#ifdef MASK_PADDED_DATA
    constexpr uint32_t num_pad = get_arg(args::num_pad);
    static_assert(num_pad > 0 && num_pad < 32, "bad pad count");
    DataflowBuffer mask(dfb::mask);
    for (uint32_t j = 0; j < group; ++j) {
#ifdef SOFTMAX_DIM_H
        push_row_pad_mask<num_pad>(mask);
#else
        // Row 0 of faces 0 and 1 only: 0 on the real columns, bf16 -inf on the padded ones. The row broadcast
        // only uses row 0 of faces 0 and 1, so the rest of the tile is left unwritten.
        push_mask_padded_tile<num_pad, 32 * 32, /*first_row_only=*/true>(mask);
#endif
    }
    // Stream position w -> tile: the padded tile first, then the rest in order.
    auto tile_of = [](uint32_t w) __attribute__((always_inline)) { return w == 0 ? Nt - 1 : w - 1; };
#else
    auto tile_of = [](uint32_t w) __attribute__((always_inline)) { return w; };
#endif

    for (uint32_t k = 0; k < rounds; ++k) {
        for (uint32_t pass = 0; pass < passes; ++pass) {
            for (uint32_t w = 0; w < Nt; ++w) {
                for (uint32_t j = 0; j < group; ++j) {
                    noc.async_read<NocOptions::TXN_ID>(
                        in_acc, in, {.page_id = first_page(row_of(p + j * R, k)) + tile_of(w) * tile_stride}, {});
                }
            }
        }
    }

    // No finish() calls: each ~DataflowBuffer() (reverse declaration order) tops up a partial ISR batch
    // and drains the ring. The host sizes the window so no ring ever ends on a partial batch.
}
