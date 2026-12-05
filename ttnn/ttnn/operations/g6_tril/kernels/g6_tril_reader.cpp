// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tril reader (NCRISC, NoC0). Regime store_route (op_design.md):
//   load_block         : block_tiles async page reads of the core's nonzero-list range, ONE barrier
//   mask_partial_block : zero the c - r > t positions of partial tiles in L1: all-zero faces by a
//                        NoC write from MEM_ZEROS_BASE (CT switch mask_face_noc_zero), partial faces
//                        by RISC stores over each face row's dropped tail
//   push               : one cb_push_back(block_tiles) per block (nominal; ring-wrap invariant)
// Zero tiles are never read (rule 1). Raw dataflow for the page reads: no kernel_lib helper wraps
// an interleaved-page block read (op_design.md "Helpers considered and rejected").

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_tril_common.hpp"

using namespace g6tril;

// Zero word column j (bf16 columns 2j, 2j+1) of rows [0, n) of one face: straight-line u32 stores at
// a 32 B row stride, entered by a fall-through switch (RISC L1 stores are ~1.6 cycles each unrolled,
// ~3.3 in a counted loop, so one dispatch per word column instead of one per row or per store).
FORCE_INLINE void zero_face_word_column(volatile tt_l1_ptr uint32_t* col, uint32_t n) {
    static_assert(FACE_DIM == 16, "one face is sixteen rows of eight u32 words");
    constexpr uint32_t S = FACE_DIM / 2;  // u32 words per face row
    switch (n) {
        case 16: col[15 * S] = 0; [[fallthrough]];
        case 15: col[14 * S] = 0; [[fallthrough]];
        case 14: col[13 * S] = 0; [[fallthrough]];
        case 13: col[12 * S] = 0; [[fallthrough]];
        case 12: col[11 * S] = 0; [[fallthrough]];
        case 11: col[10 * S] = 0; [[fallthrough]];
        case 10: col[9 * S] = 0; [[fallthrough]];
        case 9: col[8 * S] = 0; [[fallthrough]];
        case 8: col[7 * S] = 0; [[fallthrough]];
        case 7: col[6 * S] = 0; [[fallthrough]];
        case 6: col[5 * S] = 0; [[fallthrough]];
        case 5: col[4 * S] = 0; [[fallthrough]];
        case 4: col[3 * S] = 0; [[fallthrough]];
        case 3: col[2 * S] = 0; [[fallthrough]];
        case 2: col[1 * S] = 0; [[fallthrough]];
        case 1: col[0] = 0; [[fallthrough]];
        default: break;
    }
}

// Zero the positions (r, c) with c - r > t of one bf16 tile (face order), per face:
//   kept whole  (every c - r <= t)  : untouched;
//   zero whole  (every c - r >  t)  : one NoC write of MEM_ZEROS_BASE over the face (no RISC stores;
//                                     MASK_FACE_NOC_ZERO) -- the caller barriers before the push;
//   partial                          : RISC stores over the dropped tail of each face row.
// Returns whether a NoC write was issued.
template <bool face_noc_zero>
FORCE_INLINE bool mask_partial_tile(uint32_t tile_addr, int32_t t) {
    constexpr int32_t F = static_cast<int32_t>(FACE_DIM);
    constexpr uint32_t FACE_BYTES = FACE_ELEMS * ELEM_BYTES;
    bool issued = false;
    for (uint32_t f = 0; f < 4; ++f) {
        const int32_t fr = static_cast<int32_t>(f >> 1);
        const int32_t fc = static_cast<int32_t>(f & 1u);
        // Face-local offset: kept iff (cl - rl) <= tf, with cl, rl in [0, 16).
        const int32_t tf = t - fc * F + fr * F;
        if (tf >= F - 1) {
            continue;
        }
        const uint32_t face_addr = tile_addr + f * FACE_BYTES;
        if (face_noc_zero && tf < -(F - 1)) {
            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(face_addr), FACE_BYTES);
            issued = true;
            continue;
        }
        // Partial face, by word column j (columns 2j, 2j+1): column c of row rl is dropped iff
        // rl < c - tf, so rows [0, 2j - tf) drop the whole word and row 2j - tf drops column 2j + 1 only.
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_addr);
        volatile tt_l1_ptr uint16_t* elems = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face_addr);
        for (int32_t j = 0; j < F / 2; ++j) {
            const int32_t n = 2 * j - tf;  // whole-word rows [0, n); row n has only column 2j+1 dropped
            if (n <= 0) {
                if (n == 0) {
                    elems[2 * j + 1] = 0;
                }
                continue;
            }
            zero_face_word_column(words + j, n < F ? static_cast<uint32_t>(n) : FACE_DIM);
            if (n < F) {
                elems[static_cast<uint32_t>(n) * FACE_DIM + 2 * j + 1] = 0;
            }
        }
    }
    return issued;
}

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(COMMON_ARG_ADDR);
    const int32_t d_eff = get_common_arg_val<int32_t>(COMMON_ARG_D_EFF);
    const uint32_t core = get_arg_val<uint32_t>(ARG_CORE_INDEX);

    constexpr auto in_args = TensorAccessorArgs<num_common_ct_args>();
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);

    const Classification cl = classify(d_eff);
    const Range nz = nz_core_range(total_nz(cl), core);
    if (nz.count == 0) {
        return;
    }

    RangeWalk<false> walk(cl, nz, core);
    uint32_t remaining = nz.count;
    while (remaining > 0) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;

        // load_block
        cb_reserve_back(cb_input_tiles, block_tiles);
        const uint32_t base = get_write_ptr(cb_input_tiles);
        const RangeWalk<false> block_start = walk;
        for (uint32_t s = 0; s < extent; ++s) {
            noc_async_read_page(walk.page_id(), in_acc, base + s * tile_bytes);
            walk.next();
        }
        noc_async_read_barrier();

        // mask_partial_block
        RangeWalk<false> mw = block_start;
        bool zero_writes = false;
        for (uint32_t s = 0; s < extent; ++s) {
            const int32_t k = mw.k();
            if (k > cl.k_full_max) {
                zero_writes |= mask_partial_tile<mask_face_noc_zero>(base + s * tile_bytes, cl.d - TILE_DIM_I * k);
            }
            mw.next();
        }

        if (zero_writes) {
            noc_async_write_barrier();  // face zeros landed in the slots before the writer sees them
        }
        cb_push_back(cb_input_tiles, block_tiles);
        remaining -= extent;
    }
}
