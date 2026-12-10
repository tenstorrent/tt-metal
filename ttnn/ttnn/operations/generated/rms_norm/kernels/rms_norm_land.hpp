// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm: the landing of a weight or a bias (rms_norm_weight_reader.cpp describes the forms). A header of its own
// because the rows self-rings program's data-movement kernel (rms_norm_rows_self.cpp) lands gamma with it too.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "local_copy_helpers_dataflow.hpp"

// Lands the Wt pages of a weight or a bias (from page `tile_start` on) in the reserved slots of `ring`, by the form
// the header describes for its layout; the caller waits for the reads (one barrier on `user_txn`).
template <bool tiled, uint32_t page_bytes, uint32_t row_read_bytes, uint32_t stick_landings, bool stick_copies,
          uint32_t Wt, typename Accessor, typename Ring>
void land_affine(Noc& noc, const Accessor& acc, Ring& ring, uint32_t tile_start, uint32_t tile_bytes, uint32_t base) {
    constexpr uint32_t tile_face_bytes = page_bytes / 4;                // tiled: one 16 x 16 face of the page
    constexpr bool whole_page = row_read_bytes >= page_bytes;
    constexpr uint32_t stick_bytes = page_bytes;                   // row-major
    constexpr uint32_t face_row_bytes = stick_bytes / 2;           // 16 values
    constexpr uint32_t face_bytes = 16 * face_row_bytes;          // a 16 x 16 face
    constexpr uint32_t landing_offsets[4] = {
        0, face_bytes - face_row_bytes, 2 * face_bytes, 3 * face_bytes - face_row_bytes};
    static_assert(stick_landings == 2 || stick_landings == 4, "a stick lands in faces 0-1 or in every face");
    constexpr NocOptVals user_txn = {.trid = 0};
    (void)base;  // the region's address, for the local copies of the stick_copies form

    if constexpr (tiled && whole_page) {
        for (uint32_t w = 0; w < Wt; ++w) {
            noc.async_read<NocOptions::TXN_ID>(
                acc, ring, page_bytes, {.page_id = tile_start + w}, {.offset_bytes = w * tile_bytes}, user_txn);
        }
    } else if constexpr (tiled) {
        for (uint32_t w = 0; w < Wt; ++w) {
            for (uint32_t face = 0; face < 2; ++face) {  // faces 0 and 1: the two halves of row 0
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, row_read_bytes,
                    {.page_id = tile_start + w, .offset_bytes = face * tile_face_bytes},
                    {.offset_bytes = w * tile_bytes + face * tile_face_bytes},
                    user_txn);
            }
        }
    } else if constexpr (stick_copies) {
        for (uint32_t w = 0; w < Wt; ++w) {  // one read per stick, to the head of its slot
            noc.async_read<NocOptions::TXN_ID>(
                acc, ring, stick_bytes, {.page_id = tile_start + w}, {.offset_bytes = w * tile_bytes}, user_txn);
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        // Local copies of one half each (destination face f row 0 <- source half f % 2 of the stick).
        const uint8_t noc_id = noc.get_noc_id();
        for (uint32_t w = 0; w < Wt; ++w) {
            const uint32_t slot = w * tile_bytes;
            for (uint32_t face = 1; face < stick_landings; ++face) {
                noc.async_read<NocOptions::TXN_ID>(
                    UnicastEndpoint{}, ring, face_row_bytes,
                    dataflow_kernel_lib::local_addr(base + slot + (face % 2) * face_row_bytes, noc_id),
                    {.offset_bytes = slot + face * face_bytes},
                    user_txn);
            }
        }
    } else {
        for (uint32_t w = 0; w < Wt; ++w) {
            for (uint32_t landing : landing_offsets) {
                if constexpr (stick_landings == 2) {
                    if (landing >= 2 * face_bytes) {
                        continue;  // faces 2 and 3: never read by the row broadcast
                    }
                }
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, stick_bytes, {.page_id = tile_start + w}, {.offset_bytes = w * tile_bytes + landing},
                    user_txn);
            }
        }
    }
}
