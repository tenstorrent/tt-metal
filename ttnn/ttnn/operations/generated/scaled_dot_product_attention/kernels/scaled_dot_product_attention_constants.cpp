// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention constants: the three constant tiles every NEO of the cluster reads, each pushed
// once into an ALL ring (one copy, seen by all NEOs; each NEO waits once at its start and pops once at its end).
//
//   cb_reduce_scaler  1.0 for MAX / REDUCE_ROW: prepare_reduce_scaler, pool-type-aware.
//   cb_ones           1.0 in columns 0-15 (faces 0 and 2), 0 in faces 1 and 3. pv_normalize multiplies the
//                     probabilities by it to get each row's sum l in every column 0-15 of a DEST tile, already
//                     broadcast across an SFPU pass's lanes. Zeroed over the NoC, faces 0 and 2 written by
//                     hand with 64-bit stores (four ones a store, 128 stores); pushed last, and the compute kernel
//                     waits for it only where PV first needs it.
//   cb_causal_mask    (causal calls only) 0 where column <= row, the most negative finite bfloat16 where
//                     column > row: added to the diagonal score tile of a causal row. On the TRISC3 path a second
//                     entry follows it, the identity (1.0 on the diagonal, 32 stores): QK adds M x I into the
//                     diagonal's DEST slot. Zeroed over the NoC; the 496 masked lanes are the pattern itself and are
//                     written by hand, once per program, four lanes a store (136 stores).
//
// The stores are what this hart's time is: a ring's write pointer is the uncached alias of L1 on a Quasar DM, and a
// store through it costs the same whatever its width, so the tiles are written in 64-bit words (136 stores for the
// mask instead of 496 bfloat16 stores). A causal call's NEOs wait for the mask before their first scores and their
// first rows are short, so the mask is written first there and the reduce scaler, which the first row max needs,
// second; without a mask the scaler is first.
//
// Explicit sync (the hart writes the entries itself): the host lists the three rings in
// disable_dfb_implicit_sync_for, and the hart's transaction tag is set to the user id before the zero writes,
// so no transfer of this kernel carries a ring's tag. The DM stores go through a write-back cache on Quasar:
// each filled tile is flushed before it is pushed (as prepare_reduce_scaler does).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

namespace {

constexpr uint16_t BF16_ONE = 0x3F80;
constexpr uint32_t FACE_HW = 16;
constexpr uint32_t FACE_ELEMS = FACE_HW * FACE_HW;
constexpr uint32_t ROW_WORDS = FACE_HW / 4;       // 64-bit words of a face row: four bfloat16 each
constexpr uint32_t FACE_WORDS = FACE_ELEMS / 4;   // ... of a face
constexpr uint64_t FOUR = 0x0001000100010001ull;  // times a bfloat16: that value in each of a word's four elements
constexpr uint16_t neg_big = static_cast<uint16_t>(get_arg(args::neg_big));
constexpr bool is_causal = get_arg(args::is_causal) != 0;
// 2 on the TRISC3 path, whose compute kernel adds the mask on the FPU (M x I): the identity tile follows the
// mask in cb_causal_mask. 1 on the other kernel's path, which adds it on its own SFPU.
constexpr uint32_t mask_entries = get_arg(args::mask_entries);

// A 32 x 32 tile in tile layout is four 16 x 16 faces, row-major inside each: element (r, c) is element c % 16 of
// row r % 16 of face (r / 16) * 2 + c / 16. Element e of a face row is bits 16 e .. of its little-endian word e / 4.

template <uint32_t dfb_id, typename Ring, typename Fill>
void push_constant_tile(Ring& ring, Noc& noc, Fill fill) {
    ring.reserve_back(1);
    const uint32_t addr = ring.get_write_ptr();
    noc.async_write_zeros(ring, get_tile_size(dfb_id));
    noc.write_zeros_l1_barrier();
    fill(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr));
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    flush_l2_cache_range(addr, get_tile_size(dfb_id));
#endif
    ring.push_back(1);
}

}  // namespace

void kernel_main() {
    DataflowBuffer reduce_scaler(dfb::cb_reduce_scaler);
    DataflowBuffer ones(dfb::cb_ones);
    DataflowBuffer causal_mask(dfb::cb_causal_mask);
    Noc noc;
    // Every transfer of this kernel carries the user id (explicit-sync rings).
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());

    if constexpr (is_causal) {  // a call without a mask never reads it; a causal call needs it first
        push_constant_tile<dfb::cb_causal_mask>(causal_mask, noc, [](volatile tt_l1_ptr uint16_t* tile) {
            volatile tt_l1_ptr uint64_t* w = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(tile);
            constexpr uint64_t NEG4 = FOUR * neg_big;
            // Face 1 (rows 0-15, columns 16-31): every column is after the row.
            for (uint32_t e = 0; e < FACE_WORDS; ++e) {
                w[FACE_WORDS + e] = NEG4;
            }
            // Faces 0 and 3, the triangle above the diagonal: of face row i the columns i + 1 .. 15, which are of
            // word x the elements from max(i + 1 - 4 x, 0) on. Face 2 (rows 16-31, columns 0-15) stays zero.
            for (uint32_t face = 0; face < 4; face += 3) {
                for (uint32_t i = 0; i < FACE_HW; ++i) {
                    for (uint32_t x = (i + 1) / 4; x < ROW_WORDS; ++x) {
                        const uint32_t first = i + 1 > 4 * x ? i + 1 - 4 * x : 0;
                        w[face * FACE_WORDS + i * ROW_WORDS + x] = NEG4 << (16 * first);
                    }
                }
            }
        });
    }

    if constexpr (is_causal && mask_entries == 2) {
        // The identity, 1.0 on the diagonal: element (i, i) of faces 0 and 3, element i % 4 of word i / 4 of row i.
        push_constant_tile<dfb::cb_causal_mask>(causal_mask, noc, [](volatile tt_l1_ptr uint16_t* tile) {
            volatile tt_l1_ptr uint64_t* w = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(tile);
            for (uint32_t face = 0; face < 4; face += 3) {
                for (uint32_t i = 0; i < FACE_HW; ++i) {
                    w[face * FACE_WORDS + i * ROW_WORDS + i / 4] = static_cast<uint64_t>(BF16_ONE) << (16 * (i % 4));
                }
            }
        });
    }

    dataflow_kernel_lib::prepare_reduce_scaler<dfb::cb_reduce_scaler, ckernel::PoolType::MAX,
                                               ckernel::ReduceDim::REDUCE_ROW>(reduce_scaler, 1.0f);

    // The ones tile last: the compute kernel needs it first in its first PV, the mask before its first scores.
    push_constant_tile<dfb::cb_ones>(ones, noc, [](volatile tt_l1_ptr uint16_t* tile) {
        volatile tt_l1_ptr uint64_t* w = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(tile);
        for (uint32_t face = 0; face < 4; face += 2) {
            for (uint32_t e = 0; e < FACE_WORDS; ++e) {
                w[face * FACE_WORDS + e] = FOUR * BF16_ONE;
            }
        }
    });
}
