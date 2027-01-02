// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#ifndef ARCH_QUASAR
// On Quasar, ckernel.h is the LLK header, which a data-movement build cannot include
// (ckernel_trisc_id.h #errors without COMPILE_FOR_TRISC).
#include "ckernel.h"
#endif
#include <type_traits>
#include "ttnn/cpp/ttnn/kernel_lib/id_only_helpers.hpp"

namespace dataflow_kernel_lib {

namespace detail {
// Writes all 1024 entries of the index tile at width position wt to SRAM with ordinary RISC-V stores
// (no NoC). Ptr is a pointer to the index type, or a CoreLocalMem of it.
template <typename Ptr>
FORCE_INLINE void store_index_tile(Ptr ptr, const uint32_t wt) {
    constexpr uint32_t tile_faces = 2;
    constexpr uint32_t face_size = 16;
    const uint32_t w = wt << 5;  // wt * 32
    uint32_t count = 0;
    for (uint32_t i = 0; i < tile_faces; ++i) {
        for (uint32_t j = 0; j < tile_faces; ++j) {
            for (uint32_t k = 0; k < face_size; ++k) {
                for (uint32_t l = 0; l < face_size; ++l) {
                    ptr[count] = l + face_size * j + w;
                    count++;
                }
            }
        }
    }
}

#ifdef ARCH_QUASAR
// store_index_tile's bytes in 64-bit stores (4 x 16-bit or 2 x 32-bit indices); the two face rows are built once.
// Ptr is a CoreLocalMem of volatile uint64_t.
template <typename T, typename Ptr>
FORCE_INLINE void store_index_tile_u64(Ptr ptr, const uint32_t wt) {
    constexpr uint32_t tile_faces = 2;
    constexpr uint32_t face_size = 16;
    constexpr uint32_t per_word = sizeof(uint64_t) / sizeof(T);
    constexpr uint32_t row_words = face_size / per_word;
    const uint32_t w = wt << 5;  // wt * 32
    uint64_t row[tile_faces][row_words];
#pragma GCC unroll 8
    for (uint32_t j = 0; j < tile_faces; ++j) {
#pragma GCC unroll 8
        for (uint32_t q = 0; q < row_words; ++q) {
            uint64_t word = 0;
#pragma GCC unroll 8
            for (uint32_t e = 0; e < per_word; ++e) {
                const T index = static_cast<T>(w + face_size * j + per_word * q + e);
                word |= static_cast<uint64_t>(index) << (e * 8 * sizeof(T));
            }
            row[j][q] = word;
        }
    }
    uint32_t count = 0;
    for (uint32_t i = 0; i < tile_faces; ++i) {
#pragma GCC unroll 2
        for (uint32_t j = 0; j < tile_faces; ++j) {
            for (uint32_t k = 0; k < face_size; ++k) {
#pragma GCC unroll 8
                for (uint32_t q = 0; q < row_words; ++q) {
                    ptr[count] = row[j][q];
                    count++;
                }
            }
        }
    }
}
#endif
}  // namespace detail

/**
 * Generate one index tile for the sorting ops (top-k, sort, moe, sampling).
 *
 * The tile holds, for every element of the corresponding width tile, that element's position
 * along the width: the tile at width position `wt` covers indices [wt*32, wt*32+31], repeated
 * down all 32 rows. The ops carry it alongside the values through the sort network so that the
 * original position of each value survives the sort.
 *
 * The 32x32 tile is four 16x16 faces stored contiguously: top-left, top-right, bottom-left,
 * bottom-right. The index depends only on the column, so all 16 rows of a face are identical
 * and the two lower faces repeat the two upper ones. Only 32 of the 1024 entries are distinct.
 *
 * Rather than write all 1024 entries to SRAM with ordinary RISC-V stores, seed two rows of each
 * upper face and let the NoC replicate them. Per tile that is 32 stores of a 32-bit word holding two
 * indices, and 15 NoC read commands, against 1024 16-bit stores. This is the same construction the
 * DeepSeek gate writers already use
 * (experimental/reduction/deepseek_grouped_gate, experimental/deepseek_prefill/moe_grouped_topk).
 * The NoC replication is used only for 16-bit indices on WH/BH. For 32-bit indices, ordinary RISC-V
 * stores write all 1024 entries to SRAM; on Quasar, 64-bit stores write every index tile.
 *
 * T selects the index width, which must match the top-k LLK's dest mode: uint16_t for a 16-bit
 * index tile (UInt16 with UINT16 dest on WH/BH; Int16 with UINT16 dest on Quasar, where tt-metal does
 * not yet support UInt16 dataflow buffers), uint32_t for a 32-bit index tile (INT32 dest).
 *
 * @param dfb The kernel's dataflow buffer to write the generated index tile to. Construct it once at
 *            kernel scope and pass it by reference: on Quasar a DataflowBuffer drains when it goes out
 *            of scope, so a helper-owned one would block here until the consumer pops the tile.
 * @param wt  Width tile position [0, Wt)
 */
template <typename T = uint16_t, typename DFB, std::enable_if_t<is_dataflow_buffer_v<std::remove_cv_t<DFB>>, int> = 0>
FORCE_INLINE void generate_index_tile(DFB& dfb, const uint32_t wt) {
    constexpr uint32_t one_tile = 1;

    dfb.reserve_back(one_tile);

#ifdef ARCH_QUASAR
    // The NoC replication below needs the seed rows to be in SRAM before the NoC reads them. On WH/BH,
    // ckernel::load_blocking ensures this is the case, but it doesn't support Quasar.
    // So on Quasar, write all 1024 entries to SRAM with ordinary RISC-V stores instead. Hold a scoped
    // write lock while writing: releasing it flushes the reserved tile's address range from data cache,
    // so consumer sees written data in SRAM.
    {
        auto lock = dfb.scoped_write_lock(one_tile);
        detail::store_index_tile_u64<T>(lock.template get_ptr<volatile uint64_t>(), wt);
    }
    dfb.push_back(one_tile);
#else
    constexpr uint32_t tile_faces = 2;
    constexpr uint32_t face_size = 16;
    const uint32_t tile_addr = dfb.get_write_ptr();
    const uint32_t w = wt << 5;  // wt * 32

    if constexpr (sizeof(T) == 2) {
        constexpr uint32_t face_line_bytes = face_size * sizeof(T);         // 32
        constexpr uint32_t face_bytes = face_size * face_size * sizeof(T);  // 512

        // How many rows of each upper face the RISC seeds before the NoC replicates them. Per tile
        // that is tile_faces * seed_rows * (face_size / 2) stores and
        // tile_faces * (face_size / seed_rows - 1) + 1 NoC read commands, so a second seed row
        // trades 16 more stores for 16 fewer reads: 32 stores and 15 reads here, against 16 and 31
        // at one row. Two is the measured optimum on `ttnn.sort [1,1,32,8192]`, the shape where
        // this cost is most exposed: 1 row 839 us, 2 rows 805 us, 4 rows 839 us, 8 rows 925 us.
        // The reads are asynchronous and overlap, so those four points are the evidence rather
        // than a per-instruction cost model.
        //
        // The optimum depends on what a store costs against a NoC read command, which is a property
        // of the machine. One to four rows sit inside a 4% band on the numbers above, so a part
        // with a different ratio pays at most that much until someone re-measures; eight rows is
        // where the trade clearly turns. Only this constant needs to change.
        constexpr uint32_t seed_rows = 2;
        constexpr uint32_t seed_words = seed_rows * face_size / 2;
        constexpr uint32_t seed_bytes = seed_rows * face_line_bytes;

        Noc noc;
        const uint8_t noc_id = noc.get_noc_id();
        UnicastEndpoint local_l1;

        for (uint32_t j = 0; j < tile_faces; ++j) {
            // Seed rows of the face: two 16-bit indices per 32-bit word, every row identical.
            const uint32_t face_addr = tile_addr + j * face_bytes;
            volatile tt_l1_ptr uint32_t* seed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_addr);
            for (uint32_t r = 0; r < seed_rows; ++r) {
                uint32_t value = w + face_size * j;
                for (uint32_t m = 0; m < face_size / 2; ++m) {
                    seed[r * (face_size / 2) + m] = ((value + 1) << 16) | value;
                    value += 2;
                }
            }
            // A baby-RISCV store can retire before its write lands in L1, and the RISCV core and
            // the NoC are different L1 clients with no program-order guarantee between them
            // (WormholeB0/TensixTile/BabyRISCV/MemoryOrdering.md). Read the last written word back
            // so the seed is in L1 before the NoC reads it.
            (void)ckernel::load_blocking(seed + (seed_words - 1));

            // Replicate the seed down the remaining rows of the face.
            uint32_t dst_addr = face_addr + seed_bytes;
            for (uint32_t k = seed_rows; k < face_size; k += seed_rows) {
                noc.async_read(
                    local_l1,
                    CoreLocalMem<uint32_t>(dst_addr),
                    seed_bytes,
                    {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = face_addr},
                    {});
                dst_addr += seed_bytes;
            }
        }
        noc.async_read_barrier();

        // The two lower faces are copies of the two upper ones.
        noc.async_read(
            local_l1,
            CoreLocalMem<uint32_t>(tile_addr + tile_faces * face_bytes),
            tile_faces * face_bytes,
            {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = tile_addr},
            {});
        noc.async_read_barrier();

        dfb.push_back(one_tile);
        return;
    }

    detail::store_index_tile(reinterpret_cast<volatile tt_l1_ptr T*>(tile_addr), wt);
    dfb.push_back(one_tile);
#endif
}

// The id-only form: builds the DataflowBuffer from the id and runs the form above. See id_only_helpers.hpp.
template <typename T = uint16_t>
KERNEL_LIB_ID_ONLY_HELPER FORCE_INLINE void generate_index_tile(const uint32_t dfb_id, const uint32_t wt) {
    DataflowBuffer dfb(dfb_id);
    generate_index_tile<T>(dfb, wt);
}

}  // namespace dataflow_kernel_lib
