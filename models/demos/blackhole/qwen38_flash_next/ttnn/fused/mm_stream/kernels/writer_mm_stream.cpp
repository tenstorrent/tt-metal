// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// x52 streamed decode matmul, writer (NOC 1, one per compute core): releases the x CB's K blocks to compute as the
// hub's multicast lands them (semaphore >= block + 1), then writes the core's output tiles to page (bank * bank_tiles +
// col0 + j) of the DRAM tile tensor.  Runtime args: out address, first global output tile, ncols.
// Verify rows: `rows` = R live rows (1 = the decode row), the output tiles are `prow` x 32 (P >= R, 64 * P B): face 0
// rows 0..P-1 then face 1 rows 0..P-1; rows 0..R-1 of each face are written (R * 32 B at byte 0 and at byte 512).
// With `zero_pad` (R > 1, the L1 shard form) the rest of every output tile (face rows R..15 and faces 2, 3) is written
// as zeros, so the result is the stock op's tile for a zero-row-padded activation and needs no pinned zero buffer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#ifdef X52_DPRINT
#include "api/debug/dprint.h"
#endif
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t prow = get_named_compile_time_arg_val("prow");
    constexpr uint32_t zero_pad = get_named_compile_time_arg_val("zero_pad");
    constexpr uint32_t out_l1 = get_named_compile_time_arg_val("out_l1");  // 1: the output is an L1 width shard
    constexpr auto out_args = TensorAccessorArgs<0, 0>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(1);
    const uint32_t ncols = get_arg_val<uint32_t>(2);
    const auto out_tensor = TensorAccessor(out_args, out_addr);
    // L1 width shard: tile n is tile (n % shard_tiles) of shard core n / shard_tiles (the stock op's layout: a shard is
    // one row tile of shard_tiles columns, row-major); the cores' NoC coordinates follow the per-core runtime args 3..
    const uint32_t shard_tiles = out_l1 ? get_named_compile_time_arg_val("shard_out_tiles") : 1;

    Noc noc;
    CircularBuffer x(cb_x);
    CircularBuffer out(cb_out);
#ifdef X52_DPRINT
    DPRINT << "w start sem_x=" << *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0))
           << " first=" << first_tile << ENDL();
#endif
    // tell the hub this core's kernel is running (its semaphore is initialised): the hub multicasts only after every
    // core of the rectangle has said so, so the data and the semaphore never reach a core still being launched
    noc_semaphore_inc(
        get_noc_addr(
            get_arg_val<uint32_t>(3),
            get_arg_val<uint32_t>(4),
            get_semaphore(get_named_compile_time_arg_val("sem_hub"))),
        1);
    uint32_t zero_buf = 0;
    if constexpr (zero_pad) {
        CircularBuffer zero_cb(get_named_compile_time_arg_val("cb_zero"));
        zero_buf = zero_cb.get_write_ptr();
        volatile tt_l1_ptr uint32_t* zeros = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_buf);
        for (uint32_t i = 0; i < 256; ++i) {
            zeros[i] = 0;
        }
    }
    x.reserve_back(kt);
    {
        Semaphore<> sem(0);
        sem.wait_min(1);  // the hub's one multicast of the compact activation (kt tiles of 1 x 32) has landed
        sem.set(0);
        x.push_back(kt);
    }
    out.wait_front(ncols);
    // the output tiles are 1 x 32 (64 B: row 0 of face 0, row 0 of face 1): row 0 of page first_tile + j at bytes 0 and
    // 512
    for (uint32_t j = 0; j < ncols; ++j) {
        const uint32_t tile = first_tile + j;
#ifdef X52_SKIP_WRITES
        continue;
#endif
        if constexpr (out_l1) {
            const uint32_t shard = tile / shard_tiles;
            const uint32_t dst = out_addr + (tile % shard_tiles) * 2048;
            const uint32_t cx = get_arg_val<uint32_t>(5 + 2 * shard);
            const uint32_t cy = get_arg_val<uint32_t>(6 + 2 * shard);
            UnicastEndpoint remote;
            noc.async_write(
                CoreLocalMem<uint32_t>(out.get_read_ptr() + j * 64 * prow),
                remote,
                32 * rows,
                {},
                {.noc_x = cx, .noc_y = cy, .addr = dst});
            noc.async_write(
                CoreLocalMem<uint32_t>(out.get_read_ptr() + j * 64 * prow + 32 * prow),
                remote,
                32 * rows,
                {},
                {.noc_x = cx, .noc_y = cy, .addr = dst + 512});
            if constexpr (zero_pad) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(zero_buf),
                    remote,
                    32 * (16 - rows),
                    {},
                    {.noc_x = cx, .noc_y = cy, .addr = dst + 32 * rows});
                noc.async_write(
                    CoreLocalMem<uint32_t>(zero_buf),
                    remote,
                    32 * (16 - rows),
                    {},
                    {.noc_x = cx, .noc_y = cy, .addr = dst + 512 + 32 * rows});
                noc.async_write(
                    CoreLocalMem<uint32_t>(zero_buf), remote, 1024, {}, {.noc_x = cx, .noc_y = cy, .addr = dst + 1024});
            }
        } else {
#ifdef S2I_FOLD_F32
            {
                // the DRAM output is an fp32 TILE tensor: widen the two bf16 row chunks (32 B each) to
                // fp32 (the same values the stock ShardedToInterleaved dtype=float32 gives) in a scratch CB, then write
                // row 0 of face 0 (byte 0) and of face 1 (byte 1024) of the 4 KB page.
                // R rows: face 0 row r (16 values) at byte 64 r, face 1 row r at byte 1024 + 64 r of the fp32 page
                const uint32_t src = out.get_read_ptr() + j * 64 * prow;
                CircularBuffer scratch_cb(get_named_compile_time_arg_val("cb_scratch"));
                const uint32_t scr = scratch_cb.get_write_ptr() + j * 128 * rows;
                volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
                volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        d32[16 * r + i] = static_cast<uint32_t>(s16[16 * r + i]) << 16;
                        d32[16 * rows + 16 * r + i] = static_cast<uint32_t>(s16[16 * prow + 16 * r + i]) << 16;
                    }
                }
                noc.async_write(
                    CoreLocalMem<uint32_t>(scr), out_tensor, 64 * rows, {}, {.page_id = tile, .offset_bytes = 0});
                noc.async_write(
                    CoreLocalMem<uint32_t>(scr + 64 * rows),
                    out_tensor,
                    64 * rows,
                    {},
                    {.page_id = tile, .offset_bytes = 1024});
            }
            continue;
#endif
            noc.async_write(
                CoreLocalMem<uint32_t>(out.get_read_ptr() + j * 64 * prow),
                out_tensor,
                32 * rows,
                {},
                {.page_id = tile, .offset_bytes = 0});
            noc.async_write(
                CoreLocalMem<uint32_t>(out.get_read_ptr() + j * 64 * prow + 32 * prow),
                out_tensor,
                32 * rows,
                {},
                {.page_id = tile, .offset_bytes = 512});
        }
    }
    noc.async_write_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();  // the L1 form issues legacy writes
    out.pop_front(ncols);
}
