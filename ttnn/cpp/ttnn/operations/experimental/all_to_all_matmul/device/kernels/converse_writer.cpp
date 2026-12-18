// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) worker writer (BRISC, NoC 1; the reader takes NoC 0) —
// publish_block.
//
// cb_out holds every block of this core's heads until the program ends (fabric_tx pulls remote
// blocks from it by address), so blocks are waited cumulatively and nothing is popped before the
// end. Per block:
//   local head (destination == this chip): write its tiles into the local L1 output, one barrier
//   remote head (sent by a fabric_tx core): bump that head's block counter (a per-head-slot
//                                           GlobalSemaphore; its fabric_tx reader polls it and resets it
//                                           to 0 after the head's last block)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/zones.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/converse_args.hpp"

namespace args = all_to_all_matmul_converse;

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(args::writer_ct::CB_OUT);
    constexpr uint32_t Mt = get_compile_time_arg_val(args::writer_ct::MT);
    constexpr uint32_t Nt = get_compile_time_arg_val(args::writer_ct::NT);
    constexpr uint32_t mt_block = get_compile_time_arg_val(args::writer_ct::MT_BLOCK);
    constexpr uint32_t heads_per_chip = get_compile_time_arg_val(args::writer_ct::HEADS_PER_CHIP);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(args::writer_ct::OUT_TILE_BYTES);
    constexpr auto out_args = TensorAccessorArgs<args::writer_ct::COUNT>();

    // Row blocks (> 1): cb_out is a ring of two slots of slot_tiles (one row block of heads_per_core heads, padded by
    // compute); slot rb % 2 is popped once every remote head of this core has been pulled from it (each fabric_tx
    // reader bumps semaphore CONSUMED_SEM<rb % 2> per (head, row block)), one block behind the publishing.
    constexpr uint32_t row_blocks = get_compile_time_arg_val(args::writer_ct::ROW_BLOCKS);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(args::writer_ct::SLOT_TILES);
    constexpr uint32_t MtB = Mt / row_blocks;
    constexpr uint32_t blocks_per_rb = (MtB + mt_block - 1) / mt_block;
    // Output tile (h_local, token tile row R, column c) = h_local * head_stride + R * row_stride + c: per head
    // (1, H/G, T*G, V) or heads concatenated (1, 1, T*G, H/G*V).
    constexpr uint32_t head_stride = get_compile_time_arg_val(args::writer_ct::HEAD_STRIDE);
    constexpr uint32_t row_stride = get_compile_time_arg_val(args::writer_ct::ROW_STRIDE);

    // Common runtime args only (no per-core args, which keeps the launch short):
    //   [out_addr, my_pos, grid_x, table_base, block-counter address per head slot...,
    //    from table_base, per logical core index y * grid_x + x: head_start | num_heads << 8]
    const uint32_t out_addr = get_common_arg_val<uint32_t>(args::writer_common::OUT_ADDR);
    // this chip's ring position = source index j
    const uint32_t my_pos = get_common_arg_val<uint32_t>(args::writer_common::MY_POS);
    const uint32_t core_word = get_common_arg_val<uint32_t>(
        get_common_arg_val<uint32_t>(args::writer_common::TABLE_BASE) +
        get_relative_logical_y() * get_common_arg_val<uint32_t>(args::writer_common::GRID_X) +
        get_relative_logical_x());
    const uint32_t head_start = (core_word >> args::table_word::HEAD_START_SHIFT) & args::table_word::FIELD_MASK;
    const uint32_t num_heads = (core_word >> args::table_word::NUM_HEADS_SHIFT) & args::table_word::FIELD_MASK;
    const uint8_t noc = noc_index;  // NoC 1 on every worker core (the reader takes NoC 0)
    constexpr uint32_t counter_args_base = args::writer_common::COUNTERS;

    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    const uint32_t cb_base = get_read_ptr(cb_out);

    uint32_t num_remote = 0;
    for (uint32_t head_idx = 0; head_idx < num_heads; ++head_idx) {
        num_remote += ((head_start + head_idx) / heads_per_chip) != my_pos ? 1 : 0;
    }
    // wait until every remote head of row block rb has been pulled from its slot, then free the slot
    auto release_slot = [&](uint32_t rb) {
        const uint32_t sem_id = (rb & 1) ? get_compile_time_arg_val(args::writer_ct::CONSUMED_SEM1)
                                         : get_compile_time_arg_val(args::writer_ct::CONSUMED_SEM0);
        volatile tt_l1_ptr uint32_t* consumed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        {
            MaybeDeviceZoneScope("writer_wait_pulled");
            noc_semaphore_wait_min(consumed, num_remote);
        }
        // no bump for this slot is in flight: the next block of its parity is not published yet
        noc_semaphore_set(consumed, 0);
        cb_pop_front(cb_out, slot_tiles);
    };

    uint32_t front = 0;  // tiles of cb_out waited for and not yet popped (the slot of block rb - 1)
    for (uint32_t rb = 0; rb < row_blocks; ++rb) {
        const uint32_t slot_base = cb_base + (row_blocks > 1 ? (rb & 1) * slot_tiles * out_tile_bytes : 0);
        uint32_t in_slot = 0;
        for (uint32_t head_idx = 0; head_idx < num_heads; ++head_idx) {
            const uint32_t h = head_start + head_idx;
            const bool local = (h / heads_per_chip) == my_pos;
            const uint32_t h_local = h % heads_per_chip;
            const uint64_t counter_noc_addr =
                get_noc_addr(get_common_arg_val<uint32_t>(counter_args_base + head_idx), noc);
            for (uint32_t mb = 0; mb < blocks_per_rb; ++mb) {
                const uint32_t mt0 = (rb * MtB) + (mb * mt_block);
                const uint32_t mt_rows = (MtB - mb * mt_block) < mt_block ? (MtB - mb * mt_block) : mt_block;
                const uint32_t block_tiles = mt_rows * Nt;
                {
                    MaybeDeviceZoneScope("writer_wait_block");  // starved on compute
                    cb_wait_front(cb_out, front + in_slot + block_tiles);
                }
                if (local) {
                    MaybeDeviceZoneScope("writer_local_write");  // issue + barrier into the local L1 output
                    uint32_t l1 = slot_base + in_slot * out_tile_bytes;
                    uint32_t row0 = h_local * head_stride + (my_pos * Mt + mt0) * row_stride;
                    for (uint32_t r = 0; r < mt_rows; ++r, row0 += row_stride) {
                        for (uint32_t c = 0; c < Nt; ++c) {
                            noc_async_write(l1, out.get_noc_addr(row0 + c, 0, noc), out_tile_bytes, noc);
                            l1 += out_tile_bytes;
                        }
                    }
                    noc_async_write_barrier(noc);
                }
                in_slot += block_tiles;
                if (!local) {
                    noc_semaphore_inc(counter_noc_addr, 1, noc);
                }
            }
        }
        if constexpr (row_blocks > 1) {
            cb_wait_front(cb_out, front + slot_tiles);  // compute's padding of this slot
            front += slot_tiles;
            if (rb > 0) {
                release_slot(rb - 1);
                front -= slot_tiles;
            }
        } else {
            front = in_slot;
        }
    }
    noc_async_atomic_barrier(noc);
    if constexpr (row_blocks > 1) {
        release_slot(row_blocks - 1);
    } else {
        cb_pop_front(cb_out, front);
    }
}
