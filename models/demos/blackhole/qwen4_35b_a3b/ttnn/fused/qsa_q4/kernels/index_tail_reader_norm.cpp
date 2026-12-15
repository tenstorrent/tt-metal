// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: copy of qsa_block/kernels/index_tail_reader_norm.cpp (main 4ce3c493b43) with one extra runtime arg (13
// ring_user: the ring page of EVERY lane of this core is ring_user * 4 + c; L stays the tile row of the raw key and of
// the positions). POSITIONS: kv_block_start is the full position vector P (uint32 [1,1,1,32]); kv_row_hit is no
// longer read (its accessor args / address stay in the lists). K1 (one program for the rows of a user): the lanes of
// one core are the CONSECUTIVE tile rows of one user (lane_count = rows per user, one shared ring); lane i > 0 does not
// re-read the ring from DRAM (the writer of lane i - 1 may not have drained it yet): the ring tiles of lane i - 1 are
// still in this CB (cb_ring holds exactly one lane, the compute only reads it and the write pointer wraps back to the
// same address), so lane i just patches its own raw-key row into them.
// RING_POS (K-D, D-713, QWEN4_QSA_INDEX_K2; default undefined = byte-identical to the K1 / K0 kernel): ONE lane per
// core (lane_count 1), the lanes of a user run on different cores in parallel.  The ring tensor holds 16 snapshot
// groups per user (page = (group * ring_pool + ring_user) * head_tiles + c, group = position & 15); the lane reads the
// COMMITTED ring from group (P[user_first] - 1) & 15 (the state after the last accepted position), patches the raw keys
// of the earlier lanes of its user in order (lanes user_first .. lane - 1: slot P & 3) and then its own, exactly the
// ring state a sequential in-place chain would hold after this lane.  Runtime args 14 user_first (first tile row of the
// user's lanes), 15 ring_pool (users of the ring tensor).  The WRITERS (index_tail_writer_norm.cpp /
// index_tail_writer_rope.cpp, whose bodies are sha-pinned by tests/test_idx_pool_no_device.py: no comment of theirs may
// change) under RING_POS: the norm writer sends the lane's ring tiles to snapshot group (P & 15) of the user (page =
// (group * ring_pool + ring_user) * head_tiles + c, runtime arg 14 ring_pool); both writers write the compressed cache
// row only on a block completion (P & 3 == 3): the lanes of one user run in parallel and the partial rows of the open
// block are never read.
// models/demos/blackhole/qwen38_flash_next/ttnn/fused/qsa_block/kernels/index_tail_reader_norm.cpp at main 4ce3c493b43
//
// index_tail, norm core reader: the constant tiles (1.0 and 0.25 reduce scalers, eps, ones), the gamma rows, the index
// query tile row (do_query), then per lane the raw-key ring with row (P % 4) replaced by the lane's raw key (-0 -> +0,
// as the SFPU one-hot select does).
// Compile-time args: 0 eps bits, then TensorAccessorArgs: index_q, raw_key, kv_block_start, gamma_q, gamma_k, ring,
// kv_row_hit. Runtime args: 0 index_q, 1 raw_key, 2 kv_block_start, 3 gamma_q, 4 gamma_k, 5 ring, 6 kv_row_hit
// addresses, 7 rows, 8 first tile of the index query in index_q, 9 first tile of the raw key in raw_key, 10 lane_first,
// 11 lane_count, 12 do_query, 13 ring_user (Qwen4).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "../../qsa_block/kernels/index_tail_cbs.h"
#include "positions_u32.h"

using namespace index_tail;

void kernel_main() {
    const uint32_t index_query_addr = get_arg_val<uint32_t>(0);
    const uint32_t raw_key_addr = get_arg_val<uint32_t>(1);
    const uint32_t block_start_addr = get_arg_val<uint32_t>(2);
    const uint32_t gamma_query_addr = get_arg_val<uint32_t>(3);
    const uint32_t gamma_key_addr = get_arg_val<uint32_t>(4);
    const uint32_t ring_addr = get_arg_val<uint32_t>(5);
    const uint32_t row_hit_addr = get_arg_val<uint32_t>(6);
    const uint32_t rows = get_arg_val<uint32_t>(7);
    const uint32_t query_first_tile = get_arg_val<uint32_t>(8);
    const uint32_t raw_key_first_tile = get_arg_val<uint32_t>(9);
    const uint32_t lane_first = get_arg_val<uint32_t>(10);
    const uint32_t lane_count = get_arg_val<uint32_t>(11);
    const uint32_t do_query = get_arg_val<uint32_t>(12);
    const uint32_t ring_user = get_arg_val<uint32_t>(
        13);  // Qwen4: the user of this core's lanes (ring page / cache row set), same for all lanes
#ifdef RING_POS
    const uint32_t user_first = get_arg_val<uint32_t>(14);
    const uint32_t ring_pool = get_arg_val<uint32_t>(15);
    constexpr uint32_t ring_groups = 16;  // mirrored in qsa_wide.RING_GROUPS / qsa_q4.RING_GROUPS
#endif
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr auto index_query_args = TensorAccessorArgs<1>();
    constexpr auto raw_key_args = TensorAccessorArgs<index_query_args.next_compile_time_args_offset()>();
    constexpr auto block_start_args = TensorAccessorArgs<raw_key_args.next_compile_time_args_offset()>();
    constexpr auto gamma_query_args = TensorAccessorArgs<block_start_args.next_compile_time_args_offset()>();
    constexpr auto gamma_key_args = TensorAccessorArgs<gamma_query_args.next_compile_time_args_offset()>();
    constexpr auto ring_args = TensorAccessorArgs<gamma_key_args.next_compile_time_args_offset()>();
    constexpr auto row_hit_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    const auto index_query = TensorAccessor(index_query_args, index_query_addr);
    const auto raw_key = TensorAccessor(raw_key_args, raw_key_addr);
    const auto block_start = TensorAccessor(block_start_args, block_start_addr);
    const auto gamma_query = TensorAccessor(gamma_query_args, gamma_query_addr);
    const auto gamma_key = TensorAccessor(gamma_key_args, gamma_key_addr);
    const auto ring = TensorAccessor(ring_args, ring_addr);
    const Noc noc;

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler_ring, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(
        0.25f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);
    CircularBuffer(cb_ones).reserve_back(1);
    tile_rows::fill_words(CircularBuffer(cb_ones).get_write_ptr(), tile_bytes / 4, 0x3F803F80u);
    CircularBuffer(cb_ones).push_back(1);

    CircularBuffer(cb_gamma_q).reserve_back(head_tiles);
    CircularBuffer(cb_gamma_k).reserve_back(head_tiles);
    CircularBuffer(cb_x).reserve_back(head_tiles);
    CircularBuffer(cb_raw).reserve_back(head_tiles);
    CircularBuffer(cb_pos_r).reserve_back(1);
    CircularBuffer(cb_poscr).reserve_back(1);
    // cb_raw and cb_pos_r are scratch: reserved once and never pushed, read by the RISC after the reads land
    const uint32_t raw_key_l1 = CircularBuffer(cb_raw).get_write_ptr();
    const CoreLocalMem<volatile uint32_t> positions(CircularBuffer(cb_pos_r).get_write_ptr());
    {
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_read(
                gamma_key,
                CircularBuffer(cb_gamma_k),
                gamma_key.get_aligned_page_size(),
                {.page_id = c},
                {.offset_bytes = c * tile_bytes});
            noc.async_read(
                raw_key,
                CoreLocalMem<uint32_t>(raw_key_l1),
                raw_key.get_aligned_page_size(),
                {.page_id = raw_key_first_tile + c},
                {.offset_bytes = c * tile_bytes});
            if (do_query) {
                noc.async_read(
                    gamma_query,
                    CircularBuffer(cb_gamma_q),
                    gamma_query.get_aligned_page_size(),
                    {.page_id = c},
                    {.offset_bytes = c * tile_bytes});
                noc.async_read(
                    index_query,
                    CircularBuffer(cb_x),
                    index_query.get_aligned_page_size(),
                    {.page_id = query_first_tile + c},
                    {.offset_bytes = c * tile_bytes});
            }
        }
        noc.async_read_barrier();
        tile_rows::read_positions_u32(positions, block_start, rows, CircularBuffer(cb_poscr).get_write_ptr());
        CircularBuffer(cb_gamma_k).push_back(head_tiles);
        if (do_query) {
            CircularBuffer(cb_gamma_q).push_back(head_tiles);
            CircularBuffer(cb_x).push_back(head_tiles);
        }
    }

    uint32_t first_ring_l1 = 0;
    for (uint32_t i = 0; i < lane_count; ++i) {
        const uint32_t lane = lane_first + i;
        const uint32_t slot = positions[lane] & 3;
        CircularBuffer(cb_ring).reserve_back(head_tiles);
        const uint32_t ring_l1 = CircularBuffer(cb_ring).get_write_ptr();
        if (i == 0) {
            first_ring_l1 = ring_l1;
        }
        ASSERT(ring_l1 == first_ring_l1);  // watcher only (audit F1): lane i > 0 patches the tiles lane i - 1 left here
        if (i == 0) {  // lane i > 0: the ring tiles of lane i - 1 (patched, same user) are still in ring_l1
#ifdef RING_POS
            const uint32_t ring_page0 =
                (((positions[user_first] - 1) & (ring_groups - 1)) * ring_pool + ring_user) * head_tiles;
#else
            const uint32_t ring_page0 = ring_user * head_tiles;
#endif
            for (uint32_t c = 0; c < head_tiles; ++c) {
                noc.async_read(
                    ring,
                    CircularBuffer(cb_ring),
                    ring.get_aligned_page_size(),
                    {.page_id = ring_page0 + c},
                    {.offset_bytes = c * tile_bytes});
            }
            noc.async_read_barrier();
            invalidate_l1_cache();
        }
#ifdef RING_POS
        for (uint32_t e = user_first; e < lane; ++e) {  // the earlier lanes of this user, in position order
            const uint32_t earlier_slot = positions[e] & 3;
            for (uint32_t c = 0; c < head_tiles; ++c) {
                copy_tile_row(raw_key_l1 + c * tile_bytes, e, ring_l1 + c * tile_bytes, earlier_slot, true);
            }
        }
#endif
        for (uint32_t c = 0; c < head_tiles; ++c) {
            copy_tile_row(raw_key_l1 + c * tile_bytes, lane, ring_l1 + c * tile_bytes, slot, true);
        }
        {  // audit F5 (read-back hardening): the RISC stores above are not ordered against push_back's CB-counter MMIO
           // write by themselves; load the last stored element back and consume it in a real instruction so every store
           // has landed before the compute sees the page
            const CoreLocalMem<const volatile uint16_t> last(
                ring_l1 + (head_tiles - 1) * tile_bytes + tile_rows::chunk_offset(slot, 1));
            uint32_t readback = last[15];
            asm volatile("mv %0, %0" : "+r"(readback)::"memory");
        }
        CircularBuffer(cb_ring).push_back(head_tiles);
    }
}
