// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) worker reader (NCRISC, NoC 0).
//
// Per head h owned by this core:
//   load_weight_block : W[h] = Kt x Nt bf8_b tiles -> cb_weight (resident across mt); in flight behind the
//                       first attn tile row, pushed right after it (compute tilizes row 0 before it needs W)
//   load_attn_block   : one 32-stick tile row at a time -> cb_attn_rm (Kt tile-pages per tile row)
//
// Every DRAM read (attn stick or W tile) is on NoC 0 and every worker write (converse_writer.cpp) on NoC 1, on every
// core: reads and writes never share a NoC link. (A per-bank split of the reads over both NoCs mixes the two on the
// links next to the DRAM columns and is no faster.)
//
// Completion is tracked with transaction ids: W is issued before the first attn tile row, and each tile row waits
// only for its own sticks (trid ROW_TRID), not for W (trid W_TRID). The trid is reset to 0 before exit.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/zones.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/converse_args.hpp"

namespace args = all_to_all_matmul_converse;

namespace {
constexpr uint32_t ROW_TRID = 1;
constexpr uint32_t W_TRID = 2;

template <typename Acc>
FORCE_INLINE void read_page(const Acc& acc, uint32_t page, uint32_t l1, uint32_t bytes) {
    noc_async_read(acc.get_noc_addr(page), l1, bytes);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_weight = get_compile_time_arg_val(args::reader_ct::CB_WEIGHT);
    constexpr uint32_t cb_attn_rm = get_compile_time_arg_val(args::reader_ct::CB_ATTN_RM);
    constexpr uint32_t Kt = get_compile_time_arg_val(args::reader_ct::KT);
    constexpr uint32_t Nt = get_compile_time_arg_val(args::reader_ct::NT);
    constexpr uint32_t Mt = get_compile_time_arg_val(args::reader_ct::MT);
    constexpr uint32_t tokens = get_compile_time_arg_val(args::reader_ct::TOKENS);  // T: sticks per head
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(args::reader_ct::STICK_BYTES);
    constexpr uint32_t attn_page_bytes = get_compile_time_arg_val(args::reader_ct::ATTN_PAGE_BYTES);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(args::reader_ct::W_TILE_BYTES);
    constexpr uint32_t tile_h = get_compile_time_arg_val(args::reader_ct::TILE_H);  // token rows per tile row
    constexpr auto attn_args = TensorAccessorArgs<args::reader_ct::COUNT>();
    constexpr auto w_args = TensorAccessorArgs<attn_args.next_compile_time_args_offset()>();

    constexpr uint32_t w_block_tiles = Kt * Nt;
    constexpr uint32_t padded_stick_bytes = Kt * get_tile_size(cb_attn_rm) / tile_h;
    // Row blocks: tile rows [rb * MtB, (rb + 1) * MtB) of every head, block by block (W re-read per block and head)
    constexpr uint32_t row_blocks = get_compile_time_arg_val(args::reader_ct::ROW_BLOCKS);
    constexpr uint32_t MtB = Mt / row_blocks;
    static_assert(MtB * row_blocks == Mt, "row blocks split Mt evenly");

    // Common runtime args only (no per-core args, which keeps the launch short):
    //   [attn_addr, w_addr, grid_x, per logical core index y * grid_x + x:
    //    head_start | num_heads << 8]
    const uint32_t attn_addr = get_common_arg_val<uint32_t>(args::reader_common::ATTN_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(args::reader_common::W_ADDR);
    const uint32_t grid_x = get_common_arg_val<uint32_t>(args::reader_common::GRID_X);
    const uint32_t core_word = get_common_arg_val<uint32_t>(
        args::reader_common::TABLE + get_relative_logical_y() * grid_x + get_relative_logical_x());
    const uint32_t head_start = (core_word >> args::table_word::HEAD_START_SHIFT) & args::table_word::FIELD_MASK;
    const uint32_t num_heads = (core_word >> args::table_word::NUM_HEADS_SHIFT) & args::table_word::FIELD_MASK;

    const auto attn = TensorAccessor(attn_args, attn_addr, attn_page_bytes);
    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);

#ifdef A2A_READ_GATE_OFF
    // Local-head read gate (gate_k from converse::read_gate_k). Common args at A2A_READ_GATE_OFF - 3: [gate core
    // noc x, noc y, gate_k], then a role per logical core: 1 = remote-head core (bumps the counter after its last
    // read), 2 = local-head core (waits for gate_k bumps before its first read). Remote cores never wait, so the
    // fabric-bound heads take the DRAM bandwidth first and only local heads finish at the end of the read stream.
    constexpr uint32_t gate_base = A2A_READ_GATE_OFF - args::reader_gate::ROLES;
    const uint32_t gate_role =
        get_common_arg_val<uint32_t>(A2A_READ_GATE_OFF + get_relative_logical_y() * grid_x + get_relative_logical_x());
    const uint64_t gate_addr = get_noc_addr(
        get_common_arg_val<uint32_t>(gate_base + args::reader_gate::NOC_X),
        get_common_arg_val<uint32_t>(gate_base + args::reader_gate::NOC_Y),
        get_semaphore(A2A_READ_GATE_SEM),
        noc_index);
    if (gate_role == args::gate_role::WAIT) {
        MaybeDeviceZoneScope("reader_gate");  // local-head core: wait for gate_k remote cores to finish reading
        const uint32_t gate_k = get_common_arg_val<uint32_t>(gate_base + args::reader_gate::GATE_K);
        const uint32_t scratch = get_write_ptr(cb_attn_rm);  // free until the first reserve / push
        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (;;) {
            noc_async_read(gate_addr, scratch, sizeof(uint32_t), noc_index);
            noc_async_read_barrier(noc_index);
            if (*v >= gate_k) {
                break;
            }
            const uint32_t t0 = get_timestamp_32b();
            while (get_timestamp_32b() - t0 < 500) {  // ~0.4 us between polls
            }
        }
    }
#endif

    for (uint32_t rb = 0; rb < row_blocks; ++rb) {
        for (uint32_t head_idx = 0; head_idx < num_heads; ++head_idx) {
            const uint32_t h = head_start + head_idx;

            {
                MaybeDeviceZoneScope("reader_w_issue");  // reserve (compute releases the previous W) + issue
                cb_reserve_back(cb_weight, w_block_tiles);
                uint32_t l1 = get_write_ptr(cb_weight);
                const uint32_t w_tile0 = h * w_block_tiles;
                noc_async_read_set_trid(W_TRID);
                for (uint32_t t = 0; t < w_block_tiles; ++t) {
                    read_page(w, w_tile0 + t, l1, w_tile_bytes);
                    l1 += w_tile_bytes;
                }
            }

            for (uint32_t r = rb * MtB; r < (rb + 1) * MtB; ++r) {  // one tile row per iteration
                MaybeDeviceZoneScope("reader_attn_block");
                const uint32_t tok0 = r * tile_h;
                const uint32_t rows = (tokens - tok0) < tile_h ? (tokens - tok0) : tile_h;
                cb_reserve_back(cb_attn_rm, Kt);
                uint32_t l1 = get_write_ptr(cb_attn_rm);
                noc_async_read_set_trid(ROW_TRID);
                for (uint32_t i = 0; i < rows; ++i) {
                    read_page(attn, h * tokens + tok0 + i, l1, stick_bytes);
                    l1 += padded_stick_bytes;
                }
                noc_async_read_barrier_with_trid(ROW_TRID);
                cb_push_back(cb_attn_rm, Kt);
                if (r == rb * MtB) {
                    noc_async_read_barrier_with_trid(W_TRID);  // W landed behind the first tile row
                    cb_push_back(cb_weight, w_block_tiles);
                }
            }
        }
    }  // row blocks
    noc_async_read_set_trid(0);
#ifdef A2A_READ_GATE_OFF
    if (gate_role == args::gate_role::SIGNAL) {
        noc_semaphore_inc(gate_addr, 1, noc_index);  // this remote-head core's reads have all landed
        noc_async_atomic_barrier(noc_index);
    }
#endif
}
