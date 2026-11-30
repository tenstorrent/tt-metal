// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) worker reader (NCRISC) — per-bank NoC choice (Perf 1, idea
// reader_issue).
//
// Per head h owned by this core:
//   load_weight_block : W[h] = Kt x Nt bf8_b tiles -> cb_weight (resident across mt); in flight behind the
//                       first attn tile row, pushed right after it (compute tilizes row 0 before it needs W)
//   load_attn_block   : one 32-stick tile row at a time -> cb_attn_rm (Kt tile-pages per tile row)
//
// Every page (attn stick or W tile) goes out on the NoC picked by a host mask (16 bits, in the core's common
// arg table word, see below): bit
// bank + 8 * ((page / num_banks) & 1) set = NoC 1, else NoC 0. The host spreads each core's DRAM responses
// over both NoCs so that no NoC link (the NoC 1 north links of the two DRAM columns carry the R2 "halves"
// split) saturates; see the code-gen a2a_wkv_b2 program descriptor NOC1_BANK_MASKS. The reader-alone time is unchanged
// (~52.4 us, a DRAM ceiling); the win (82.4 -> 78.6 us per call measured in isolation) is the NoC 1 DRAM-
// column links handed back to the fabric_tx pulls / sends.
//
// Raw NoC calls instead of dataflow_kernel_lib::read_sticks_for_tilize (capability, not ergonomics): the helper
// issues every stick on the kernel's one NoC and ends each tile row with noc_async_read_barrier(), which only
// counts this RISC's reads on its own NoC. Here NCRISC also issues on the other NoC through that NoC's read
// command buffer (buf 1; the worker writer on that NoC never reads, so the buffer is free), and completion is
// tracked with transaction ids (hardware per-trid counters, valid on both NoCs): trid ROW_TRID per tile row,
// W_TRID for W. The trid is reset to 0 before exit. Measured: helper vs this kernel on ONE NoC 52.4 vs 52.3 us
// reader-alone (a tie); the bypass is justified only by the dual-NoC issue (78.6 vs 82.4 us per call).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_matmul/device/kernels/converse_zone.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_matmul/device/kernels/converse_args.hpp"

namespace args = all_to_all_matmul_converse;

namespace {
constexpr uint32_t ROW_TRID = 1;
constexpr uint32_t W_TRID = 2;

FORCE_INLINE void set_trid_both(uint32_t trid) {
    noc_async_read_set_trid(trid, 0);
    noc_async_read_set_trid(trid, 1);
}

FORCE_INLINE void barrier_trid_both(uint32_t trid) {
    noc_async_read_barrier_with_trid(trid, 0);
    noc_async_read_barrier_with_trid(trid, 1);
}

template <typename Acc>
FORCE_INLINE void read_page(const Acc& acc, uint32_t page, uint32_t l1, uint32_t bytes, uint32_t noc1_mask) {
    const uint32_t unit = (page % NUM_DRAM_BANKS) + NUM_DRAM_BANKS * ((page / NUM_DRAM_BANKS) & 1);
    const uint8_t noc = (noc1_mask >> unit) & 1;
    noc_async_read(acc.get_noc_addr(page, 0, noc), l1, bytes, noc);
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

    // Common runtime args only (no per-core args: launch gap, Perf 1):
    //   [attn_addr, w_addr, grid_x, per logical core index y * grid_x + x:
    //    head_start | num_heads << 8 | noc1_mask << 16]
    const uint32_t attn_addr = get_common_arg_val<uint32_t>(args::reader_common::ATTN_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(args::reader_common::W_ADDR);
    const uint32_t grid_x = get_common_arg_val<uint32_t>(args::reader_common::GRID_X);
    const uint32_t core_word = get_common_arg_val<uint32_t>(
        args::reader_common::TABLE + get_relative_logical_y() * grid_x + get_relative_logical_x());
    const uint32_t head_start = (core_word >> args::table_word::HEAD_START_SHIFT) & args::table_word::FIELD_MASK;
    const uint32_t num_heads = (core_word >> args::table_word::NUM_HEADS_SHIFT) & args::table_word::FIELD_MASK;
    const uint32_t noc1_mask = core_word >> args::table_word::NOC_SHIFT;

    const auto attn = TensorAccessor(attn_args, attn_addr, attn_page_bytes);
    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);

#ifdef A2A_READ_GATE_OFF
    // Local-head read gate (Perf 2, read_order; the code-gen a2a_wkv_b2 program descriptor READ_GATE_FRACTION). Common
    // args at A2A_READ_GATE_OFF - 3: [gate core noc x, noc y, gate_k], then a role per logical core: 1 = remote-head
    // core (bumps the counter after its last read), 2 = local-head core (waits for gate_k bumps before its first read).
    // Remote cores never wait, so the fabric-bound heads take the DRAM bandwidth first and only local heads finish
    // at the end of the read stream (measured 73.8 -> 65.0 us per call together with the "spread" placement).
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

    for (uint32_t head_idx = 0; head_idx < num_heads; ++head_idx) {
        const uint32_t h = head_start + head_idx;

        {
            MaybeDeviceZoneScope("reader_w_issue");  // reserve (compute releases the previous W) + issue
            cb_reserve_back(cb_weight, w_block_tiles);
            uint32_t l1 = get_write_ptr(cb_weight);
            const uint32_t w_tile0 = h * w_block_tiles;
            set_trid_both(W_TRID);
            for (uint32_t t = 0; t < w_block_tiles; ++t) {
#ifndef A2A_ABL_NO_READ
                read_page(w, w_tile0 + t, l1, w_tile_bytes, noc1_mask);
#endif
                l1 += w_tile_bytes;
            }
        }

        for (uint32_t r = 0; r < Mt; ++r) {  // one tile row per iteration (mt_block only groups compute)
            MaybeDeviceZoneScope("reader_attn_block");
            const uint32_t tok0 = r * tile_h;
            const uint32_t rows = (tokens - tok0) < tile_h ? (tokens - tok0) : tile_h;
            cb_reserve_back(cb_attn_rm, Kt);
            uint32_t l1 = get_write_ptr(cb_attn_rm);
            set_trid_both(ROW_TRID);
            for (uint32_t i = 0; i < rows; ++i) {
#ifndef A2A_ABL_NO_READ
                read_page(attn, h * tokens + tok0 + i, l1, stick_bytes, noc1_mask);
#endif
                l1 += padded_stick_bytes;
            }
            barrier_trid_both(ROW_TRID);
            cb_push_back(cb_attn_rm, Kt);
            if (r == 0) {
                barrier_trid_both(W_TRID);  // W landed behind the first tile row
                cb_push_back(cb_weight, w_block_tiles);
            }
        }
    }
    set_trid_both(0);
#ifdef A2A_READ_GATE_OFF
    if (gate_role == args::gate_role::SIGNAL) {
        noc_semaphore_inc(gate_addr, 1, noc_index);  // this remote-head core's reads have all landed
        noc_async_atomic_barrier(noc_index);
    }
#endif
}
