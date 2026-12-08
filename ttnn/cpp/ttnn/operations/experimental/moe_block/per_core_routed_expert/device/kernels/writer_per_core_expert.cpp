// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, writer. Per unit of this core's plan (written by the reader): the down weight blocks of
// its expert (down_proj [E, H, d], block_tiles hidden rows each, read here so the two weight streams use both NoCs),
// then each output tile-row (32 untilized bf16 rows) to output rows first + 32 m + r, valid rows only.
//
// combine_handoff (routed_experts_combine's per-core backend): output row o goes to the combine instead, as the
// hand-off table's row o says (destination, gate weight, header): into this writer's own ring at that destination
// (expert_handoff.hpp, per-writer rings), once a slot there is granted; the trailers follow once the rows' writes are
// acknowledged.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "expert_plan.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/routed_experts_combine/device/kernels/dataflow/combine_formats.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/routed_experts_combine/device/kernels/dataflow/expert_handoff.hpp"

constexpr bool handoff = get_named_compile_time_arg_val("combine_handoff") != 0;

// The hand-off to the combine's per-writer rings (args: [0] down_proj, [1] the writer index, [2..] the report block).
struct Handoff {
    static constexpr uint32_t kL1 = 2 + combine_handoff::kReportArgs;   // (the L1 hand-off args)
    uint32_t destinations, stride, table, words, cached_page, pending;  // (set by init: no static initializer)
    uint32_t ring[combine_handoff::kMaxDestinations], slots[combine_handoff::kMaxDestinations];
    uint32_t issued[combine_handoff::kMaxDestinations];
    uint64_t noc[combine_handoff::kMaxDestinations];
    uint64_t pending_at[32];  // (the staged trailers' destinations)
    volatile tt_l1_ptr uint32_t* grants;

    void init() {
        using namespace combine_handoff;
        cached_page = 0xFFFFFFFF;
        pending = 0;
        destinations = moe_block_args::arg(kL1 + kArgDestinations);
        stride = moe_block_args::arg(kL1 + kArgSlotStride);
        table = moe_block_args::arg(kL1 + kArgTable);
        words = moe_block_args::arg(kL1 + kArgWords);
        const uint32_t w = moe_block_args::arg(1);
        for (uint32_t d = 0; d < destinations; ++d) {
            const uint32_t at = kL1 + kArgFirstDestination + kDestinationArgs * d;
            noc[d] = get_noc_addr(moe_block_args::arg(at), moe_block_args::arg(at + 1), 0);
            slots[d] = moe_block_args::arg(at + 3);
            ring[d] = moe_block_args::arg(at + 2) + w * slots[d] * stride;  // (this writer's ring there)
            issued[d] = 0;
        }
        grants = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words);
        // the words are in the call's arena: zeroed, then counted in on the zero gate before any grant can arrive
        const uint32_t zero_bytes = moe_block_args::arg(kL1 + kArgZeroBytes),
                       gate_xy = moe_block_args::arg(kL1 + kArgZeroGateXY);
        Noc().async_write_zeros(CoreLocalMem<uint32_t>(words), zero_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(
            get_noc_addr(gate_xy & 0xFFFF, gate_xy >> 16, moe_block_args::arg(kL1 + kArgZeroGateWords) + 8), 1);
        noc_async_atomic_barrier();
    }
    uint32_t stage(uint32_t i) const { return words + combine_handoff::kWordsTrailerStageBytes + i * 32; }
    // the pending rows' trailers, once their rows' writes are acknowledged
    void flush() {
        if (pending == 0) {
            return;
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < pending; ++i) {
            noc_async_write(stage(i), pending_at[i], combine_formats::kTrailerBytes);
        }
        noc_async_writes_flushed();  // (the stage is reused)
        pending = 0;
    }
    // row o (its bf16 values at L1 src) to its destination's next slot of this writer's ring there
    template <typename Table>
    void write_row(const Table& table_acc, uint32_t src, uint32_t o, uint32_t row_bytes) {
        namespace fmt = combine_formats;
        using namespace combine_handoff;
        const uint32_t page = o / 32, tab = words + kWordsTablePageBytes;
        if (page != cached_page) {
            noc_async_read(table_acc.get_noc_addr(page), tab, kTablePageBytes);
            noc_async_read_barrier();
            cached_page = page;
        }
        volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab) + 2 * (o % 32);
        const uint32_t d = table_destination(row[0]);
        invalidate_l1_cache();
        while (grants[d] <= issued[d]) {  // (no granted slot: the pending trailers first, they free slots)
            flush();
            invalidate_l1_cache();
        }
        const uint64_t slot = noc[d] | (ring[d] + (issued[d] % slots[d]) * stride);
        ++issued[d];
        noc_async_write(src, slot, row_bytes);
        volatile tt_l1_ptr uint32_t* tr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage(pending));
        for (uint32_t i = 0; i < fmt::kTrailerBytes / 4; ++i) {
            tr[i] = 0;
        }
        tr[fmt::kTrailerHeader] = row[1];
        tr[fmt::kTrailerWeight] = table_weight_bits(row[0]);
        tr[fmt::kTrailerFlagLow] = 1;
        tr[fmt::kTrailerFlagHigh] = 1;
        asm volatile("fence" ::: "memory");  // (the NoC reads the stage from L1)
        pending_at[pending++] = slot + row_bytes;
    }
};

Handoff g_handoff;  // (~1 KB: not on the RISC's small stack)

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t cb_down = get_named_compile_time_arg_val("cb_down");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");

    constexpr auto down_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;
    constexpr uint32_t DN_TILES = block_tiles * d_tiles;
    constexpr uint32_t FIRST_BLOCK = get_named_compile_time_arg_val("first_block");
    constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");

    // (handoff: the down weights' address is a per-core arg; out_args are the hand-off table's)
    const auto down_acc = TensorAccessor(
        down_args, handoff ? moe_block_args::arg(0) : get_common_arg_val<uint32_t>(0), weight_tile_bytes);
    [[maybe_unused]] Handoff& h = g_handoff;
    if constexpr (handoff) {
        h.init();
    }
    const auto out_acc = TensorAccessor(
        out_args,
        handoff ? h.table : get_common_arg_val<uint32_t>(1),
        handoff ? combine_handoff::kTablePageBytes : ROW_BYTES);

    Noc noc;
    CircularBuffer cbdn(cb_down), cbo(cb_out), cbplan(cb_plan);
    cbplan.wait_front(1);
    invalidate_l1_cache();  // the plan page was written by the reader (another RISC)
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
    const uint32_t units = plan[0];

    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* unit = plan + 1 + u * expert_plan::kUnitWords;
        const uint32_t e = unit[0], first = unit[1], mt = unit[2], rows = unit[3];
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            cbdn.reserve_back(DN_TILES);
            const uint32_t page = (e * hidden_tiles + (FIRST_BLOCK + j) * block_tiles) * d_tiles;
            for (uint32_t i = 0; i < DN_TILES; ++i) {
                noc.async_read(
                    down_acc, cbdn, weight_tile_bytes, {.page_id = page + i}, {.offset_bytes = i * weight_tile_bytes});
            }
            noc.async_read_barrier();
            cbdn.push_back(DN_TILES);
        }
        for (uint32_t m = 0; m < mt; ++m) {
            cbo.wait_front(d_tiles);
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            const uint32_t base = first + m * 32;
            if constexpr (handoff) {
                const uint32_t src = cbo.get_read_ptr();
                for (uint32_t r = 0; r < valid; ++r) {
                    h.write_row(out_acc, src + r * ROW_BYTES, base + r, ROW_BYTES);
                }
                h.flush();
            } else {
                for (uint32_t r = 0; r < valid; ++r) {
                    noc.async_write(cbo, out_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + r});
                }
            }
            noc.async_write_barrier();
            cbo.pop_front(d_tiles);
        }
    }
}
