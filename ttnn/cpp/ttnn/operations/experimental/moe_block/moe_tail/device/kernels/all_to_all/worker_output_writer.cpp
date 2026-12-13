// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Worker BRISC reads the optional shared expert and publishes the tilized result in L1.
// Only the local destination goes directly to DRAM. Ports read the other columns on chip.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb: the compute's output, the z-ready words' CB - the same address on the
// ports; the zero gate's semaphore id)
constexpr uint32_t CB_SHARED_EXPERT = 2, CB_OUTPUT = 3, CB_Z_READY = 5, ZERO_GATE_SEM = 0;

void kernel_main() {
    constexpr bool has_shared = get_named_compile_time_arg_val(moe_tail_named_args::kHasSharedExpert) != 0;
    constexpr uint32_t slots = get_named_compile_time_arg_val(moe_tail_named_args::kOutputSlots);
    constexpr bool recycle = get_named_compile_time_arg_val(moe_tail_named_args::kRecycleSlots) != 0;
    constexpr uint32_t ready_words = get_named_compile_time_arg_val(moe_tail_named_args::kReadyWords);
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr auto output_args = TensorAccessorArgs<0>();
    constexpr auto aux_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    // row blocks: their count and, a block, the output's rows that much further in every bank (bytes)
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    constexpr uint32_t capacity = get_named_compile_time_arg_val(moe_tail_named_args::kBlockCapacity);
    constexpr uint32_t output_block_stride_bytes =
        get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);
    constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    auto read_shared = [&](uint32_t address, uint32_t first_tile) {
        const auto shared = TensorAccessor(aux_args, address, tile_bytes);
        cb_reserve_back(CB_SHARED_EXPERT, worker_columns);
        const uint32_t dest = get_write_ptr(CB_SHARED_EXPERT);
        for (uint32_t col = 0; col < worker_columns; ++col) {
            noc_async_read(shared.get_noc_addr(first_tile + col), dest + col * tile_bytes, tile_bytes);
        }
    };
    constexpr bool early_shared = has_shared && !skip_padding && moe_block_args::kEnabled;
    if constexpr (early_shared) {
        // Source 1 in sources_of is the shared expert, refreshed on a cache hit. Only
        // the starting column and delay are needed before the table arrives. The normal
        // read barrier below still precedes publication of the first row.
        moe_block_args::load_with_work<3>([&]() {
            noc_async_read_set_trid(1);
            const uint32_t address = get_common_arg_val<uint32_t>(moe_block_args::kCommonIndex + 6 + 1);
            const uint32_t start_delay = get_arg_val<uint32_t>(1);
            if (start_delay != 0) {
                riscv_wait(start_delay);
            }
            read_shared(address, get_arg_val<uint32_t>(0));
        });
    } else {
        moe_block_args::load();
    }
    size_t arg_index = 0;
    const uint32_t output_address = moe_block_args::arg(arg_index++), aux_address = moe_block_args::arg(arg_index++);
    const uint32_t first_column = moe_block_args::arg(arg_index++), owned_row_tiles = moe_block_args::arg(arg_index++);
    const uint32_t hidden_tiles = moe_block_args::arg(arg_index++), block_tiles = moe_block_args::arg(arg_index++);
    const uint32_t my_position = moe_block_args::arg(arg_index++), z_ready_address = get_write_ptr(CB_Z_READY);
    const uint32_t padding_args = arg_index;  // (the padding args, at a fixed place)
    if constexpr (skip_padding) {
        arg_index += 7;
    }
    const uint32_t num_carrying_ports = moe_block_args::arg(arg_index++);
    const uint32_t carrying_ports = arg_index;  // (x | y << 16 each)
    constexpr uint32_t shared_stride =
        get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);
    const uint32_t my_block_owner = first_column / block_tiles;  // (the TP position my columns' block goes to)
    auto await_ports = [&]() {
        volatile tt_l1_ptr uint32_t* gate =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ZERO_GATE_SEM));
        noc_semaphore_wait_min(gate, num_carrying_ports);
        noc_semaphore_inc(get_noc_addr(get_semaphore(ZERO_GATE_SEM)), 0u - num_carrying_ports);
        noc_async_atomic_barrier();
    };
    PaddedRows padded_rows{};
    if constexpr (skip_padding) {
        padded_rows = read_padded_rows(padding_args, get_write_ptr(CB_PADDING_SCRATCH) + PADDING_SCRATCH_WRITER_OFFSET);
    }
    bool zero_tile_ready = false;
    uint32_t slot = 0;
    for (uint32_t block = 0; block < row_blocks; ++block) {
        if constexpr (has_shared && !skip_padding) {
            if (block != 0 || !early_shared) {
                read_shared(aux_address + block * shared_stride, first_column);
            }
        }
        const auto output = TensorAccessor(output_args, output_address + block * output_block_stride_bytes, tile_bytes);
        if (block == 0) {
            await_ports();
        }
        uint32_t first_row = 0;
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            first_row = first_owned_row(padding_args, block);
            live_mask = live_row_tile_mask(padded_rows, first_row, owned_row_tiles);
            if (has_shared && block == 0 && live_mask != 0) {
                const uint32_t delay = moe_block_args::arg(carrying_ports + num_carrying_ports);
                if (delay != 0) {
                    riscv_wait(delay);
                }
            }
        }
        for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
            if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                continue;  // (nor counted in: the ports skip it too)
            }
            if constexpr (has_shared) {
                // Prefetch within a live run. Restart after a gap without reserving a CB slot for padding.
                if constexpr (skip_padding) {
                    if (row_tile == 0 || !row_tile_is_live<true>(live_mask, row_tile - 1)) {
                        read_shared(aux_address + block * shared_stride, row_tile * hidden_tiles + first_column);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_SHARED_EXPERT, worker_columns);
                if (row_tile + 1 < owned_row_tiles && row_tile_is_live<skip_padding>(live_mask, row_tile + 1)) {
                    read_shared(aux_address + block * shared_stride, (row_tile + 1) * hidden_tiles + first_column);
                }
            }
            // Compute packs only live tiles. The ports advance the same slot index, across block boundaries.
            constexpr uint32_t tile_stride = recycle ? worker_columns : 0;
            cb_wait_front(CB_OUTPUT, slot * tile_stride + worker_columns);
            if (my_block_owner == my_position) {
                const uint32_t tiles_l1 = get_read_ptr(CB_OUTPUT) + slot * tile_stride * tile_bytes;
                const uint32_t first_tile = (my_position * owned_row_tiles + row_tile) * block_tiles + first_column -
                                            my_block_owner * block_tiles;
                for (uint32_t column = 0; column < worker_columns; ++column) {
                    noc_async_write(
                        tiles_l1 + column * tile_bytes, output.get_noc_addr(first_tile + column), tile_bytes);
                }
                noc_async_write_barrier();
            } else {
                const uint32_t counter = z_ready_address + sizeof(uint32_t) * (ready_words * slot + my_block_owner);
                for (uint32_t i = 0; i < num_carrying_ports; ++i) {
                    const uint32_t port_xy = moe_block_args::arg(carrying_ports + i);
                    noc_semaphore_inc(get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, counter), 1);
                }
            }
            ++slot;
            if constexpr (recycle) {
                // Hold the whole window until every carrying port has pulled the last remote tile.
                if (slot == slots) {
                    await_ports();
                    cb_pop_front(CB_OUTPUT, slots * worker_columns);
                    slot = 0;
                }
            } else {
                cb_pop_front(CB_OUTPUT, worker_columns);  // No slot can be overwritten in this call.
            }
        }
        if constexpr (skip_padding) {
            // my output's padding row tiles - every chip's owned rows of my SP row, my block's columns: zeros, the
            // units (row tile, worker_columns columns) round-robin over the workers; nothing else writes them
            const uint32_t column_groups = block_tiles / worker_columns, num_workers = hidden_tiles / worker_columns;
            const uint32_t worker_index = first_column / worker_columns;
            const uint32_t units = (hidden_tiles / block_tiles) * owned_row_tiles * column_groups;
            const uint32_t sp_row_first_row = first_row - my_position * tt::constants::TILE_HEIGHT * owned_row_tiles;
            const uint32_t zero_tile = get_write_ptr(CB_PADDING_SCRATCH) + PADDING_SCRATCH_ZERO_TILE_OFFSET;
            for (uint32_t unit = worker_index; unit < units; unit += num_workers) {
                const uint32_t row_tile = unit / column_groups, column_group = unit % column_groups;
                if (active && padded_tile_real(padded_rows, sp_row_first_row, row_tile)) {
                    continue;
                }
                if (!zero_tile_ready) {
                    // The zero tile has its own scratch space and stays valid across row blocks.
                    static_assert(tile_bytes % MEM_ZEROS_SIZE == 0);
                    for (uint32_t offset = 0; offset < tile_bytes; offset += MEM_ZEROS_SIZE) {
                        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero_tile + offset, MEM_ZEROS_SIZE);
                    }
                    noc_async_read_barrier();
                    zero_tile_ready = true;
                }
                for (uint32_t column = 0; column < worker_columns; ++column) {
                    noc_async_write(
                        zero_tile,
                        output.get_noc_addr(row_tile * block_tiles + column_group * worker_columns + column),
                        tile_bytes);
                }
            }
            noc_async_write_barrier();
        }
        noc_async_atomic_barrier();
    }
}
