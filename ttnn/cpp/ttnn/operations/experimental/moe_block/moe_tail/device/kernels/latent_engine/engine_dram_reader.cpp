// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// engine_dram_reader: a latent engine core's DRAM reader - W', own rows' shares, shared expert tiles, output and gates
// Runs on: latent engine cores (plan.engine_cores, engine_columns x 2 num_pairs), RISCV_0 (BRISC), NoC 0
// Responsibilities:
//  - reads from DRAM over NoC 0: its W' K range once a call, its share of this chip's own rows (the combine output,
//    row-major) and its shared expert tiles every row block; pushes them to engine_norm_projection_compute's CBs
//  - the NoC 1 writer can fill the first block's row shares. This kernel still owns all CB_OWN_ROWS pushes.
//  - writes the finished output tiles to DRAM on NoC 0, leaving NoC 1 free for the row and fabric senders
//  - exchanges projection partials and sums with the worker on the other K half
//  - multicasts W' down its half column (NoC 0) with a ready flag or a W_LOADED_SEM bit
//  - zeroes this call's step words and counts in on the lead (BLOCK_GATE_COUNT_SEM); the lead core runs the gate a
//    row block (engine_common.hpp): releases the writers (BLOCK_GATE_GO_SEM multicast) and the gather ports
//    (PORT_READER_GO_SEM / PORT_WRITER_GO_SEM increments)

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"
#include "api/debug/kernel_profiler.hpp"

// (the combine's output: this chip's owned rows, row-major)
constexpr auto own_rows_args = TensorAccessorArgs<0>();
constexpr auto shared_expert_args = TensorAccessorArgs<own_rows_args.next_compile_time_args_offset()>();
constexpr auto output_args = TensorAccessorArgs<shared_expert_args.next_compile_time_args_offset()>();
constexpr uint32_t output_block_stride_bytes =
    get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);
constexpr uint32_t rows_block_stride_bytes = get_named_compile_time_arg_val(moe_tail_named_args::kRowsBlockStrideBytes);
constexpr uint32_t shared_expert_block_stride_bytes =
    get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    constexpr uint32_t tile_row_bytes = tile_bytes / tt::constants::TILE_HEIGHT;  // (a tile column's row-major row)
    size_t arg_index = 0;
    const uint32_t pair = moe_block_args::arg(arg_index++), column_tiles = moe_block_args::arg(arg_index++);
    const uint32_t k_half_first = moe_block_args::arg(arg_index++);
    const uint32_t w_address = moe_block_args::arg(arg_index++), w_bank = moe_block_args::arg(arg_index++);
    const uint32_t w_offset = moe_block_args::arg(arg_index++);
    const uint32_t w_k_first = moe_block_args::arg(arg_index++), w_k_end = moe_block_args::arg(arg_index++);
    // (my half column's NoC x, top and bottom NoC y: the W' multicast)
    const uint32_t my_noc_x = moe_block_args::arg(arg_index++), half_column_top = moe_block_args::arg(arg_index++);
    const uint32_t half_column_bottom = moe_block_args::arg(arg_index++);
    const uint32_t own_rows_address = moe_block_args::arg(arg_index++),
                   share_k_first = moe_block_args::arg(arg_index++);
    const uint32_t share_k_end = moe_block_args::arg(arg_index++);
    const uint32_t shared_expert_address = moe_block_args::arg(arg_index++);
    const uint32_t output_address = moe_block_args::arg(arg_index++), output_tiles = moe_block_args::arg(arg_index++);
    const uint32_t finished_first = moe_block_args::arg(arg_index++);
    const uint32_t finished_count = moe_block_args::arg(arg_index++), steps = moe_block_args::arg(arg_index++);
    const uint32_t own_steps = moe_block_args::arg(arg_index++);
    constexpr uint32_t reduction_column = get_named_compile_time_arg_val(moe_tail_named_args::kReductionColumn);
    const uint32_t column = moe_block_args::arg(arg_index++);
    const bool reduce_row = column == reduction_column;
    const uint32_t partner = moe_block_args::arg(arg_index++);
    // (the gates: the lead core (its NoC x | y << 16), the engine's NoC rectangle, its cores, am I the lead)
    const uint32_t lead_xy = moe_block_args::arg(arg_index++), engine_start_x = moe_block_args::arg(arg_index++);
    const uint32_t engine_start_y = moe_block_args::arg(arg_index++);
    const uint32_t engine_end_x = moe_block_args::arg(arg_index++), engine_end_y = moe_block_args::arg(arg_index++);
    const uint32_t engine_cores = moe_block_args::arg(arg_index++);
    const bool is_lead = moe_block_args::arg(arg_index++) != 0;
    // (the lead: the port cores it releases, x | y << 16)
    const uint32_t num_port_cores = moe_block_args::arg(arg_index++), port_cores = arg_index;
    const uint32_t chunk_order = port_cores + num_port_cores;  // (chunk position -> its owner's TP position)
    volatile tt_l1_ptr uint32_t* step_words =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_STEP_WORDS));
    volatile tt_l1_ptr uint32_t* block_go_source =
        step_words + step_word_offset(STEP_SHARES, BLOCK_GO_SLOT) / sizeof(uint32_t);
    // The writer publishes sums into alternating slots.
    const uint32_t sum_base = get_write_ptr(CB_SUM_OF_SQUARES);
    auto extra = [&](uint32_t i) { return moe_block_args::arg(chunk_order + num_chunks + i); };
    constexpr bool shift_lower_half = transport_mask == moe_tail_transport::kRectangular;
    auto broadcast = [&](uint32_t from, uint32_t to) {
        // The leader belongs to the upper rectangle. Every startup and weight
        // gate must also reach the shifted lower rectangle.
        noc_semaphore_set_multicast_loopback_src(
            from,
            get_noc_multicast_addr(engine_start_x, engine_start_y, engine_end_x, engine_end_y, to),
            shift_lower_half ? engine_cores / 2 : (finish_workers ? engine_cores - 2 : engine_cores));
        if constexpr (shift_lower_half) {
            const auto a = extra(0), b = extra(1);
            noc_semaphore_set_multicast(
                from, get_noc_multicast_addr(a & 65535, a >> 16, b & 65535, b >> 16, to), engine_cores / 2);
        } else if constexpr (finish_workers) {
            const auto a = extra(1), b = extra(2);
            noc_semaphore_set_multicast(from, get_noc_multicast_addr(a & 65535, a >> 16, b & 65535, b >> 16, to), 2);
        }
    };
    // the lead's gate a block: wait for `expected` count-ins on its BLOCK_GATE_COUNT_SEM, then release the writers
    // (BLOCK_GATE_GO_SEM) and the ports. Loop 0: every engine core zeroed its step words; block b > 0: every engine
    // writer and every port reader is done with block b - 1 (they count in at their block's end).
    auto release = [&](uint32_t expected) {
        volatile tt_l1_ptr uint32_t* count = semaphore(BLOCK_GATE_COUNT_SEM);
        noc_semaphore_wait(count, expected);
        *count = 0;  // (re-arm: every count-in of this gate landed; the next gate's come only after this release)
        // (the go's source: the step words' spare slot, not my BLOCK_GATE_GO_SEM - my writer re-arms that one,
        // possibly before the multicast has read it)
        *block_go_source = 1;
        broadcast(reinterpret_cast<uint32_t>(block_go_source), get_semaphore(BLOCK_GATE_GO_SEM));
        for (uint32_t i = 0; i < num_port_cores; ++i) {
            const uint32_t port_xy = moe_block_args::arg(port_cores + i);
            noc_semaphore_inc(get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, get_semaphore(PORT_READER_GO_SEM)), 1);
            noc_semaphore_inc(get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, get_semaphore(PORT_WRITER_GO_SEM)), 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    };
    // Prefetch the first weight range for the lower half and the widest column.
    const bool prefetch = finish_workers && pair == 0 && (k_half_first != 0 || column == 0);
    auto read_weights = [&](uint32_t dest, uint32_t size) {
        noc_async_read(get_noc_addr_from_bank_id<true>(w_bank, w_address + w_offset), dest, size);
    };
    const uint32_t share_tiles = share_k_end - share_k_first;
    const uint32_t first_rows = reader_rows(share_k_first, pair);
    auto load_rows = [&](uint32_t block) {
        const auto rows = TensorAccessor(
            own_rows_args, own_rows_address + block * rows_block_stride_bytes, latent_tiles * tile_row_bytes);
        const uint32_t count = block == 0 ? first_rows : tile_height;
        const uint32_t rotation = split_input ? pair + share_k_first / 7 : my_noc_x + pair;
        for (uint32_t step = 0; step < own_steps; ++step) {
            cb_reserve_back(CB_OWN_ROWS, max_share_tiles);
            if (count != 0) {
                read_input_share(
                    rows,
                    get_write_ptr(CB_OWN_ROWS),
                    step_row_tile(step, pair),
                    k_half_first + share_k_first,
                    share_tiles,
                    rotation,
                    0,
                    count);
                noc_async_read_barrier();
            }
            if (count < tile_height && step == 0) {
                // The writer publishes all of its first-block rows together.
                noc_semaphore_wait(step_words + step_word_offset(STEP_SHARES, INPUT_READY_SLOT) / sizeof(uint32_t), 1);
            }
            cb_push_back(CB_OWN_ROWS, max_share_tiles);
        }
    };
    const uint32_t weight_source = get_write_ptr(CB_UP_WEIGHTS) + w_k_first * column_tiles * w_tile_bytes;
    const uint32_t weight_bytes = (w_k_end - w_k_first) * column_tiles * w_tile_bytes;
    if (prefetch) {
        read_weights(weight_source, weight_bytes);
    }
    {  // this call's step words zeroed here (once: the blocks count on from them), then counted in on the lead; the
       // lead releases the writers and the ports
        DeviceZoneScopedN("TL-ZGATE");
        // Each 16-byte slot holds a single 32-bit counter and alignment padding.
        for (uint32_t i = 0; i < resident_blocks * STEP_WORDS_BYTES / STEP_WORD_BYTES; ++i) {
            step_words[i * (STEP_WORD_BYTES / sizeof(uint32_t))] = 0;
        }
        noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
        if (is_lead) {
            release(engine_cores);
        }
    }
    if (reduce_row) {
        cb_reserve_back(CB_ONES, 1);
        constexpr uint32_t two_bf16_ones = 0x3F803F80u;
        volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
            ones[i] = two_bf16_ones;
        }
        cb_push_back(CB_ONES, 1);
    }
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto shared_expert = TensorAccessor(
            shared_expert_args, shared_expert_address + block * shared_expert_block_stride_bytes, tile_bytes);
        if (!pipeline_blocks && block > 0 &&
            is_lead) {  // (block b's gate: every engine writer and every port reader done with block b - 1)
            DeviceZoneScopedN("TL-LGATE");
            release(engine_cores + num_port_cores);
        }
        if (!pipeline_blocks || block == 0) {
            DeviceZoneScopedN("TL-RMREAD");
            load_rows(block);
        }
        if (block == 0) {  // W' once a call: resident in CB_UP_WEIGHTS for every block
            {              // Finish the first local reads before the main wave of weight requests.
                           // Letting every worker issue its burst early stalls the gather ports.
                DeviceZoneScopedN("TL-WGATE");
                noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(W_GATE_COUNT_SEM)), 1);
                volatile tt_l1_ptr uint32_t* go = semaphore(W_GATE_GO_SEM);
                if (is_lead) {
                    volatile tt_l1_ptr uint32_t* count = semaphore(W_GATE_COUNT_SEM);
                    noc_semaphore_wait(count, engine_cores);
                    *count = 0;  // (re-arm: every core's one increment landed)
                    *go = 1;
                    broadcast(get_semaphore(W_GATE_GO_SEM), get_semaphore(W_GATE_GO_SEM));
                    noc_async_write_barrier();
                }
                while (*go == 0) {
                    invalidate_l1_cache();
                }
                *go = 0;  // (re-arm: one set a call)
            }
            {  // W': my K range of my half column's [K half][column_tiles] (one contiguous bank region: one burst),
               // then down the half column
                DeviceZoneScopedN("TL-WLOAD");
                // Use concurrent bank reads with multiple windows so the next block's
                // row reads can start earlier. Keep the multicast order unchanged.
                const uint32_t words = reinterpret_cast<uint32_t>(step_words);
                auto wait_previous_range = [&]() {
                    while (pair > 0 && !weight_ready(words, pair - 1)) {
                        invalidate_l1_cache();
                    }
                };
                // Pipelined calls overlap bank reads. Serialize the multicasts in K order.
                if constexpr (!pipeline_blocks) {
                    wait_previous_range();
                }
                if (!prefetch) {
                    read_weights(weight_source, weight_bytes);
                }
                noc_async_read_barrier();
                if constexpr (pipeline_blocks) {
                    wait_previous_range();
                }
                const uint32_t x = finish_workers ? extra(0) : my_noc_x;
                const bool upper = k_half_first == 0;
                // A regular upper worker sends to the other three workers here.
                // Its row writer handles the displaced fourth peer.
                const bool duplicate = finish_workers && upper && pair != 0;
                const uint32_t count = num_pairs - 1 - duplicate;

                const auto range = [&](uint32_t a) {
                    return get_noc_multicast_addr(x, half_column_top, x, half_column_bottom, a);
                };
                if constexpr (linked_weights) {
                    // The local read barrier made this range available. Keep the multicast
                    // route through the final flag write on the same VC. Peers can
                    // then consume the range without a separate atomic notification.
                    auto* ready = weight_flag(words, pair);
                    *ready = 1;
                    const uint32_t flag = reinterpret_cast<uint32_t>(ready);
                    noc_async_write_multicast(
                        weight_source, range(weight_source), weight_bytes, count, /*linked=*/true);
                    noc_semaphore_set_multicast(flag, range(flag), count);
                } else {
                    if (count != 0) {
                        if (weight_bytes != 0) {
                            noc_async_write_multicast(weight_source, range(weight_source), weight_bytes, count);
                            // The ready atomic can overtake unacknowledged writes to peer L1.
                            noc_async_write_barrier();
                        }
                        noc_semaphore_inc_multicast(range(get_semaphore(W_LOADED_SEM)), 1u << pair, count);
                    }
                    noc_semaphore_inc(get_noc_addr(get_semaphore(W_LOADED_SEM)), 1u << pair);
                }
            }
        }
        if (pipeline_blocks && block + 1 < row_blocks) {
            // Compute consumes this block's local rows before projecting it.
            load_rows(block + 1);
        }
        if (delegates_output(column, reduction_column)) {
            constexpr uint32_t fp32_tile_bytes = moe_block_tiles::kFp32TileBytes;
            const uint32_t helper = extra(3);
            const uint32_t half = extra(4);
            const uint32_t group = reduce_row;
            auto dst = [&](uint32_t addr) { return get_noc_addr(helper & 65535, helper >> 16, addr); };
            noc_semaphore_wait_min(semaphore(FINISH_BASE_SEM), 1);
            const uint32_t base = *semaphore(FINISH_BASE_SEM);
            for (uint32_t step = 0; step < steps; ++step) {
                cb_wait_front(CB_FINISHED, moe_tail_finish::partials);
                cb_wait_front(CB_SUM_OF_SQUARES, 1);
                if (block) {
                    noc_semaphore_wait_min(semaphore(FINISH_CREDIT_SEM), step + 1);
                }
                const uint32_t slot = moe_tail_finish::groups * step + group;
                const uint32_t target =
                    base + (slot * moe_tail_finish::group_pages + half * moe_tail_finish::half_pages) * fp32_tile_bytes;
                noc_async_write(get_read_ptr(CB_FINISHED), dst(target), column_tiles * fp32_tile_bytes);
                noc_async_write(
                    get_read_ptr(CB_SUM_OF_SQUARES),
                    dst(target + moe_tail_finish::partials * fp32_tile_bytes),
                    fp32_tile_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(dst(get_semaphore(2 * group + half)), 1);
                cb_pop_front(CB_FINISHED, moe_tail_finish::partials);
                cb_pop_front(CB_SUM_OF_SQUARES, 1);
            }
            continue;
        }
        auto exchange = [&](uint32_t step) {
            constexpr uint32_t bytes = moe_block_tiles::kFp32TileBytes;
            const uint32_t global_step = block * steps + step;
            // Both partners advance one slot per exchange. The peer sent g-1
            // after consuming g-2, so the double-buffered slot is free on both.
            cb_reserve_back(CB_EXCHANGE_RECEIVE, exchange_tiles);
            const uint32_t slot = get_write_ptr(CB_EXCHANGE_RECEIVE);
            const uint32_t window = block % resident_blocks;
            const uint32_t ready = window * STEP_WORDS_BYTES + step_word_offset(STEP_SHARES, SUM_READY_SLOT);
            noc_semaphore_wait_min(step_words + ready / sizeof(uint32_t), global_step + 1);
            auto dest = [&](uint32_t offset) { return get_noc_addr(partner & 65535, partner >> 16, offset); };

            noc_async_write(get_read_ptr(CB_EXCHANGE_SEND), dest(slot), (column_tiles - finished_count) * bytes);
            noc_async_write(sum_base + (global_step % 2) * bytes, dest(slot + (exchange_tiles - 1) * bytes), bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(dest(get_semaphore(PARTNER_EXCHANGE_SEM)), 1);
            cb_pop_front(CB_EXCHANGE_SEND, exchange_tiles);

            // Compute needs this notification before consuming and popping
            // the local sum. The preceding barrier has retired both sources.
            noc_semaphore_wait_min(semaphore(PARTNER_EXCHANGE_SEM), global_step + 1);
            cb_push_back(CB_EXCHANGE_RECEIVE, exchange_tiles);
        };
        const auto output = TensorAccessor(output_args, output_address + block * output_block_stride_bytes, tile_bytes);
        auto first_tile = [&](uint32_t step) {
            const uint32_t row_tile = step_row_tile(landing_step(step, transport_mask != 0, pair), pair);
            const uint32_t output_row_tile =
                moe_block_args::arg(chunk_order + row_tile / row_tiles_per_chunk) * row_tiles_per_chunk +
                row_tile % row_tiles_per_chunk;
            return output_row_tile * output_tiles + finished_first;
        };
        auto write_output = [&](uint32_t step) {
            cb_wait_front(CB_OUTPUT, finished_count);
            const uint32_t source = get_read_ptr(CB_OUTPUT);
            const uint32_t first = first_tile(step);
            for (uint32_t j = 0; j < finished_count; ++j) {
                noc_async_write(source + j * tile_bytes, output.get_noc_addr(first + j), tile_bytes);
            }
            // Source storage can be reused once the writes leave L1. Wait for
            // the DRAM acknowledgments together at the block boundary.
            noc_async_writes_flushed();
            cb_pop_front(CB_OUTPUT, finished_count);
        };
        for (uint32_t step = 0; step < steps; ++step) {
            // On four-step calls, defer the residual read while weights are still loading.
            const bool pack_first = split_input && step + 1 < steps;
            if (pack_first) {
                cb_wait_front(CB_EXCHANGE_SEND, exchange_tiles);
            }
            const uint32_t first = first_tile(step);
            cb_reserve_back(CB_SHARED_EXPERT, finished_count);
            const uint32_t destination = get_write_ptr(CB_SHARED_EXPERT);
            for (uint32_t j = 0; j < finished_count; ++j) {
                noc_async_read(shared_expert.get_noc_addr(first + j), destination + j * tile_bytes, tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(CB_SHARED_EXPERT, finished_count);
            if (!pack_first) {
                cb_wait_front(CB_EXCHANGE_SEND, exchange_tiles);
            }
            exchange(step);
            // Compute finishes step g-1 after projecting g. The residual CB holds
            // at least two steps, so the next residual can always be queued first.
            if (step > 0) {
                write_output(step - 1);
            }
        }
        if (steps > 0) {
            write_output(steps - 1);
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
