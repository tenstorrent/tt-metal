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
//  - exchanges partial projections and sums on NoC 0 for the K3.1 panel schedule
//  - multicasts W' down its half column (NoC 0) with a ready flag or a W_LOADED_SEM bit
//  - zeroes this call's step words and counts in on the lead (BLOCK_GATE_COUNT_SEM); the lead core runs the gate a
//    row block (engine_common.hpp): releases the writers (BLOCK_GATE_GO_SEM multicast) and the gather ports
//    (PORT_READER_GO_SEM / PORT_WRITER_GO_SEM increments)

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_input.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_partition.hpp"
#include "api/debug/kernel_profiler.hpp"

// (the combine's output: this chip's owned rows, row-major)
constexpr auto own_rows_args = TensorAccessorArgs<0>();
constexpr auto shared_expert_args = TensorAccessorArgs<own_rows_args.next_compile_time_args_offset()>();
constexpr auto output_args = TensorAccessorArgs<shared_expert_args.next_compile_time_args_offset()>();
constexpr uint32_t output_block_stride_bytes =
    get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);
// row blocks: their count and, a block, the own rows' / shared expert's rows that much further in every bank (bytes)
constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr uint32_t rows_block_stride_bytes = get_named_compile_time_arg_val(moe_tail_named_args::kRowsBlockStrideBytes);
constexpr uint32_t shared_expert_block_stride_bytes =
    get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);
// (a share's tiles at most: the CB_OWN_ROWS block pushed for every own step)
constexpr uint32_t max_share_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kMaxShareTiles);

void kernel_main() {
    load_engine_args<false>();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    constexpr uint32_t tile_row_bytes = tile_bytes / tt::constants::TILE_HEIGHT;  // (a tile column's row-major row)
    size_t arg_index = 0;
    const uint32_t pair = moe_block_args::arg(arg_index++), column_tiles = moe_block_args::arg(arg_index++);
    const uint32_t k_half_first = moe_block_args::arg(arg_index++);
    const uint32_t w_address = moe_block_args::arg(arg_index++), w_bank = moe_block_args::arg(arg_index++);
    const uint32_t w_offset = moe_block_args::arg(arg_index++);
    const uint32_t w_k_first = moe_block_args::arg(arg_index++), w_k_end = moe_block_args::arg(arg_index++);
    // (my half column's NoC x, top and bottom NoC y: the W' multicast)
    [[maybe_unused]] const uint32_t my_noc_x = moe_block_args::arg(arg_index++),
                                    half_column_top = moe_block_args::arg(arg_index++);
    const uint32_t half_column_bottom = moe_block_args::arg(arg_index++);
    const uint32_t own_rows_address = moe_block_args::arg(arg_index++),
                   share_k_first = moe_block_args::arg(arg_index++);
    const uint32_t share_k_end = moe_block_args::arg(arg_index++);
    const uint32_t shared_expert_address = moe_block_args::arg(arg_index++);
    const uint32_t output_address = moe_block_args::arg(arg_index++), output_tiles = moe_block_args::arg(arg_index++);
    const uint32_t finished_first = moe_block_args::arg(arg_index++);
    const uint32_t finished_count = moe_block_args::arg(arg_index++), steps = moe_block_args::arg(arg_index++);
    const uint32_t own_steps = moe_block_args::arg(arg_index++);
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
    volatile tt_l1_ptr uint32_t* block_go_source = step_words + step_word_offset(STEP_BLOCK_GO, 0) / sizeof(uint32_t);
    // Save both bases before the first exchange. The sum CB holds two pages.
    const uint32_t sum_base = get_write_ptr(CB_SUM_OF_SQUARES);
    const uint32_t peer_base = get_write_ptr(CB_EXCHANGE_RECEIVE);
    auto extra = [&](uint32_t i) { return moe_block_args::arg(chunk_order + num_chunks + i); };
    constexpr bool shift_lower_half = get_named_compile_time_arg_val(moe_tail_named_args::kShiftLowerHalf) != 0;
    auto broadcast = [&](uint32_t from, uint32_t to) {
        // The leader belongs to the upper rectangle. Every startup, weight
        // and diagnostic gate must also reach the shifted lower rectangle.
        noc_semaphore_set_multicast_loopback_src(
            from,
            get_noc_multicast_addr(engine_start_x, engine_start_y, engine_end_x, engine_end_y, to),
            shift_lower_half ? engine_cores / 2 : (finish_workers ? engine_cores - 2 : engine_cores));
        if constexpr (shift_lower_half) {
            const auto a = extra(0), b = extra(1);
            noc_semaphore_set_multicast(
                from, get_noc_multicast_addr(a & 65535, a >> 16, b & 65535, b >> 16, to), engine_cores / 2);
        } else if constexpr (finish_workers) {
            const auto a = extra(2), b = extra(3);
            noc_semaphore_set_multicast(from, get_noc_multicast_addr(a & 65535, a >> 16, b & 65535, b >> 16, to), 2);
        }
    };
    auto release_ports = [&]() {
        for (uint32_t i = 0; i < num_port_cores; ++i) {
            const uint32_t port_xy = moe_block_args::arg(port_cores + i);
            noc_semaphore_inc(get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, get_semaphore(PORT_READER_GO_SEM)), 1);
            noc_semaphore_inc(get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, get_semaphore(PORT_WRITER_GO_SEM)), 1);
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
#ifndef MOE_TAIL_ISOLATE_GATHER
        release_ports();
#endif
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    };
    // In the two-window layout, prefetch the first weight range on all lower
    // workers of pair zero and on the upper six-tile worker. The six-tile column
    // needs both halves to finish before its output worker can start.
    // Wait for the prefetched weights immediately before multicast.
    const bool prefetch = finish_workers && pair == 0 && (k_half_first != 0 || column_tiles == 6);
    auto read_weights = [&](uint32_t dest, uint32_t size) {
        noc_async_read(get_noc_addr_from_bank_id<true>(w_bank, w_address + w_offset), dest, size);
    };
    const uint32_t share_tiles = share_k_end - share_k_first;
    // my share of my own rows of a block, row-major (the combine's output: the TILE_HEIGHT rows of row tile t, K tiles
    // k_half_first + share_k_first ..), own step by own step, a whole max_share_tiles block each (the CB's pointer
    // then wraps on whole blocks, block after block): the compute tilizes each into its landing slot (the other steps'
    // shares land by the fabric)
    auto issue_own_share = [&](const auto& own_rows, uint32_t own_step) {
        const uint32_t row_tile = step_row_tile(own_step, pair);
        cb_reserve_back(CB_OWN_ROWS, max_share_tiles);
        const uint32_t destination = get_write_ptr(CB_OWN_ROWS);
        // Inactive transport columns still advance their CBs for each local step.
        if (share_tiles == 0) {
            return;
        }
        // Rotate the first DRAM bank across workers without changing the tilize layout.
        const uint32_t rows = split_input ? input_reader_rows(share_k_first) : tt::constants::TILE_HEIGHT;
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t i =
                split_input ? input_row(j, pair, share_k_first) : (j + my_noc_x + pair) % tt::constants::TILE_HEIGHT;
            noc_async_read(
                own_rows.get_noc_addr(
                    row_tile * tt::constants::TILE_HEIGHT + i, (k_half_first + share_k_first) * tile_row_bytes),
                destination + i * share_tiles * tile_row_bytes,
                share_tiles * tile_row_bytes);
        }
    };
    // Match the compute kernel's CB_ONES wait on every block layout.
    // Keep the longer calls' existing spacing between initial reads.
    constexpr bool reducer_only_ones = shift_lower_half && row_blocks == 1 && max_steps == 4;
    // Let pair zero start reading while clearing the step words. The
    // input stays private until the usual read barrier below.
#if defined(ARCH_BLACKHOLE)
    constexpr bool first_row = row_blocks == 1 && (reducer_only_ones || max_steps == 8) && k_half_tiles == 56 &&
                               engine_columns == 11 && num_pairs == 5 && num_chunks == 4;
#else
    constexpr bool first_row = false;
#endif
    const bool writer_input = split_input || writer_reads_input(share_k_first, pair);
    const bool early = launch_input && pair < input_pairs && (split_input || !writer_input);
    const bool issued = early || (first_row && own_steps && pair == 0 && (split_input || !writer_input));
    if (early) {
        // The read used the first empty slot. Reserve it here before the
        // ordinary input barrier and CB push, even for inactive columns.
        cb_reserve_back(CB_OWN_ROWS, max_share_tiles);
    } else if (issued) {
        const auto first_rows = TensorAccessor(own_rows_args, own_rows_address, latent_tiles * tile_row_bytes);
        issue_own_share(first_rows, 0);
    }
    // On either eight-step schedule, eligible workers initially have
    // no local input traffic on NoC 0. Keep the weight read independent of
    // the writer's NoC 1 input fence. The weight barrier below covers both
    // this prefix and the remaining bytes issued after the gate.
    constexpr bool linked_weights =
        use_weight_flags(get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask));
    constexpr bool overlap_weights = linked_weights && row_blocks == 1 && max_steps == 8 && !finish_workers;
    constexpr bool prime_second =
        linked_weights && finish_workers && pipeline_blocks && row_blocks == 2 && max_steps == 8;
    const uint32_t weight_source = get_write_ptr(CB_UP_WEIGHTS) + w_k_first * column_tiles * w_tile_bytes;
    const uint32_t weight_bytes = (w_k_end - w_k_first) * column_tiles * w_tile_bytes;
    constexpr uint32_t first_limit = prime_second ? 16 * 1024 : 8 * 1024;
    const bool early_range = prime_second ? pair == 1 && k_half_first == 0 : overlap_weights && pair == 0;
    const uint32_t first_bytes = early_range && (writer_input || share_tiles == 0)
                                     ? (weight_bytes < first_limit ? weight_bytes : first_limit)
                                     : 0;
    // On the four-step schedule, use NoC 1 for the tail of the weight
    // range on the wide and reduction columns. The mask leaves column
    // nine empty. Its step-zero arrival slot holds four local words.
    constexpr uint32_t suffix = 24 * 1024;
    const bool assist = split_input && weight_bytes > suffix && (column_tiles == 6 || share_k_first == 21);
    const uint32_t reader_bytes = assist ? weight_bytes - suffix : weight_bytes;
    auto* const request = step_words + share_word_offset(0, 9) / sizeof(uint32_t);
    if (first_bytes) {
        read_weights(weight_source, first_bytes);
    }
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
        if (assist) {
            request[1] = w_bank;
            request[2] = w_address + w_offset + reader_bytes;
            request[3] = weight_source + reader_bytes;
            request[0] = suffix;
        }
        noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
        if (is_lead) {
            release(engine_cores);
        }
    }
    if (!reducer_only_ones || extra(2) != 0) {
        cb_reserve_back(CB_ONES, 1);
        constexpr uint32_t two_bf16_ones = 0x3F803F80u;
        volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
            ones[i] = two_bf16_ones;
        }
        cb_push_back(CB_ONES, 1);
    }
    auto read_own_share = [&](const auto& own_rows, uint32_t own_step, bool already_issued = false) {
        if (!already_issued) {
            issue_own_share(own_rows, own_step);
        }
        // Empty slots can advance while weights arrive. Always fence real
        // tiles here, including later windows on a NoC 1 input worker.
        if (first_bytes == 0 || share_tiles != 0) {
            noc_async_read_barrier();
        }
        if constexpr (split_input) {
            // The local barrier covers only the NoC 0 slice. The writer signals
            // after its own barrier and after this worker cleared the word.
            noc_semaphore_wait(step_words + step_word_offset(STEP_SHARES, INPUT_READY_SLOT) / sizeof(uint32_t), 1);
        }
        cb_push_back(CB_OWN_ROWS, max_share_tiles);
    };
    for (uint32_t block = 0; block < row_blocks; ++block) {
        // (a page: one latent row)
        const auto own_rows = TensorAccessor(
            own_rows_args, own_rows_address + block * rows_block_stride_bytes, latent_tiles * tile_row_bytes);
        const auto shared_expert = TensorAccessor(
            shared_expert_args, shared_expert_address + block * shared_expert_block_stride_bytes, tile_bytes);
        if (!pipeline_blocks && block > 0 &&
            is_lead) {  // (block b's gate: every engine writer and every port reader done with block b - 1)
            DeviceZoneScopedN("TL-LGATE");
            release(engine_cores + num_port_cores);
        }
        if (!pipeline_blocks || block == 0) {
            DeviceZoneScopedN("TL-RMREAD");
            if (block == 0 && writer_input && !split_input) {
                // A single signal still covers both local rows on the other pairs.
                noc_semaphore_wait(step_words + step_word_offset(STEP_SHARES, INPUT_READY_SLOT) / sizeof(uint32_t), 1);
                for (uint32_t own_step = 0; own_step < own_steps; ++own_step) {
                    if (own_step != 0 && publish_rows_separately(pair, share_tiles)) {
                        noc_semaphore_wait(
                            step_words + step_word_offset(STEP_SHARES, INPUT_READY_SLOT + 1) / sizeof(uint32_t), 1);
                    }
                    cb_reserve_back(CB_OWN_ROWS, max_share_tiles);
                    cb_push_back(CB_OWN_ROWS, max_share_tiles);
                }
            } else {
                for (uint32_t own_step = 0; own_step < own_steps; ++own_step) {
                    read_own_share(own_rows, own_step, issued && block == 0 && own_step == 0);
                }
            }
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
                    while (pair > 0 && !weight_ready(linked_weights, words, pair - 1)) {
                        invalidate_l1_cache();
                    }
                };
                const uint32_t source = weight_source;
                const uint32_t bytes = weight_bytes;
                uint32_t issued_bytes = first_bytes;
                if constexpr (overlap_weights) {
                    // Read up to 32 KiB one range ahead. Pair 1 starts at
                    // the gate along with pair 0. Each later pair waits for
                    // the flag two ranges back. The remaining read and the
                    // multicast both wait for the immediately preceding flag.
                    if (pair > 0) {
                        while (pair > 1 && !weight_ready(true, words, pair - 2)) {
                            invalidate_l1_cache();
                        }
                        constexpr uint32_t ahead_limit = 32 * 1024;
                        issued_bytes = bytes < ahead_limit ? bytes : ahead_limit;
                        read_weights(source, issued_bytes);
                    }
                }
                // On the four-step schedule column zero projects six tiles. Start
                // its final weight read when pair three is ready to multicast.
                // The unused column-zero arrival word in step three is outside
                // the five weight flags. The zero gate clears it once per call.
                const bool overlap_last = split_input && column_tiles == 6;
                const uint32_t read_go = words + share_word_offset(3, 0);
                if (overlap_last && pair == 4) {
                    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(read_go), 1);
                } else if (!pipeline_blocks) {
                    wait_previous_range();
                } else if constexpr (!linked_weights && finish_workers && max_steps == 8 && row_blocks == 2) {
                    // On the two-block bitmask path, give earlier K ranges
                    // priority at the DRAM banks. This only spaces requests.
                    // The wait below still orders the weight multicasts.
                    constexpr uint32_t pair_spacing_cycles = 345;
                    if (pair > 0) {
                        riscv_wait(pair * pair_spacing_cycles);
                    }
                }
                if (!prefetch) {
                    if (issued_bytes < reader_bytes) {
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(w_bank, w_address + w_offset + issued_bytes),
                            source + issued_bytes,
                            reader_bytes - issued_bytes);
                    }
                }
                // A row-ready signal from NoC 1 does not retire the NoC 0 prefetch.
                noc_async_read_barrier();
                // Neither network can publish the range on its own.
                // The multicast below always covers the full weight_bytes.
                if (assist) {
                    noc_semaphore_wait(request, 0);
                }
                // Reads may overlap the preceding transfer. Multicasts stay in K order.
                if (pipeline_blocks || (overlap_last && pair == 4)) {
                    wait_previous_range();
                }
                const uint32_t x = finish_workers ? extra(1) : my_noc_x;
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
                    if (overlap_last && pair == 3) {
                        noc_semaphore_inc(get_noc_addr(my_noc_x, half_column_bottom, read_go), 1);
                    }
                    noc_async_write_multicast(source, range(source), bytes, count, /*linked=*/true);
                    noc_semaphore_set_multicast(flag, range(flag), count);
                } else {
                    if (count != 0) {
                        if (bytes != 0) {
                            noc_async_write_multicast(source, range(source), bytes, count);
                        }
                        noc_async_writes_flushed();
                        noc_semaphore_inc_multicast(range(get_semaphore(W_LOADED_SEM)), 1u << pair, count);
                    }
                    noc_semaphore_inc(get_noc_addr(get_semaphore(W_LOADED_SEM)), 1u << pair);
                }
            }
        }
        if (pipeline_blocks && block + 1 < row_blocks) {
            // Compute consumes this block's local rows before projecting it.
            const auto next_rows = TensorAccessor(
                own_rows_args, own_rows_address + (block + 1) * rows_block_stride_bytes, latent_tiles * tile_row_bytes);
            for (uint32_t own_step = 0; own_step < own_steps; ++own_step) {
                read_own_share(next_rows, own_step);
            }
        }
#ifdef MOE_TAIL_ISOLATE_GATHER
        // Diagnostic only. Count prefilled landing slots before starting the real port kernels.
        // No second use of the block counter by a port is possible before release_ports().
        if (is_lead) {
            volatile tt_l1_ptr uint32_t* ready = semaphore(BLOCK_GATE_COUNT_SEM);
            noc_semaphore_wait(ready, engine_cores);
            *ready = 0;
            {
                DeviceZoneScopedN("TL-GATHER");
                release_ports();
                // The weight gate is idle once all weights are in L1. Reuse its counter for
                // receiver completion, including the notification to every non-watcher.
                volatile tt_l1_ptr uint32_t* received = semaphore(W_GATE_COUNT_SEM);
                noc_semaphore_wait(received, engine_cores);
                *received = 0;
            }
            broadcast(reinterpret_cast<uint32_t>(block_go_source), get_semaphore(W_GATE_GO_SEM));
            noc_async_write_barrier();
        }
#endif
        constexpr bool two_columns = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile) != 0;
        const bool second = two_columns && extra(6);
        // The second column finishes its last step locally, in parallel
        // with the helper's last output for column zero.
        const bool local_last = second && block + 1 == row_blocks;
        const uint32_t delegated =
            ((finish_workers || edge_finish) && (column_tiles == 6 || second)) ? steps - local_last : 0;
        if (delegated) {
            constexpr uint32_t fp32_tile_bytes = moe_block_tiles::kFp32TileBytes;
            constexpr uint32_t finished_cb = 5;
            // Two gate coordinates precede the helper on rectangular rows.
            // The displaced layout passes four coordinates instead.
            constexpr uint32_t helper_arg = edge_finish ? 2 : 4;
            const uint32_t helper = extra(helper_arg);
            const uint32_t half = extra(helper_arg + 1);
            auto dst = [&](uint32_t addr) { return get_noc_addr(helper & 65535, helper >> 16, addr); };
            noc_semaphore_wait_min(semaphore(FINISH_BASE_SEM), 1);
            const uint32_t base = *semaphore(FINISH_BASE_SEM);
            for (uint32_t step = 0; step < delegated; ++step) {
                cb_wait_front(finished_cb, 6);
                cb_wait_front(CB_SUM_OF_SQUARES, 1);
                if (two_columns && block) {
                    noc_semaphore_wait_min(semaphore(FINISH_CREDIT_SEM), step + 1);
                }
                const uint32_t slot = two_columns ? 2 * step + second : block * steps + step;
                const uint32_t target = base + (slot * finish_group_pages + half * finish_half_pages) * fp32_tile_bytes;
                noc_async_write(get_read_ptr(finished_cb), dst(target), column_tiles * fp32_tile_bytes);
                noc_async_write(get_read_ptr(CB_SUM_OF_SQUARES), dst(target + 6 * fp32_tile_bytes), fp32_tile_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(dst(get_semaphore(2 * second + half)), 1);
                cb_pop_front(finished_cb, 6);
                cb_pop_front(CB_SUM_OF_SQUARES, 1);
            }
            if (!local_last) {
                continue;
            }
        }
        static_assert(!balance_outputs || reader_exchange);
        const OutputPartition partition{finished_count, column_tiles == 5 && !second, finished_first};
        auto exchange = [&](uint32_t step, bool pack_ready) {
            constexpr uint32_t bytes = moe_block_tiles::kFp32TileBytes;
            const uint32_t global_step = block * steps + step;
            auto local = [&](uint32_t slot) {
                return step_words + (block * STEP_WORDS_BYTES + step_word_offset(STEP_SHARES, slot)) / sizeof(uint32_t);
            };
            // The writer can advance to the next panel once it has published
            // the sum. Copy this sum before compute can release its slot.
            if (local_last) {
                // Only the reader consumes this column's sum CB. Supply the final
                // local sum beside the peer data in the unused exchange window.
                cb_wait_front(CB_SUM_OF_SQUARES, 1);
                noc_async_write(
                    get_read_ptr(CB_SUM_OF_SQUARES), get_noc_addr(peer_base + exchange_tiles * bytes), bytes);
            } else {
                noc_semaphore_wait_min(local(SUM_READY_SLOT), step + 1);
            }
            const uint32_t partner = *local(PARTNER_XY_SLOT);
            const uint32_t slot = peer_base + (local_last ? 0 : step) * exchange_tiles * bytes;
            auto dest = [&](uint32_t offset) { return get_noc_addr(partner & 65535, partner >> 16, offset); };
            if (!pack_ready) {
                cb_wait_front(CB_EXCHANGE_SEND, exchange_tiles);
            }
            noc_async_write(get_read_ptr(CB_EXCHANGE_SEND), dest(slot), (column_tiles - partition.count(step)) * bytes);
            noc_async_write(sum_base + (global_step % 2) * bytes, dest(slot + (exchange_tiles - 1) * bytes), bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(dest(get_semaphore(PARTNER_EXCHANGE_SEM)), 1);
            cb_pop_front(CB_EXCHANGE_SEND, exchange_tiles);

            // Compute needs this notification before consuming and popping
            // the local sum. The preceding barrier has retired both sources.
            noc_semaphore_wait_min(semaphore(PARTNER_EXCHANGE_SEM), local_last ? 1 : global_step + 1);
            if (local_last) {
                cb_pop_front(CB_SUM_OF_SQUARES, 1);
            }
            const uint32_t pages = local_last ? 2 * exchange_tiles : exchange_tiles;
            cb_reserve_back(CB_EXCHANGE_RECEIVE, pages);
            cb_push_back(CB_EXCHANGE_RECEIVE, pages);
        };
        const auto output = TensorAccessor(output_args, output_address + block * output_block_stride_bytes, tile_bytes);
        auto first_tile = [&](uint32_t step) {
            const uint32_t row_tile = step_row_tile(
                landing_step(step, get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) != 0, pair),
                pair);
            const uint32_t output_row_tile =
                moe_block_args::arg(chunk_order + row_tile / row_tiles_per_chunk) * row_tiles_per_chunk +
                row_tile % row_tiles_per_chunk;
            return output_row_tile * output_tiles + partition.first(finished_first, step);
        };
        auto write_output = [&](uint32_t step) {
            constexpr bool striped_output =
                balance_outputs && finish_workers && pipeline_blocks && max_steps == 8 && row_blocks == 2 &&
                get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == 0b11001111011;
            cb_wait_front(CB_OUTPUT, partition.pages());
            const uint32_t source = get_read_ptr(CB_OUTPUT);
            const uint32_t first = first_tile(step);
            // Rotate the unicast channel between steps. Adjacent outputs have disjoint
            // destinations and the block write barrier retires every channel.
            const uint32_t vc = striped_output ? (step & 3) : NOC_UNICAST_WRITE_VC;
            for (uint32_t j = 0; j < partition.count(step); ++j) {
                noc_async_write(source + j * tile_bytes, output.get_noc_addr(first + j), tile_bytes, noc_index, vc);
            }
            // Source storage can be reused once the writes leave L1. Wait for
            // the DRAM acknowledgments together at the block boundary.
            noc_async_writes_flushed();
            cb_pop_front(CB_OUTPUT, partition.pages());
        };
        for (uint32_t step = delegated; step < steps; ++step) {
            // Let this worker finish loading its weights before the
            // first residual read. Move the projection pack wait here while
            // compute still has the next projection to hide the read.
            const bool pack_ready = split_input && step + 1 < steps;
            if (pack_ready) {
                cb_wait_front(CB_EXCHANGE_SEND, exchange_tiles);
            }
            const uint32_t first = first_tile(step);
            cb_reserve_back(CB_SHARED_EXPERT, partition.pages());
            const uint32_t destination = get_write_ptr(CB_SHARED_EXPERT);
            for (uint32_t j = 0; j < partition.count(step); ++j) {
                noc_async_read(shared_expert.get_noc_addr(first + j), destination + j * tile_bytes, tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(CB_SHARED_EXPERT, partition.pages());
            if (reader_exchange || local_last) {
                exchange(step, pack_ready);
            }
            // Compute finishes step g-1 after projecting g. The residual CB holds
            // at least two steps, so the next residual can always be queued first.
            if (step > delegated) {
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
