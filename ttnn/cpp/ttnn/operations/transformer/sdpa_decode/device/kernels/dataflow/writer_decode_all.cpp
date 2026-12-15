// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/debug/assert.h"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "dataflow_common.hpp"

#define MAX_TREE_REDUCTION_ROUNDS 6

void kernel_main() {
    Noc noc;

    constexpr uint32_t B = get_compile_time_arg_val(0);     // batch size
    constexpr uint32_t PNHt = get_compile_time_arg_val(1);  // padded number of heads in tiles
    constexpr uint32_t St = get_compile_time_arg_val(2);    // full sequence length of kv cache in tiles
    constexpr uint32_t DHt = get_compile_time_arg_val(3);   // head dim
    constexpr uint32_t vDHt = get_compile_time_arg_val(4);  // head dim for V
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);  // number of tiles in seqlen of a k/v/mask chunk
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(6);
    constexpr uint32_t zero_scalar_packed = get_compile_time_arg_val(7);
    constexpr uint32_t scale_val = get_compile_time_arg_val(8);
    constexpr uint32_t num_cores_per_batch = get_compile_time_arg_val(9);           // num cores per batch
    constexpr uint32_t num_cores = get_compile_time_arg_val(10);                    // num running cores in total
    constexpr uint32_t reducer_semaphore_id = get_compile_time_arg_val(11);         // semaphore ID for reducer
    uint32_t reducer_semaphore_addr = get_semaphore(reducer_semaphore_id);          // semaphore for reducer
    constexpr uint32_t output_semaphore_id = get_compile_time_arg_val(12);          // semaphore ID for sender
    constexpr bool is_out_sharded = get_compile_time_arg_val(13);
    constexpr uint32_t k_chunk_size = get_compile_time_arg_val(14);
    constexpr uint32_t num_q_heads = get_compile_time_arg_val(15);
    constexpr uint32_t num_kv_heads = get_compile_time_arg_val(16);
    constexpr uint32_t num_cores_per_head = get_compile_time_arg_val(17);
    constexpr uint32_t num_heads_per_core = get_compile_time_arg_val(18);
    constexpr uint32_t num_reducer_cores = get_compile_time_arg_val(19);
    constexpr uint32_t num_output_cores = get_compile_time_arg_val(20);
    constexpr uint32_t ELEMENT_SIZE = get_compile_time_arg_val(21);
    constexpr bool is_causal = get_compile_time_arg_val(22) == 1;
    constexpr uint32_t max_dynamic_chunk_size = get_compile_time_arg_val(23);
    constexpr uint32_t q_heads_parallel_factor = get_compile_time_arg_val(24);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(25);
    constexpr uint32_t num_tree_reduction_rounds = get_compile_time_arg_val(26);
    constexpr uint32_t original_block_size = get_compile_time_arg_val(27);
    constexpr bool has_block_padding = original_block_size > 0 && original_block_size < 32;
    constexpr bool use_dual_noc_v = (get_compile_time_arg_val(28) & 1) == 1;
    constexpr bool is_paged_attention = ((get_compile_time_arg_val(28) >> 1) & 1) == 1;
    constexpr bool fuse_concat_heads = ((get_compile_time_arg_val(28) >> 2) & 1) == 1;
    constexpr uint32_t block_size_t = get_compile_time_arg_val(29);
    constexpr uint32_t capacity_t = get_compile_time_arg_val(30);
    constexpr uint32_t Bkv = get_compile_time_arg_val(31);
    constexpr uint32_t batches_per_core = get_compile_time_arg_val(32);

    constexpr auto out_args = TensorAccessorArgs<33>();
    constexpr auto v_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_identity_scale_in = tt::CBIndex::c_5;
    constexpr uint32_t cb_m_in = tt::CBIndex::c_6;
    constexpr uint32_t cb_l_in = tt::CBIndex::c_7;
    // #44366: c_8 is the writer-only cur_pos CB after the split.
    // Compute reads from c_15 (see sdpa_flash_decode.cpp), so the writer
    // owns c_8 alone and can always pop it.
    constexpr uint32_t cb_cur_pos = tt::CBIndex::c_8;
    constexpr uint32_t cb_id_page_table = tt::CBIndex::c_9;
    constexpr uint32_t cb_col_identity = tt::CBIndex::c_11;
    constexpr uint32_t cb_zero_in = tt::CBIndex::c_12;
    constexpr uint32_t cb_sliding_window_mask_in = tt::CBIndex::c_13;  // Separate buffer for sliding window mask
    constexpr uint32_t cb_block_pad_mask = tt::CBIndex::c_14;          // Block padding mask (block_size < TILE_HEIGHT)
    constexpr uint32_t cb_out_o = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_worker = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_m = tt::CBIndex::c_17;
    constexpr uint32_t cb_out_l = tt::CBIndex::c_18;
    constexpr uint32_t cb_intermed_out =
        tt::CBIndex::c_19;  // this cb holds the output intermediates from other worker cores
    constexpr uint32_t cb_out = tt::CBIndex::c_20;

    uint32_t arg_idx = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t worker_id_for_reduce = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t worker_id_for_output = get_arg_val<uint32_t>(arg_idx++);
    const bool is_worker = get_arg_val<uint32_t>(arg_idx++) == 0;
    const bool do_output = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t cur_head_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t base_batch = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_output = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cur_pos_arg = get_arg_val<uint32_t>(arg_idx++);

    // Tree reduction parameters
    const bool is_tree_root = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t parent_core_in_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t send_at_round = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_children = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t my_active_rounds = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t reduction_group_base_idx = get_arg_val<uint32_t>(arg_idx++);

    // Semaphore encoding: each round uses a 4-bit field (nibble) in the semaphore value
    // Round 0: bits 0-3, Round 1: bits 4-7, Round 2: bits 8-11, etc.
    // step_semaphore_inc[r] = 1 << (r * 4) is the value to add to increment round r's counter
    constexpr uint32_t step_semaphore_inc[6] = {1, 16, 256, 4096, 65536, 1048576};
    // step_semaphore_shift[r] = r * 4 is the bit position to read round r's counter
    constexpr uint32_t step_semaphore_shift[6] = {0, 4, 8, 12, 16, 20};

    // Read children_per_round array

    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
        children_per_round[r] = get_arg_val<uint32_t>(arg_idx++);
    }

    // Read reduction group physical core coordinates
    tt_l1_ptr uint32_t* reduction_group_core_xs = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_cores_per_head;
    tt_l1_ptr uint32_t* reduction_group_core_ys = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_cores_per_head;

    // idle core
    if (out_addr == 0) {
        return;
    }
    // Get cur_pos (once for all batches on this core)
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos_arr[batches_per_core];
    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        cur_pos_arr[bi] = cur_pos_base;
    }
    if constexpr (is_causal) {
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos_arr[0] = cur_pos_arg;
        } else {
            CircularBuffer cb_index(cb_cur_pos);
            cb_index.wait_front(1);
            uint32_t index_cb_ptr = cb_index.get_read_ptr();
            volatile tt_l1_ptr uint32_t* index_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_cb_ptr);
            for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
                const uint32_t b_i = base_batch + bi * num_cores;
                cur_pos_arr[bi] = index_ptr[(uint32_t)(b_i / q_heads_parallel_factor)];
            }
            cb_index.pop_front(1);
        }
    }

    tt_l1_ptr uint32_t* all_reducer_noc_x = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_reducer_cores;
    tt_l1_ptr uint32_t* all_reducer_noc_y = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_reducer_cores;
    tt_l1_ptr uint32_t* all_output_noc_x = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_output_cores;
    tt_l1_ptr uint32_t* all_output_noc_y = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx++));

    uint32_t reduce_core_index = (base_batch * num_cores_per_batch) / num_cores_per_head + cur_head_group;
    uint32_t reduce_core_noc_x = all_reducer_noc_x[reduce_core_index];
    uint32_t reduce_core_noc_y = all_reducer_noc_y[reduce_core_index];

    constexpr uint32_t out_chunk_tiles = PNHt * vDHt;
    constexpr uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr uint32_t tile_bytes_intermed = get_tile_size(cb_intermed_out);
    const auto out_writer = TensorAccessor(out_args, out_addr);
    volatile tt_l1_ptr uint32_t* in0_receiver_semaphore_addr_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reducer_semaphore_addr);
    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<tile_bytes, num_cores>();
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t v_barrier_threshold = get_barrier_read_threshold<v_tile_bytes, num_cores>();
    const auto v_reader = TensorAccessor(v_args, v_addr);

    // Prepare static scalar/zero tiles ONCE (reused across all batches on this core)
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    dataflow_kernel_lib::prepare_zero_tile<cb_zero_in>();
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), identity_scalar_packed);

    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        const uint32_t cur_batch = base_batch + bi * num_cores;
        uint32_t cur_pos = cur_pos_arr[bi];
        if constexpr (is_causal) {
            if (cur_pos == UINT32_MAX) {
                continue;
            }
        }

        // When block_size < TILE_HEIGHT, convert cur_pos to padded tile space.
        if constexpr (has_block_padding && is_causal) {
            cur_pos = (cur_pos / original_block_size) * 32 + (cur_pos % original_block_size);
        }

        auto Sk_chunk_t_dynamic = get_dynamic_Sk_chunk_t<Sk_chunk_t, max_dynamic_chunk_size>(cur_pos);
        auto k_chunk_size_dynamic = Sk_chunk_t_dynamic * tt::constants::TILE_HEIGHT;

        // Sequence length assignment
        auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk] =
            get_workload_for_core(
                cur_pos,
                cur_batch,
                core_num_in_reduce,
                num_cores_per_head,
                k_chunk_size_dynamic,
                sliding_window_size > 0 ? std::optional<uint32_t>(sliding_window_size) : std::nullopt);

        bool has_local_data = (k_chunk_start != k_chunk_end);
        if (!has_local_data) {
            continue;
        }

        uint32_t num_active_children = 0;
        uint32_t active_children_per_round[MAX_TREE_REDUCTION_ROUNDS];
        uint32_t num_active_rounds = 0;

        for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
            uint32_t child_id = children_per_round[r];
            if (child_id != UINT32_MAX && child_id < k_num_chunks) {
                active_children_per_round[r] = child_id;
                num_active_children++;
                num_active_rounds = r + 1;
            } else {
                active_children_per_round[r] = UINT32_MAX;
            }
        }

        const bool should_send_to_parent = (parent_core_in_group != UINT32_MAX);

        uint32_t num_cores_to_wait = num_cores_per_head - 1;
        if (num_cores_per_head > k_num_chunks) {
            num_cores_to_wait = k_num_chunks - 1;
        }
        uint32_t num_tiles_to_wait = (out_chunk_tiles + 2 * PNHt) * num_cores_to_wait;

        if (has_local_data && k_chunk_start == window_start_chunk && window_start_unaligned > 0) {
            generate_sliding_window_mask<cb_sliding_window_mask_in, PNHt>(
                k_num_chunks, Sk_chunk_t_dynamic, window_start_unaligned);
        }

        if constexpr (has_block_padding) {
            if (bi == 0) {
                generate_block_padding_mask<cb_block_pad_mask, PNHt>(Sk_chunk_t_dynamic, original_block_size);
            }
        }

        const bool single_chunk_causal_fast =
            is_causal && (Sk_chunk_t > 0) && (PNHt == 1) && (num_cores_per_head == 1) &&
            (sliding_window_size == 0) && !has_block_padding &&
            (k_num_chunks == 1) && (k_chunk_start == 0) && (k_chunk_end == 1);

        if constexpr (is_causal) {
            if (single_chunk_causal_fast) {
                CircularBuffer cb_mask(cb_mask_in);
                cb_mask.reserve_back(Sk_chunk_t_dynamic);
                const uint32_t cur_pos_in_tile = cur_pos & 31u;
                if (cur_pos_in_tile != 31u) {
                    constexpr uint32_t NEG_INF = 0xFF80FF80;
                    constexpr uint32_t mask_tile_bytes = get_tile_size(cb_mask_in);
                    fill_tile_partial<mask_tile_bytes>(cb_mask_in, 0, cur_pos_in_tile, NEG_INF);
                }
                cb_mask.push_back(Sk_chunk_t_dynamic);
            } else {
                generate_mask<cb_mask_in, PNHt>(k_num_chunks, Sk_chunk_t_dynamic, cur_pos);
            }
        }

        uint32_t barrier_count = 0;
        const uint32_t v_chunk_tiles = Sk_chunk_t_dynamic * vDHt;
        uint32_t v_barrier_count = 0;
        const uint32_t valid_kv_rows_t = is_causal ? (cur_pos / tt::constants::TILE_HEIGHT + 1) : UINT32_MAX;
        volatile tt_l1_ptr uint32_t* page_table_ptr_u32 = nullptr;
        if constexpr (use_dual_noc_v && is_paged_attention) {
            CircularBuffer cb_page_table(cb_id_page_table);
            cb_page_table.wait_front(1);
            invalidate_l1_cache();
            page_table_ptr_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_page_table.get_read_ptr());
        }

        if (!fuse_concat_heads || bi == 0) {
            noc.async_write_barrier();  // #19201 BH hang workaround
        }

        const uint32_t v_batch_offset = ((cur_batch / q_heads_parallel_factor) % Bkv) * num_kv_heads * St * vDHt;

        auto read_v_for_head = [&](uint32_t h_idx) {
            if constexpr (is_paged_attention) {
                for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
                    const uint32_t k_chunk_start_row_num = k_chunk * Sk_chunk_t_dynamic;
                    read_v<
                        cb_v_in,
                        vDHt,
                        num_kv_heads,
                        block_size_t,
                        v_tile_bytes,
                        v_barrier_threshold,
                        false,
                        false,
                        capacity_t>(
                        v_chunk_tiles,
                        h_idx,
                        Sk_chunk_t_dynamic,
                        k_chunk_start_row_num,
                        v_reader,
                        nullptr,
                        page_table_ptr_u32,
                        v_barrier_count,
                        0,
                        0,
                        valid_kv_rows_t,
                        cur_batch + 4u,
                        single_chunk_causal_fast);
                }
            } else {
                CircularBuffer cb_v(cb_v_in);
                uint32_t v_tid = v_batch_offset + h_idx * St * vDHt + k_chunk_start * Sk_chunk_t_dynamic * vDHt;
                for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
                    const uint32_t k_row_start = k_chunk * Sk_chunk_t_dynamic;
                    const uint32_t valid_in_chunk =
                        (k_row_start >= valid_kv_rows_t)
                            ? 0u
                            : ((valid_kv_rows_t - k_row_start < Sk_chunk_t_dynamic)
                                   ? (valid_kv_rows_t - k_row_start)
                                   : Sk_chunk_t_dynamic);
                    cb_v.reserve_back(v_chunk_tiles);
                    uint32_t v_wr = cb_v.get_write_ptr();
                    uint32_t v_bc = 0;
                    bool did_zero = false;
                    const uint32_t v_rot = cur_batch + 4u;
                    const uint32_t row_off = (valid_in_chunk > 1u) ? ((v_rot >> 2) % valid_in_chunk) : 0u;
                    const uint32_t col_off = v_rot & (vDHt - 1u);
                    for (uint32_t ri = 0; ri < valid_in_chunk; ++ri) {
                        const uint32_t r = (ri + row_off < valid_in_chunk) ? (ri + row_off) : (ri + row_off - valid_in_chunk);
                        const uint32_t row_tid = v_tid + r * vDHt;
                        const uint32_t row_wr = v_wr + r * vDHt * v_tile_bytes;
                        for (uint32_t ci = 0; ci < vDHt; ++ci) {
                            const uint32_t col = (ci + col_off) & (vDHt - 1u);
                            noc.async_read(
                                v_reader,
                                CoreLocalMem<uint32_t>(row_wr + col * v_tile_bytes),
                                v_tile_bytes,
                                {.page_id = row_tid + col},
                                {});
                            if (++v_bc == v_barrier_threshold) {
                                noc.async_read_barrier();
                                v_bc = 0;
                            }
                        }
                    }
                    if (!single_chunk_causal_fast) {
                        for (uint32_t r = valid_in_chunk; r < Sk_chunk_t_dynamic; ++r) {
                            noc.async_write_zeros(CoreLocalMem<uint32_t>(v_wr + r * vDHt * v_tile_bytes), vDHt * v_tile_bytes);
                            did_zero = true;
                        }
                    }
                    v_tid += Sk_chunk_t_dynamic * vDHt;
                    noc.async_read_barrier();
                    if (did_zero) {
                        noc.write_zeros_l1_barrier();
                    }
                    cb_v.push_back(v_chunk_tiles);
                }
            }
        };

    constexpr bool do_head_rot = use_dual_noc_v && (num_cores_per_head == 1) &&
                                 (num_heads_per_core > 1) && ((num_heads_per_core & (num_heads_per_core - 1u)) == 0u);
    const uint32_t head_start = cur_head_group * num_heads_per_core;
    const uint32_t head_rot = do_head_rot ? (cur_batch & (num_heads_per_core - 1u)) : 0u;
    auto head_at = [&](uint32_t hi) -> uint32_t {
        return head_start + (do_head_rot ? ((hi + head_rot) & (num_heads_per_core - 1u)) : hi);
    };
    const bool prefetch_next_v = use_dual_noc_v && is_tree_root && (num_active_children == 0) &&
                                 (k_chunk_end - k_chunk_start == 1) && (num_heads_per_core > 1);
    if constexpr (use_dual_noc_v) {
        if (prefetch_next_v) {
            read_v_for_head(head_at(0));
        }
    }

    for (uint32_t hi = 0; hi < num_heads_per_core; ++hi) {
        const uint32_t cur_head = head_at(hi);
        if constexpr (use_dual_noc_v) {
            if (prefetch_next_v) {
                if (hi + 1 < num_heads_per_core) {
                    read_v_for_head(head_at(hi + 1));
                }
            } else {
                read_v_for_head(cur_head);
            }
        }
        // Tree reduction: receive from children at each round
        // Each round, we wait for one child (if any), read remote_sum, remote_max, remote_output, and push to CBs
        // The compute kernel processes each child's data before we move to the next round
        // Only receive from children that actually have data
        if (num_active_children > 0) {
            // If there are workers, then head must be split across workers
            ASSERT(num_heads_per_core == 1);

            for (uint32_t round = 0; round < num_active_rounds; ++round) {
                uint32_t child_id = active_children_per_round[round];
                if (child_id != UINT32_MAX) {
                    // Wait for this specific child to send its results
                    // Poll until round-specific nibble is >= 1
                    // Each round uses a 4-bit field: round 0 = bits 0-3, round 1 = bits 4-7, etc.
                    while (true) {
                        invalidate_l1_cache();
                        uint32_t sem_val = *in0_receiver_semaphore_addr_ptr;
                        uint8_t step_sem = (sem_val >> step_semaphore_shift[round]) & 0x0F;
                        if (step_sem >= 1) {
                            break;
                        }
                    }

                    // Now read the data from the intermediate buffer
                    constexpr uint32_t tile_bytes_intermed = get_tile_size(cb_intermed_out);
                    constexpr uint32_t o_read_size = out_chunk_tiles * tile_bytes_intermed;
                    constexpr uint32_t ml_read_size = PNHt * tile_bytes_intermed;

                    // Calculate offset based on round (child writes at round offset)
                    uint32_t block_offset = round * (out_chunk_tiles + 2 * PNHt) * tile_bytes_intermed;
                    CircularBuffer cb_intermed(cb_intermed_out);
                    const uint8_t noc_id = noc.get_noc_id();
                    const uint32_t my_noc_x = my_x[noc_id];
                    const uint32_t my_noc_y = my_y[noc_id];
                    uint32_t intermed_l1_read_addr = cb_intermed.get_read_ptr() + block_offset;
                    UnicastEndpoint intermed_src;

                    // Reserve space in CBs and read data
                    // Order: l, m, o (same as sender writes)
                    CircularBuffer cb_l(cb_l_in);
                    cb_l.reserve_back(PNHt);
                    uint32_t l_write_ptr = cb_l.get_write_ptr();
                    noc.async_read(
                        intermed_src,
                        CoreLocalMem<uint32_t>(l_write_ptr),
                        ml_read_size,
                        {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = intermed_l1_read_addr},
                        {});
                    intermed_l1_read_addr += ml_read_size;
                    noc.async_read_barrier();
                    cb_l.push_back(PNHt);

                    CircularBuffer cb_m(cb_m_in);
                    cb_m.reserve_back(PNHt);
                    uint32_t m_write_ptr = cb_m.get_write_ptr();
                    noc.async_read(
                        intermed_src,
                        CoreLocalMem<uint32_t>(m_write_ptr),
                        ml_read_size,
                        {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = intermed_l1_read_addr},
                        {});
                    intermed_l1_read_addr += ml_read_size;
                    noc.async_read_barrier();
                    cb_m.push_back(PNHt);

                    CircularBuffer cb_o(cb_out_o);
                    cb_o.reserve_back(out_chunk_tiles);
                    uint32_t o_write_ptr = cb_o.get_write_ptr();
                    noc.async_read(
                        intermed_src,
                        CoreLocalMem<uint32_t>(o_write_ptr),
                        o_read_size,
                        {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = intermed_l1_read_addr},
                        {});
                    noc.async_read_barrier();
                    cb_o.push_back(out_chunk_tiles);
                }
            }
        }

        // SENDER: send intermediates to parent (only need to do this ONCE, once you send you are done)
        // We have data (checked at function start), so send it
        if (!is_tree_root && should_send_to_parent) {
            // Wait for compute to finish writing to cb_out_worker, cb_out_m, cb_out_l
            CircularBuffer cb_out_w(cb_out_worker);
            CircularBuffer cb_out_m_buf(cb_out_m);
            CircularBuffer cb_out_l_buf(cb_out_l);
            CircularBuffer cb_intermed(cb_intermed_out);
            cb_out_w.wait_front(out_chunk_tiles);
            cb_out_m_buf.wait_front(PNHt);
            cb_out_l_buf.wait_front(PNHt);

            constexpr uint32_t tile_bytes = get_tile_size(cb_out_worker);
            uint32_t block_offset = send_at_round * (out_chunk_tiles + 2 * PNHt) * tile_bytes;
            constexpr uint32_t o_write_size = out_chunk_tiles * tile_bytes;
            constexpr uint32_t ml_write_size = PNHt * tile_bytes;

            // Get parent's NOC address
            uint32_t parent_noc_x = reduction_group_core_xs[parent_core_in_group];
            uint32_t parent_noc_y = reduction_group_core_ys[parent_core_in_group];
            uint32_t output_write_addr = cb_intermed.get_write_ptr() + block_offset;
            UnicastEndpoint output_dst;

            // Send l, m, o to parent (same order as original worker_compute)
            noc.async_write(
                CoreLocalMem<uint32_t>(cb_out_l_buf.get_read_ptr()),
                output_dst,
                ml_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            output_write_addr += ml_write_size;
            noc.async_write(
                CoreLocalMem<uint32_t>(cb_out_m_buf.get_read_ptr()),
                output_dst,
                ml_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            output_write_addr += ml_write_size;
            noc.async_write(
                CoreLocalMem<uint32_t>(cb_out_w.get_read_ptr()),
                output_dst,
                o_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            noc.async_write_barrier();
            // Reducer semaphore lives at the same L1 offset on every core, so Semaphore<>::up()
            // (which encodes the dst NoC addr from local_l1_addr_) is the correct fit here.
            Semaphore<>(reducer_semaphore_id).up(noc, parent_noc_x, parent_noc_y, step_semaphore_inc[send_at_round]);

            // pop front
            cb_out_w.pop_front(out_chunk_tiles);
            cb_out_m_buf.pop_front(PNHt);
            cb_out_l_buf.pop_front(PNHt);
            noc.async_atomic_barrier();
            // Senders can return, dont need to participate
            return;
        }

        if (!is_tree_root) {
            return;
        }

        // ROOT CORE REMAINING WRITER WORK
        // Offset for current batch
        uint32_t out_tile_id = cur_batch * out_chunk_tiles;
        CircularBuffer cb_out_buf(cb_out);
        if constexpr (num_kv_heads > 1 || !is_out_sharded) {
            cb_out_buf.wait_front(out_chunk_tiles);
        }
        noc.async_writes_flushed();

        if constexpr (num_kv_heads > 1) {
            // if gqa, we will need to write partial outputs for each head
            // we are assuming here that num_heads_to_write = nh/nkv is a power of 2 here, so that we don't write
            // partial across phase
            constexpr uint32_t num_heads_to_write = num_q_heads / num_kv_heads;  // each head is one row in a tile
            if (!is_out_sharded) {
                if constexpr (fuse_concat_heads) {
                    constexpr uint32_t FACE_LINE_BYTES = 16 * ELEMENT_SIZE;
                    constexpr uint32_t FACE_BYTES = 256 * ELEMENT_SIZE;
                    constexpr uint32_t total_hidden_tiles = num_q_heads * vDHt;
                    const uint32_t out_tile_row = cur_batch >> 5;
                    const uint32_t ri = cur_batch & 31u;
                    const uint32_t dst_off0 = (ri < 16u) ? (ri * FACE_LINE_BYTES)
                                                         : (2 * FACE_BYTES + (ri - 16u) * FACE_LINE_BYTES);
                    const uint32_t dst_row_base = out_tile_row * total_hidden_tiles;
                    const uint32_t l1_base_addr = cb_out_buf.get_read_ptr();

                    for (uint32_t d_i = 0; d_i < vDHt; ++d_i) {
                        const uint32_t d = (d_i + cur_batch) % vDHt;
                        const uint32_t tile_l1 = l1_base_addr + d * tile_bytes;
                        for (uint32_t head = 0; head < num_heads_to_write; ++head) {
                            const uint32_t h = cur_head * num_heads_to_write + head;
                            const uint32_t src_off0 = h * FACE_LINE_BYTES;
                            const uint32_t dst_tid = dst_row_base + h * vDHt + d;
                            noc.async_write(
                                CoreLocalMem<uint32_t>(tile_l1 + src_off0),
                                out_writer,
                                FACE_LINE_BYTES,
                                {},
                                {.page_id = dst_tid, .offset_bytes = dst_off0});
                            noc.async_write(
                                CoreLocalMem<uint32_t>(tile_l1 + src_off0 + FACE_BYTES),
                                out_writer,
                                FACE_LINE_BYTES,
                                {},
                                {.page_id = dst_tid, .offset_bytes = dst_off0 + FACE_BYTES});
                            if (++barrier_count == barrier_threshold) {
                                noc.async_writes_flushed();
                                barrier_count = 0;
                            }
                        }
                    }
                    constexpr uint32_t B_pad = ((B + 31u) / 32u) * 32u;
                    if (cur_head == 0 && cur_batch < (B_pad - B)) {
                        const uint32_t zero_l1 = CircularBuffer(cb_zero_in).get_read_ptr();
                        for (uint32_t pad_row = B + cur_batch; pad_row < B_pad; pad_row += B) {
                            const uint32_t p_tr = pad_row >> 5;
                            const uint32_t p_ri = pad_row & 31u;
                            const uint32_t p_off0 = (p_ri < 16u) ? (p_ri * FACE_LINE_BYTES)
                                                                 : (2 * FACE_BYTES + (p_ri - 16u) * FACE_LINE_BYTES);
                            const uint32_t p_base = p_tr * total_hidden_tiles;
                            for (uint32_t t = 0; t < total_hidden_tiles; ++t) {
                                noc.async_write(
                                    CoreLocalMem<uint32_t>(zero_l1),
                                    out_writer,
                                    FACE_LINE_BYTES,
                                    {},
                                    {.page_id = p_base + t, .offset_bytes = p_off0});
                                noc.async_write(
                                    CoreLocalMem<uint32_t>(zero_l1),
                                    out_writer,
                                    FACE_LINE_BYTES,
                                    {},
                                    {.page_id = p_base + t, .offset_bytes = p_off0 + FACE_BYTES});
                                if (++barrier_count == barrier_threshold) {
                                    noc.async_writes_flushed();
                                    barrier_count = 0;
                                }
                            }
                        }
                    }
                } else {
                    barrier_count = write_partial_tiles_to_memory<cb_out, ELEMENT_SIZE, barrier_threshold, PNHt>(
                        out_tile_id, out_writer, barrier_count, cur_head, num_heads_to_write, out_chunk_tiles);
                }
            }
            // sharded out case
            else if (do_output) {
                constexpr uint32_t SUBTILE_LINE_BYTES = 16 * ELEMENT_SIZE;
                // read from reducer cores
                constexpr uint32_t num_reducers_per_output = num_reducer_cores / num_output_cores;
                constexpr uint32_t num_reducers_to_wait = num_reducers_per_output - 1;
                Semaphore<>(output_semaphore_id).wait(num_reducers_to_wait);

                uint32_t reduce_core_read_index_start = (cur_batch * num_cores_per_batch) / num_cores_per_head;

                UnicastEndpoint out_src;
                const uint32_t peer_l1_base = cb_out_buf.get_read_ptr();
                for (uint32_t reduce_core_read_index = reduce_core_read_index_start + 1;
                     reduce_core_read_index < reduce_core_read_index_start + num_reducers_per_output;
                     reduce_core_read_index++) {
                    uint32_t reduce_core_read_noc_x = all_reducer_noc_x[reduce_core_read_index];
                    uint32_t reduce_core_read_noc_y = all_reducer_noc_y[reduce_core_read_index];

                    for (uint32_t tile = 0; tile < out_chunk_tiles; ++tile) {
                        uint32_t l1_write_addr = cb_out_buf.get_write_ptr() + tile * tile_bytes;
                        uint32_t peer_tile_base = peer_l1_base + tile * tile_bytes;
                        // write partial output for each head
                        for (uint32_t head = 0; head < num_heads_to_write; ++head) {
                            uint32_t starting_row = cur_head * num_heads_to_write + head;
                            uint32_t in_tile_offset_by_starting_head =
                                starting_row < 16 ? starting_row * SUBTILE_LINE_BYTES
                                                  : (starting_row - 16) * SUBTILE_LINE_BYTES + 512 * ELEMENT_SIZE;
                            uint32_t peer_addr_head = peer_tile_base + in_tile_offset_by_starting_head;
                            uint32_t l1_write_addr_head = l1_write_addr + in_tile_offset_by_starting_head;

                            // First phase
                            noc.async_read(
                                out_src,
                                CoreLocalMem<uint32_t>(l1_write_addr_head),
                                SUBTILE_LINE_BYTES,
                                {.noc_x = reduce_core_read_noc_x,
                                 .noc_y = reduce_core_read_noc_y,
                                 .addr = peer_addr_head},
                                {});

                            // Second phase
                            noc.async_read(
                                out_src,
                                CoreLocalMem<uint32_t>(l1_write_addr_head + 256 * ELEMENT_SIZE),
                                SUBTILE_LINE_BYTES,
                                {.noc_x = reduce_core_read_noc_x,
                                 .noc_y = reduce_core_read_noc_y,
                                 .addr = peer_addr_head + 256 * ELEMENT_SIZE},
                                {});

                            if (++barrier_count == barrier_threshold) {
                                noc.async_read_barrier();
                                barrier_count = 0;
                            }
                        }
                    }
                }
                noc.async_read_barrier();
            } else {
                // tell output core that its output is ready
                uint32_t output_core_noc_x = all_output_noc_x[cur_batch];
                uint32_t output_core_noc_y = all_output_noc_y[cur_batch];
                Semaphore<>(output_semaphore_id).up(noc, output_core_noc_x, output_core_noc_y, 1);
            }
        } else {
            // MQA (Multi Query Attention):  we don't need to gather outputs for other heads so we can just write entire
            // tiles to memory
            if (!is_out_sharded) {
                barrier_count = write_tiles_to_memory<cb_out, out_chunk_tiles, barrier_threshold>(
                    out_tile_id, out_writer, barrier_count);
            }
        }
        if constexpr (num_kv_heads > 1 || !is_out_sharded) {
            if constexpr (fuse_concat_heads) {
                noc.async_writes_flushed();
            } else {
                noc.async_write_barrier();
            }
            cb_out_buf.pop_front(out_chunk_tiles);
        }
    }
    if constexpr (batches_per_core > 1 && use_dual_noc_v && is_paged_attention) {
        CircularBuffer cb_page_table(cb_id_page_table);
        cb_page_table.pop_front(1);
    }
    }  // end bi loop
    if constexpr (fuse_concat_heads) {
        noc.async_write_barrier();
    }
}
