// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include <vector>

#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "dataflow_common.hpp"

void kernel_main() {
    Noc noc;

    /*
    In DRAM, Q is (B, PNHt, DHt), K is (B, St, DHt), V is (B, St, DHt), mask is (B, PNHt, PSt)
    We want to read for a particular batch cur_batch, and sequence length up to padded layer length.
    We read Q: (cur_batch, PNHt, DHt), K: (cur_batch, PSt, DHt), V: (cur_batch, PSt, DHt), mask: (cur_batch, PNHt, PSt)
    */
    constexpr uint32_t B = get_compile_time_arg_val(0);           // batch size
    constexpr uint32_t PNHt = get_compile_time_arg_val(1);        // padded number of heads in tiles
    constexpr uint32_t St = get_compile_time_arg_val(2);          // full sequence length of kv cache in tiles
    constexpr uint32_t DHt = get_compile_time_arg_val(3);         // head dim
    constexpr uint32_t vDHt = get_compile_time_arg_val(4);        // head dim of V
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);  // number of tiles in seqlen of a k/v/mask chunk
    constexpr uint32_t num_cores = get_compile_time_arg_val(6);
    constexpr bool is_q_sharded = get_compile_time_arg_val(7);
    constexpr uint32_t num_cores_per_batch = get_compile_time_arg_val(8);
    constexpr uint32_t k_chunk_size = get_compile_time_arg_val(9);
    constexpr uint32_t index_stick_size_B = get_compile_time_arg_val(10);
    constexpr bool is_paged_attention = get_compile_time_arg_val(11) == 1;
    constexpr uint32_t num_kv_heads = get_compile_time_arg_val(12);
    constexpr uint32_t block_size_t = get_compile_time_arg_val(13);
    constexpr uint32_t Bkv = get_compile_time_arg_val(14);
    constexpr uint32_t q_heads_parallel_factor = get_compile_time_arg_val(15);
    constexpr uint32_t num_cores_per_head = get_compile_time_arg_val(16);
    constexpr uint32_t num_heads_per_core = get_compile_time_arg_val(17);
    constexpr uint32_t num_output_cores = get_compile_time_arg_val(18);
    constexpr bool is_causal = get_compile_time_arg_val(19) == 1;
    constexpr bool use_attention_mask = get_compile_time_arg_val(20) == 1;
    constexpr bool use_attention_sink = get_compile_time_arg_val(21) == 1;
    constexpr uint32_t max_dynamic_chunk_size = get_compile_time_arg_val(22);
    constexpr bool tilize_q = get_compile_time_arg_val(23) == 1;
    constexpr bool reuse_k = get_compile_time_arg_val(24) == 1;
    constexpr bool use_half_tile = get_compile_time_arg_val(25);
    constexpr uint32_t q_chunk_size_bytes = get_compile_time_arg_val(26);
    constexpr bool is_cur_pos_tensor_sharded = get_compile_time_arg_val(27);
    constexpr bool is_page_table_sharded = get_compile_time_arg_val(28);
    constexpr uint32_t q_page_size_bytes = get_compile_time_arg_val(29);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(30);
    constexpr uint32_t original_block_size = get_compile_time_arg_val(31);
    constexpr bool has_block_padding = is_paged_attention && original_block_size > 0 && original_block_size < 32;
    constexpr uint32_t k_mcast_semaphore_id = get_compile_time_arg_val(32);
    constexpr bool q_locally_available = get_compile_time_arg_val(33) == 1;
    constexpr bool use_k_mcast = get_compile_time_arg_val(34) == 1;
    constexpr uint32_t Bmask = get_compile_time_arg_val(35);
    // 0 = unbounded cache (legacy); nonzero = wrap virtual tile index mod this value
    // before page_table lookup. Value is in TILE rows (= cache_position_modulo /
    // TILE_HEIGHT). Validated to be a multiple of block_size_t at op level.
    constexpr uint32_t capacity_t = get_compile_time_arg_val(36);
    constexpr bool use_dual_noc_v = get_compile_time_arg_val(37) == 1;
    constexpr uint32_t batches_per_core = get_compile_time_arg_val(38);

    constexpr auto q_args = TensorAccessorArgs<39>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_attention_sink = tt::CBIndex::c_4;
    // #44366: cur_pos is consumed by both the writer (c_8) and compute (c_15).
    // Using one shared CB races — whichever consumer pops first drains the
    // count and the other hangs waiting for tiles. Each consumer gets its own CB.
    constexpr uint32_t cb_writer_cur_pos = tt::CBIndex::c_8;
    constexpr uint32_t cb_id_page_table = tt::CBIndex::c_9;
    constexpr uint32_t cb_q_rm = tt::CBIndex::c_10;
    constexpr uint32_t cb_compute_cur_pos = tt::CBIndex::c_15;

    uint32_t arg_idx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t k_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t page_table_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t attention_sink_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t page_table_page_size = get_arg_val<uint32_t>(arg_idx++);
    const bool is_worker = get_arg_val<uint32_t>(arg_idx++) == 0;
    const bool is_output_core = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t cur_head_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t base_batch = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_output = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cur_pos_arg = get_arg_val<uint32_t>(arg_idx++);
    const bool do_k_mcast = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mcast_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_dests = get_arg_val<uint32_t>(arg_idx++);

    // idle core
    if (q_addr == 0) {
        return;
    }

    // Get cur_pos (once for all batches on this core)
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos_arr[batches_per_core];
    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        cur_pos_arr[bi] = cur_pos_base;
    }
    if constexpr (is_causal) {
        // using UINT32_MAX as a flag to indicate that cur_pos is not provided as a list
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos_arr[0] = cur_pos_arg;
        } else {
            // Reader fills cb_writer_cur_pos (c_8) first (from DRAM, or via the
            // aliased sharded buffer) then copies the same stick into
            // cb_compute_cur_pos (c_15) via an L1->L1 read.
            CircularBuffer cb_writer(cb_writer_cur_pos);
            cb_writer.reserve_back(1);
            uint32_t index_cb_wr_ptr = cb_writer.get_write_ptr();
            if constexpr (!is_cur_pos_tensor_sharded) {
                const auto addrg = TensorAccessor(pos_args, pos_addr);
                // index_tensor has one page to read
                noc.async_read(addrg, CoreLocalMem<uint32_t>(index_cb_wr_ptr), index_stick_size_B, {.page_id = 0}, {});
                noc.async_read_barrier();
            }
            CircularBuffer cb_compute(cb_compute_cur_pos);
            cb_compute.reserve_back(1);
            uint32_t index_cb_compute_wr_ptr = cb_compute.get_write_ptr();
            const uint8_t noc_id = noc.get_noc_id();
            const uint32_t my_noc_x = my_x[noc_id];
            const uint32_t my_noc_y = my_y[noc_id];
            UnicastEndpoint pos_src;
            noc.async_read(
                pos_src,
                CoreLocalMem<uint32_t>(index_cb_compute_wr_ptr),
                index_stick_size_B,
                {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = index_cb_wr_ptr},
                {});
            noc.async_read_barrier();
            volatile tt_l1_ptr uint32_t* index_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_cb_wr_ptr);
            for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
                const uint32_t b_i = base_batch + bi * num_cores;
                cur_pos_arr[bi] = index_ptr[b_i / q_heads_parallel_factor];
            }
            cb_writer.push_back(1);
            cb_compute.push_back(1);
        }
    }

    tt_l1_ptr uint32_t* all_output_noc_x = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_output_cores;
    tt_l1_ptr uint32_t* all_output_noc_y = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx++));

    const uint32_t output_core_noc_x = all_output_noc_x[base_batch];
    const uint32_t output_core_noc_y = all_output_noc_y[base_batch];

    constexpr uint32_t q_chunk_tiles = PNHt * DHt;
    constexpr uint32_t onetile = 1;
    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t mask_tile_bytes = get_tile_size(cb_mask_in);
    constexpr uint32_t attention_sink_tile_bytes = get_tile_size(cb_attention_sink);
    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<q_tile_bytes, num_cores>();
    constexpr uint32_t k_barrier_threshold = get_barrier_read_threshold<k_tile_bytes, num_cores>();
    constexpr uint32_t v_barrier_threshold = get_barrier_read_threshold<v_tile_bytes, num_cores>();

    const auto k_reader = TensorAccessor(k_args, k_addr);
    const auto v_reader = TensorAccessor(v_args, v_addr);
    const auto mask_reader = TensorAccessor(mask_args, mask_addr);

    for (uint32_t bi = 0; bi < batches_per_core; ++bi) {
        const uint32_t cur_batch = base_batch + bi * num_cores;
        uint32_t cur_pos = cur_pos_arr[bi];
        if constexpr (is_causal) {
            if (cur_pos == UINT32_MAX) {
                continue;
            }
        }

        // When block_size < TILE_HEIGHT, each tile has zero-padded rows. Convert cur_pos from
        // the original sequence space to the padded tile space so get_runtime_args computes the
        // correct number of tiles to process. Only needed for causal mode where cur_pos comes
        // from user input; non-causal uses cur_pos_base which is already in the padded space.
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

        if (k_chunk_start == k_chunk_end) {
            continue;  // early exit because no computes needs to be done
        }

        uint32_t k_chunk_tiles = Sk_chunk_t_dynamic * DHt;
        uint32_t v_chunk_tiles = Sk_chunk_t_dynamic * vDHt;
        uint32_t mask_chunk_tiles = PNHt * Sk_chunk_t_dynamic;
        uint32_t barrier_count = 0;
        const uint32_t valid_kv_rows_t = is_causal ? (cur_pos / tt::constants::TILE_HEIGHT + 1) : UINT32_MAX;
        const bool single_chunk_causal_fast =
            is_causal && (Sk_chunk_t > 0) && (PNHt == 1) && (num_cores_per_head == 1) &&
            (sliding_window_size == 0) && !has_block_padding &&
            (k_num_chunks == 1) && (k_chunk_start == 0) && (k_chunk_end == 1);

        // Read Q entirely - always read into cb_q_in
        const uint32_t q_batch_offset = cur_batch * q_chunk_tiles;
        const uint32_t q_addr_bi = q_addr + bi * q_chunk_tiles * q_page_size_bytes;

        // Read Q
        read_q<cb_q_in, cb_q_rm, q_tile_bytes, q_chunk_tiles, is_q_sharded, tilize_q, use_half_tile, barrier_threshold>(
            q_locally_available,
            is_output_core,
            q_addr_bi,
            output_core_noc_x,
            output_core_noc_y,
            q_chunk_size_bytes,
            q_args,
            q_page_size_bytes,
            q_batch_offset);

    // Read attention sink
    if constexpr (use_attention_sink) {
        const auto attention_sink_reader = TensorAccessor(attention_sink_args, attention_sink_addr);

        CircularBuffer cb_sink(cb_attention_sink);
        cb_sink.reserve_back(PNHt);
        uint32_t attention_sink_write_ptr = cb_sink.get_write_ptr();

        for (uint32_t tile = 0; tile < PNHt; ++tile) {
            // Use noc.async_read with explicit size instead of noc.async_read_page because
            // the CB may use half tiles (16x32) while the DRAM buffer stores full tiles (32x32).
            // noc.async_read_page would read buffer->aligned_page_size() bytes, overflowing the CB.
            noc.async_read(
                attention_sink_reader,
                CoreLocalMem<uint32_t>(attention_sink_write_ptr),
                attention_sink_tile_bytes,
                {.page_id = tile},
                {});
            attention_sink_write_ptr += attention_sink_tile_bytes;
        }
        noc.async_read_barrier();
        cb_sink.push_back(PNHt);
    }

    // Read page table
    volatile tt_l1_ptr uint32_t* page_table_ptr;
    uint32_t page_table_cb_wr_ptr = 0;
    volatile tt_l1_ptr uint16_t* page_table_ptr_u16 = nullptr;
    volatile tt_l1_ptr uint32_t* page_table_ptr_u32 = nullptr;
    if constexpr (is_paged_attention) {
        CircularBuffer cb_page_table(cb_id_page_table);
        uint32_t num_pages_to_read = is_page_table_sharded ? B : 1;
        cb_page_table.reserve_back(num_pages_to_read);
        // Read page table from DRAM
        if constexpr (!is_page_table_sharded) {
            page_table_ptr = read_page_table_for_batch(
                noc,
                cb_id_page_table,
                cur_batch / q_heads_parallel_factor,
                page_table_args,
                page_table_addr,
                page_table_page_size);
            page_table_ptr_u32 = page_table_ptr;
        } else {  // Read page table from dynamically allocated L1 buffer
            page_table_cb_wr_ptr =
                cb_page_table.get_write_ptr() + (cur_batch / q_heads_parallel_factor) * page_table_page_size;
            page_table_ptr_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page_table_cb_wr_ptr);
        }
        cb_page_table.push_back(num_pages_to_read);
    }

    constexpr bool do_head_rot = use_dual_noc_v && (num_cores_per_head == 1) &&
                                 (num_heads_per_core > 1) && ((num_heads_per_core & (num_heads_per_core - 1u)) == 0u);
    const uint32_t head_start = cur_head_group * num_heads_per_core;
    const uint32_t head_rot = do_head_rot ? (cur_batch & (num_heads_per_core - 1u)) : 0u;
    for (uint32_t hi = 0; hi < num_heads_per_core; ++hi) {
        const uint32_t cur_head = head_start + (do_head_rot ? ((hi + head_rot) & (num_heads_per_core - 1u)) : hi);
        const uint32_t mask_batch_offset = ((cur_batch / q_heads_parallel_factor) % Bmask) * PNHt * St;
        const uint32_t mask_chunk_offset = k_chunk_start * Sk_chunk_t_dynamic;
        uint32_t mask_start_tile_id = mask_batch_offset + mask_chunk_offset;
        // Setup multicast parameters for K streaming (vertical multicast)
        KMcastParams k_mcast_params = {
            .do_mcast = do_k_mcast,
            .mcast_x = mcast_x,
            .mcast_y0 = mcast_y0,
            .mcast_y1 = mcast_y1,
            .num_dests = num_dests,
            .mcast_sem_id = k_mcast_semaphore_id};

        if constexpr (is_paged_attention) {
            for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
                const uint32_t k_chunk_start_row_num = k_chunk * Sk_chunk_t_dynamic;
                uint64_t k_base_read_ptr;

                // Read K chunk - supports both multicast and non-multicast paths
                k_base_read_ptr = read_k<
                    cb_k_in,
                    DHt,
                    num_kv_heads,
                    block_size_t,
                    k_tile_bytes,
                    k_barrier_threshold,
                    is_page_table_sharded,
                    use_k_mcast,
                    capacity_t>(
                    k_chunk_tiles,
                    cur_head,
                    Sk_chunk_t_dynamic,
                    k_chunk_start_row_num,
                    k_reader,
                    page_table_ptr_u16,
                    page_table_ptr_u32,
                    barrier_count,
                    k_mcast_params,
                    valid_kv_rows_t,
                    cur_batch,
                    single_chunk_causal_fast);

                if constexpr (use_attention_mask) {
                    mask_start_tile_id = read_mask_chunk<cb_mask_in, mask_tile_bytes, barrier_threshold, PNHt>(
                        PSt, Sk_chunk_t_dynamic, mask_chunk_tiles, mask_start_tile_id, mask_reader);
                }
                // Read V chunk - either from DRAM or from K's L1 buffer (transpose) when reuse_k is true
                // When use_dual_noc_v is enabled, BRISC (writer_decode_all.cpp) streams V on NOC1 in parallel.
                if constexpr (!use_dual_noc_v) {
                    read_v<
                        cb_v_in,
                        vDHt,
                        num_kv_heads,
                        block_size_t,
                        v_tile_bytes,
                        v_barrier_threshold,
                        is_page_table_sharded,
                        reuse_k,
                        capacity_t>(
                        v_chunk_tiles,
                        cur_head,
                        Sk_chunk_t_dynamic,
                        k_chunk_start_row_num,
                        v_reader,
                        page_table_ptr_u16,
                        page_table_ptr_u32,
                        barrier_count,
                        k_base_read_ptr,
                        k_tile_bytes,
                        valid_kv_rows_t);
                }
            }
        } else {
            // Offset for current batch
            const uint32_t k_batch_offset = ((cur_batch / q_heads_parallel_factor) % Bkv) * num_kv_heads * St * DHt;
            const uint32_t k_head_offset = cur_head * St * DHt;

            // Then, read K, V, Mask k_chunk_tiles at a time
            const uint32_t k_chunk_offset = k_chunk_start * Sk_chunk_t_dynamic * DHt;
            uint32_t k_start_tile_id = k_batch_offset + k_head_offset + k_chunk_offset;

            // V has its own layout when it's an independent tensor (width = vDHt, not DHt)
            const uint32_t v_batch_offset = ((cur_batch / q_heads_parallel_factor) % Bkv) * num_kv_heads * St * vDHt;
            const uint32_t v_head_offset = cur_head * St * vDHt;
            const uint32_t v_chunk_offset = k_chunk_start * Sk_chunk_t_dynamic * vDHt;
            uint32_t v_start_tile_id = v_batch_offset + v_head_offset + v_chunk_offset;

            if constexpr (use_dual_noc_v) {
                // Dual-NOC unpaged: NCRISC streams K transposed [DHt, Sk_chunk_t] on NOC0
                // (skipping causal-masked padding rows >= valid_kv_rows_t) while BRISC streams V on NOC1.
                CircularBuffer cb_k(cb_k_in);
                for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
                    const uint32_t k_row_start = k_chunk * Sk_chunk_t_dynamic;
                    const uint32_t valid_in_chunk =
                        (k_row_start >= valid_kv_rows_t)
                            ? 0u
                            : ((valid_kv_rows_t - k_row_start < Sk_chunk_t_dynamic)
                                   ? (valid_kv_rows_t - k_row_start)
                                   : Sk_chunk_t_dynamic);
                    cb_k.reserve_back(k_chunk_tiles);
                    uint32_t k_wr = cb_k.get_write_ptr();
                    uint32_t k_bc = 0;
                    bool did_zero = false;
                    const uint32_t row_off = (valid_in_chunk > 1u) ? ((cur_batch >> 2) % valid_in_chunk) : 0u;
                    const uint32_t col_off = cur_batch & (DHt - 1u);
                    for (uint32_t ri = 0; ri < valid_in_chunk; ++ri) {
                        const uint32_t r = (ri + row_off < valid_in_chunk) ? (ri + row_off) : (ri + row_off - valid_in_chunk);
                        const uint32_t row_tid = k_start_tile_id + r * DHt;
                        const uint32_t row_wr = k_wr + r * k_tile_bytes;
                        for (uint32_t ci = 0; ci < DHt; ++ci) {
                            const uint32_t col = (ci + col_off) & (DHt - 1u);
                            noc.async_read(
                                k_reader,
                                CoreLocalMem<uint32_t>(row_wr + col * Sk_chunk_t_dynamic * k_tile_bytes),
                                k_tile_bytes,
                                {.page_id = row_tid + col},
                                {});
                            if (++k_bc == k_barrier_threshold) {
                                noc.async_read_barrier();
                                k_bc = 0;
                            }
                        }
                    }
                    if (!single_chunk_causal_fast) {
                        for (uint32_t r = valid_in_chunk; r < Sk_chunk_t_dynamic; ++r) {
                            uint32_t k_wr_col = k_wr + r * k_tile_bytes;
                            for (uint32_t col = 0; col < DHt; ++col) {
                                noc.async_write_zeros(CoreLocalMem<uint32_t>(k_wr_col), k_tile_bytes);
                                k_wr_col += Sk_chunk_t_dynamic * k_tile_bytes;
                            }
                            did_zero = true;
                        }
                    }
                    noc.async_read_barrier();
                    if (did_zero) {
                        noc.write_zeros_l1_barrier();
                    }
                    cb_k.push_back(k_chunk_tiles);
                    k_start_tile_id += k_chunk_tiles;
                }
            } else {
                read_kv_mask_chunks<
                    DHt,
                    vDHt,
                    barrier_threshold,
                    mask_tile_bytes,
                    PNHt,
                    use_attention_mask,
                    cb_k_in,
                    cb_v_in,
                    cb_mask_in,
                    reuse_k>(
                    k_chunk_start,
                    k_chunk_end,
                    k_start_tile_id,
                    v_start_tile_id,
                    mask_start_tile_id,
                    Sk_chunk_t_dynamic,
                    k_chunk_tiles,
                    v_chunk_tiles,
                    mask_chunk_tiles,
                    k_reader,
                    v_reader,
                    mask_reader,
                    k_tile_bytes,
                    v_tile_bytes,
                    PSt);
            }
        }
    }
    if constexpr (batches_per_core > 1 && is_paged_attention && !use_dual_noc_v) {
        CircularBuffer cb_page_table(cb_id_page_table);
        cb_page_table.wait_front(1);
        cb_page_table.pop_front(1);
    }
    }  // end bi loop
}
