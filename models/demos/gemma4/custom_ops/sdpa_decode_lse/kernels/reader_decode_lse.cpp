// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sdpa_decode_lse reader: a copy of the stock
// ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/reader_decode_all.cpp
// (tt-metal 298c06426a8). Edits, each marked [sdpa_decode_lse]: the dataflow_common.hpp include names the stock
// header by its path (the copy lives outside the stock kernel directory); under SDPA_LSE_PAIR_SPLIT (the op's
// pair_split mode only) the K-chunk range is this device's half of the row (pair_split.hpp, the half index is the
// compile-time arg after the TensorAccessorArgs). The host (custom_ops/sdpa_decode_lse/planner.py) passes the stock
// compile-time / runtime argument layout with the paths this op uses: paged, causal, cur_pos tensor, interleaved
// Q / page table / cur_pos, no mask, no sink, no sliding window, no K multicast.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include <vector>

#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"
#if defined(SDPA_LSE_PAIR_SPLIT) || defined(SDPA_LSE_HALF_BLOCK)
#include "pair_split.hpp"  // [sdpa_decode_lse] pair split / half-block mode
#endif
#ifdef SDPA_LSE_K_FROM_V
#include "k_from_v.hpp"  // [sdpa_decode_lse] K from V
#endif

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
    constexpr uint32_t index_stick_size_B = get_compile_time_arg_val(8);
    constexpr bool is_paged_attention = get_compile_time_arg_val(9) == 1;
    constexpr uint32_t num_kv_heads = get_compile_time_arg_val(10);
    constexpr uint32_t block_size_t = get_compile_time_arg_val(11);
    constexpr uint32_t Bkv = get_compile_time_arg_val(12);
    constexpr uint32_t q_heads_parallel_factor = get_compile_time_arg_val(13);
    constexpr uint32_t num_cores_per_head = get_compile_time_arg_val(14);
    constexpr uint32_t num_heads_per_core = get_compile_time_arg_val(15);
    constexpr uint32_t num_output_cores = get_compile_time_arg_val(16);
    constexpr bool is_causal = get_compile_time_arg_val(17) == 1;
    constexpr bool use_attention_mask = get_compile_time_arg_val(18) == 1;
    constexpr bool use_attention_sink = get_compile_time_arg_val(19) == 1;
    constexpr uint32_t max_dynamic_chunk_size = get_compile_time_arg_val(20);
    constexpr bool tilize_q = get_compile_time_arg_val(21) == 1;
    constexpr bool reuse_k = get_compile_time_arg_val(22) == 1;
    constexpr bool use_half_tile = get_compile_time_arg_val(23);
    constexpr uint32_t q_chunk_size_bytes = get_compile_time_arg_val(24);
    constexpr bool is_cur_pos_tensor_sharded = get_compile_time_arg_val(25);
    constexpr bool is_page_table_sharded = get_compile_time_arg_val(26);
    constexpr uint32_t q_page_size_bytes = get_compile_time_arg_val(27);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(28);
    constexpr uint32_t original_block_size = get_compile_time_arg_val(29);
    constexpr bool has_block_padding = is_paged_attention && original_block_size > 0 && original_block_size < 32;
    constexpr uint32_t k_mcast_semaphore_id = get_compile_time_arg_val(30);
    constexpr bool q_locally_available = get_compile_time_arg_val(31) == 1;
    constexpr bool use_k_mcast = get_compile_time_arg_val(32) == 1;
    constexpr uint32_t Bmask = get_compile_time_arg_val(33);
    // 0 = unbounded cache (legacy); nonzero = wrap virtual tile index mod this value
    // before page_table lookup. Value is in TILE rows (= cache_position_modulo /
    // TILE_HEIGHT). Validated to be a multiple of block_size_t at op level.
    constexpr uint32_t capacity_t = get_compile_time_arg_val(34);
    // Speculative multi-position mode: Tg candidates share one batch row (PNHt == Tg) and the
    // scan range is driven by the LAST (largest) entry of this batch row's GROUP of Tg bounds,
    // i.e. cur_pos[cur_batch*Tg + Tg-1], rather than by cur_pos[cur_batch]. 0 = off.
    constexpr uint32_t spec_multi_pos_T = get_compile_time_arg_val(35);
    constexpr bool spec_multi_pos = spec_multi_pos_T > 0;

    constexpr auto q_args = TensorAccessorArgs<36>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();
#if defined(SDPA_LSE_PAIR_SPLIT) || defined(SDPA_LSE_HALF_BLOCK)
    // [sdpa_decode_lse] pair split / half-block mode: this device's pair half (its mesh column's parity)
    constexpr uint32_t pair_half = get_compile_time_arg_val(attention_sink_args.next_compile_time_args_offset());
    static_assert(sliding_window_size == 0, "sdpa_decode_lse pair split: no sliding window");
#endif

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
    const bool is_output_core = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t cur_head_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cur_batch = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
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

    // Get cur_pos
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos = cur_pos_base;  // default to non-causal, which we do attention on the entire kv cache. In this
                                      // case we set cur_pos to the last position
    if constexpr (is_causal) {
        // using UINT32_MAX as a flag to indicate that cur_pos is not provided as a list
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos = cur_pos_arg;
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
            cb_writer.push_back(1);
            cb_compute.push_back(1);
            volatile tt_l1_ptr uint32_t* index_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_cb_wr_ptr);
            // Spec mode: cur_pos holds B*Tg bounds, one GROUP of Tg per batch row. This core's
            // group occupies [cur_batch*Tg, cur_batch*Tg + Tg), so the KV scan range is set by
            // that group's largest bound (positions are ascending within a group). Per-row
            // bounds are applied later, by the mask.
            if constexpr (spec_multi_pos) {
                cur_pos = index_ptr[cur_batch * spec_multi_pos_T + (spec_multi_pos_T - 1)];
#if ASSERT_ENABLED
                // The reader derives the group's KV scan range from the group's LAST entry and skips
                // k-chunks that end before its FIRST, so a non-ascending group silently drops KV; this
                // is the on-device half of a contract validate cannot see, because in spec mode the
                // positions live in cur_pos_tensor and are only ever read here, on device.
                const uint32_t spec_pos_base = cur_batch * spec_multi_pos_T;
                for (uint32_t j = 0; j + 1 < spec_multi_pos_T; ++j) {
                    ASSERT(index_ptr[spec_pos_base + j] <= index_ptr[spec_pos_base + j + 1]);
                }
#endif
            } else {
                cur_pos = index_ptr[cur_batch / q_heads_parallel_factor];
            }
        }
#ifdef SDPA_LSE_HALF_BLOCK
        // [sdpa_decode_lse] half-block mode (pair-sharded global KV): this device holds chunk half pair_half of
        // every logical block (chunks of SDPA_LSE_HALF_BLOCK tokens), entry i of the page table being its half of
        // the row's block i; its keys are the chunks c with c % 2 == pair_half, attended as one compacted sequence
        // whose last index is the effective cur_pos (-1 when this device owns none of the row's keys).
        if (cur_pos != UINT32_MAX) {
            constexpr uint32_t hb = SDPA_LSE_HALF_BLOCK;
            const uint32_t n = cur_pos / hb;
            const uint32_t len = ((n + 1 - pair_half) / 2) * hb + ((n % 2) == pair_half ? cur_pos % hb + 1 : 0);
            cur_pos = len == 0 ? UINT32_MAX : len - 1;
        }
#endif
        if (cur_pos == UINT32_MAX) {
            // cur_pos of -1 indicates that the user should be skipped
            return;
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
#ifdef SDPA_LSE_PAIR_SPLIT
    // [sdpa_decode_lse] pair split: this core's chunks within this device's half of the row
    auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk, half_num_chunks] =
        get_pair_workload_for_core<pair_half>(cur_pos, core_num_in_reduce, num_cores_per_head, k_chunk_size_dynamic);
#else
    auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk] =
        get_workload_for_core(
            cur_pos,
            core_num_in_reduce,
            num_cores_per_head,
            k_chunk_size_dynamic,
            sliding_window_size > 0 ? std::optional<uint32_t>(sliding_window_size) : std::nullopt);
#endif

    if (k_chunk_start == k_chunk_end) {
        return;  // early exit because no computes needs to be done
    }

    tt_l1_ptr uint32_t* all_output_noc_x = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_output_cores;
    tt_l1_ptr uint32_t* all_output_noc_y = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx++));

    uint32_t output_core_noc_x = all_output_noc_x[cur_batch];
    uint32_t output_core_noc_y = all_output_noc_y[cur_batch];

    constexpr uint32_t q_chunk_tiles = PNHt * DHt;
    uint32_t k_chunk_tiles = Sk_chunk_t_dynamic * DHt;
    uint32_t v_chunk_tiles = Sk_chunk_t_dynamic * vDHt;
    uint32_t mask_chunk_tiles = PNHt * Sk_chunk_t_dynamic;

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
#ifdef SDPA_LSE_K_FROM_V
    // [sdpa_decode_lse] K from V: the paged, non-multicast, non-reused K path only (planner.py pins all three)
    static_assert(is_paged_attention && !use_k_mcast && !reuse_k && DHt == vDHt && k_tile_bytes == v_tile_bytes);
#endif
    constexpr uint32_t mask_tile_bytes = get_tile_size(cb_mask_in);
    constexpr uint32_t attention_sink_tile_bytes = get_tile_size(cb_attention_sink);
    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<q_tile_bytes, num_cores>();
    uint32_t barrier_count = 0;

    // Read Q entirely - always read into cb_q_in
    // When tilize_q is true, compute will tilize back to cb_q_in
    // When tilize_q is false, Q is already tilized
    const uint32_t q_batch_offset = cur_batch * q_chunk_tiles;

    // Read Q
    read_q<cb_q_in, cb_q_rm, q_tile_bytes, q_chunk_tiles, is_q_sharded, tilize_q, use_half_tile, barrier_threshold>(
        q_locally_available,
        is_output_core,
        q_addr,
        output_core_noc_x,
        output_core_noc_y,
        q_chunk_size_bytes,
        q_args,
        q_page_size_bytes,
        q_batch_offset);

    const auto k_reader = TensorAccessor(k_args, k_addr);

    const auto v_reader = TensorAccessor(v_args, v_addr);

    const auto mask_reader = TensorAccessor(mask_args, mask_addr);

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

    for (uint32_t cur_head = cur_head_group * num_heads_per_core;
         cur_head < cur_head_group * num_heads_per_core + num_heads_per_core;
         ++cur_head) {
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
#ifdef SDPA_LSE_K_FROM_V
                // [sdpa_decode_lse] K from V: V in full, K's masked tiles from DRAM, the rest from V in L1
                read_k_from_v<
                    cb_k_in,
                    cb_v_in,
                    DHt,
                    num_kv_heads,
                    block_size_t,
                    k_tile_bytes,
                    barrier_threshold,
                    is_page_table_sharded,
                    capacity_t,
                    SDPA_LSE_K_FROM_V>(
                    Sk_chunk_t_dynamic,
                    cur_head,
                    k_chunk_start_row_num,
                    k_reader,
                    v_reader,
                    page_table_ptr_u16,
                    page_table_ptr_u32,
                    barrier_count);
                if constexpr (use_attention_mask) {
                    mask_start_tile_id = read_mask_chunk<cb_mask_in, mask_tile_bytes, barrier_threshold, PNHt>(
                        PSt, Sk_chunk_t_dynamic, mask_chunk_tiles, mask_start_tile_id, mask_reader);
                }
#else
                uint64_t k_base_read_ptr;

                // Read K chunk - supports both multicast and non-multicast paths
                k_base_read_ptr = read_k<
                    cb_k_in,
                    DHt,
                    num_kv_heads,
                    block_size_t,
                    k_tile_bytes,
                    barrier_threshold,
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
                    k_mcast_params);

                if constexpr (use_attention_mask) {
                    mask_start_tile_id = read_mask_chunk<cb_mask_in, mask_tile_bytes, barrier_threshold, PNHt>(
                        PSt, Sk_chunk_t_dynamic, mask_chunk_tiles, mask_start_tile_id, mask_reader);
                }
                // Read V chunk - either from DRAM or from K's L1 buffer (transpose) when reuse_k is true
                read_v<
                    cb_v_in,
                    vDHt,
                    num_kv_heads,
                    block_size_t,
                    v_tile_bytes,
                    barrier_threshold,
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
                    k_tile_bytes);
#endif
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
