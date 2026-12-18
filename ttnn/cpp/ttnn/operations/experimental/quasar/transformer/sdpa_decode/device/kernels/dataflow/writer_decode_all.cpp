// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/debug/assert.h"
#include "ttnn/operations/experimental/quasar/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "dataflow_common.hpp"
#include "internal/local_mem/address_access.h"

#define MAX_TREE_REDUCTION_ROUNDS 6

void kernel_main() {
    Noc noc;

    constexpr auto B = get_arg(args::B);                    // batch size
    constexpr auto PNHt = get_arg(args::PNHt);              // padded number of heads in tiles
    constexpr auto St = get_arg(args::St);                  // full sequence length of kv cache in tiles
    constexpr auto DHt = get_arg(args::DHt);                // head dim
    constexpr auto vDHt = get_arg(args::vDHt);              // head dim for V
    constexpr auto Sk_chunk_t = get_arg(args::Sk_chunk_t);  // number of tiles in seqlen of a k/v/mask chunk
    constexpr auto identity_scalar_packed = get_arg(args::identity_scalar_packed);
    constexpr auto zero_scalar_packed = get_arg(args::zero_scalar_packed);
    constexpr auto scale_val = get_arg(args::scale_val);
    constexpr auto num_cores_per_batch = get_arg(args::num_cores_per_batch);  // num cores per batch
    constexpr auto num_cores = get_arg(args::num_cores);                      // num running cores in total
    // Reducer semaphore lives at the same L1 offset on every core.
    Semaphore reducer_sem(sem::reducer);
    Semaphore output_sem(sem::output);
    constexpr auto k_chunk_size = get_arg(args::k_chunk_size);
    constexpr auto num_q_heads = get_arg(args::num_q_heads);
    constexpr auto num_kv_heads = get_arg(args::num_kv_heads);
    constexpr auto num_cores_per_head = get_arg(args::num_cores_per_head);
    constexpr auto num_heads_per_core = get_arg(args::num_heads_per_core);
    constexpr auto num_reducer_cores = get_arg(args::num_reducer_cores);
    constexpr auto num_output_cores = get_arg(args::num_output_cores);
    constexpr auto ELEMENT_SIZE = get_arg(args::ELEMENT_SIZE);
    constexpr auto max_dynamic_chunk_size = get_arg(args::max_dynamic_chunk_size);
    constexpr auto q_heads_parallel_factor = get_arg(args::q_heads_parallel_factor);
    constexpr auto sliding_window_size = get_arg(args::sliding_window_size);
    constexpr auto num_tree_reduction_rounds = get_arg(args::num_tree_reduction_rounds);
    constexpr auto original_block_size = get_arg(args::original_block_size);

#ifdef IS_CAUSAL
    constexpr bool is_causal = true;
#else
    constexpr bool is_causal = false;
#endif
#ifdef IS_OUT_SHARDED
    constexpr bool is_out_sharded = true;
#else
    constexpr bool is_out_sharded = false;
#endif
    constexpr bool has_block_padding = original_block_size > 0 && original_block_size < 32;

    constexpr auto dfb_identity_scale_in = dfb::identity_scale_in;
    constexpr auto dfb_m_in = dfb::m_in;
    constexpr auto dfb_l_in = dfb::l_in;
#ifdef USE_CUR_POS_TENSOR
    // #44366: writer_cur_pos is the writer-only cur_pos DFB after the split.
    // Compute reads from compute_cur_pos (see sdpa_flash_decode.cpp), so the writer
    // owns writer_cur_pos alone and can always pop it.
    constexpr auto dfb_cur_pos = dfb::cur_pos;
#endif
#ifdef SLIDING_WINDOW
    constexpr auto dfb_sliding_window_mask_in = dfb::sliding_window_mask_in;
#endif
#ifdef HAS_BLOCK_PADDING
    constexpr auto dfb_block_pad_mask = dfb::block_pad_mask;
#endif
#ifdef IS_CAUSAL
    constexpr auto dfb_mask_in = dfb::mask_in;
#endif
    constexpr auto dfb_out_o = dfb::out_o;
    constexpr auto dfb_out_worker = dfb::out_worker;
    constexpr auto dfb_out_m = dfb::out_m;
    constexpr auto dfb_out_l = dfb::out_l;
#ifdef HAS_INTERMED_OUT
    // Per-core NOC staging buffer for tree-reduction child->parent transfers (Gen2 scratchpad).
    constexpr auto scratch_id_intermed_out = scratch::intermed_out;
#endif
    constexpr auto dfb_out = dfb::out;

    const uint32_t worker_id_for_reduce = get_arg(args::worker_id_for_reduce);
    const uint32_t worker_id_for_output = get_arg(args::worker_id_for_output);
    // idle core: do_reduce==65 is out of the valid {0,1} range and marks a core with no assigned
    // work. Exit before touching any binding or semaphore. (Legacy keyed this off out_addr==0; Metal
    // 2.0 supplies addresses via TensorBindings, so the compute kernel's ==65 marker is reused.)
    if (get_arg(args::do_reduce) == 65) {
        return;
    }
    const bool is_worker = get_arg(args::do_reduce) == 0;
    const bool do_output = get_arg(args::do_output) == 1;
    const uint32_t cur_head_group = get_arg(args::cur_head_group);
    const uint32_t cur_batch = get_arg(args::cur_batch);
    const uint32_t core_num_in_reduce = get_arg(args::core_num_in_reduce);
    const uint32_t core_num_in_output = get_arg(args::core_num_in_output);
    const uint32_t cur_pos_arg = get_arg(args::cur_pos_arg);

    // Tree reduction parameters
    const bool is_tree_root = get_arg(args::is_tree_root) == 1;
    const uint32_t parent_core_in_group = get_arg(args::parent_core_in_group);
    const uint32_t send_at_round = get_arg(args::send_at_round);
    const uint32_t num_children = get_arg(args::num_children);
    const uint32_t my_active_rounds = get_arg(args::my_active_rounds);
    const uint32_t reduction_group_base_idx = get_arg(args::reduction_group_base_idx);

    // Semaphore encoding: each round uses a 4-bit field (nibble) in the semaphore value
    // Round 0: bits 0-3, Round 1: bits 4-7, Round 2: bits 8-11, etc.
    // step_semaphore_inc[r] = 1 << (r * 4) is the value to add to increment round r's counter
    constexpr uint32_t step_semaphore_inc[6] = {1, 16, 256, 4096, 65536, 1048576};
    // step_semaphore_shift[r] = r * 4 is the bit position to read round r's counter
    constexpr uint32_t step_semaphore_shift[6] = {0, 4, 8, 12, 16, 20};

    // Read children_per_round array
    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS] = {
        get_arg(args::children_per_round_0),
        get_arg(args::children_per_round_1),
        get_arg(args::children_per_round_2),
        get_arg(args::children_per_round_3),
        get_arg(args::children_per_round_4),
        get_arg(args::children_per_round_5)};

    // Read reduction group physical core coordinates — varargs.
    //   reduction_group_core_xs[c] = get_vararg(c)
    //   reduction_group_core_ys[c] = get_vararg(num_cores_per_head + c)
    // (Reducer / output coord arrays follow; offsets computed at their use sites below.)

    // Get cur_pos
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos = cur_pos_base;  // default to non-causal, which we do attention on the entire kv cache. In this
                                      // case we set cur_pos to the last position
    // using UINT32_MAX as a flag to indicate that cur_pos is not provided as a list
    if constexpr (is_causal) {
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos = cur_pos_arg;
        } else {
#ifdef USE_CUR_POS_TENSOR
            DataflowBuffer dfb_index(dfb_cur_pos);
            dfb_index.wait_front(1);
            uint32_t index_dfb_ptr = dfb_index.get_read_ptr();
            volatile tt_l1_ptr uint32_t* index_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_dfb_ptr);
            cur_pos = index_ptr[(uint32_t)(cur_batch / q_heads_parallel_factor)];
            dfb_index.pop_front(1);
#endif
        }

        if (cur_pos == UINT32_MAX) {
            // cur_pos of -1 indicates that the user should be skipped
            return;
        }
    }

    // When block_size < TILE_HEIGHT, convert cur_pos to padded tile space.
    // Only for causal mode; non-causal cur_pos is already in padded space.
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

    // Check if this core has local data to process
    bool has_local_data = (k_chunk_start != k_chunk_end);

    // Cores without data don't participate in tree reduction at all
    if (!has_local_data) {
        return;
    }

    // Determine which children actually participate in reduction (based on chunk allocation)
    // A child at core_num has data if core_num < k_num_chunks
    uint32_t num_active_children = 0;
    uint32_t active_children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    uint32_t num_active_rounds = 0;

    for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
        uint32_t child_id = children_per_round[r];
        if (child_id != UINT32_MAX && child_id < k_num_chunks) {
            // This child has data
            active_children_per_round[r] = child_id;
            num_active_children++;
            num_active_rounds = r + 1;
        } else {
            active_children_per_round[r] = UINT32_MAX;
        }
    }

    // We send if we have a parent (and we have data, which we do if we reach here)
    const bool should_send_to_parent = (parent_core_in_group != UINT32_MAX);

    // Vararg coordinate-array base offsets (see comment near the top).
    constexpr uint32_t reducer_x_base = 2 * num_cores_per_head;
    constexpr uint32_t reducer_y_base = reducer_x_base + num_reducer_cores;
    constexpr uint32_t output_x_base = reducer_y_base + num_reducer_cores;
    constexpr uint32_t output_y_base = output_x_base + num_output_cores;

    uint32_t reduce_core_index = (cur_batch * num_cores_per_batch) / num_cores_per_head + cur_head_group;
    uint32_t reduce_core_noc_x = get_vararg(reducer_x_base + reduce_core_index);
    uint32_t reduce_core_noc_y = get_vararg(reducer_y_base + reduce_core_index);

    constexpr uint32_t out_chunk_tiles = PNHt * vDHt;
    uint32_t num_cores_to_wait = num_cores_per_head - 1;
    if (num_cores_per_head > k_num_chunks) {
        num_cores_to_wait = k_num_chunks - 1;
    }
    uint32_t num_tiles_to_wait = (out_chunk_tiles + 2 * PNHt) * num_cores_to_wait;

    DataflowBuffer identity_scale_dfb(dfb_identity_scale_in);
#ifdef SLIDING_WINDOW
    DataflowBuffer sliding_window_mask_dfb(dfb_sliding_window_mask_in);
#endif
#ifdef HAS_BLOCK_PADDING
    DataflowBuffer block_pad_mask_dfb(dfb_block_pad_mask);
#endif
#ifdef IS_CAUSAL
    DataflowBuffer mask_dfb(dfb_mask_in);
#endif
#ifdef HAS_INTERMED_OUT
    DataflowBuffer l_in_dfb(dfb_l_in);
    DataflowBuffer m_in_dfb(dfb_m_in);
    DataflowBuffer out_o_dfb(dfb_out_o);
    DataflowBuffer out_worker_dfb(dfb_out_worker);
    DataflowBuffer out_m_dfb(dfb_out_m);
    DataflowBuffer out_l_dfb(dfb_out_l);
#endif
    DataflowBuffer out_dfb(dfb_out);

    // generate and send scaler to compute
    // These helper functions respect tile size of CBs (ie. no need for special handling of tiny tiles)
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        dfb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>(identity_scale_dfb);
    // Zero tile goes behind the scaler in the same DFB (entry 1); see the factory's identity_scale note.
    dataflow_kernel_lib::prepare_zero_tile(identity_scale_dfb);

    // Generate sliding window mask only if we have local data and need it
#ifdef SLIDING_WINDOW
    if (has_local_data && k_chunk_start == window_start_chunk && window_start_unaligned > 0) {
        // If this core processes the first chunk and we need to apply sliding window mask, generate it here
        generate_sliding_window_mask<dfb_sliding_window_mask_in, PNHt>(
            sliding_window_mask_dfb, k_num_chunks, Sk_chunk_t_dynamic, window_start_unaligned);
    }
#endif

    // Generate block padding mask: rows [0, block_size) = 0, rows [block_size, 32) = -inf.
    // Pushed once and reused (not popped) by compute for every K chunk.
#ifdef HAS_BLOCK_PADDING
    generate_block_padding_mask<dfb_block_pad_mask, PNHt>(block_pad_mask_dfb, Sk_chunk_t_dynamic, original_block_size);
#endif

    // generate and send mask to compute if causal (only if we have local data to process)
#ifdef IS_CAUSAL
    // These helper functions respect tile size of CBs (ie. no need for special handling of tiny tiles)
    {
        // The op rejects an attention mask with is_causal.
        constexpr bool shorten_tail = shorten_k_tail(PNHt, num_heads_per_core, sliding_window_size, true, false);
        generate_mask<dfb_mask_in, PNHt>(
            mask_dfb,
            k_num_chunks,
            Sk_chunk_t_dynamic,
            cur_pos,
            shorten_tail ? get_tail_Sk_chunk_t<Sk_chunk_t, has_block_padding>(cur_pos, Sk_chunk_t_dynamic) : 0);
    }
#endif

    // *** Tree Reduction Logic ***
    // Each core participates in tree reduction by:
    // 1. Computing its local attention (done in compute kernel)
    // 2. For each round it receives: wait for child, receive data, combine with local (done in compute kernel)
    // 3. If not root: send combined result to parent
    // 4. If root: write final output

    constexpr uint32_t tile_bytes = get_tile_size(dfb_out);

#ifndef IS_OUT_SHARDED
    const auto out_writer = TensorAccessor(tensor::out);
#endif

    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<tile_bytes, num_cores>();
    uint32_t barrier_count = 0;

    noc.async_write_barrier();  // #19201 BH hang workaround

#ifdef HAS_INTERMED_OUT
    Scratchpad<uint8_t> intermed_scratch(scratch_id_intermed_out);
#endif

    for (uint32_t cur_head = cur_head_group * num_heads_per_core;
         cur_head < cur_head_group * num_heads_per_core + num_heads_per_core;
         ++cur_head) {
        // Tree reduction: receive from children at each round (only when cores split across a head).
#ifdef HAS_INTERMED_OUT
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
                        uint32_t sem_val = reducer_sem.value();
                        uint8_t step_sem = (sem_val >> step_semaphore_shift[round]) & 0x0F;
                        if (step_sem >= 1) {
                            break;
                        }
                    }

                    // Now read the data from the intermediate buffer
                    constexpr uint32_t tile_bytes_intermed = get_tile_size(dfb_out_m);
                    constexpr uint32_t o_read_size = out_chunk_tiles * tile_bytes_intermed;
                    constexpr uint32_t ml_read_size = PNHt * tile_bytes_intermed;

                    // Calculate offset based on round (child writes at round offset)
                    uint32_t block_offset = round * (out_chunk_tiles + 2 * PNHt) * tile_bytes_intermed;
                    // Local L1 loopback reads: the scratchpad is the NoC-side source.
                    uint32_t intermed_read_offset = block_offset;

                    // Reserve space in CBs and read data
                    // Order: l, m, o (same as sender writes)
                    l_in_dfb.reserve_back(PNHt);
                    uint32_t l_write_ptr = l_in_dfb.get_write_ptr();
                    noc.async_read(
                        intermed_scratch,
                        CoreLocalMem<uint32_t>(l_write_ptr),
                        ml_read_size,
                        {.offset_bytes = intermed_read_offset},
                        {});
                    intermed_read_offset += ml_read_size;
                    noc.async_read_barrier();
                    l_in_dfb.push_back(PNHt);

                    m_in_dfb.reserve_back(PNHt);
                    uint32_t m_write_ptr = m_in_dfb.get_write_ptr();
                    noc.async_read(
                        intermed_scratch,
                        CoreLocalMem<uint32_t>(m_write_ptr),
                        ml_read_size,
                        {.offset_bytes = intermed_read_offset},
                        {});
                    intermed_read_offset += ml_read_size;
                    noc.async_read_barrier();
                    m_in_dfb.push_back(PNHt);

                    out_o_dfb.reserve_back(out_chunk_tiles);
                    uint32_t o_write_ptr = out_o_dfb.get_write_ptr();
                    noc.async_read(
                        intermed_scratch,
                        CoreLocalMem<uint32_t>(o_write_ptr),
                        o_read_size,
                        {.offset_bytes = intermed_read_offset},
                        {});
                    noc.async_read_barrier();
                    out_o_dfb.push_back(out_chunk_tiles);
                }
            }
        }

        // SENDER: send intermediates to parent (only need to do this ONCE, once you send you are done)
        // We have data (checked at function start), so send it
        if (!is_tree_root && should_send_to_parent) {
            // Wait for compute to finish writing to dfb_out_worker, dfb_out_m, dfb_out_l
            out_worker_dfb.wait_front(out_chunk_tiles);
            out_m_dfb.wait_front(PNHt);
            out_l_dfb.wait_front(PNHt);

            constexpr uint32_t tile_bytes_w = get_tile_size(dfb_out_worker);
            uint32_t block_offset = send_at_round * (out_chunk_tiles + 2 * PNHt) * tile_bytes_w;
            constexpr uint32_t o_write_size = out_chunk_tiles * tile_bytes_w;
            constexpr uint32_t ml_write_size = PNHt * tile_bytes_w;

            // Get parent's NOC address — reduction_group_core_xs/ys[c] = get_vararg(c) / get_vararg(ncph + c).
            uint32_t parent_noc_x = get_vararg(parent_core_in_group);
            uint32_t parent_noc_y = get_vararg(num_cores_per_head + parent_core_in_group);
            // Raw address: the parent's intermediate scratchpad sits at the same L1 address as ours, and a remote
            // core's L1 has no handle form.
            uint32_t output_write_addr =
                static_cast<uint32_t>(local_mem::detail::AddressAccess::address(intermed_scratch.local_mem())) +
                block_offset;
            UnicastEndpoint output_dst;

            // Send l, m, o to parent (same order as original worker_compute)
            noc.async_write(
                CoreLocalMem<uint32_t>(out_l_dfb.get_read_ptr()),
                output_dst,
                ml_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            output_write_addr += ml_write_size;
            noc.async_write(
                CoreLocalMem<uint32_t>(out_m_dfb.get_read_ptr()),
                output_dst,
                ml_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            output_write_addr += ml_write_size;
            noc.async_write(
                CoreLocalMem<uint32_t>(out_worker_dfb.get_read_ptr()),
                output_dst,
                o_write_size,
                {},
                {.noc_x = parent_noc_x, .noc_y = parent_noc_y, .addr = output_write_addr});
            noc.async_write_barrier();
            // Reducer semaphore lives at the same L1 offset on every core, so Semaphore::up()
            // (which encodes the dst NoC addr from local_l1_addr_) is the correct fit here.
            reducer_sem.up(noc, parent_noc_x, parent_noc_y, step_semaphore_inc[send_at_round]);

            // pop front
            out_worker_dfb.pop_front(out_chunk_tiles);
            out_m_dfb.pop_front(PNHt);
            out_l_dfb.pop_front(PNHt);
            noc.async_atomic_barrier();
            // Senders can return, dont need to participate
            return;
        }

        if (!is_tree_root) {
            return;
        }
#endif  // HAS_INTERMED_OUT

        // ROOT CORE REMAINING WRITER WORK
        // Offset for current batch
        uint32_t out_tile_id = cur_batch * out_chunk_tiles;
        if constexpr (num_kv_heads > 1 || !is_out_sharded) {
            out_dfb.wait_front(out_chunk_tiles);
        }
        noc.async_writes_flushed();

        if constexpr (num_kv_heads > 1) {
            // if gqa, we will need to write partial outputs for each head
            // we are assuming here that num_heads_to_write = nh/nkv is a power of 2 here, so that we don't write
            // partial across phase
            constexpr uint32_t num_heads_to_write = num_q_heads / num_kv_heads;  // each head is one row in a tile
#ifndef IS_OUT_SHARDED
            barrier_count = write_partial_tiles_to_memory<dfb_out, ELEMENT_SIZE, barrier_threshold, PNHt>(
                out_dfb, out_tile_id, out_writer, barrier_count, cur_head, num_heads_to_write, out_chunk_tiles);
#else
            // sharded out case
            if (do_output) {
                constexpr uint32_t SUBTILE_LINE_BYTES = 16 * ELEMENT_SIZE;
                // read from reducer cores
                constexpr uint32_t num_reducers_per_output = num_reducer_cores / num_output_cores;
                constexpr uint32_t num_reducers_to_wait = num_reducers_per_output - 1;
                output_sem.wait(num_reducers_to_wait);

                uint32_t reduce_core_read_index_start = (cur_batch * num_cores_per_batch) / num_cores_per_head;

                UnicastEndpoint out_src;
                const uint32_t peer_l1_base = out_dfb.get_read_ptr();
                for (uint32_t reduce_core_read_index = reduce_core_read_index_start + 1;
                     reduce_core_read_index < reduce_core_read_index_start + num_reducers_per_output;
                     reduce_core_read_index++) {
                    uint32_t reduce_core_read_noc_x = get_vararg(reducer_x_base + reduce_core_read_index);
                    uint32_t reduce_core_read_noc_y = get_vararg(reducer_y_base + reduce_core_read_index);

                    for (uint32_t tile = 0; tile < out_chunk_tiles; ++tile) {
                        uint32_t l1_write_addr = out_dfb.get_write_ptr() + tile * tile_bytes;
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
                // tell output core that its output is ready — all_output_noc_x/y[cur_batch]
                uint32_t output_core_noc_x = get_vararg(output_x_base + cur_batch);
                uint32_t output_core_noc_y = get_vararg(output_y_base + cur_batch);
                output_sem.up(noc, output_core_noc_x, output_core_noc_y, 1);
            }
#endif
        } else {
            // MQA (Multi Query Attention):  we don't need to gather outputs for other heads so we can just write entire
            // tiles to memory
#ifndef IS_OUT_SHARDED
            barrier_count = write_tiles_to_memory<dfb_out, out_chunk_tiles, barrier_threshold>(
                out_dfb, out_tile_id, out_writer, barrier_count);
#endif
        }
        if constexpr (num_kv_heads > 1 || !is_out_sharded) {
            noc.async_write_barrier();
            out_dfb.pop_front(out_chunk_tiles);
        }
    }
}
