// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// gpt-oss model-local copy (models/demos/gpt_oss/tt/sdpa): ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/writer_interleaved.cpp
// at tt-metal b9507206 plus cf4a5c2c8e (chunked causal K split). SDPA-local includes point at the copies here.
// One change from the original: buffer addresses come from common runtime args ("model-local change").

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "dataflow_common.hpp"
#include "windowed_mask_gen.hpp"

void kernel_main() {
    Noc noc;

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t valid_Sqt = get_compile_time_arg_val(2);
    constexpr uint32_t unpadded_Sk = get_compile_time_arg_val(3);
    constexpr uint32_t vDHt = get_compile_time_arg_val(4);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(5);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(6);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(7);
    constexpr uint32_t k_num_chunks = get_compile_time_arg_val(8);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(9);
    constexpr uint32_t num_cores = get_compile_time_arg_val(10);
    constexpr uint32_t is_causal = get_compile_time_arg_val(11) == 1;
    constexpr uint32_t use_provided_mask = get_compile_time_arg_val(12) == 1;
    constexpr uint32_t use_padded_mask = get_compile_time_arg_val(13) == 1;
    constexpr uint32_t is_chunked = get_compile_time_arg_val(14) == 1;
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(15);
    constexpr bool use_lightweight_mask = get_compile_time_arg_val(16) == 1;
    constexpr bool use_streaming_compute = get_compile_time_arg_val(17) == 1;
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(18);
    constexpr uint32_t k_partial_col = get_compile_time_arg_val(19);
    constexpr bool use_zigzag_balancing = get_compile_time_arg_val(20) == 1;
    // Windowed (block-diagonal) mask generation flags. Fixed scalar slots BEFORE the tensor-accessor
    // block so the accessor offset chain stays intact for all configs.
    constexpr auto windowed_mode = static_cast<WindowedMode>(get_compile_time_arg_val(21));
    constexpr bool use_windowed_mask = is_windowed_mode(windowed_mode);
    // Write the heads side by side as [B x 1 x S x NQH*DH] (what nlp_concat_heads produces) instead of [B x NQH x S x
    // DH].
    constexpr bool out_concat_heads = get_compile_time_arg_val(22) == 1;

    // Causal K/V chains (kv chain mode 3): this writer forwards the K/V slots the reader queues on the ctrl CB.
    constexpr uint32_t sender_semaphore_id = get_compile_time_arg_val(23);
    constexpr uint32_t receiver_semaphore_id = get_compile_time_arg_val(24);
    constexpr uint32_t valid_semaphore_id = get_compile_time_arg_val(25);
    constexpr uint32_t fwd_done_semaphore_id = get_compile_time_arg_val(26);
    constexpr bool causal_chain = get_compile_time_arg_val(27) == 3;
    // Q-head crossing with out_concat_heads: NQH counts packed heads of gqa_pack query heads x gqa_pack_sqt row tiles
    // each. Both are 1 otherwise.
    constexpr uint32_t gqa_pack = get_compile_time_arg_val(28);
    constexpr uint32_t gqa_pack_sqt = get_compile_time_arg_val(29);
    constexpr bool packed_concat = out_concat_heads && gqa_pack > 1;

    // out accessor, then the cu_window accessor chained immediately after it (before the CB-id block).
    constexpr auto out_args = TensorAccessorArgs<30>();
    constexpr auto cu_window_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    // Per-device Q offset accessor, chained after cu_window so the offset chain stays intact.
    constexpr auto q_offset_args = TensorAccessorArgs<cu_window_args.next_compile_time_args_offset()>();

    // (model-local change: the output address is common runtime arg 0; per-core arg 0 is an unused placeholder)
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t num_phases = get_arg_val<uint32_t>(1);
    const uint32_t use_chunk_start_idx_tensor = get_arg_val<uint32_t>(2);
    uint32_t chunk_start_t_in_q_chunks_phase_1 = get_arg_val<uint32_t>(3);
    const uint32_t write_offset_phase_1 = get_arg_val<uint32_t>(4);
    uint32_t chunk_start_t_in_q_chunks_phase_2 = 0;
    uint32_t write_offset_phase_2 = 0;
    if (num_phases == 2) {
        chunk_start_t_in_q_chunks_phase_2 = get_arg_val<uint32_t>(5);
        write_offset_phase_2 = get_arg_val<uint32_t>(6);
    }

    // Global Q scheduling args follow phase_2 args.
    const uint32_t global_q_start = get_arg_val<uint32_t>(7);
    const uint32_t global_q_count = get_arg_val<uint32_t>(8);
    const uint32_t cu_window_seqlens_addr = get_arg_val<uint32_t>(9);
    const uint32_t cu_window_seqlens_eles = get_arg_val<uint32_t>(10);
    // Global row index of this tensor's first Q row. Non-zero when Q is a sequence-parallel shard:
    // Q/output are addressed locally, but cu_window_seqlens and K/V are global, so the mask generator
    // needs the shard's global origin. Windowed builds only: the ring-distributed factory shares this
    // kernel, never sets use_windowed_mask, and supplies runtime args only through slot 10 — so slots
    // 11/12 must not be read there (mirrors the reader's guarded windowed tail).
    uint32_t q_tok_offset = 0;
    // Per-device form: when a tensor was supplied its value wins, read below once cb_cu_window_in is
    // available. Zero address means the caller used the scalar above.
    uint32_t q_tok_offset_addr = 0;
    if constexpr (use_windowed_mask) {
        q_tok_offset = get_arg_val<uint32_t>(11);
        q_tok_offset_addr = get_arg_val<uint32_t>(12);
    }

    // Causal chain tail: the host pushes it from kv chain mode 2 on, only mode 3 reads it.
    uint32_t is_chain_participant = 0;
    uint32_t next_physical_x = 0;
    uint32_t next_physical_y = 0;
    if constexpr (causal_chain) {
        is_chain_participant = get_arg_val<uint32_t>(13);
        next_physical_x = get_arg_val<uint32_t>(14);
        next_physical_y = get_arg_val<uint32_t>(15);
    }
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * vDHt;  // non-streaming drain only

    // Chunked K split (sdpa_standard_v2), args 13..: [slice index], then a sender's reducer core (x, y), or the
    // reducer's ksplit_count - 1 sender cores (x, y). Senders write no output: their compute leaves the raw state in
    // half A (max_A, sum_A, out_im_A) and signals; the reducer's writer pulls each sender's state into the cb_ksplit_*
    // CBs, then drains the merged output as usual.
    constexpr uint32_t ksplit_count = get_named_compile_time_arg_val("ksplit_count");
    constexpr bool ksplit_enabled = ksplit_count > 1;
    static_assert(!(ksplit_enabled && causal_chain), "K split arg slots overlap the causal chain tail");
    const uint32_t ksplit_idx = ksplit_enabled ? get_arg_val<uint32_t>(13) : 0;
    const bool ksplit_sender = ksplit_enabled && ksplit_idx + 1 < ksplit_count;

    constexpr uint32_t cb_arg_offset = q_offset_args.next_compile_time_args_offset();
    constexpr uint32_t cb_mask_in = get_compile_time_arg_val(cb_arg_offset + 0);
    constexpr uint32_t cb_identity_scale_in = get_compile_time_arg_val(cb_arg_offset + 1);
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(cb_arg_offset + 2);
    constexpr uint32_t cb_chunk_start_idx = get_compile_time_arg_val(cb_arg_offset + 3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(cb_arg_offset + 4);
    // cu_window CB id lives in the CB-id block (appended by CBIds for windowed mode; inactive otherwise).
    constexpr uint32_t cb_cu_window_in = get_compile_time_arg_val(cb_arg_offset + 5);
    // Dedicated 1-tile CB for the per-device Q-offset tensor; allocated only when that tensor is passed
    // (q_in otherwise, same fallback rule as cb_cu_window_in), and only touched behind the runtime guard.
    constexpr uint32_t cb_windowed_q_offset = get_compile_time_arg_val(cb_arg_offset + 6);
    // Causal chains: reader -> writer forward requests (see post_kv_forward in the reader).
    constexpr uint32_t cb_id_kv_fwd_ctrl = get_compile_time_arg_val(cb_arg_offset + 7);

    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    const auto out_writer = TensorAccessor(out_args, out_addr);

    // Packed, the output is [B, 1, gqa_pack_sqt, NQH*gqa_pack*vDH], and a Q chunk may run into the next query head of
    // its group (q chunk not dividing Sq); the drain wraps those rows (head_wrap_tile_skip).
    const auto out_tile_shape =
        out_concat_heads ? TensorTileShape(B, 1, packed_concat ? gqa_pack_sqt : valid_Sqt, NQH * gqa_pack * vDHt)
                         : TensorTileShape(B, NQH, valid_Sqt, vDHt);
    constexpr uint32_t out_row_stride = out_concat_heads ? NQH * gqa_pack * vDHt : vDHt;
    constexpr uint32_t head_rows = packed_concat ? gqa_pack_sqt : 0;  // 0 = rows never wrap to another head

    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<tile_bytes, num_cores>();

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), identity_scalar_packed);

    // Lightweight mask: generate template tiles once, leave permanently fronted.
    // Sliding layout: [neginf, trailing_primary, leading_prev, leading_current, trailing_next, k_partial?].
    // Non-sliding layout: [neginf, causal_diag?, k_partial?].
    if constexpr (use_lightweight_mask) {
        // is_causal handles K-partial via causal stamp; skip emitting partial tile in causal mode.
        constexpr uint32_t writer_partial_col = is_causal ? 0u : k_partial_col;
        generate_lightweight_mask_tiles<
            writer_partial_col,
            /*joint_l*/ 0u,
            cb_mask_in,
            is_causal,
            sliding_window_size>(noc);
    }

    // Windowed: load cu_window_seqlens into L1 once; the writer synthesizes the block-diagonal mask per
    // Q chunk from it (so the reader streams Q/K/V only).
    if constexpr (use_windowed_mask) {
        const auto cu_window_reader = TensorAccessor(cu_window_args, cu_window_seqlens_addr);
        constexpr uint32_t cu_tile_bytes = get_tile_size(cb_cu_window_in);
        CircularBuffer cb_cu(cb_cu_window_in);
        cb_cu.reserve_back(1);
        noc.async_read(
            cu_window_reader, CoreLocalMem<uint32_t>(cb_cu.get_write_ptr()), cu_tile_bytes, {.page_id = 0}, {});
        noc.async_read_barrier();
        // Per-device Q origin, if the caller passed it as a tensor. Lands in its own dedicated CB —
        // every other CB here has a producer/consumer contract with another kernel that a writer-side
        // reserve/push would break.
        if (q_tok_offset_addr != 0) {
            const auto q_offset_reader = TensorAccessor(q_offset_args, q_tok_offset_addr);
            CircularBuffer cb_off(cb_windowed_q_offset);
            cb_off.reserve_back(1);
            const uint32_t off_ptr = cb_off.get_write_ptr();
            noc.async_read(q_offset_reader, CoreLocalMem<uint32_t>(off_ptr), 4, {.page_id = 0}, {});
            noc.async_read_barrier();
            q_tok_offset = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(off_ptr);
        }
        // Watcher-build guard for the offset contract the host cannot check in the tensor form (the
        // per-device value lives on device, so validate() never sees it): the origin must be
        // tile-aligned, and the Q shard must fit in the K sequence. Tile-granular -- the host's
        // scalar-form check rounded up to whole tiles. Compiled out of non-watcher builds.
        ASSERT(q_tok_offset % tt::constants::TILE_HEIGHT == 0);
        ASSERT(
            q_tok_offset / tt::constants::TILE_HEIGHT + valid_Sqt <=
            (unpadded_Sk + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT);
        cb_cu.push_back(1);
    }

    if constexpr (is_chunked) {
        if (use_chunk_start_idx_tensor != 0) {
            CircularBuffer cb_chunk_start(cb_chunk_start_idx);
            cb_chunk_start.wait_front(1);
            auto chunk_start_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_chunk_start.get_read_ptr());
            uint32_t chunk_start_idx = chunk_start_ptr[0];
            cb_chunk_start.pop_front(1);
            const uint32_t q_chunk_size = Sq_chunk_t * tt::constants::TILE_HEIGHT;
            chunk_start_t_in_q_chunks_phase_1 = chunk_start_idx / q_chunk_size;
            if (num_phases == 2) {
                chunk_start_t_in_q_chunks_phase_2 = chunk_start_t_in_q_chunks_phase_1;
            }
        }
    }

    uint32_t chunk_start_t_in_q_chunks = 0;
    uint32_t write_offset = 0;
    for (uint32_t phase = 0; phase < num_phases; ++phase) {
        if (phase == 0) {
            chunk_start_t_in_q_chunks = chunk_start_t_in_q_chunks_phase_1;
            write_offset = write_offset_phase_1;
        } else {
            chunk_start_t_in_q_chunks = chunk_start_t_in_q_chunks_phase_2;
            write_offset = write_offset_phase_2;
        }
        for (uint32_t global_q_iter = 0; global_q_iter < global_q_count; ++global_q_iter) {
            if constexpr (ksplit_enabled) {
                Semaphore<> ready(get_named_compile_time_arg_val("ksplit_sem_id"));
                if (ksplit_sender) {
                    // Compute signals once its state sits in half A; it keeps the signal page (and half A) until
                    // the reducer acks its pull, then may overwrite half A with its next unit.
                    CircularBuffer staged(get_named_compile_time_arg_val("cb_ksplit_signal"));
                    staged.wait_front(1);
                    ready.up(noc, get_arg_val<uint32_t>(14), get_arg_val<uint32_t>(15), 1u << ksplit_idx);
                    noc.async_atomic_barrier();
                    WAYPOINT("KSAW");
                    Semaphore<>(get_named_compile_time_arg_val("ksplit_ack_sem_id")).down(1);
                    WAYPOINT("KSAD");
                    staged.pop_front(1);
                    continue;
                }
                // Reducer: land each sender's state in the cb_ksplit_* CBs, one at a time (one entry each).
                constexpr uint32_t ks_out_tiles = Sq_chunk_t * vDHt;
                constexpr uint32_t cb_max_A = get_named_compile_time_arg_val("cb_ksplit_max_A");
                constexpr uint32_t cb_sum_A = get_named_compile_time_arg_val("cb_ksplit_sum_A");
                constexpr uint32_t cb_out_im_A = get_named_compile_time_arg_val("cb_ksplit_out_im_A");
                UnicastEndpoint sender_l1;
                for (uint32_t sender = 0; sender + 1 < ksplit_count; ++sender) {
                    const uint32_t x = get_arg_val<uint32_t>(14 + 2 * sender);
                    const uint32_t y = get_arg_val<uint32_t>(15 + 2 * sender);
                    WAYPOINT("KSPW");
                    while ((ready.value() & (1u << sender)) == 0) {
                        invalidate_l1_cache();
                    }
                    WAYPOINT("KSPD");
                    auto pull = [&](CircularBuffer& cb, uint32_t source_cb, uint32_t tiles) {
                        cb.reserve_back(tiles);
                        noc.async_read(
                            sender_l1,
                            CoreLocalMem<uint32_t>(cb.get_write_ptr()),
                            tiles * get_tile_size(source_cb),
                            {.noc_x = x, .noc_y = y, .addr = CircularBuffer(source_cb).get_read_ptr()},
                            {});
                    };
                    CircularBuffer in_max(get_named_compile_time_arg_val("cb_ksplit_max_in"));
                    CircularBuffer in_sum(get_named_compile_time_arg_val("cb_ksplit_sum_in"));
                    CircularBuffer in_out(get_named_compile_time_arg_val("cb_ksplit_prev_out"));
                    pull(in_max, cb_max_A, Sq_chunk_t);
                    pull(in_sum, cb_sum_A, Sq_chunk_t);
                    pull(in_out, cb_out_im_A, ks_out_tiles);
                    noc.async_read_barrier();
                    in_max.push_back(Sq_chunk_t);
                    in_sum.push_back(Sq_chunk_t);
                    in_out.push_back(ks_out_tiles);
                    // Clear this sender's bit with a NoC atomic (other senders' bits may land meanwhile), then ack:
                    // the sender posts its next unit only after the ack, so the bit is clear by then.
                    noc_semaphore_inc(
                        get_noc_addr(
                            my_x[noc_index],
                            my_y[noc_index],
                            get_semaphore(get_named_compile_time_arg_val("ksplit_sem_id"))),
                        0u - (1u << sender));
                    noc_async_atomic_barrier();
                    Semaphore<>(get_named_compile_time_arg_val("ksplit_ack_sem_id")).up(noc, x, y, 1);
                }
                noc.async_atomic_barrier();
            }
            const auto decoded =
                decompose_global_q_index(global_q_start + global_q_iter, q_num_chunks, NQH, use_zigzag_balancing);
            const uint32_t nb = decoded.nb;
            const uint32_t nq = decoded.nq;
            const uint32_t q_chunk = decoded.q_chunk;

            // Generate masks only for legacy generated-mask variants. No-mask variants do not allocate cb_mask_in.
            if constexpr (
                !use_provided_mask && !use_lightweight_mask &&
                (is_causal || sliding_window_size > 0 || use_padded_mask)) {
                generate_mask<is_chunked, sliding_window_size, use_padded_mask, cb_mask_in>(
                    noc,
                    Sq_chunk_t,
                    Sk_chunk_t,
                    q_chunk,
                    chunk_start_t_in_q_chunks,
                    true,
                    false,
                    unpadded_Sk,
                    0,
                    is_causal);
            }

            // Windowed: synthesize this Q chunk's block-diagonal mask (all K chunks) before draining its
            // output. The call resolves to a no-op overload for WindowedMode::None, so the generator is only
            // instantiated in a windowed mode (kernel_main is not a template, so a bare `if constexpr` here
            // would still compile the discarded body). valid_Skt derived from the unpadded K length.
            constexpr uint32_t windowed_valid_Skt =
                (unpadded_Sk + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT;
            windowed_generate_if_enabled<windowed_mode, cb_mask_in, cb_cu_window_in>(
                noc,
                q_chunk,
                Sq_chunk_t,
                Sk_chunk_t,
                valid_Sqt,
                windowed_valid_Skt,
                k_num_chunks,
                cu_window_seqlens_eles,
                q_tok_offset);

            // Forwards before the drain: the reader queues all of them before compute can push this Q chunk's output.
            if constexpr (causal_chain) {
                if (is_chain_participant) {
                    CircularBuffer cb_kv_fwd(cb_id_kv_fwd_ctrl);
                    cb_kv_fwd.wait_front(1);
                    const uint32_t fwd_entries =
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_kv_fwd.get_read_ptr());
                    cb_kv_fwd.pop_front(1);
                    Semaphore<> sender_sem(sender_semaphore_id);
                    for (uint32_t n = 0; n < fwd_entries; ++n) {
                        cb_kv_fwd.wait_front(1);
                        volatile tt_l1_ptr uint32_t* entry =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_kv_fwd.get_read_ptr());
                        const uint32_t src_address = entry[0];
                        const uint32_t bytes = entry[1];
                        cb_kv_fwd.pop_front(1);
                        // the receiver posts its slot address as the ready signal
                        sender_sem.wait_min(1);
                        const uint32_t dst_address = sender_sem.value();
                        sender_sem.set(0);
                        noc.async_write(
                            CoreLocalMem<uint32_t>(src_address),
                            UnicastEndpoint{},
                            bytes,
                            {},
                            {.noc_x = next_physical_x, .noc_y = next_physical_y, .addr = dst_address});
                        noc.async_writes_flushed();
                        Semaphore<>(valid_semaphore_id)
                            .relay_unicast(noc, Semaphore<>(receiver_semaphore_id), next_physical_x, next_physical_y);
                        Semaphore<>(fwd_done_semaphore_id).up(1);
                    }
                }
            }

            // Determine how many rows of OUT will be written. Both start and end rows are
            // capped by valid_Sqt, since Sq padding is independent of Sk padding.
            const uint32_t out_row_start_tile = std::min(q_chunk * Sq_chunk_t, valid_Sqt);
            const uint32_t out_row_end_tile = std::min(out_row_start_tile + Sq_chunk_t, valid_Sqt);
            const uint32_t out_row_tile_count = out_row_end_tile - out_row_start_tile;
            uint32_t out_tile_id;
            uint32_t first_row_in_head = 0;
            if constexpr (packed_concat) {
                // packed row r of packed head nq is row r % gqa_pack_sqt of query head nq * gqa_pack + r / gqa_pack_sqt
                const uint32_t packed_row = write_offset + out_row_start_tile;
                first_row_in_head = packed_row % gqa_pack_sqt;
                out_tile_id =
                    out_tile_shape.id_of(nb, 0, first_row_in_head, (nq * gqa_pack + packed_row / gqa_pack_sqt) * vDHt);
            } else if constexpr (out_concat_heads) {
                out_tile_id = out_tile_shape.id_of(nb, 0, write_offset + out_row_start_tile, nq * vDHt);
            } else {
                out_tile_id = out_tile_shape.id_of(nb, nq, write_offset + out_row_start_tile, 0);
            }
            if constexpr (use_streaming_compute) {
                // Streaming: drain per row-group (cb_out is a 2-slot ping-pong).
                // Compute always pushes Sq_chunk_t rows; rows past out_row_tile_count
                // are padding and get popped without being written.
                write_block_row_grouped<head_rows>(
                    noc,
                    out_writer,
                    cb_out,
                    Sq_chunk_t,
                    out_row_tile_count,
                    vDHt,
                    out_tile_id,
                    tile_bytes,
                    out_subblock_h,
                    barrier_threshold,
                    out_row_stride,
                    first_row_in_head);
            } else {
                write_block<head_rows>(
                    noc,
                    out_writer,
                    cb_out,
                    out_chunk_tiles,
                    out_row_tile_count,
                    vDHt,
                    out_tile_id,
                    tile_bytes,
                    barrier_threshold,
                    out_row_stride,
                    first_row_in_head);
            }
        }
    }  // close phase
}
