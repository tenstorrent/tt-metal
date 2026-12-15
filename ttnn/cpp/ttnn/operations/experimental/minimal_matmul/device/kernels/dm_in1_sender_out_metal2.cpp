// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of dm_in1_sender_out.cpp. Bound by MinimalMatmulDeviceOperation::ProgramFactory;
// the legacy original beside it still serves the fused-CCL emitter
// (minimal_matmul_factory_helper_common).
//
// The FUSE_AG / SRS_FUSE_OP_SIGNALER / MM_WINDOW_BLOCKS regions below are retained verbatim from
// the original but are NOT converted: only the legacy emitter defines those macros, so the fork
// never compiles them. They still read positional runtime args (e.g. an out_addr_rt_arg_idx base)
// that this file no longer has. Converting one means giving the Metal 2.0 spec the matching
// bindings first -- do that with the CCL op's own port, not here.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "matmul_dataflow_common_metal2.hpp"
#include "ttnn/operations/experimental/ccl/strided_all_gather_async/device/kernels/fused_receiver_utils.hpp"

void kernel_main() {
    Noc noc;
    constexpr auto M_tiles = get_arg(args::M_tiles);
    constexpr auto padded_M_tiles = get_arg(args::padded_M_tiles);
    constexpr auto K_tiles = get_arg(args::K_tiles);
    constexpr auto padded_K_tiles = get_arg(args::padded_K_tiles);
    constexpr auto N_tiles = get_arg(args::N_tiles);
    constexpr auto padded_N_tiles = get_arg(args::padded_N_tiles);
    constexpr auto M_block_tiles = get_arg(args::M_block_tiles);
    constexpr auto K_block_tiles = get_arg(args::K_block_tiles);
    constexpr auto N_block_tiles = get_arg(args::N_block_tiles);
    constexpr auto M_blocks_per_core = get_arg(args::M_blocks_per_core);
    constexpr auto N_blocks_per_core = get_arg(args::N_blocks_per_core);
    constexpr auto in1_tile_size = get_arg(args::in1_tile_size);
    // Tile stride for the output L1 walks in write_block_sync*. (It also fed the legacy
    // TensorAccessor page-size 3rd argument, which the binding model now supplies itself.)
    constexpr auto out_tile_size = get_arg(args::out_tile_size);
    constexpr auto in2_tile_size = get_arg(args::in2_tile_size);
    Semaphore in1_sender_semaphore(sem::in1_sender);
    Semaphore in1_receiver_semaphore(sem::in1_receiver);
    Semaphore in1_valid_semaphore(sem::in1_valid);
    // is_output_writer was a compile-time arg; it is now a define, because it gates which
    // DataflowBuffers this kernel instance binds (dfb::out on the writer, dfb::in2 / dfb::ternary_*
    // on the non-writer) and `if constexpr` still name-looks-up the discarded branch.
    constexpr auto is_injector_core = get_arg(args::is_injector_core);
    constexpr auto N_chunks = get_arg(args::N_chunks);
    constexpr auto N_tiles_per_chunk = get_arg(args::N_tiles_per_chunk);
#ifdef FUSE_RMSNORM
    constexpr auto h_out_tile_size = get_arg(args::h_out_tile_size);
    constexpr auto rms_col_cores = get_arg(args::rms_col_cores);
#ifdef IS_OUTPUT_WRITER
    Semaphore rms_arrive_sem(sem::rms_arrive);
    Semaphore rms_inv_ready_sem(sem::rms_inv_ready);
    Semaphore rms_inv_valid_sem(sem::rms_inv_valid);
#endif
#endif

    // Range parameters. The buffer addresses that used to lead this list are TensorBindings now.
    const auto is_sink_core = get_arg(args::is_sink_core);
    const auto in1_dest_noc_x = get_arg(args::in1_dest_noc_x);
    const auto in1_dest_noc_y = get_arg(args::in1_dest_noc_y);
    const auto in1_sender_noc_x = get_arg(args::in1_sender_noc_x);
    const auto in1_sender_noc_y = get_arg(args::in1_sender_noc_y);
    const auto M_start_tile = get_arg(args::M_start_tile);
    const auto M_end_tile = get_arg(args::M_end_tile);
    const auto N_start_tile = get_arg(args::N_start_tile);
    const auto N_end_tile = get_arg(args::N_end_tile);
    const auto defer_write_k_block = get_arg(args::defer_write_k_block);
    const auto max_defer_write_k_block = get_arg(args::max_defer_write_k_block);
#ifdef USE_HW_MCAST
    const auto in1_mcast_x0 = get_arg(args::in1_mcast_x0);
    const auto in1_mcast_y0 = get_arg(args::in1_mcast_y0);
    const auto in1_mcast_x1 = get_arg(args::in1_mcast_x1);
    const auto in1_mcast_y1 = get_arg(args::in1_mcast_y1);
    const auto in1_mcast_num_dests = get_arg(args::in1_mcast_num_dests);
#endif

#ifdef FUSE_TERNARY
    const auto broadcast_ternary_b = get_arg(args::broadcast_ternary_b);
#endif  // FUSE_TERNARY
#ifdef FUSE_RMSNORM
    const auto rms_col_idx = get_arg(args::rms_col_idx);
    const auto rms_root_x = get_arg(args::rms_root_x);
    const auto rms_root_y = get_arg(args::rms_root_y);
    const auto rms_mcast_x0 = get_arg(args::rms_mcast_x0);
    const auto rms_mcast_y0 = get_arg(args::rms_mcast_y0);
    const auto rms_mcast_x1 = get_arg(args::rms_mcast_x1);
    const auto rms_mcast_y1 = get_arg(args::rms_mcast_y1);
#endif

    const auto in1_reader = TensorAccessor(tensor::in1);

    // Tuple of output accessors, one per chunk. tensor::outputs is a TensorBindingSequence, which
    // is how a compile-time-variadic binding count is expressed: its size is N_chunks.
    auto outputs_tuple = make_tensor_accessors(tensor::outputs);

#ifdef FUSE_BIAS
    const auto in2_reader = TensorAccessor(tensor::in2);
#endif

#ifdef FUSE_TERNARY
    const auto ternary_a_reader = TensorAccessor(tensor::ternary_a);
    const auto ternary_b_reader = TensorAccessor(tensor::ternary_b);
#elif defined(FUSE_RESIDUAL)
    const auto ternary_a_reader = TensorAccessor(tensor::ternary_a);
#endif  // FUSE_TERNARY

    const TensorShape2D in1_shape(K_tiles, N_tiles, padded_K_tiles, padded_N_tiles);
#ifdef MM_WINDOW_BLOCKS
    // The output tensor holds only the window, so its height is the host-computed
    // grid.y * MM_WINDOW_BLOCKS * M_block_tiles rather than the full M. Both the row bound and the
    // row stride come from it. Width is untouched — windowing is purely along M.
    const TensorShape2D out_shape(MM_WINDOW_TOTAL_M_TILES, N_tiles, MM_WINDOW_TOTAL_M_TILES, padded_N_tiles);
#else
    const TensorShape2D out_shape(M_tiles, N_tiles, padded_M_tiles, padded_N_tiles);
#endif
    const TensorShape2D out0_shape(M_tiles, N_tiles_per_chunk, padded_M_tiles, N_tiles_per_chunk);

    constexpr uint32_t K_num_blocks = padded_K_tiles / K_block_tiles;
    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    constexpr uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

#ifdef FUSE_SWIGLU
    // SwiGLU emits one output tile per interleaved gate/up pair, so the output along N
    // is half the matmul (weight) N. Compute the halved output geometry once here; the
    // weight-space n ranges (n_tile, N_tiles, ...) are halved at each write call site.
    constexpr uint32_t out_N_block_tiles = N_block_tiles / 2;
    constexpr uint32_t out_block_num_tiles_swiglu = M_block_tiles * out_N_block_tiles;
    const TensorShape2D out_shape_swiglu(M_tiles, N_tiles / 2, padded_M_tiles, padded_N_tiles / 2);
    // Split (chunks>1): each output chunk is half the weight per-chunk width.
    constexpr uint32_t out_N_tiles_per_chunk = N_tiles_per_chunk / 2;
    const TensorShape2D out0_shape_swiglu(M_tiles, out_N_tiles_per_chunk, padded_M_tiles, out_N_tiles_per_chunk);
#endif

    // in1 is bound on every instance; out only on the writer, in2 / ternary only on the non-writer.
    DataflowBuffer dfb_in1(dfb::in1);
#ifdef IS_OUTPUT_WRITER
    DataflowBuffer dfb_out(dfb::out);
#ifdef FUSE_RMSNORM
    DataflowBuffer dfb_psq(dfb::psq);
    DataflowBuffer dfb_psq_gather(dfb::psq_gather);
    DataflowBuffer dfb_inv_tx(dfb::inv_tx);
    DataflowBuffer dfb_inv(dfb::inv);
    DataflowBuffer dfb_h_out(dfb::h_out);
#endif
#endif
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_in2(dfb::in2);
#endif

#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_ternary_a(dfb::ternary_a);
    DataflowBuffer dfb_ternary_b(dfb::ternary_b);
    // Legacy declared these constexpr, so they keep the free-function form with the binding token
    // (a member getter cannot produce a constant expression).
    constexpr uint32_t ternary_a_tile_size = get_tile_size(dfb::ternary_a);
    constexpr uint32_t ternary_b_tile_size = get_tile_size(dfb::ternary_b);
#elif defined(FUSE_RESIDUAL) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_ternary_a(dfb::ternary_a);
    constexpr uint32_t ternary_a_tile_size = get_tile_size(dfb::ternary_a);
#endif

#ifdef FUSE_AG
    // Receiver for ccl fusing
    MinimalMatmulOpReceiver fused_op_receiver;
    uint32_t fused_op_rt_args_idx = out_addr_rt_arg_idx + N_chunks;
    uint32_t num_devices = get_arg_val<uint32_t>(fused_op_rt_args_idx);
    uint32_t num_k_blocks = get_arg_val<uint32_t>(fused_op_rt_args_idx + 1);
    uint8_t k_block_device_expected[num_k_blocks]{};
    uint8_t k_block_device_received[num_k_blocks]{};
    uint32_t device_k_block_counts[num_devices]{};
    uint32_t device_k_block_start_ids[num_devices]{};
    uint32_t forward_k_block_schedule[num_k_blocks]{};
    if constexpr (is_injector_core) {
        fused_op_receiver = MinimalMatmulOpReceiver(
            false,
            fused_op_rt_args_idx,
            k_block_device_expected,
            k_block_device_received,
            device_k_block_counts,
            device_k_block_start_ids,
            forward_k_block_schedule);
    }
#endif

#ifdef SRS_FUSE_OP_SIGNALER
    // OpSignaler runtime args start after output addresses and optional FUSE_AG args
    uint32_t srs_fuse_signaler_rt_args_idx = out_addr_rt_arg_idx + N_chunks;
#ifdef FUSE_AG
    srs_fuse_signaler_rt_args_idx += 12;  // Skip MinimalMatmulFusedOpSignaler::push_matmul_fused_op_rt_args (12 args)
#endif
    OpSignaler srs_fuse_signaler;
    uint32_t mm_progress_counters_base = 0;
#ifdef MM_WINDOW_BLOCKS
    uint32_t M_window_start_tile = 0;
    uint32_t rs_credit_counters_base = 0;
    uint32_t num_rs_readers = 0;
#endif
    if constexpr (is_output_writer) {
        srs_fuse_signaler = OpSignaler(srs_fuse_signaler_rt_args_idx);
        // Per-core signaling: base L1 address of the RS cores' per-core progress counter array
        mm_progress_counters_base = get_arg_val<uint32_t>(srs_fuse_signaler_rt_args_idx++);
#ifdef MM_WINDOW_BLOCKS
        M_window_start_tile = get_arg_val<uint32_t>(srs_fuse_signaler_rt_args_idx++);
        rs_credit_counters_base = get_arg_val<uint32_t>(srs_fuse_signaler_rt_args_idx++);
        num_rs_readers = get_arg_val<uint32_t>(srs_fuse_signaler_rt_args_idx++);
        if constexpr (is_output_writer) {
            // Clear stale credits from whatever used this L1 before us. Safe against the readers:
            // their first credit only lands after they have consumed M block 0, which cannot happen
            // until we have written it, long after this point.
            volatile tt_l1_ptr uint32_t* credits =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rs_credit_counters_base);
            for (uint32_t r = 0; r < num_rs_readers; r++) {
                credits[r] = 0;
            }
        }
#endif
    }
#endif

    in1_valid_semaphore.set(VALID);

    constexpr uint32_t full_N_tiles_bytes = N_block_tiles * in1_tile_size;

    bool k_forward = true;

    uint32_t defer_write_m_tile = 0;
    uint32_t defer_write_m_tile_end = 0;
    uint32_t defer_write_n_tile = 0;
    uint32_t defer_write_n_tile_end = 0;
    bool defer_write = false;
#if defined(USE_HW_MCAST) && (!defined(DIRECT_DST) || defined(DIRECT_DST_DB_IN1))
    bool in1_mcast_in_flight = false;
#endif

#if defined(DIRECT_DST_DB_IN1) && defined(IS_OUTPUT_WRITER)
    // DIRECT_DST + double-buffered in1 + full-block out_cb:
    // Prefetches in1[next] while TRISC computes block [cur], then drains out[cur] to DRAM (zero in1 stall bubbles!).
    auto fetch_in1_ddst = [&](uint32_t nt, uint32_t nt_end) {
        const uint32_t cur_n_bytes = (nt_end - nt) * in1_tile_size;
        dfb_in1.reserve_back(in1_block_num_tiles);
        uint32_t in1_start_addr = dfb_in1.get_write_ptr();
        if constexpr (is_injector_core) {
            read_in1_block_sync<K_block_tiles, N_block_tiles>(
                in1_reader, in1_shape, dfb_in1, in1_tile_size, 0, K_block_tiles, nt, nt_end);
        } else {
            in1_receiver_semaphore.set(INVALID);
            in1_sender_semaphore.up(noc, in1_sender_noc_x, in1_sender_noc_y, 1);
            in1_receiver_semaphore.wait(VALID);
        }
        dfb_in1.push_back(in1_block_num_tiles);
        if constexpr (is_injector_core) {
            in1_sender_semaphore.wait(in1_mcast_num_dests);
            in1_sender_semaphore.set(0);
#ifdef ARCH_BLACKHOLE
            if (in1_mcast_in_flight) {
                noc.async_writes_flushed();
                in1_mcast_in_flight = false;
            }
#endif
            const MulticastEndpoint mcast_dst;
            if (cur_n_bytes == full_N_tiles_bytes) {
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(in1_start_addr),
                    mcast_dst,
                    K_block_tiles * full_N_tiles_bytes,
                    in1_mcast_num_dests,
                    {},
                    {.noc_x_start = in1_mcast_x0,
                     .noc_y_start = in1_mcast_y0,
                     .noc_x_end = in1_mcast_x1,
                     .noc_y_end = in1_mcast_y1,
                     .addr = in1_start_addr},
                    true);
            } else {
                for (uint32_t i = 0; i < K_block_tiles; i++) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(in1_start_addr),
                        mcast_dst,
                        cur_n_bytes,
                        in1_mcast_num_dests,
                        {},
                        {.noc_x_start = in1_mcast_x0,
                         .noc_y_start = in1_mcast_y0,
                         .noc_x_end = in1_mcast_x1,
                         .noc_y_end = in1_mcast_y1,
                         .addr = in1_start_addr},
                        true);
                    in1_start_addr += full_N_tiles_bytes;
                }
            }
            in1_valid_semaphore.relay_multicast(
                noc,
                in1_receiver_semaphore,
                in1_mcast_x0,
                in1_mcast_y0,
                in1_mcast_x1,
                in1_mcast_y1,
                in1_mcast_num_dests,
                false);
#ifdef ARCH_BLACKHOLE
            in1_mcast_in_flight = true;
#endif
        }
    };

    if (M_blocks_per_core > 0 && N_blocks_per_core > 0) {
        fetch_in1_ddst(N_start_tile, std::min(N_start_tile + N_block_tiles, N_end_tile));
    }
    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        const uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        const uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            const uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            const uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
            const bool is_last = (m_block_iter == M_blocks_per_core - 1) && (n_block_iter == N_blocks_per_core - 1);
            if (!is_last) {
                const uint32_t next_n_iter = (n_block_iter + 1 < N_blocks_per_core) ? (n_block_iter + 1) : 0u;
                const uint32_t next_nt = N_start_tile + next_n_iter * N_block_tiles;
                fetch_in1_ddst(next_nt, std::min(next_nt + N_block_tiles, N_end_tile));
            }
#ifdef FUSE_SWIGLU
            if constexpr (N_chunks == 1) {
                write_block_sync_granular<M_block_tiles, out_N_block_tiles>(
                    std::get<0>(outputs_tuple),
                    out_shape_swiglu,
                    dfb_out,
                    out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile / 2,
                    n_tile_end / 2);
            } else {
                write_block_sync_granular_split<M_block_tiles, out_N_block_tiles, N_chunks, out_N_tiles_per_chunk>(
                    outputs_tuple,
                    out0_shape_swiglu,
                    dfb_out,
                    out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile / 2,
                    n_tile_end / 2);
            }
#else
            if constexpr (N_chunks == 1) {
                write_block_sync_granular<M_block_tiles, N_block_tiles>(
                    std::get<0>(outputs_tuple),
                    out_shape,
                    dfb_out,
                    out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile,
                    n_tile_end);
            } else {
                write_block_sync_granular_split<M_block_tiles, N_block_tiles, N_chunks, N_tiles_per_chunk>(
                    outputs_tuple, out0_shape, dfb_out, out_tile_size, m_tile, m_tile_end, n_tile, n_tile_end);
            }
#endif
#ifdef ARCH_BLACKHOLE
            in1_mcast_in_flight = false;  // write_block_sync_granular already called async_writes_flushed()
#endif
        }
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
    return;
#endif  // DIRECT_DST_DB_IN1 && IS_OUTPUT_WRITER

    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
#ifdef MM_WINDOW_BLOCKS
        // Fold this block's rows into window slot m_block_iter % MM_WINDOW_BLOCKS. Done here, at the
        // single place m_tile is derived, so every downstream use (including the deferred write,
        // which captures m_tile a block later) is already windowed.
        if constexpr (is_output_writer) {
            // Recycling this slot overwrites the block MM_WINDOW_BLOCKS earlier, so first wait until
            // EVERY RS reader has finished reading it. The minimum is what matters, not a total: the
            // readers stripe disjoint tiles and drift apart, so a fast one must not speak for a slow
            // one.
            if (m_block_iter >= MM_WINDOW_BLOCKS) {
                const uint32_t blocks_released_needed = m_block_iter - MM_WINDOW_BLOCKS + 1;
                volatile tt_l1_ptr uint32_t* credits =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rs_credit_counters_base);
                for (uint32_t r = 0; r < num_rs_readers; r++) {
                    if (credits[r] < blocks_released_needed) {
                        noc_semaphore_wait_min(&credits[r], blocks_released_needed);
                    }
                }
            }
            const uint32_t rows_in_block = m_tile_end - m_tile;
            m_tile = M_window_start_tile + (m_block_iter % MM_WINDOW_BLOCKS) * M_block_tiles;
            m_tile_end = m_tile + rows_in_block;
        }
#endif
#ifdef FUSE_AG
        if constexpr (is_injector_core) {
            fused_op_receiver.reset();
        }
#endif

        k_forward = true;

        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
            uint32_t current_N_block_tiles = n_tile_end - n_tile;
            uint32_t current_N_tiles_bytes = current_N_block_tiles * in1_tile_size;
            bool is_last_block = (m_block_iter == M_blocks_per_core - 1) && (n_block_iter == (N_blocks_per_core - 1));
            bool not_first_block = (n_block_iter > 0 || m_block_iter > 0);
            for (uint32_t k_block_iter = 0; k_block_iter < K_num_blocks; k_block_iter++) {
                if (defer_write && k_block_iter == defer_write_k_block) {
#ifdef IS_OUTPUT_WRITER
#ifdef FUSE_SWIGLU
                    dfb_out.wait_front(out_block_num_tiles_swiglu);
                    uint32_t out_read_ptr = dfb_out.get_read_ptr();
                    if constexpr (N_chunks == 1) {
                        write_block_sync<M_block_tiles, out_N_block_tiles>(
                            std::get<0>(outputs_tuple),
                            out_shape_swiglu,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile / 2,
                            defer_write_n_tile_end / 2);
                    } else {
                        write_block_sync_split<M_block_tiles, out_N_block_tiles, N_chunks, out_N_tiles_per_chunk>(
                            outputs_tuple,
                            out0_shape_swiglu,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile / 2,
                            defer_write_n_tile_end / 2);
                    }
                    dfb_out.pop_front(out_block_num_tiles_swiglu);
#else
                    dfb_out.wait_front(out_block_num_tiles);
                    uint32_t out_read_ptr = dfb_out.get_read_ptr();

                    // write_block_sync_split is more generic (support multiple output tensors)
                    // But for N_chunks == 1 (non-split minimal_matmul), write_block_sync should be faster
                    if constexpr (N_chunks == 1) {
                        write_block_sync<M_block_tiles, N_block_tiles>(
                            std::get<0>(outputs_tuple),
                            out_shape,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                    } else {
                        write_block_sync_split<M_block_tiles, N_block_tiles, N_chunks, N_tiles_per_chunk>(
                            outputs_tuple,
                            out0_shape,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                    }
                    dfb_out.pop_front(out_block_num_tiles);
#endif  // FUSE_SWIGLU
#endif  // IS_OUTPUT_WRITER
                }
#ifdef FUSE_RMSNORM
                {
                    const uint32_t defer_h_k_block =
                        (defer_write_k_block + 1u < K_num_blocks) ? (defer_write_k_block + 1u) : defer_write_k_block;
                    if (defer_write && k_block_iter == defer_h_k_block) {
                        dfb_h_out.wait_front(out_block_num_tiles);
                        uint32_t h_out_read_ptr = dfb_h_out.get_read_ptr();
                        write_block_sync<M_block_tiles, N_block_tiles>(
                            std::get<1>(outputs_tuple),
                            out_shape,
                            h_out_read_ptr,
                            h_out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                        dfb_h_out.pop_front(out_block_num_tiles);
                    }
                }
#endif

#ifdef REUSE_IN1_ACROSS_M
                if (m_block_iter == 0) {
#endif
                uint32_t k_block = k_forward ? k_block_iter : (K_num_blocks - 1) - k_block_iter;
                dfb_in1.reserve_back(in1_block_num_tiles);

                uint32_t in1_start_address = dfb_in1.get_write_ptr();
                if constexpr (is_injector_core) {
#ifdef FUSE_AG
                    if (is_injector_core) {
                        k_block =
                            fused_op_receiver.compute_actual_k_block_iter(n_block_iter == 0, k_block_iter, k_forward);
                    }
#endif
                    read_in1_block_sync<K_block_tiles, N_block_tiles>(
                        in1_reader,
                        in1_shape,
                        dfb_in1,
                        in1_tile_size,
                        k_block * K_block_tiles,
                        (k_block + 1) * K_block_tiles,
                        n_tile,
                        n_tile_end);
                } else {
                    in1_receiver_semaphore.set(INVALID);
                    in1_sender_semaphore.up(noc, in1_sender_noc_x, in1_sender_noc_y, 1);
                    in1_receiver_semaphore.wait(VALID);
                }

                // Critical to performance for sender to push data to compute before mcasting
                // This frees sender to start next read earlier
                dfb_in1.push_back(in1_block_num_tiles);

#ifdef USE_HW_MCAST
                if constexpr (is_injector_core) {
                    in1_sender_semaphore.wait(in1_mcast_num_dests);
                    in1_sender_semaphore.set(0);
#if defined(ARCH_BLACKHOLE) && (!defined(DIRECT_DST) || defined(DIRECT_DST_DB_IN1))
                    if (in1_mcast_in_flight) {
                        noc.async_writes_flushed();
                        in1_mcast_in_flight = false;
                    }
#endif
                    const MulticastEndpoint mcast_dst;
                    if (current_N_tiles_bytes == full_N_tiles_bytes) {
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(in1_start_address),
                            mcast_dst,
                            K_block_tiles * full_N_tiles_bytes,
                            in1_mcast_num_dests,
                            {},
                            {.noc_x_start = in1_mcast_x0,
                             .noc_y_start = in1_mcast_y0,
                             .noc_x_end = in1_mcast_x1,
                             .noc_y_end = in1_mcast_y1,
                             .addr = in1_start_address},
                            true);
                    } else {
                        for (uint32_t i = 0; i < K_block_tiles; i++) {
                            noc.async_write_multicast(
                                CoreLocalMem<uint32_t>(in1_start_address),
                                mcast_dst,
                                current_N_tiles_bytes,
                                in1_mcast_num_dests,
                                {},
                                {.noc_x_start = in1_mcast_x0,
                                 .noc_y_start = in1_mcast_y0,
                                 .noc_x_end = in1_mcast_x1,
                                 .noc_y_end = in1_mcast_y1,
                                 .addr = in1_start_address},
                                true);
                            in1_start_address += full_N_tiles_bytes;
                        }
                    }
                    in1_valid_semaphore.relay_multicast(
                        noc,
                        in1_receiver_semaphore,
                        in1_mcast_x0,
                        in1_mcast_y0,
                        in1_mcast_x1,
                        in1_mcast_y1,
                        in1_mcast_num_dests,
                        false);
#ifdef ARCH_BLACKHOLE
#if defined(DIRECT_DST) && !defined(DIRECT_DST_DB_IN1)
                    noc.async_writes_flushed();
#else
                    in1_mcast_in_flight = true;
#endif
#endif
                }
#else
                if (!is_sink_core) {
                    in1_sender_semaphore.wait(1);
                    in1_sender_semaphore.set(0);

                    /**
                     * in1 is K_block_tiles x N_block_tiles. When N block is partial, we don't need to write the
                     * padded tiles. For each tile in the K block, write only the non-padded N tiles. Use
                     * `current_N_tiles_bytes`.
                     */
                    for (uint32_t i = 0; i < K_block_tiles; i++) {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(in1_start_address),
                            UnicastEndpoint{},
                            current_N_tiles_bytes,
                            {},
                            {.noc_x = in1_dest_noc_x, .noc_y = in1_dest_noc_y, .addr = in1_start_address});
                        in1_start_address += full_N_tiles_bytes;
                    }

#ifdef ARCH_BLACKHOLE
                    noc.async_writes_flushed();
#endif

                    in1_valid_semaphore.relay_unicast(noc, in1_receiver_semaphore, in1_dest_noc_x, in1_dest_noc_y);
                }
#endif
#ifdef REUSE_IN1_ACROSS_M
                }
#endif
#ifdef SRS_FUSE_OP_SIGNALER
                if constexpr (is_output_writer) {
                    // Synchronize and signal strided reduce scatter readers after
                    // previous block has been produced and any data from this core has been written to NOC afterwards,
                    // at the moment all cores are expected to be done writing their corresponding blocks.
                    if (not_first_block && k_block_iter == max_defer_write_k_block) {
                        noc.async_write_barrier();
                        srs_fuse_signaler.signal_op_per_core(mm_progress_counters_base);
                    }
                }
#endif
            }
#ifdef FUSE_BIAS
#ifndef IS_OUTPUT_WRITER
            dfb_in2.reserve_back(N_block_tiles);

            uint32_t l1_write_addr_in2 = dfb_in2.get_write_ptr();
            for (uint32_t n_tile_id = n_tile; n_tile_id < n_tile_end; n_tile_id++) {
                noc.async_read(
                    in2_reader, CoreLocalMem<uint32_t>(l1_write_addr_in2), in2_tile_size, {.page_id = n_tile_id}, {});
                l1_write_addr_in2 += in2_tile_size;
            }
            noc.async_read_barrier();

            dfb_in2.push_back(N_block_tiles);
#endif  // !IS_OUTPUT_WRITER
#endif

#ifdef FUSE_TERNARY
#ifndef IS_OUTPUT_WRITER
            read_ternary_blocks_sync<M_block_tiles, N_block_tiles>(
                ternary_a_reader,
                ternary_b_reader,
                out_shape,
                dfb_ternary_a,
                dfb_ternary_b,
                ternary_a_tile_size,
                ternary_b_tile_size,
                broadcast_ternary_b,
                m_tile,
                m_tile_end,
                n_tile,
                n_tile_end);
#endif  // !IS_OUTPUT_WRITER
#elif defined(FUSE_RESIDUAL)
#ifndef IS_OUTPUT_WRITER
            read_residual_block_sync<M_block_tiles, N_block_tiles>(
                ternary_a_reader,
                out_shape,
                dfb_ternary_a,
                ternary_a_tile_size,
                m_tile,
                m_tile_end,
                n_tile,
                n_tile_end);
#endif  // !IS_OUTPUT_WRITER
#endif  // FUSE_TERNARY

            k_forward = !k_forward;
            // We have an output block to write out

            defer_write_m_tile = m_tile;
            defer_write_m_tile_end = m_tile_end;
            defer_write_n_tile = n_tile;
            defer_write_n_tile_end = n_tile_end;
            /**
             * If this isn't the last output block, defer writing until the defer_k_write_block iteration
             * of the next output block.
             */
#ifdef FUSE_RMSNORM
            // Column reduction of partial_sq -> inv_rms happens BEFORE defer_write decision,
            // so DRAM writes of BOTH x_new (outputs[0]) and h_norm (outputs[1]) can be deferred
            // into the next M_block's K-loop (or overlapped with Phase 4 on !defer_write cores)!
            {
                constexpr uint32_t psq_bytes = M_block_tiles * 2048u;
                dfb_psq.wait_front(M_block_tiles);
                const uint32_t psq_l1 = dfb_psq.get_read_ptr();
                const uint32_t psq_gather_base = dfb_psq_gather.get_write_ptr();
                if (rms_col_idx == 0u) {
                    dfb_psq_gather.reserve_back(rms_col_cores * M_block_tiles);
                    noc_async_write(psq_l1, get_noc_addr(rms_root_x, rms_root_y, psq_gather_base), psq_bytes);
                    rms_arrive_sem.wait(rms_col_cores - 1u);
                    rms_arrive_sem.set(0u);
                    noc_async_write_barrier();
                    dfb_psq.pop_front(M_block_tiles);
                    dfb_psq_gather.push_back(rms_col_cores * M_block_tiles);

                    dfb_inv_tx.wait_front(M_block_tiles);
                    dfb_inv.reserve_back(M_block_tiles);
                    const uint32_t inv_tx_l1 = dfb_inv_tx.get_read_ptr();
                    const uint32_t inv_l1 = dfb_inv.get_write_ptr();
                    rms_inv_ready_sem.wait(rms_col_cores - 1u);
                    rms_inv_ready_sem.set(0u);

                    noc_async_write(inv_tx_l1, get_noc_addr(rms_root_x, rms_root_y, inv_l1), psq_bytes);
                    uint64_t mcast_inv_addr =
                        get_noc_multicast_addr(rms_mcast_x0, rms_mcast_y0, rms_mcast_x1, rms_mcast_y1, inv_l1);
                    noc_async_write_multicast(inv_tx_l1, mcast_inv_addr, psq_bytes, rms_col_cores - 1u);
                    noc_async_write_barrier();

                    rms_inv_valid_sem.inc_multicast(
                        noc, rms_mcast_x0, rms_mcast_y0, rms_mcast_x1, rms_mcast_y1, 1u, rms_col_cores - 1u);
                    noc_async_atomic_barrier();

                    dfb_inv_tx.pop_front(M_block_tiles);
                    dfb_inv.push_back(M_block_tiles);
                } else {
                    noc_async_write(
                        psq_l1,
                        get_noc_addr(rms_root_x, rms_root_y, psq_gather_base + rms_col_idx * psq_bytes),
                        psq_bytes);
                    noc_async_write_barrier();
                    dfb_psq.pop_front(M_block_tiles);
                    rms_arrive_sem.up(noc, rms_root_x, rms_root_y, 1u);

                    dfb_inv.reserve_back(M_block_tiles);
                    rms_inv_ready_sem.up(noc, rms_root_x, rms_root_y, 1u);
                    rms_inv_valid_sem.wait(1u);
                    rms_inv_valid_sem.set(0u);
                    dfb_inv.push_back(M_block_tiles);
                }
            }
#endif
#ifdef DIRECT_DST
            defer_write = false;
#elif defined(USE_HW_MCAST)
            defer_write = !is_last_block;
#else
            defer_write = !is_last_block;
            defer_write = defer_write && !is_injector_core;
#endif

            if (!defer_write) {
#ifdef IS_OUTPUT_WRITER
#ifdef FUSE_RMSNORM
                // Overlaps x_new DRAM write with TRISC Phase 4 (h_norm)!
                dfb_out.wait_front(out_block_num_tiles);
                write_block_sync<M_block_tiles, N_block_tiles>(
                    std::get<0>(outputs_tuple),
                    out_shape,
                    dfb_out.get_read_ptr(),
                    out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile,
                    n_tile_end);
                dfb_out.pop_front(out_block_num_tiles);

                dfb_h_out.wait_front(out_block_num_tiles);
                write_block_sync<M_block_tiles, N_block_tiles>(
                    std::get<1>(outputs_tuple),
                    out_shape,
                    dfb_h_out.get_read_ptr(),
                    h_out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile,
                    n_tile_end);
                dfb_h_out.pop_front(out_block_num_tiles);
#elif defined(FUSE_SWIGLU)
                if constexpr (N_chunks == 1) {
                    write_block_sync_granular<M_block_tiles, out_N_block_tiles>(
                        std::get<0>(outputs_tuple),
                        out_shape_swiglu,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile / 2,
                        n_tile_end / 2);
                } else {
                    write_block_sync_granular_split<M_block_tiles, out_N_block_tiles, N_chunks, out_N_tiles_per_chunk>(
                        outputs_tuple,
                        out0_shape_swiglu,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile / 2,
                        n_tile_end / 2);
                }
#else
                // write_block_sync_granular_split is more generic (support multiple output tensors)
                // But for N_chunks == 1 (non-split minimal_matmul), write_block_sync_granular should be faster
                if constexpr (N_chunks == 1) {
                    write_block_sync_granular<M_block_tiles, N_block_tiles>(
                        std::get<0>(outputs_tuple),
                        out_shape,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile,
                        n_tile_end);
                } else {
                    write_block_sync_granular_split<M_block_tiles, N_block_tiles, N_chunks, N_tiles_per_chunk>(
                        outputs_tuple, out0_shape, dfb_out, out_tile_size, m_tile, m_tile_end, n_tile, n_tile_end);
                }
#endif  // FUSE_RMSNORM / FUSE_SWIGLU
#ifdef SRS_FUSE_OP_SIGNALER
                if (is_last_block) {
                    noc.async_write_barrier();
                    srs_fuse_signaler.signal_op_per_core(mm_progress_counters_base);
                }
#endif
#endif  // IS_OUTPUT_WRITER
            }
        }
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
