// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "matmul_dataflow_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#ifdef USE_MCAST
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args_metal2.hpp"
#endif
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"

using ttnn::ccl::Topology;

#if defined(GROUPED_N) && defined(IS_OUTPUT_WRITER)
#error "Grouped N runs on the transposed grid, where in0 writes the output; this kernel's writes are not grouped"
#endif

void kernel_main() {
    constexpr uint32_t K_tiles = get_arg(args::K_tiles);
    constexpr uint32_t padded_K_tiles = get_arg(args::padded_K_tiles);
    constexpr uint32_t N_tiles = get_arg(args::N_tiles);
    constexpr uint32_t padded_N_tiles = get_arg(args::padded_N_tiles);
    constexpr uint32_t M_block_tiles = get_arg(args::M_block_tiles);
    constexpr uint32_t K_block_tiles = get_arg(args::K_block_tiles);
    constexpr uint32_t N_block_tiles = get_arg(args::N_block_tiles);
    constexpr uint32_t out_piece_tiles = get_arg(args::out_piece_w);  // the compute's output pieces
    constexpr uint32_t in1_chunk_w = get_arg(args::in1_chunk_w);      // 0: whole in1 blocks
    // The core grid and the in1 chain through it, from which each core computes its own position (AgmmCore).
    constexpr bool transpose_grid = get_arg(args::transpose_grid);
    constexpr uint32_t grid_x = get_arg(args::grid_x);
    constexpr uint32_t N_tiles_per_core = get_arg(args::N_tiles_per_core);
    constexpr uint32_t k_blocks_per_core = get_arg(args::k_blocks_per_core);
    constexpr uint32_t K_blocks = get_arg(args::K_blocks);
    constexpr uint32_t in1_chain_len = get_arg(args::in1_chain_len);
    constexpr bool in1_chain_increasing = get_arg(args::in1_chain_increasing);
    constexpr uint32_t in1_chunks = N_block_tiles / (in1_chunk_w > 0 ? in1_chunk_w : N_block_tiles);  // 1: whole
    constexpr uint32_t N_blocks_per_core = get_arg(args::N_blocks_per_core);
    constexpr uint32_t in1_tile_size = get_arg(args::in1_tile_size);
    constexpr uint32_t out_tile_size = get_arg(args::out_tile_size);
    constexpr uint32_t in2_tile_size = get_arg(args::in2_tile_size);
    constexpr uint32_t is_injector_core = get_arg(args::is_injector_core);
    constexpr uint32_t num_devices = get_arg(args::num_devices);
    constexpr uint32_t N_chunks = get_arg(args::N_chunks);
    constexpr uint32_t N_tiles_per_chunk = get_arg(args::N_tiles_per_chunk);
    // Per-chunk tile widths + prefix-sum offsets (from CHUNK_TILE_WIDTHS/CHUNK_TILE_OFFSETS defines).
    constexpr uint32_t chunk_tile_widths[N_chunks] = {CHUNK_TILE_WIDTHS};
    constexpr uint32_t chunk_tile_offsets[N_chunks + 1] = {CHUNK_TILE_OFFSETS};
    constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
    constexpr bool is_linear = (topology == Topology::Linear);
    constexpr uint32_t K_tiles_per_device = get_arg(args::K_tiles_per_device);
    constexpr uint32_t K_block_tail_tiles = get_arg(args::K_block_tail_tiles);
    constexpr uint32_t in0_parallel_axis_cores = get_arg(args::in0_parallel_axis_cores);

    const uint32_t M_tiles = get_arg(args::M_tiles);
#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
    const uint32_t broadcast_ternary_b = get_arg(args::broadcast_ternary_b);
#endif
    const uint32_t my_rank = get_arg(args::my_rank);

    // This core's position, in1 chain neighbours and N range.
    const AgmmCore core = agmm_core<transpose_grid>();
#ifndef USE_MCAST
    const auto noc_coords = get_arg(args::noc_coords);
    const RelayChain in1_chain =
        relay_chain<grid_x>(core, transpose_grid, in1_chain_len, in1_chain_increasing, noc_coords);
    const uint32_t is_sink_core = in1_chain.is_sink;
    const uint32_t in1_dest_noc_x = in1_chain.next_noc_x;
    const uint32_t in1_dest_noc_y = in1_chain.next_noc_y;
    const uint32_t in1_sender_noc_x = in1_chain.prev_noc_x;
    const uint32_t in1_sender_noc_y = in1_chain.prev_noc_y;
    Semaphore in1_sender_sem(sem::in1_sender);
    Semaphore in1_receiver_sem(sem::in1_receiver);
    Semaphore in1_valid_sem(sem::in1_valid);
#endif
    const uint32_t in0_idx = core.in0_idx;
    const uint32_t N_start_tile = N_tiles_per_core * core.in1_idx;
    const uint32_t N_end_tile = N_start_tile + N_tiles_per_core;
    // Defer the write to the K block with the same coordinate as the core
    const uint32_t defer_write_k_block = std::min(core.y * k_blocks_per_core, K_blocks - 1);

    // The PWB when FSDP_FUSED, else the weight.
    const auto in1_reader = TensorAccessor(tensor::in1);
#ifdef IS_OUTPUT_WRITER
    // One output accessor per chunk
    auto outputs_tuple = make_tensor_accessors(tensor::outputs);
#endif
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
    const auto in2_reader = TensorAccessor(tensor::in2);
#endif
#ifdef FSDP_FUSED
    // This device's K slice of the weight
    const auto local_weight_reader = TensorAccessor(tensor::local_weight);
#endif
#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_ternary_a(dfb::ternary_a);
    DataflowBuffer dfb_ternary_b(dfb::ternary_b);
    constexpr uint32_t ternary_a_tile_size = get_tile_size(dfb::ternary_a);
    constexpr uint32_t ternary_b_tile_size = get_tile_size(dfb::ternary_b);
    const auto ternary_a_reader = TensorAccessor(tensor::ternary_a);
    const auto ternary_b_reader = TensorAccessor(tensor::ternary_b);
#endif

    const auto [M_tiles_per_core, M_blocks_per_core, padded_M_tiles, M_start_tile, M_end_tile] =
        ttnn::runtime_length::uniform_split(M_tiles, in0_parallel_axis_cores, in0_idx, M_block_tiles);

    const TensorShape2D in1_shape(K_tiles, N_tiles, padded_K_tiles, padded_N_tiles);
    const TensorShape2D out_shape(M_tiles, N_tiles, padded_M_tiles, padded_N_tiles);
    const TensorShape2D out0_shape(M_tiles, N_tiles_per_chunk, padded_M_tiles, N_tiles_per_chunk);

    // K_blocks_per_device uses div_up semantics: when K_block_tiles does not evenly divide
    // K_tiles_per_device, the last block per device is a "tail" block of K_block_tail_tiles
    // (< K_block_tiles). When it divides cleanly, K_block_tail_tiles == K_block_tiles.
    constexpr uint32_t K_blocks_per_device = (K_tiles_per_device + K_block_tiles - 1) / K_block_tiles;
    constexpr uint32_t K_num_blocks = K_blocks_per_device * num_devices;
    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    constexpr uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

#ifdef FUSE_SWIGLU
    // SwiGLU emits one output tile per interleaved gate/up pair -> output N is half the
    // matmul (weight) N. Weight-space n ranges are halved at each write call site.
    constexpr uint32_t out_N_block_tiles = N_block_tiles / 2;
    constexpr uint32_t out_block_num_tiles_swiglu = M_block_tiles * out_N_block_tiles;
    const TensorShape2D out_shape_swiglu(M_tiles, N_tiles / 2, padded_M_tiles, padded_N_tiles / 2);
#endif

    Noc noc_obj;
    DataflowBuffer dfb_in1(dfb::in1);
#ifdef IS_OUTPUT_WRITER
    DataflowBuffer dfb_out(dfb::out);
#endif
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_in2(dfb::in2);
#endif

#ifdef USE_MCAST
    // Each in1 block goes down the column from its row-0 injector in one multicast write (DFB addresses advance in
    // lockstep on every core).
    constexpr auto in1_mcast_args = MCAST_ARGS(in1);
    [[maybe_unused]] auto in1_tx = in1_mcast_args.optional_sender(noc_obj);
    [[maybe_unused]] auto in1_rx = in1_mcast_args.optional_receiver(noc_obj);
    // Chunked in1: the first chunk goes in the in1 round (its handshake covers the block); later chunks use their
    // own handshake-less pipes, once per block.
    constexpr auto in1_chunk1_mcast_args = MCAST_ARGS(in1_chunk1);
    [[maybe_unused]] auto in1_chunk1_tx = in1_chunk1_mcast_args.optional_sender(noc_obj);
    [[maybe_unused]] auto in1_chunk1_rx = in1_chunk1_mcast_args.optional_receiver(noc_obj);
    constexpr auto in1_chunk2_mcast_args = MCAST_ARGS(in1_chunk2);
    [[maybe_unused]] auto in1_chunk2_tx = in1_chunk2_mcast_args.optional_sender(noc_obj);
    [[maybe_unused]] auto in1_chunk2_rx = in1_chunk2_mcast_args.optional_receiver(noc_obj);
    static_assert(in1_chunks <= 3, "at most three in1 chunks per block");
#else
    static_assert(in1_chunk_w == 0, "in1 goes in chunks only by multicast");
    in1_valid_sem.set(VALID);
#endif

    constexpr uint32_t full_N_tiles_bytes = N_block_tiles * in1_tile_size;

#ifdef FSDP_FUSED
    // PWB N width in tiles — per-device N. PWB shape is [K_full, N_local] with N_local = N_tiles.
    constexpr uint32_t pwb_N_Wt = N_tiles;

    // Counters the previous-rank and next-rank devices' fabric sends increment on this injector core.
    GlobalSemaphore fsdp_sem_backward(global_sem::fsdp_backward);
    GlobalSemaphore fsdp_sem_forward(global_sem::fsdp_forward);
    uint32_t fsdp_sem_target_forward = 0;
    uint32_t fsdp_sem_target_backward = 0;
#endif

#ifdef USE_MUX
    // The peer's injector sits at this device's injector's coordinates.
    const uint64_t target_injector_sem_noc_addr =
        safe_get_noc_addr(in1_chain.injector_noc_x, in1_chain.injector_noc_y, fsdp_sem_forward.address(), 0);
    // Uni-ring, as in0: one hop to the previous FSDP rank, or rank 0's long send to the last one.
    ccl_routing_utils::line_unicast_route_info_t unicast_route_info;
    unicast_route_info.dst_mesh_id = get_arg(args::route_mesh_id);
    unicast_route_info.dst_chip_id = get_arg(args::route_chip_id);  // the hop count on a 1D fabric
    const PacketHeaders pkt_hdrs = allocate_and_init_packet_headers(unicast_route_info, in1_reader, 1, in1_tile_size);

    constexpr auto mux_token = fabric_mux::v1::mux;
    auto mux =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
    tt::tt_fabric::fabric_client_connect(mux);
#endif

    bool k_forward = true;

#ifdef IS_OUTPUT_WRITER
    uint32_t defer_write_m_tile = 0;
    uint32_t defer_write_m_tile_end = 0;
    uint32_t defer_write_n_tile = 0;
    uint32_t defer_write_n_tile_end = 0;
    bool defer_write = false;
#endif

    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);

        k_forward = true;

        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
#ifdef GROUPED_N
            n_tile_end = grp_phys_n(n_tile) + (n_tile_end - n_tile);
            n_tile = grp_phys_n(n_tile);
#endif
            uint32_t current_N_block_tiles = n_tile_end - n_tile;
            uint32_t current_N_tiles_bytes = current_N_block_tiles * in1_tile_size;
            // Relay must NOT forward padding N-tiles (n >= N_tiles): the relay dst_tile is
            // k * pwb_N_Wt + n, so a padding column (n >= pwb_N_Wt == N_tiles) wraps into the
            // NEXT K-row's low N-tiles and corrupts them with stale CB data. Padding is always
            // the trailing tiles of the last row's N-stripe, so clamp the relayed count to real N.
            uint32_t relay_N_block_tiles = (n_tile < N_tiles) ? std::min(current_N_block_tiles, N_tiles - n_tile) : 0;

            for (uint32_t k_block_iter = 0; k_block_iter < K_num_blocks; k_block_iter++) {
#ifdef IS_OUTPUT_WRITER
                if (defer_write && k_block_iter == defer_write_k_block) {
#ifdef FUSE_SWIGLU
                    dfb_out.wait_front(out_block_num_tiles_swiglu);
                    uint32_t out_read_ptr = dfb_out.get_read_ptr();
                    write_block_sync<M_block_tiles, out_N_block_tiles>(
                        noc_obj,
                        std::get<0>(outputs_tuple),
                        out_shape_swiglu,
                        out_read_ptr,
                        out_tile_size,
                        defer_write_m_tile,
                        defer_write_m_tile_end,
                        defer_write_n_tile / 2,
                        defer_write_n_tile_end / 2);
                    dfb_out.pop_front(out_block_num_tiles_swiglu);
#else
                    dfb_out.wait_front(out_block_num_tiles);
                    uint32_t out_read_ptr = dfb_out.get_read_ptr();
                    // write_block_sync_split is more generic (support multiple output tensors)
                    // But for N_chunks == 1 (non-split minimal_matmul), write_block_sync should be faster
                    if constexpr (N_chunks == 1) {
                        write_block_sync<M_block_tiles, N_block_tiles>(
                            noc_obj,
                            std::get<0>(outputs_tuple),
                            out_shape,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                    } else {
                        write_block_sync_split<M_block_tiles, N_block_tiles, N_chunks>(
                            noc_obj,
                            outputs_tuple,
                            out0_shape,
                            chunk_tile_widths,
                            chunk_tile_offsets,
                            out_read_ptr,
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                    }
                    dfb_out.pop_front(out_block_num_tiles);
#endif  // FUSE_SWIGLU
                }
#endif  // IS_OUTPUT_WRITER

                dfb_in1.reserve_back(in1_block_num_tiles);

                uint32_t in1_start_address = dfb_in1.get_write_ptr();
#ifdef USE_MUX
                // Remembered for fabric send (the NOC-chain block below increments in1_start_address).
                uint32_t in1_send_l1_addr = in1_start_address;
#endif
                // Computed for ALL cores: injector uses for reads, last-two cores use for fabric send.
                uint32_t k_block_left_tile = 0;
                uint32_t k_block_right_tile = 0;
                uint32_t actual_k_block = k_forward ? k_block_iter : (K_num_blocks - 1 - k_block_iter);
                uint32_t device_k_block_iter = actual_k_block % K_blocks_per_device;
                bool is_tail_k_block = (device_k_block_iter == K_blocks_per_device - 1);
                uint32_t current_K_block_tiles = is_tail_k_block ? K_block_tail_tiles : K_block_tiles;
                bool k_block_odd = (actual_k_block % K_blocks_per_device) & 1;
                uint32_t k_left_tiles, k_right_tiles;
                if constexpr (is_linear) {
                    // Linear: full block from one direction. Tail block has current_K_block_tiles
                    // valid tiles + (K_block_tiles - current_K_block_tiles) zero-fill tiles to
                    // preserve the K_block_tiles L1 row stride in the CB layout.
                    k_left_tiles = current_K_block_tiles;
                    k_right_tiles = K_block_tiles - current_K_block_tiles;
                } else {
                    // Ring: bidirectional half-block. Requires K_block_tiles | K_tiles_per_device.
                    k_left_tiles = k_block_odd ? (K_block_tiles - (K_block_tiles / 2)) : (K_block_tiles / 2);
                    k_right_tiles = k_block_odd ? (K_block_tiles / 2) : (K_block_tiles - k_left_tiles);
                }
                {
                    compute_actual_k_block<is_linear>(
                        k_block_iter,
                        K_num_blocks,
                        my_rank,
                        K_blocks_per_device,
                        K_block_tiles,
                        K_tiles_per_device,
                        num_devices,
                        k_forward,
#if defined(IS_IN0) || defined(IS_IN1)
                        // in1 reuses each weight stripe across M, so the gather wait fires on the
                        // first m-pass (in0's mirror uses n==0). The skewed sharding makes the
                        // consume order == the uni-ring receive order, so the standard wait gates
                        // correctly with no offset.
                        /*wait_for_forwarded_data=*/(m_block_iter == 0),
                        fsdp_sem_forward,
                        fsdp_sem_backward,
                        fsdp_sem_target_forward,
                        fsdp_sem_target_backward,
                        is_injector_core,
                        /*core_order_size=*/1,
#endif
                        k_left_tiles,
                        k_block_left_tile,
                        k_block_right_tile);
                    if constexpr (is_linear) {
                        // For Linear tail, the right half is pure zero-fill padding. Point past the
                        // logical K end so read_in1_block_sync's `i < logical_d0` check triggers
                        // fill_zeros_async for every right-half tile (in1's K dim is d0).
                        if (is_tail_k_block) {
                            k_block_right_tile = K_tiles;
                        }
                    }
                }
                if constexpr (is_injector_core) {
#ifdef FSDP_FUSED
                    // Skewed-shard mirror of in0: the K-block's stripe == my_rank is this device's
                    // local weight slice (device_iter 0) — read from local weight DRAM; any other
                    // stripe is a gathered remote stripe in PWB. The per-stripe arrival wait already
                    // happened inside compute_actual_k_block (Linear wait_for_forwarded_data), so the
                    // PWB data is guaranteed present here. Linear right-half is zero-fill padding
                    // (k_block_right_tile == K_tiles), filled with zeros.
                    const uint32_t local_k_start = my_rank * K_tiles_per_device;
                    const uint32_t local_k_end = local_k_start + K_tiles_per_device;
                    {
                        uint32_t write_ptr = in1_start_address;
                        // Left half (real data: local weight DRAM if this is our stripe, else PWB).
                        for (uint32_t k = 0; k < k_left_tiles; k++) {
                            uint32_t global_k_tile = k_block_left_tile + k;
                            bool local = (global_k_tile >= local_k_start) && (global_k_tile < local_k_end);
                            for (uint32_t n = n_tile; n < n_tile_end; n++) {
                                if (n >= N_tiles) {
                                    write_ptr += in1_tile_size;
                                    continue;
                                }
                                if (local) {
                                    noc_obj.async_read(
                                        local_weight_reader,
                                        CoreLocalMem<uint8_t>(write_ptr),
                                        in1_tile_size,
                                        {.page_id = (global_k_tile - local_k_start) * N_tiles + n},
                                        {});
                                } else {
                                    noc_obj.async_read(
                                        in1_reader,
                                        CoreLocalMem<uint8_t>(write_ptr),
                                        in1_tile_size,
                                        {.page_id = global_k_tile * pwb_N_Wt + n},
                                        {});
                                }
                                write_ptr += in1_tile_size;
                            }
                            write_ptr += (N_block_tiles - (n_tile_end - n_tile)) * in1_tile_size;
                        }
                        // Right half (Linear: zero-fill; Ring: real backward data).
                        for (uint32_t k = 0; k < k_right_tiles; k++) {
                            uint32_t global_k_tile = k_block_right_tile + k;
                            bool local = (global_k_tile >= local_k_start) && (global_k_tile < local_k_end);
                            for (uint32_t n = n_tile; n < n_tile_end; n++) {
                                if (n >= N_tiles) {
                                    write_ptr += in1_tile_size;
                                    continue;
                                }
                                if (global_k_tile >= K_tiles) {
                                    fill_zeros_async(noc_obj, dfb_in1, in1_tile_size, write_ptr - in1_start_address);
                                } else if (local) {
                                    noc_obj.async_read(
                                        local_weight_reader,
                                        CoreLocalMem<uint8_t>(write_ptr),
                                        in1_tile_size,
                                        {.page_id = (global_k_tile - local_k_start) * N_tiles + n},
                                        {});
                                } else {
                                    noc_obj.async_read(
                                        in1_reader,
                                        CoreLocalMem<uint8_t>(write_ptr),
                                        in1_tile_size,
                                        {.page_id = global_k_tile * pwb_N_Wt + n},
                                        {});
                                }
                                write_ptr += in1_tile_size;
                            }
                            write_ptr += (N_block_tiles - (n_tile_end - n_tile)) * in1_tile_size;
                        }
                        noc_obj.async_read_barrier();
                    }
#else
#ifdef USE_MCAST
                    if constexpr (in1_chunk_w > 0) {
                        // The K block in chunk-major column chunks, one multicast each; chunk c + 1 is read while chunk
                        // c goes out.
                        constexpr uint32_t n_chunks = in1_chunks;
                        constexpr uint32_t chunk_w = N_block_tiles / n_chunks;
                        constexpr uint32_t chunk_tiles = chunk_w * K_block_tiles;
                        static_assert(N_block_tiles % chunk_w == 0, "a chunk is a whole number of columns");
                        const uint32_t chunk_bytes = chunk_tiles * in1_tile_size;
                        const uint32_t block_l1 = in1_start_address;
                        // The factory picks chunks only with K_block_tiles | K per device: no K row is past the
                        // tensor, so there is nothing to zero-fill. Columns past it are skipped (their slots kept).
                        ASSERT(k_block_left_tile + k_left_tiles <= in1_shape.logical_d0);
                        ASSERT(k_block_right_tile + k_right_tiles <= in1_shape.logical_d0);
                        auto read_rows = [&](uint32_t dst, uint32_t k_start, uint32_t k_end, uint32_t n0) {
                            const uint32_t n_end = std::min(n0 + chunk_w, in1_shape.logical_d1);
                            for (uint32_t k = k_start; k < k_end; k++, dst += chunk_w * in1_tile_size) {
                                for (uint32_t n = n0; n < n_end; n++) {
                                    noc_obj.async_read(
                                        in1_reader,
                                        CoreLocalMem<uint8_t>(dst + (n - n0) * in1_tile_size),
                                        in1_tile_size,
                                        {.page_id = k * in1_shape.logical_d1 + n},
                                        {});
                                }
                            }
                            return dst;
                        };
                        auto read_chunk = [&](uint32_t c) __attribute__((always_inline)) {
                            noc_async_read_set_trid(1 + (c & 1), noc_obj.get_noc_id());
                            const uint32_t n0 = n_tile + c * chunk_w;
                            const uint32_t left_end = read_rows(
                                block_l1 + c * chunk_bytes, k_block_left_tile, k_block_left_tile + k_left_tiles, n0);
                            read_rows(left_end, k_block_right_tile, k_block_right_tile + k_right_tiles, n0);
                        };
                        read_chunk(0);
                        for (uint32_t c = 0; c < n_chunks; c++) {
                            if (c + 1 < n_chunks) {
                                read_chunk(c + 1);
                            }
                            noc_obj.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + (c & 1)});
                            dfb_in1.push_back(chunk_tiles);
                            const uint32_t chunk_l1 = block_l1 + c * chunk_bytes;
                            // The chunks' L1 is next written a whole block later, so one flush per block protects
                            // it (CallerManaged): the chunks go out back to back.
                            constexpr auto kGuard = dataflow_kernel_lib::SourceL1Guard::CallerManaged;
                            if (c == 0) {
                                in1_tx->template send<kGuard>(chunk_l1, chunk_l1, chunk_bytes);
                            } else if (c == 1) {
                                in1_chunk1_tx->template send<kGuard>(chunk_l1, chunk_l1, chunk_bytes);
                            } else {
                                in1_chunk2_tx->template send<kGuard>(chunk_l1, chunk_l1, chunk_bytes);
                            }
                        }
                        noc_obj.async_writes_flushed();
                        noc_async_read_set_trid(0, noc_obj.get_noc_id());
                    } else
#endif  // USE_MCAST
                    {
                        read_in1_block_sync<K_block_tiles, N_block_tiles>(
                            noc_obj,
                            in1_reader,
                            in1_shape,
                            dfb_in1,
                            in1_tile_size,
                            k_block_left_tile,
                            k_block_left_tile + k_left_tiles,
                            k_block_right_tile,
                            k_block_right_tile + k_right_tiles,
                            n_tile,
                            n_tile_end);
                    }
#endif
                } else {
#ifdef USE_MCAST
                    in1_rx
                        ->receive();  // the block, or its first chunk (its handshake covers the block, reserved above)
                    if constexpr (in1_chunk_w > 0) {
                        constexpr uint32_t chunk_tiles = in1_chunk_w * K_block_tiles;
                        dfb_in1.push_back(chunk_tiles);  // compute starts on each chunk as it lands
                        in1_chunk1_rx->receive();
                        dfb_in1.push_back(chunk_tiles);
                        if constexpr (in1_chunks == 3) {
                            in1_chunk2_rx->receive();
                            dfb_in1.push_back(chunk_tiles);
                        }
                    }
#else
                    in1_receiver_sem.set(INVALID);
                    in1_sender_sem.up(noc_obj, in1_sender_noc_x, in1_sender_noc_y, 1);
                    in1_receiver_sem.wait(VALID);
#endif  // USE_MCAST
                }

                // Critical to performance for sender to push data to compute before mcasting
                // This frees sender to start next read earlier
                if constexpr (in1_chunk_w == 0) {  // chunked: pushed and multicast chunk by chunk above
                    dfb_in1.push_back(in1_block_num_tiles);
                }

#ifdef USE_MCAST
                if constexpr (is_injector_core && in1_chunk_w == 0) {
                    in1_tx->send(in1_start_address, in1_start_address, in1_block_num_tiles * in1_tile_size);
                }
#else
                if (!is_sink_core) {
                    in1_sender_sem.wait(1);
                    in1_sender_sem.set(0);

                    /**
                     * in1 is K_block_tiles x N_block_tiles. When N block is partial, we don't need to write the
                     * padded tiles. For each tile in the K block, write only the non-padded N tiles. Use
                     * `current_N_tiles_bytes`.
                     */
                    for (uint32_t i = 0; i < K_block_tiles; i++) {
                        noc_obj.async_write(
                            CoreLocalMem<uint32_t>(in1_start_address),
                            UnicastEndpoint{},
                            current_N_tiles_bytes,
                            {},
                            {.noc_x = in1_dest_noc_x, .noc_y = in1_dest_noc_y, .addr = in1_start_address});
                        in1_start_address += full_N_tiles_bytes;
                    }

#ifdef ARCH_BLACKHOLE
                    noc_obj.async_writes_flushed();
#endif

                    in1_valid_sem.relay_unicast(noc_obj, in1_receiver_sem, in1_dest_noc_x, in1_dest_noc_y);
                }
#endif  // USE_MCAST
#ifdef USE_MUX
                // Fabric relay (uni-ring, mirrors in0): on the first m-pass, relay the just-consumed
                // full K-block to the FSDP predecessor's PWB. Skewed (a+b) sharding makes our consume
                // order identical to the predecessor's receive order, so relay-what-you-consume needs
                // no reordering. Only the real (left) half is relayed; Linear-tail padding is re-zero-filled
                // by the predecessor's own consume.
                if (m_block_iter == 0 && k_block_iter < (K_num_blocks - K_blocks_per_device)) {
                    forward_in1_half_block_to_fabric_neighbor(
                        noc_obj,
                        k_block_left_tile,
                        n_tile,
                        k_left_tiles,
                        k_right_tiles,
                        relay_N_block_tiles,
                        N_block_tiles,
                        1,
                        in1_send_l1_addr,
                        pwb_N_Wt,
                        in1_reader,
                        mux,
                        pkt_hdrs,
                        in1_tile_size,
                        target_injector_sem_noc_addr,
                        /*write_left_half=*/true,
                        /*do_write=*/true);
                }
#endif
            }
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
            dfb_in2.reserve_back(N_block_tiles);

            uint32_t l1_write_addr_in2 = dfb_in2.get_write_ptr();
            for (uint32_t n_tile_id = n_tile; n_tile_id < n_tile_end; n_tile_id++) {
                noc_obj.async_read(
                    in2_reader, CoreLocalMem<uint8_t>(l1_write_addr_in2), in2_tile_size, {.page_id = n_tile_id}, {});
                l1_write_addr_in2 += in2_tile_size;
            }
            noc_obj.async_read_barrier();

            dfb_in2.push_back(N_block_tiles);
#endif

#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
            read_ternary_blocks_sync<M_block_tiles, N_block_tiles>(
                noc_obj,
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
#endif  // FUSE_TERNARY

#ifndef K_FORWARD_ONLY
            if constexpr (!is_linear) {
                k_forward = !k_forward;
            }
#endif
            // We have an output block to write out

#ifdef IS_OUTPUT_WRITER
            defer_write_m_tile = m_tile;
            defer_write_m_tile_end = m_tile_end;
            defer_write_n_tile = n_tile;
            defer_write_n_tile_end = n_tile_end;
            /**
             * If this isn't the last output block, defer writing until the defer_k_write_block iteration
             * of the next output block.
             */
            defer_write = !((m_block_iter == M_blocks_per_core - 1) && (n_block_iter == (N_blocks_per_core - 1)));
            defer_write = defer_write && !is_injector_core;

            if (!defer_write) {
#ifdef FUSE_SWIGLU
                write_block_sync_granular<M_block_tiles, out_N_block_tiles, out_piece_tiles>(
                    noc_obj,
                    std::get<0>(outputs_tuple),
                    out_shape_swiglu,
                    dfb_out,
                    out_tile_size,
                    m_tile,
                    m_tile_end,
                    n_tile / 2,
                    n_tile_end / 2);
#else
                // write_block_sync_granular_split is more generic (support multiple output tensors)
                // But for N_chunks == 1 (non-split minimal_matmul), write_block_sync_granular should be faster
                if constexpr (N_chunks == 1) {
                    write_block_sync_granular<M_block_tiles, N_block_tiles, out_piece_tiles>(
                        noc_obj,
                        std::get<0>(outputs_tuple),
                        out_shape,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile,
                        n_tile_end);
                } else {
                    write_block_sync_granular_split<M_block_tiles, N_block_tiles, N_chunks>(
                        noc_obj,
                        outputs_tuple,
                        out0_shape,
                        chunk_tile_widths,
                        chunk_tile_offsets,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile,
                        n_tile_end);
                }
#endif  // FUSE_SWIGLU
            }
#endif  // IS_OUTPUT_WRITER
        }
    }
    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();

#ifdef USE_MUX
    tt::tt_fabric::fabric_client_disconnect(mux);
    tt::tt_fabric::fabric_endpoint_terminate(mux_token);
#endif

#ifdef FSDP_FUSED
    noc_obj.async_write_barrier();

    // Reset FSDP semaphores so the next op-launch starts clean (matches the in0 pattern).
    fsdp_sem_forward.set(0);
    fsdp_sem_backward.set(0);
#endif
}
