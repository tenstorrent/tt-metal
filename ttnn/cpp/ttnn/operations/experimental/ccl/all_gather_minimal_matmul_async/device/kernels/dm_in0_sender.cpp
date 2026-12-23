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

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////
constexpr uint32_t K_tiles = get_arg(args::K_tiles);
constexpr uint32_t padded_K_tiles = get_arg(args::padded_K_tiles);
constexpr uint32_t N_tiles = get_arg(args::N_tiles);
constexpr uint32_t padded_N_tiles = get_arg(args::padded_N_tiles);
constexpr uint32_t M_block_tiles = get_arg(args::M_block_tiles);
constexpr uint32_t K_block_tiles = get_arg(args::K_block_tiles);
constexpr uint32_t N_block_tiles = get_arg(args::N_block_tiles);
constexpr uint32_t out_piece_tiles = get_arg(args::out_piece_w);  // the compute's output pieces
// The core grid and the in0 chain through it, from which each core computes its own position (AgmmCore).
constexpr bool transpose_grid = get_arg(args::transpose_grid);
constexpr uint32_t grid_x = get_arg(args::grid_x);
constexpr uint32_t N_tiles_per_core = get_arg(args::N_tiles_per_core);
constexpr uint32_t k_blocks_per_core = get_arg(args::k_blocks_per_core);
constexpr uint32_t K_blocks = get_arg(args::K_blocks);
constexpr uint32_t in0_chain_len = get_arg(args::in0_chain_len);
constexpr bool in0_chain_increasing = get_arg(args::in0_chain_increasing);
constexpr uint32_t N_blocks_per_core = get_arg(args::N_blocks_per_core);
constexpr uint32_t in0_tile_size = get_arg(args::in0_tile_size);
constexpr uint32_t out_tile_size = get_arg(args::out_tile_size);
constexpr uint32_t in2_tile_size = get_arg(args::in2_tile_size);
constexpr uint32_t is_injector_core = get_arg(args::is_injector_core);
constexpr uint32_t num_devices = get_arg(args::num_devices);
constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
constexpr bool is_linear = (topology == Topology::Linear);
constexpr uint32_t N_chunks = get_arg(args::N_chunks);
constexpr uint32_t N_tiles_per_chunk = get_arg(args::N_tiles_per_chunk);
// Per-chunk tile widths + prefix-sum offsets (from CHUNK_TILE_WIDTHS/CHUNK_TILE_OFFSETS defines).
constexpr uint32_t chunk_tile_widths[N_chunks] = {CHUNK_TILE_WIDTHS};
constexpr uint32_t chunk_tile_offsets[N_chunks + 1] = {CHUNK_TILE_OFFSETS};
#ifdef GROUPED_N
// Output-space chunk table (the SwiGLU chunk is half its weight width).
constexpr uint32_t chunk_tile_widths_out[N_chunks] = {CHUNK_TILE_WIDTHS_OUT};
constexpr uint32_t chunk_tile_offsets_out[N_chunks + 1] = {CHUNK_TILE_OFFSETS_OUT};
#endif
constexpr uint32_t K_tiles_per_device = get_arg(args::K_tiles_per_device);
constexpr uint32_t K_block_tail_tiles = get_arg(args::K_block_tail_tiles);
constexpr uint32_t in0_parallel_axis_cores = get_arg(args::in0_parallel_axis_cores);

#ifdef USE_MUX
constexpr uint32_t in3_tile_size = get_arg(args::in3_tile_size);
constexpr uint32_t num_tiles_to_write_per_packet = get_arg(args::num_tiles_to_write_per_packet);
// Which of the in0 chain's two fabric senders this is: the one towards the previous rank (rank - 1), or the one
// towards the next rank (on a Linear 1D line, rank 0's long send to the last rank).
constexpr bool to_previous_rank = get_arg(args::to_previous_rank);
#endif

void kernel_main() {
    const uint32_t M_tiles = get_arg(args::M_tiles);
#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
    const uint32_t broadcast_ternary_b = get_arg(args::broadcast_ternary_b);
#endif
    const uint32_t my_rank = get_arg(args::my_rank);

    // This core's position, in0 chain neighbours and N range.
    const auto noc_coords = get_arg(args::noc_coords);
    const AgmmCore core = agmm_core<transpose_grid>();
    [[maybe_unused]] const RelayChain in0_chain =
        relay_chain<grid_x>(core, !transpose_grid, in0_chain_len, in0_chain_increasing, noc_coords);
#ifndef USE_MCAST
    const uint32_t is_sink_core = in0_chain.is_sink;
    const uint32_t in0_dest_noc_x = in0_chain.next_noc_x;
    const uint32_t in0_dest_noc_y = in0_chain.next_noc_y;
    const uint32_t in0_sender_noc_x = in0_chain.prev_noc_x;
    const uint32_t in0_sender_noc_y = in0_chain.prev_noc_y;
    Semaphore in0_sender_sem(sem::in0_sender);
    Semaphore in0_receiver_sem(sem::in0_receiver);
    Semaphore in0_valid_sem(sem::in0_valid);
#endif
    const uint32_t in0_idx = core.in0_idx;
    const uint32_t N_start_tile = N_tiles_per_core * core.in1_idx;
    const uint32_t N_end_tile = N_start_tile + N_tiles_per_core;
    // Defer the write to the K block with the same coordinate as the core
    const uint32_t defer_write_k_block = std::min(core.y * k_blocks_per_core, K_blocks - 1);

    const auto in0_reader = TensorAccessor(tensor::in0);
#ifdef IS_OUTPUT_WRITER
    // One output accessor per chunk
    auto outputs_tuple = make_tensor_accessors(tensor::outputs);
#endif
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
    const auto in2_reader = TensorAccessor(tensor::in2);
#endif

    const auto [M_tiles_per_core, M_blocks_per_core, padded_M_tiles, M_start_tile, M_end_tile] =
        ttnn::runtime_length::uniform_split(M_tiles, in0_parallel_axis_cores, in0_idx, M_block_tiles);

    const TensorShape2D in0_shape(M_tiles, K_tiles, padded_M_tiles, padded_K_tiles);
    const TensorShape2D out_shape(M_tiles, N_tiles, padded_M_tiles, padded_N_tiles);
    const TensorShape2D out0_shape(M_tiles, N_tiles_per_chunk, padded_M_tiles, N_tiles_per_chunk);

    // K_blocks_per_device uses div_up semantics: when K_block_tiles does not evenly divide
    // K_tiles_per_device, the last block per device is a "tail" block of K_block_tail_tiles
    // (< K_block_tiles). When it divides cleanly, K_block_tail_tiles == K_block_tiles.
    constexpr uint32_t K_blocks_per_device = (K_tiles_per_device + K_block_tiles - 1) / K_block_tiles;
    constexpr uint32_t K_num_blocks = K_blocks_per_device * num_devices;
    constexpr uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    constexpr uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

#ifdef FUSE_SWIGLU
    // SwiGLU emits one output tile per interleaved gate/up pair -> output N is half the
    // matmul (weight) N. Weight-space n ranges are halved at each write call site.
    constexpr uint32_t out_N_block_tiles = N_block_tiles / 2;
    constexpr uint32_t out_block_num_tiles_swiglu = M_block_tiles * out_N_block_tiles;
    const TensorShape2D out_shape_swiglu(M_tiles, N_tiles / 2, padded_M_tiles, padded_N_tiles / 2);
#endif

    Noc noc_obj;
    DataflowBuffer dfb_in0(dfb::in0);
#ifdef IS_OUTPUT_WRITER
    DataflowBuffer dfb_out(dfb::out);
#endif
#if defined(FUSE_BIAS) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_in2(dfb::in2);
#endif

#ifdef READ_FROM_LOCAL_INPUT
    const auto in3_reader = TensorAccessor(tensor::in3);
#endif

#if defined(FUSE_TERNARY) && !defined(IS_OUTPUT_WRITER)
    DataflowBuffer dfb_ternary_a(dfb::ternary_a);
    DataflowBuffer dfb_ternary_b(dfb::ternary_b);
    constexpr uint32_t ternary_a_tile_size = get_tile_size(dfb::ternary_a);
    constexpr uint32_t ternary_b_tile_size = get_tile_size(dfb::ternary_b);
    const auto ternary_a_reader = TensorAccessor(tensor::ternary_a);
    const auto ternary_b_reader = TensorAccessor(tensor::ternary_b);
#endif

#ifdef USE_MCAST
    // Each in0 block goes along the row from its injector (x = 0) in one multicast write; the fabric cores receive it
    // like any core and forward it from L1 below.
    constexpr auto in0_mcast_args = MCAST_ARGS(in0);
    [[maybe_unused]] auto in0_tx = in0_mcast_args.optional_sender(noc_obj);
    [[maybe_unused]] auto in0_rx = in0_mcast_args.optional_receiver(noc_obj);
#else
    in0_valid_sem.set(VALID);
#endif

    // all gather
    GlobalSemaphore out_ready_sem_backward(global_sem::out_ready_backward);
    GlobalSemaphore out_ready_sem_forward(global_sem::out_ready_forward);
    uint32_t sem_target_backward = 0;
    uint32_t sem_target_forward = 0;

#ifdef USE_MUX
    ccl_routing_utils::line_unicast_route_info_t unicast_route_info;
    unicast_route_info.dst_mesh_id = get_arg(args::route_mesh_id);
    unicast_route_info.dst_chip_id = get_arg(args::route_chip_id);  // the hop count on a 1D fabric
    const PacketHeaders pkt_hdrs =
        allocate_and_init_packet_headers(unicast_route_info, in0_reader, num_tiles_to_write_per_packet, in3_tile_size);

    constexpr auto mux_token = fabric_mux::v1::mux;
    tt::tt_fabric::WorkerToFabricMuxSender<mux_token.num_buffers_per_client()> mux;
    auto connect_mux = [&]() {
        mux =
            tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
        tt::tt_fabric::fabric_client_connect(mux);
    };

    // The forward sender writes into rank - 1; the backward sender into rank + 1 (Ring, the other half of the block)
    // or, on a line, from rank 0 into the last rank (the whole block).
    constexpr bool whole_or_left = to_previous_rank || is_linear;
    const uint64_t target_injector_sem_noc_addr = safe_get_noc_addr(
        in0_chain.injector_noc_x,
        in0_chain.injector_noc_y,
        whole_or_left ? out_ready_sem_forward.address() : out_ready_sem_backward.address(),
        0);
    struct BlockToForward {
        uint32_t m_tile, k_left_start, k_right_start, m_block_tiles, k_left_tiles, k_right_tiles, l1;
    };
    auto forward_block = [&](const BlockToForward& b) {
        forward_half_block_to_fabric_neighbor(
            noc_obj,
            b.m_tile,
            whole_or_left ? b.k_left_start : b.k_right_start,
            b.m_block_tiles,
            b.k_left_tiles,
            b.k_right_tiles,
            num_tiles_to_write_per_packet,
            b.l1,
            K_tiles,
            in0_reader,
            mux,
            pkt_hdrs,
            in0_tile_size,
            target_injector_sem_noc_addr,
            whole_or_left,
            M_tiles,
            true);
    };

#ifdef HAS_BARRIER
    GlobalSemaphore barrier_sem(global_sem::barrier);
#endif
#ifdef FABRIC_2D
    // Whether this core sends (and waits for its target's entry), and to which fabric node it announces this device's
    // entry.
    const bool fabric_sends = get_arg(args::fabric_sends);
    // Fabric2D: join the fabric at the first fabric write. Entry barrier: announce this device's entry to the device
    // that writes into it, so a fast peer's next call never lands in a buffer still being read.
    auto join_fabric = [&]() {
        connect_mux();
#ifdef HAS_BARRIER
        if (!get_arg(args::fabric_announces)) {
            return;
        }
        // The other direction's fabric sender: the neighbour in the in0 chain
        constexpr bool far_fabric_core = to_previous_rank == in0_chain_increasing;
        const uint64_t barrier_partner_noc_addr = safe_get_noc_addr(
            far_fabric_core ? in0_chain.prev_noc_x : in0_chain.next_noc_x,
            far_fabric_core ? in0_chain.prev_noc_y : in0_chain.next_noc_y,
            barrier_sem.address(),
            0);
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc(
            &mux,
            PacketHeaderPool::allocate_header(),
            static_cast<uint8_t>(get_arg(args::announce_chip_id)),
            static_cast<uint16_t>(get_arg(args::announce_mesh_id)),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_partner_noc_addr, 1});
        noc_obj.async_writes_flushed();
#endif
    };
    // Whether the neighbour has entered (waiting for it if `wait`), consuming its announcement.
    auto neighbour_entered = [&]([[maybe_unused]] bool wait) {
#ifdef HAS_BARRIER
        if (fabric_sends) {
            if (!wait && barrier_sem.value() == 0) {
                return false;
            }
            barrier_sem.down(1);
        }
#endif
        return true;
    };
    // Every fabric core passes here at least once per call, so it joins, announces and closes its mux once per call.
    bool joined_fabric = false;
    bool fabric_open = false;
    // Until the neighbour has entered, hold the forwards in the in0 buffer (up to in0_dfb_blocks - 1 blocks).
    constexpr uint32_t max_held = get_arg(args::in0_dfb_blocks) - 1;
    BlockToForward held[max_held + 1];
    uint32_t num_held = 0;
#else
    connect_mux();
#endif

    // A following gather may reuse DRAM owned by the preceding collective. Its
    // remote writes must wait until every rank has entered this program. Data
    // readiness semaphores protect reads within this gather, not prior owners.
    // This barrier covers the Ring activation gather; Linear and FSDP are unchanged.
    // Every in0 fabric core on every rank runs it symmetrically: each core signals its counterpart (its own
    // coordinates) on the num_devices - 1 peers and waits for exactly that many arrivals in its own L1.
#if defined(HAS_BARRIER) && !defined(FABRIC_2D)  // Fabric2D uses the announce barrier above
    if constexpr (topology == Topology::Ring && num_devices > 1) {
        const uint64_t barrier_noc_addr =
            safe_get_noc_addr(noc_coords[core.x], noc_coords[grid_x + core.y], barrier_sem.address(), 0);
        fabric_multicast_noc_unicast_atomic_inc(
            &mux,
            PacketHeaderPool::allocate_header(),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_noc_addr, 1},
            static_cast<uint8_t>(1),
            static_cast<uint8_t>(num_devices - 1));
        noc_obj.async_writes_flushed();
        // Consume this launch's arrivals rather than resetting: a faster rank's
        // next-launch arrival may already be here, and a reset would drop it.
        barrier_sem.down(num_devices - 1);
    }
#endif
#endif  // USE_MUX

    /**
     * This is a Row-Major output block ordering.
     * It enables reuse of the last in0 block when striding the output block N dimension.
     */

    bool k_forward = true;
    bool reuse_block = false;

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
        uint32_t current_M_block_tiles = m_tile_end - m_tile;
        uint32_t current_block_bytes = current_M_block_tiles * K_block_tiles * in0_tile_size;

        // When striding M block, in0 gets no reuse
        reuse_block = false;
        k_forward = true;
        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
#ifdef GROUPED_N
            // Blocks never straddle the A / B boundary (host-checked), so the whole block maps contiguously.
            n_tile_end = grp_phys_n(n_tile) + (n_tile_end - n_tile);
            n_tile = grp_phys_n(n_tile);
#endif

            for (uint32_t k_block_iter = 0; k_block_iter < K_num_blocks; k_block_iter++) {
#ifdef IS_OUTPUT_WRITER
                if (defer_write && k_block_iter == defer_write_k_block) {
#ifdef FUSE_SWIGLU
                    dfb_out.wait_front(out_block_num_tiles_swiglu);
                    uint32_t out_read_ptr_swiglu = dfb_out.get_read_ptr();
                    write_block_sync<M_block_tiles, out_N_block_tiles>(
                        noc_obj,
                        std::get<0>(outputs_tuple),
                        out_shape_swiglu,
                        out_read_ptr_swiglu,
                        out_tile_size,
                        defer_write_m_tile,
                        defer_write_m_tile_end,
                        defer_write_n_tile / 2,
                        defer_write_n_tile_end / 2);
                    dfb_out.pop_front(out_block_num_tiles_swiglu);
#elif defined(GROUPED_N)
                    if (defer_write_n_tile >= GRP_A_TILES) {  // SwiGLU block: half width
                        dfb_out.wait_front(out_block_num_tiles / 2);
                        write_block_sync_split<M_block_tiles, N_block_tiles / 2, N_chunks>(
                            noc_obj,
                            outputs_tuple,
                            out0_shape,
                            chunk_tile_widths_out,
                            chunk_tile_offsets_out,
                            dfb_out.get_read_ptr(),
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            grp_out_n(defer_write_n_tile),
                            grp_out_n(defer_write_n_tile_end));
                        dfb_out.pop_front(out_block_num_tiles / 2);
                    } else {
                        dfb_out.wait_front(out_block_num_tiles);
                        write_block_sync_split<M_block_tiles, N_block_tiles, N_chunks>(
                            noc_obj,
                            outputs_tuple,
                            out0_shape,
                            chunk_tile_widths_out,
                            chunk_tile_offsets_out,
                            dfb_out.get_read_ptr(),
                            out_tile_size,
                            defer_write_m_tile,
                            defer_write_m_tile_end,
                            defer_write_n_tile,
                            defer_write_n_tile_end);
                        dfb_out.pop_front(out_block_num_tiles);
                    }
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
                if (reuse_block && k_block_iter == 0) {
                    // We strided an N block and this is the first k block, so we get reuse and do not need to read in0
                    reuse_block = false;
                    continue;
                }
                dfb_in0.reserve_back(in0_block_num_tiles);

                uint32_t in0_start_address = dfb_in0.get_write_ptr();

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
                    // Ring: bidirectional half-block. Requires K_block_tiles | K_tiles_per_device
                    // (no tail support yet — enforced upstream for Ring).
                    k_left_tiles = k_block_odd ? (K_block_tiles - (K_block_tiles / 2)) : (K_block_tiles / 2);
                    k_right_tiles = k_block_odd ? (K_block_tiles / 2) : (K_block_tiles - k_left_tiles);
                }
                compute_actual_k_block<is_linear>(
                    k_block_iter,
                    K_num_blocks,
                    my_rank,
                    K_blocks_per_device,
                    K_block_tiles,
                    K_tiles_per_device,
                    num_devices,
                    k_forward,
                    n_block_iter == 0,
                    out_ready_sem_forward,
                    out_ready_sem_backward,
                    sem_target_forward,
                    sem_target_backward,
                    is_injector_core,
                    1,
                    k_left_tiles,
                    k_block_left_tile,
                    k_block_right_tile);
                if constexpr (is_linear) {
                    // For Linear tail, the right half is pure zero-fill padding (no real tiles).
                    // Point past the logical K end so read_in0_block_sync's `j < logical_d1` check
                    // triggers fill_zeros_async for every right-half tile.
                    if (is_tail_k_block) {
                        k_block_right_tile = K_tiles;
                    }
                }
                if (is_injector_core) {
                    read_in0_block_sync<M_block_tiles, K_block_tiles>(
                        noc_obj,
                        in0_reader,
                        in0_shape,
                        dfb_in0,
                        in0_tile_size,
#ifdef READ_FROM_LOCAL_INPUT
                        in3_reader,
                        my_rank * K_tiles_per_device,
                        ((my_rank + 1) * K_tiles_per_device) - 1,
                        K_tiles_per_device,
#endif
                        m_tile,
                        m_tile_end,
                        k_block_left_tile,
                        k_block_left_tile + k_left_tiles,
                        k_left_tiles,
                        k_block_right_tile,
                        k_block_right_tile + k_right_tiles,
                        k_right_tiles);
                } else {
#ifdef USE_MCAST
                    in0_rx->receive();
#else
                    // Get from previous device
                    in0_receiver_sem.set(INVALID);
                    in0_sender_sem.up(noc_obj, in0_sender_noc_x, in0_sender_noc_y, 1);
                    in0_receiver_sem.wait(VALID);
#endif
                }

                // Critical to performance for sender to push data to compute before mcasting
                // This frees sender to start next read earlier
                dfb_in0.push_back(in0_block_num_tiles);
#ifdef USE_MCAST
                if (is_injector_core) {
                    in0_tx->send(in0_start_address, in0_start_address, current_block_bytes);
                }
#else
                if (!is_sink_core) {
                    in0_sender_sem.wait(1);
                    in0_sender_sem.set(0);

                    /**
                     * in0 is M_block_tiles x K_block_tiles. When M block is partial, we don't need to write the
                     * padded tiles. Use `current_block_bytes`.
                     */
                    noc_obj.async_write(
                        CoreLocalMem<uint32_t>(in0_start_address),
                        UnicastEndpoint{},
                        current_block_bytes,
                        {},
                        {.noc_x = in0_dest_noc_x, .noc_y = in0_dest_noc_y, .addr = in0_start_address});

#ifdef ARCH_BLACKHOLE
                    noc_obj.async_writes_flushed();
#endif

                    in0_valid_sem.relay_unicast(noc_obj, in0_receiver_sem, in0_dest_noc_x, in0_dest_noc_y);
                }
#endif  // USE_MCAST
#ifdef USE_MUX
                // Every device relays each K block on: Linear, the whole block to its predecessor in the virtual ring;
                // Ring, half of it each way. Skip the last K_blocks_per_device iterations: by then every block has
                // reached every device.
                if (n_block_iter == 0 && k_block_iter < (K_num_blocks - K_blocks_per_device)) {
                    const BlockToForward block{
                        m_tile,
                        k_block_left_tile,
                        k_block_right_tile,
                        current_M_block_tiles,
                        k_left_tiles,
                        k_right_tiles,
                        in0_start_address};
#ifdef FABRIC_2D
                    if (fabric_sends) {
                        held[num_held++] = block;
                    }
                    if (!joined_fabric) {
                        join_fabric();
                        joined_fabric = true;
                    }
                    if (!fabric_open) {
                        // Wait once the buffer is full, or before the first block from a peer: that one can only
                        // arrive once the peer's forwards (held the same way) go out.
                        fabric_open = neighbour_entered(num_held > max_held || k_block_iter + 1 >= K_blocks_per_device);
                    }
                    for (uint32_t h = 0; fabric_open && h < num_held; h++) {
                        forward_block(held[h]);
                    }
                    if (fabric_open) {
                        num_held = 0;
                    }
#else
                    forward_block(block);
#endif
                }
#endif  // USE_MUX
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
#endif

#ifndef K_FORWARD_ONLY
            if constexpr (!is_linear) {
                k_forward = !k_forward;
            }
            // Ring reuses in0_cb across N strides because k_forward toggles, so n=X's last
            // actual_k_block equals n=(X+1)'s first. Linear keeps k_forward=true: reusing would
            // feed n=X's K-block (K_num_blocks-1) as if it were K-block 0 — fresh read required.
            if constexpr (!is_linear) {
                reuse_block = true;
            }
#endif  // K_FORWARD_ONLY: every N block reads K forward from block 0 (no reuse), like Linear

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
#elif defined(GROUPED_N)
                if (n_tile >= GRP_A_TILES) {  // SwiGLU block: compute pushes N_block / 2 tiles per row
                    write_block_sync_granular_split<M_block_tiles, N_block_tiles / 2, N_chunks>(
                        noc_obj,
                        outputs_tuple,
                        out0_shape,
                        chunk_tile_widths_out,
                        chunk_tile_offsets_out,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        grp_out_n(n_tile),
                        grp_out_n(n_tile_end));
                } else {
                    write_block_sync_granular_split<M_block_tiles, N_block_tiles, N_chunks>(
                        noc_obj,
                        outputs_tuple,
                        out0_shape,
                        chunk_tile_widths_out,
                        chunk_tile_offsets_out,
                        dfb_out,
                        out_tile_size,
                        m_tile,
                        m_tile_end,
                        n_tile,
                        n_tile_end);
                }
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
#ifdef FABRIC_2D
    if (joined_fabric)
#endif
    {
        tt::tt_fabric::fabric_client_disconnect(mux);
    }
    tt::tt_fabric::fabric_endpoint_terminate(mux_token);
#endif  // USE_MUX

    noc_obj.async_write_barrier();

    out_ready_sem_backward.set(0);
    out_ready_sem_forward.set(0);
}
