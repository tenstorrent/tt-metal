// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "dataflow_common.hpp"

// in1 data mover: the injector reads in1 from DRAM, the others get it from upstream, and every core but the last
// forwards it down the chain. With a transposed grid this kernel is also the core's output writer: it reads in the
// previous device's running sums and hands the core's own to the senders or to the output in the last ring step.
void kernel_main() {
    Noc noc;
    constexpr uint32_t K_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t K_num_blocks = get_compile_time_arg_val(2);
    constexpr uint32_t N_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t M_block_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t K_block_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t N_block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t m_piece_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t M_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t N_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t in1_tile_size = get_compile_time_arg_val(10);
    constexpr uint32_t out_tile_size = get_compile_time_arg_val(11);
    Semaphore<> in1_sender_semaphore(get_compile_time_arg_val(12));
    Semaphore<> in1_receiver_semaphore(get_compile_time_arg_val(13));
    Semaphore<> in1_valid_semaphore(get_compile_time_arg_val(14));
    constexpr uint32_t is_output_writer = get_compile_time_arg_val(15);
    constexpr uint32_t is_injector_core = get_compile_time_arg_val(16);
    constexpr uint32_t ring_size = get_compile_time_arg_val(17);
    constexpr uint32_t stripe_tiles = get_compile_time_arg_val(18);
    constexpr uint32_t num_dirs = get_compile_time_arg_val(19);
    constexpr bool transpose_b = get_compile_time_arg_val(20) == 1;
    constexpr bool sink_in0 = get_compile_time_arg_val(21) == 1;  // sink row: this kernel receives in0 as well
    constexpr uint32_t in0_sender_semaphore_id = get_compile_time_arg_val(22);
    constexpr uint32_t in0_receiver_semaphore_id = get_compile_time_arg_val(23);
    // Per direction. `go`: the core's sender writes here the address of the core's entry in the sender's ready table
    // (an mmrs::ProducerRecord), where the core then counts the blocks it has staged. `taken`: the blocks the sender
    // has read out of the output CB (L1 staging).
    constexpr uint32_t go_fwd_semaphore_id = get_compile_time_arg_val(24);
    constexpr uint32_t go_bwd_semaphore_id = get_compile_time_arg_val(25);
    constexpr uint32_t taken_fwd_semaphore_id = get_compile_time_arg_val(27);
    constexpr uint32_t taken_bwd_semaphore_id = get_compile_time_arg_val(28);
    constexpr bool stage_in_l1 = get_compile_time_arg_val(29) == 1;  // running sums wait for their sender in L1

    uint32_t argidx = 0;
    const uint32_t in1_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t out_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t buffer_addr = get_arg_val<uint32_t>(argidx++);     // the persistent buffer
    const uint32_t is_sink_core = get_arg_val<uint32_t>(argidx++);    // last core of the chain: nothing to forward
    const uint32_t in1_dest_noc_x = get_arg_val<uint32_t>(argidx++);  // next core in the chain
    const uint32_t in1_dest_noc_y = get_arg_val<uint32_t>(argidx++);
    const uint32_t in1_sender_noc_x = get_arg_val<uint32_t>(argidx++);  // previous core, which feeds us
    const uint32_t in1_sender_noc_y = get_arg_val<uint32_t>(argidx++);
    // This core's piece of every stripe: its rows inside a stripe and its columns.
    CorePiece piece;
    piece.m_off = get_arg_val<uint32_t>(argidx++);
    piece.m_width = get_arg_val<uint32_t>(argidx++);
    piece.n_off = get_arg_val<uint32_t>(argidx++);
    piece.n_width = get_arg_val<uint32_t>(argidx++);
    RingWriterArgs ring;
    ring.defer_write_k_block = get_arg_val<uint32_t>(argidx++);
    ring.ring_index = get_arg_val<uint32_t>(argidx++);
    // Per direction: the global semaphore the previous device's sender bumps when a running sum has landed for this
    // core.
    for (uint32_t dir = 0; dir < 2; dir++) {
        ring.landed_sem_addr[dir] = get_arg_val<uint32_t>(argidx++);
    }
    for (uint32_t dir = 0; dir < 2; dir++) {
        ring.sender_noc_x[dir] = get_arg_val<uint32_t>(argidx++);
        ring.sender_noc_y[dir] = get_arg_val<uint32_t>(argidx++);
    }
    ring.go_sem_addr[0] = get_semaphore(go_fwd_semaphore_id);
    ring.go_sem_addr[1] = get_semaphore(go_bwd_semaphore_id);
    ring.taken_sem_addr[0] = get_semaphore(taken_fwd_semaphore_id);
    ring.taken_sem_addr[1] = get_semaphore(taken_bwd_semaphore_id);
    // Sink row only: the previous core of the in0 chain.
    const uint32_t in0_upstream_noc_x = sink_in0 ? get_arg_val<uint32_t>(argidx++) : 0;
    const uint32_t in0_upstream_noc_y = sink_in0 ? get_arg_val<uint32_t>(argidx++) : 0;

    constexpr auto in1_args = TensorAccessorArgs<mmrs::kDmScalarCtArgs>();
    const auto in1_reader = TensorAccessor(in1_args, in1_addr);
    constexpr auto out_args = TensorAccessorArgs<in1_args.next_compile_time_args_offset()>();
    const auto out_writer = TensorAccessor(out_args, out_addr, out_tile_size);
    constexpr auto buffer_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto buffer = TensorAccessor(buffer_args, buffer_addr, out_tile_size);

    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;

    constexpr uint32_t cb_in0_id = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1_id = tt::CBIndex::c_1;
    CircularBuffer cb_in1(cb_in1_id);

    constexpr uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    CircularBuffer cb_in0(cb_in0_id);
    Semaphore<> in0_sender_semaphore(in0_sender_semaphore_id);
    Semaphore<> in0_receiver_semaphore(in0_receiver_semaphore_id);

    in1_valid_semaphore.set(VALID);  // relay_unicast copies this into the next core's receiver semaphore

    constexpr uint32_t full_N_tiles_bytes = N_block_tiles * in1_tile_size;

    RingWriter<
        M_block_tiles,
        N_block_tiles,
        ring_size,
        stripe_tiles,
        stage_in_l1,
        decltype(out_writer),
        decltype(buffer)>
        writer(out_writer, buffer, out_tile_size, N_tiles, ring);

    // The ring step is the outer loop. In a step the core runs its piece of one stripe per direction: it adds what the
    // previous device sent for it and passes the sum on. The last step is the device's own stripe. The N blocks are
    // the inner loop, so a core's consecutive blocks go to its two senders in turn.
    for (uint32_t step = 0; step < ring_size; step++) {
        for (uint32_t mb = 0; mb < M_blocks; mb++) {
            for (uint32_t nb = 0; nb < N_blocks; nb++) {
                const uint32_t dir = mmrs::block_direction(nb, num_dirs);  // the N blocks alternate directions
                const uint32_t stripe = mmrs::step_stripe(step, ring.ring_index, ring_size, dir);
                const BlockRegion region =
                    block_region<stripe_tiles, m_piece_tiles, M_blocks, N_blocks>(stripe, mb, nb, piece);
                // Only the block's own columns travel down the chain, K row by K row.
                const uint32_t forward_row_bytes = region.cols * in1_tile_size;
                const bool is_last_block = step == ring_size - 1 && nb == N_blocks - 1 && mb == M_blocks - 1;

                for (uint32_t k_block = 0; k_block < K_num_blocks; k_block++) {
                    if constexpr (sink_in0) {  // sink row: no in0 kernel here, so take its block too
                        cb_in0.reserve_back(in0_block_num_tiles);
                        in0_receiver_semaphore.set(INVALID);
                        in0_sender_semaphore.up(noc, in0_upstream_noc_x, in0_upstream_noc_y, 1);
                    }
                    cb_in1.reserve_back(in1_block_num_tiles);

                    uint32_t in1_start_address = cb_in1.get_write_ptr();
                    if constexpr (is_injector_core) {
                        if (region.cols > 0) {
                            read_in1_block<K_block_tiles, N_block_tiles, transpose_b>(
                                in1_reader,
                                cb_in1_id,
                                in1_tile_size,
                                K_tiles,
                                N_tiles,
                                k_block * K_block_tiles,
                                region.col0,
                                region.cols);
                        }
                    } else {  // tell upstream we have room, then wait for the block
                        in1_receiver_semaphore.set(INVALID);
                        in1_sender_semaphore.up(noc, in1_sender_noc_x, in1_sender_noc_y, 1);
                        in1_receiver_semaphore.wait(VALID);
                    }

                    cb_in1.push_back(in1_block_num_tiles);
                    if constexpr (sink_in0) {
                        in0_receiver_semaphore.wait(VALID);
                        cb_in0.push_back(in0_block_num_tiles);
                    }

                    if (!is_sink_core) {  // once downstream has room, forward the block and mark it valid
                        in1_sender_semaphore.wait(1);
                        in1_sender_semaphore.set(0);

                        if (forward_row_bytes > 0) {
                            for (uint32_t i = 0; i < K_block_tiles; i++) {
                                noc.async_write(
                                    CoreLocalMem<uint32_t>(in1_start_address),
                                    UnicastEndpoint{},
                                    forward_row_bytes,
                                    {},
                                    {.noc_x = in1_dest_noc_x, .noc_y = in1_dest_noc_y, .addr = in1_start_address});
                                in1_start_address += full_N_tiles_bytes;
                            }
                        }

#ifdef ARCH_BLACKHOLE
                        noc.async_writes_flushed();  // the block must leave before its valid flag
#endif

                        in1_valid_semaphore.relay_unicast(noc, in1_receiver_semaphore, in1_dest_noc_x, in1_dest_noc_y);
                    }

                    if constexpr (is_output_writer) {
                        writer.at_k_block(k_block);
                        if (k_block == K_num_blocks - 1) {  // compute adds the running sum once the matmul is done
                            writer.fetch_incoming(step, dir, region);
                        }
                    }
                }

                if constexpr (is_output_writer) {
                    writer.end_block(step, dir, region, is_last_block);
                }
            }
        }
    }
    if constexpr (is_output_writer) {
        writer.finish();
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
