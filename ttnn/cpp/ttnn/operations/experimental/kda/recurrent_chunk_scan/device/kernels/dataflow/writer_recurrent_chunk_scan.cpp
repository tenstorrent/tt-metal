// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/chronology.hpp"
//
// Phase B (scan) writer, value-parallel. This core produced ONE V-block of one head and writes that slice back into
// the full output tensors using their full-V row stride.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/dataflow/value_block_multicast.hpp"

template <
    uint32_t Rows,
    uint32_t Vt,
    uint32_t RowStride,
    uint32_t PacketRows,
    bool Consume = true,
    typename Accessor,
    typename DFB>
FORCE_INLINE void write_value_slice(
    const Accessor& accessor, DFB& buffer, Noc& noc, uint32_t row_base, uint32_t column_base) {
    static_assert(PacketRows > 0 && Rows % PacketRows == 0);
    static_assert(Consume || PacketRows == Rows, "Retained writes require one complete buffer packet");
    constexpr uint32_t packet_tiles = PacketRows * Vt;
    const uint32_t entry_size = buffer.get_entry_size();
    for (uint32_t packet = 0; packet < Rows; packet += PacketRows) {
        buffer.wait_front(packet_tiles);
        for (uint32_t row = 0; row < PacketRows; ++row) {
            const uint32_t destination = row_base + (packet + row) * RowStride + column_base;
            for (uint32_t value_tile = 0; value_tile < Vt; ++value_tile) {
                noc.async_write(
                    buffer,
                    accessor,
                    entry_size,
                    {.offset_bytes = (row * Vt + value_tile) * entry_size},
                    {.page_id = destination + value_tile});
            }
        }
        noc.async_write_barrier();
        if constexpr (Consume) {
            buffer.pop_front(packet_tiles);
        }
    }
}

// Consume a published matrix this mode does not emit.
template <uint32_t Rows, uint32_t Vt, typename DFB>
FORCE_INLINE void drain(DFB& buffer) {
    buffer.wait_front(Rows * Vt);
    buffer.pop_front(Rows * Vt);
}

// A slot without a valid segment holds the affine identity, which the complement form [E | B] writes as (0, 0):
// this value block's columns of E and of B in each such slot are zero tiles.
template <uint32_t Kt, uint32_t Vt, uint32_t VtFull, typename Accessor, typename DFB>
FORCE_INLINE void write_identity_slots(
    const Accessor& packed, DFB& zero_tile, Noc& noc, const uint32_t* row_bases, uint32_t slots, uint32_t value_block) {
    constexpr uint32_t row_stride = Kt + VtFull;
    const uint32_t first_column = value_block * Vt;

    zero_tile.reserve_back(1);
    const uint32_t tile_bytes = zero_tile.get_entry_size();
    noc.async_write_zeros(zero_tile, tile_bytes);
    noc.write_zeros_l1_barrier();
    for (uint32_t slot = 0; slot < slots; ++slot) {
        for (uint32_t row = 0; row < Kt; ++row) {
            const uint32_t row_page = row_bases[slot] + row * row_stride;
            for (uint32_t column = first_column; column < first_column + Vt; ++column) {
                noc.async_write(zero_tile, packed, tile_bytes, {}, {.page_id = row_page + column});
                noc.async_write(zero_tile, packed, tile_bytes, {}, {.page_id = row_page + Kt + column});
            }
        }
    }
    noc.async_write_barrier();
}

// The peers' segment and receiver count for the writer's multicast of the state update's inputs.
struct LatePeers {
    uint32_t x0;
    uint32_t y0;
    uint32_t x1;
    uint32_t y1;
    uint32_t receivers;
};

// Keep the writer's two state-update inputs one chunk ahead of the result it drains. Both input
// queues hold two chunks. The callback must also drain any split-head rows produced at the boundary
// before control returns here and the next chunk can reserve those input slots.
template <uint32_t Ct, uint32_t Kt, bool LateOnWriter, typename WriteOutput>
FORCE_INLINE void stream_chunk_outputs(
    Noc& noc,
    uint32_t head,
    uint32_t value_block,
    uint32_t num_chunks,
    uint32_t valid_chunks,
    const LatePeers& peers,
    const WriteOutput& write_output) {
    if (valid_chunks == 0) {
        return;
    }
    if constexpr (LateOnWriter) {
        // Value block 0 multicasts each chunk's k_dec_t and dl on this NoC, one chunk ahead of the output it
        // drains, while the reader multicasts the other inputs on its own.
        constexpr uint32_t key_chunk_tiles = Kt * Ct;
        DataflowBuffer k_decay_transposed(*dfb::get_token_if_present<"k_decay_transposed">());
        DataflowBuffer final_decay(*dfb::get_token_if_present<"final_decay">());
        const auto k_decay_transposed_accessor = TensorAccessor(tensor::k_decay_transposed);
        const auto final_decay_accessor = TensorAccessor(tensor::final_decay);
        Semaphore ready(sem::ready_late);
        Semaphore valid(sem::valid_late);
        const bool sender = value_block == 0;
        if (sender) {
            // set_multicast sources its payload from this local word; preset it to VALID once.
            valid.set(1);
        }
        const auto publish = [&](uint32_t chunk) {
            const uint32_t head_chunk = head * num_chunks + chunk;
            kda::SharedInput<decltype(k_decay_transposed)> inputs[2] = {
                {&k_decay_transposed,
                 key_chunk_tiles,
                 sender ? kda::stage_contiguous_tiles(
                              k_decay_transposed_accessor,
                              k_decay_transposed,
                              noc,
                              head_chunk * key_chunk_tiles,
                              key_chunk_tiles)
                        : 0},
                {&final_decay,
                 Kt,
                 sender ? kda::stage_contiguous_tiles(final_decay_accessor, final_decay, noc, head_chunk * Kt, Kt)
                        : 0}};
            if (sender) {
                kda::multicast_shared(
                    noc, inputs, ready, valid, peers.x0, peers.y0, peers.x1, peers.y1, peers.receivers);
            } else {
                kda::receive_shared(noc, inputs, ready, valid, peers.x0, peers.y0);
            }
        };
        publish(0);
        for (uint32_t chunk = 0; chunk < valid_chunks; ++chunk) {
            if (chunk + 1 < valid_chunks) {
                publish(chunk + 1);
            }
            write_output(chunk);
        }
        // Retire the multicast writes and ready increments before exit; dispatch re-initializes both semaphores
        // on every launch.
        if (sender) {
            noc.async_write_barrier();
        } else {
            noc.async_atomic_barrier();
        }
    } else {
        for (uint32_t chunk = 0; chunk < valid_chunks; ++chunk) {
            write_output(chunk);
        }
    }
}

// The two workers emit their chunk rows directly. Only the zero-seeded
// worker publishes transforms, so bring it the identity-seeded carry once
// per live segment. Both buffers hold exactly one FP32 K-by-V tile column.
// The receiver reserves that column before signaling, including on a restart.
template <uint32_t Tiles>
FORCE_INLINE void join_paths(Noc& noc, bool identity_path, uint32_t x, uint32_t y) {
    DataflowBuffer outgoing(dfb::unused_state);
    DataflowBuffer incoming(*dfb::get_token_if_present<"output_intermediate">());
    Semaphore ready(sem::pair_ready);
    Semaphore valid(sem::pair_valid);
    if (identity_path) {
        outgoing.wait_front(Tiles);
        ready.wait(1);
        ready.set(0);
        noc.async_write(
            outgoing,
            UnicastEndpoint{},
            Tiles * outgoing.get_entry_size(),
            {},
            {.noc_x = x, .noc_y = y, .addr = incoming.get_write_ptr()});
        noc.async_write_barrier();
        outgoing.pop_front(Tiles);
        valid.up(noc, x, y, 1);
    } else {
        incoming.reserve_back(Tiles);
        valid.set(0);
        ready.up(noc, x, y, 1);
        valid.wait(1);
        incoming.push_back(Tiles);
    }
    noc.async_atomic_barrier();
}

// The packed summary is [S, BH, K, K+V]: slot 0 holds head transforms and, with Tail, slot 1 holds tail transforms.
// Each row holds [E | B] (complement form, E = A - I): E at column 0 and B at column Kt of a (Kt + VtFull)-tile row.
template <
    uint32_t Ct,
    uint32_t Kt,
    uint32_t Vt,
    uint32_t VtFull,
    uint32_t BatchHeads,
    bool Tail,
    bool Init,
    bool EmitOutputs,
    uint32_t EmitBlockChunks,
    bool LateOnWriter,
    bool Parallel>
FORCE_INLINE void write_summary(
    uint32_t head,
    uint32_t worker,
    uint32_t pair_x,
    uint32_t pair_y,
    uint32_t group,
    uint32_t split_group,
    uint32_t split_in_group,
    bool local_split,
    uint32_t num_chunks,
    uint32_t valid_chunks,
    uint32_t reset_chunk,
    const LatePeers& peers) {
    const uint32_t value_block = Parallel ? worker / 2 : worker;
    const bool identity_path = Parallel && (worker & 1);
    const auto packed = TensorAccessor(tensor::output);
    DataflowBuffer full_a(dfb::output);
    DataflowBuffer full_b(dfb::final_state);
    DataflowBuffer split_head_a(dfb::summary_head_output);
    DataflowBuffer split_head_b(dfb::summary_head_state);
    Noc noc;

    constexpr uint32_t row_stride = Kt + VtFull;
    constexpr uint32_t slot_tiles = BatchHeads * Kt * row_stride;
    const uint32_t head_row_base = head * Kt * row_stride;
    const uint32_t tail_row_base = slot_tiles + head_row_base;
    const uint32_t a_column = value_block * Vt;
    const uint32_t b_column = Kt + value_block * Vt;

    // Compute publishes nothing for a group without a valid chunk; neither of its slots has a valid segment.
    const bool has_valid_chunk = valid_chunks != 0;
    const bool straddles = has_valid_chunk && local_split && split_in_group != 0 && group == split_group;
    const bool head_active = has_valid_chunk && (!local_split || group < split_group || straddles);
    const bool tail_active = has_valid_chunk && local_split && group >= split_group;

    if constexpr (EmitOutputs) {
        // Each chunk's [F(0) | F(I)] row pair as compute publishes it; the split head's rows follow the chunk before
        // the restart, as compute publishes them there (a straddling group's reset chunk is its split chunk).
        static_assert(Ct == 1, "one tile row per chunk");
        // A block's F(0) rows, then its F(I) rows (RecurrentChunkScanParams::emit_outputs).
        const auto terms = TensorAccessor(tensor::terms);
        DataflowBuffer chunk_pair(dfb::chunk_base);
        const uint32_t entry_size = chunk_pair.get_entry_size();
        const auto write_output = [&](uint32_t chunk) {
            const uint32_t row = head * num_chunks + chunk;
            const uint32_t zero_row = row / EmitBlockChunks * 2 * EmitBlockChunks + row % EmitBlockChunks;
            const uint32_t page = zero_row * VtFull + value_block * Vt;
            const uint32_t identity_page = page + EmitBlockChunks * VtFull;
            constexpr uint32_t columns = Parallel ? Vt : 2 * Vt;
            chunk_pair.wait_front(columns);
            for (uint32_t t = 0; t < columns; ++t) {
                const uint32_t base = (identity_path || t >= Vt) ? identity_page : page;
                noc.async_write(
                    chunk_pair, terms, entry_size, {.offset_bytes = t * entry_size}, {.page_id = base + t % Vt});
            }
            noc.async_writes_flushed();
            chunk_pair.pop_front(columns);
            if (straddles && chunk + 1 == reset_chunk) {
                if constexpr (Parallel) {
                    join_paths<Kt * Vt>(noc, identity_path, pair_x, pair_y);
                    if (identity_path) {
                        return;
                    }
                }
                write_value_slice<Kt, Vt, row_stride, 1>(packed, split_head_a, noc, head_row_base, a_column);
                write_value_slice<Kt, Vt, row_stride, 1>(packed, split_head_b, noc, head_row_base, b_column);
            }
        };
        stream_chunk_outputs<Ct, Kt, LateOnWriter>(noc, head, worker, num_chunks, valid_chunks, peers, write_output);
        if constexpr (Parallel) {
            if (has_valid_chunk) {
                join_paths<Kt * Vt>(noc, identity_path, pair_x, pair_y);
            }
            if (identity_path) {
                return;
            }
        }
    }

    // The emitting writer has already drained a straddling group's split head between its chunks.
    if (head_active && !(EmitOutputs && straddles)) {
        // Split-head buffers hold one tile-row each. Drain the same packets
        // compute publishes instead of waiting for a full matrix to fit.
        if (straddles) {
            write_value_slice<Kt, Vt, row_stride, 1>(packed, split_head_a, noc, head_row_base, a_column);
            write_value_slice<Kt, Vt, row_stride, 1>(packed, split_head_b, noc, head_row_base, b_column);
        } else {
            write_value_slice<Kt, Vt, row_stride, Kt>(packed, full_a, noc, head_row_base, a_column);
            write_value_slice<Kt, Vt, row_stride, Kt>(packed, full_b, noc, head_row_base, b_column);
        }
    }
    if (tail_active) {
        if constexpr (Tail) {
            write_value_slice<Kt, Vt, row_stride, Kt>(packed, full_a, noc, tail_row_base, a_column);
            write_value_slice<Kt, Vt, row_stride, Kt>(packed, full_b, noc, tail_row_base, b_column);
        } else {
            drain<Kt, Vt>(full_a);
            drain<Kt, Vt>(full_b);
        }
    }

    if constexpr (Init) {
        uint32_t identity_rows[2];
        uint32_t identity_slots = 0;
        if (!head_active) {
            identity_rows[identity_slots++] = head_row_base;
        }
        if (Tail && !tail_active) {
            identity_rows[identity_slots++] = tail_row_base;
        }
        if (identity_slots != 0) {
            DataflowBuffer zero_tile(dfb::zero_tile);
            write_identity_slots<Kt, Vt, VtFull>(packed, zero_tile, noc, identity_rows, identity_slots, value_block);
        }
    }

    if (EmitOutputs && has_valid_chunk) {
        // The last segment's transform in FP32, at this value block's columns of [BH, K, V]. Its write barrier also
        // completes the chunk rows' writes.
        DataflowBuffer final_e(dfb::final_e);
        DataflowBuffer final_b(dfb::final_b);
        const uint32_t state_row = head * Kt * VtFull;
        write_value_slice<Kt, Vt, VtFull, Kt>(TensorAccessor(tensor::final_e), final_e, noc, state_row, a_column);
        write_value_slice<Kt, Vt, VtFull, Kt>(
            TensorAccessor(tensor::final_b), final_b, noc, state_row, value_block * Vt);
    }
}

template <uint32_t Ct, uint32_t Kt, uint32_t Vt, uint32_t VtFull, uint32_t late_on_writer>
FORCE_INLINE void write_recurrent(
    uint32_t head,
    uint32_t value_block,
    uint32_t num_chunks,
    uint32_t valid_chunks,
    uint32_t final_head,
    const LatePeers& peers) {
    const auto output_accessor = TensorAccessor(tensor::output);
    const auto final_state_accessor = TensorAccessor(tensor::final_state);
    DataflowBuffer output(dfb::output);
    DataflowBuffer final_state(dfb::final_state);
    Noc noc;

    const auto write_output = [&](uint32_t chunk) {
        const uint32_t row_base = (head * num_chunks + chunk) * Ct * VtFull;
        write_value_slice<Ct, Vt, VtFull, Ct>(output_accessor, output, noc, row_base, value_block * Vt);
    };
    stream_chunk_outputs<Ct, Kt, late_on_writer != 0>(
        noc, head, value_block, num_chunks, valid_chunks, peers, write_output);
    // Preserve every valid group's state at its own index. Also publish the last
    // valid state in the final physical slot used by the layer's carry selection.
    if (final_head != head) {
        write_value_slice<Kt, Vt, VtFull, Kt, false>(
            final_state_accessor, final_state, noc, final_head * Kt * VtFull, value_block * Vt);
    }
    write_value_slice<Kt, Vt, VtFull, Kt>(final_state_accessor, final_state, noc, head * Kt * VtFull, value_block * Vt);
}

template <
    uint32_t Ct,
    uint32_t Kt,
    uint32_t Vt,
    uint32_t Vt_full,
    uint32_t batch_heads,
    uint32_t summary,
    uint32_t tail,
    uint32_t init,
    uint32_t emit_outputs,
    uint32_t parallel_paths,
    uint32_t emit_block_chunks,
    uint32_t late_on_writer,
    uint32_t has_actual_end>
TT_KERNEL void writer(
    uint32_t head,
    uint32_t value_block,
    uint32_t num_chunks,
    uint32_t group,
    uint32_t peer_x0,
    uint32_t peer_y0,
    uint32_t peer_x1,
    uint32_t peer_y1,
    uint32_t receivers,
    uint32_t pair_x,
    uint32_t pair_y) {
    kda_chronology::Topology topology{};
    uint32_t groups = 0;
    uint32_t valid_chunks = num_chunks;
    if constexpr (summary || has_actual_end) {
        DataflowBuffer chronology(*dfb::get_token_if_present<"chronology_writer">());
        chronology.wait_front(1);
        topology = kda_chronology::load(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chronology.get_read_ptr()));
        chronology.pop_front(1);
        groups = topology.local_rows / tt::constants::TILE_HEIGHT / num_chunks;
        valid_chunks = topology.valid_chunks(group, groups);
    }
    if constexpr (summary) {
        write_summary<
            Ct,
            Kt,
            Vt,
            Vt_full,
            batch_heads,
            tail != 0,
            init != 0,
            emit_outputs != 0,
            emit_block_chunks,
            late_on_writer != 0,
            parallel_paths != 0>(
            head,
            value_block,
            pair_x,
            pair_y,
            group,
            topology.split_group(groups),
            topology.split_in_group(groups),
            topology.has_valid_tail(),
            num_chunks,
            valid_chunks,
            topology.reset_chunk(group, groups),
            {peer_x0, peer_y0, peer_x1, peer_y1, receivers});
    } else {
        if (valid_chunks == 0) {
            return;
        }
        uint32_t final_head = head;
        if constexpr (has_actual_end) {
            if (group + 1 == topology.active_groups(groups)) {
                final_head = head - group + groups - 1;
            }
        }
        write_recurrent<Ct, Kt, Vt, Vt_full, late_on_writer>(
            head, value_block, num_chunks, valid_chunks, final_head, {peer_x0, peer_y0, peer_x1, peer_y1, receivers});
    }
}
