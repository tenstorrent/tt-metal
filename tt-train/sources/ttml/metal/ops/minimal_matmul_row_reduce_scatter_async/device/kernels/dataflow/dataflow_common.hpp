// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "tt-train/sources/ttml/metal/ops/minimal_matmul_row_reduce_scatter_async/device/kernels/minimal_matmul_row_reduce_scatter_async_utils.hpp"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/matmul_dataflow_common.hpp"

// A core's piece of every stripe: rows [m_off, m_off + m_width) inside the stripe by columns [n_off, n_off + n_width).
struct CorePiece {
    uint32_t m_off = 0;
    uint32_t m_width = 0;
    uint32_t n_off = 0;
    uint32_t n_width = 0;
};

// The output tiles of one block, as rows and columns of the whole [M, N] product.
struct BlockRegion {
    uint32_t row0 = 0;
    uint32_t rows = 0;
    uint32_t col0 = 0;
    uint32_t cols = 0;
    bool empty() const {
        return rows == 0 || cols == 0;
    }
};

// Block (mb, nb) of a core's piece of `stripe`. The M blocks are cut from the widest m piece and clipped to the core's
// own, so a narrower piece ends with shorter or empty blocks. The N blocks split the core's own columns evenly.
template <uint32_t stripe_tiles, uint32_t m_piece_tiles, uint32_t M_blocks, uint32_t N_blocks>
inline BlockRegion block_region(uint32_t stripe, uint32_t mb, uint32_t nb, const CorePiece& piece) {
    const mmrs::Span m = mmrs::clip(mmrs::balanced_span(mb, m_piece_tiles, M_blocks), piece.m_width);
    const mmrs::Span n = mmrs::n_block(nb, piece.n_width, N_blocks);
    return {(stripe * stripe_tiles) + piece.m_off + m.start, m.size, piece.n_off + n.start, n.size};
}

// Reads `rows` rows of an in0 block ([M, K] tiles, a row after the other) for one K block. With transpose_a the tiles
// come from a [K, M] tensor and are still transposed inside.
template <uint32_t K_block_tiles, bool transpose_a, typename Accessor>
inline void read_in0_block(
    const Accessor& input,
    uint32_t cb_id,
    uint32_t tile_bytes,
    uint32_t M_tiles,
    uint32_t K_tiles,
    uint32_t k_start,
    uint32_t row0,
    uint32_t rows) {
    Noc noc;
    CircularBuffer cb(cb_id);
    const uint32_t base = cb.get_write_ptr();
    for (uint32_t m = 0; m < rows; m++) {
        uint32_t ptr = base + (m * K_block_tiles * tile_bytes);
        for (uint32_t i = 0; i < K_block_tiles; i++, ptr += tile_bytes) {
            const uint32_t k = k_start + i;
            if (k >= K_tiles) {  // K padding
                fill_zeros_async(noc, cb, tile_bytes, ptr - base);
            } else {
                noc.async_read(
                    input,
                    CoreLocalMem<uint32_t>(ptr),
                    tile_bytes,
                    {.page_id = mmrs::input_page<transpose_a>(row0 + m, k, M_tiles, K_tiles)},
                    {});
            }
        }
    }
    noc.async_read_barrier();
    noc.write_zeros_l1_barrier();
}

// Reads `cols` columns of an in1 block ([K, N] tiles, a K row after the other) for one K block. With transpose_b the
// tiles come from an [N, K] tensor and are still transposed inside.
template <uint32_t K_block_tiles, uint32_t N_block_tiles, bool transpose_b, typename Accessor>
inline void read_in1_block(
    const Accessor& weight,
    uint32_t cb_id,
    uint32_t tile_bytes,
    uint32_t K_tiles,
    uint32_t N_tiles,
    uint32_t k_start,
    uint32_t col0,
    uint32_t cols) {
    Noc noc;
    CircularBuffer cb(cb_id);
    const uint32_t base = cb.get_write_ptr();
    for (uint32_t i = 0; i < K_block_tiles; i++) {
        const uint32_t k = k_start + i;
        uint32_t ptr = base + (i * N_block_tiles * tile_bytes);
        for (uint32_t j = 0; j < cols; j++, ptr += tile_bytes) {
            if (k >= K_tiles) {  // K padding
                fill_zeros_async(noc, cb, tile_bytes, ptr - base);
            } else {
                noc.async_read(
                    weight,
                    CoreLocalMem<uint32_t>(ptr),
                    tile_bytes,
                    {.page_id = mmrs::weight_page<transpose_b>(col0 + j, k, K_tiles, N_tiles)},
                    {});
            }
        }
    }
    noc.async_read_barrier();
    noc.write_zeros_l1_barrier();
}

// Writes a block's region from the output CB to `dst`, a tensor whose first row is row `first_row` of the product: the
// output tensor holds the device's own stripe, the persistent buffer holds the whole product. granular waits for and
// frees one row at a time - it's used for the last block, where nothing else overlaps the write.
template <uint32_t M_block_tiles, uint32_t N_block_tiles, bool granular, typename Accessor>
inline void write_block(
    const Accessor& dst,
    uint32_t cb_out_id,
    uint32_t tile_bytes,
    uint32_t N_tiles,
    uint32_t first_row,
    const BlockRegion& region) {
    Noc noc;
    CircularBuffer cb_out(cb_out_id);
    if constexpr (!granular) {
        cb_out.wait_front(M_block_tiles * N_block_tiles);
    }
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        if constexpr (granular) {
            cb_out.wait_front(N_block_tiles);
        }
        if (m < region.rows) {
            const uint32_t row_ptr =
                granular ? cb_out.get_read_ptr() : cb_out.get_read_ptr() + (m * N_block_tiles * tile_bytes);
            const uint32_t page = ((region.row0 + m - first_row) * N_tiles) + region.col0;
            for (uint32_t j = 0; j < region.cols; j++) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(row_ptr + (j * tile_bytes)), dst, tile_bytes, {}, {.page_id = page + j});
            }
        }
        if constexpr (granular) {
            noc.async_writes_flushed();
            cb_out.pop_front(N_block_tiles);
        }
    }
    if constexpr (!granular) {
        noc.async_writes_flushed();
        cb_out.pop_front(M_block_tiles * N_block_tiles);
    }
}

// Reads the running sum that landed for a block from the persistent buffer into the CB compute adds it from. The CB
// gets a whole block even when the region is short or empty: compute takes one per block.
template <uint32_t M_block_tiles, uint32_t N_block_tiles, typename Accessor>
inline void read_incoming_block(
    const Accessor& buffer, uint32_t cb_id, uint32_t tile_bytes, uint32_t N_tiles, const BlockRegion& region) {
    Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(M_block_tiles * N_block_tiles);
    const uint32_t base = cb.get_write_ptr();
    for (uint32_t m = 0; m < region.rows; m++) {
        const uint32_t page = ((region.row0 + m) * N_tiles) + region.col0;
        uint32_t ptr = base + (m * N_block_tiles * tile_bytes);
        for (uint32_t j = 0; j < region.cols; j++, ptr += tile_bytes) {
            noc.async_read(buffer, CoreLocalMem<uint32_t>(ptr), tile_bytes, {.page_id = page + j}, {});
        }
    }
    noc.async_read_barrier();
    cb.push_back(M_block_tiles * N_block_tiles);
}

// What the output writer knows about the ring. The arrays are per direction.
struct RingWriterArgs {
    uint32_t ring_index = 0;
    uint32_t defer_write_k_block = 0;  // the K block of the next block at which a finished block is dealt with
    uint32_t landed_sem_addr[2] = {};  // global semaphore: running sums that have landed here for this core
    uint32_t sender_noc_x[2] = {};     // this core's sender
    uint32_t sender_noc_y[2] = {};
    uint32_t go_sem_addr[2] = {};     // the sender writes the address of this core's ProducerRecord here
    uint32_t taken_sem_addr[2] = {};  // L1 staging: blocks the sender has read out of our output CB
};

// The output side of a core's data mover. A finished block is not written at once: compute packs its output during
// the next block, so the writer keeps the block's region and deals with it at defer_write_k_block of that next block.
// Blocks of the last ring step are the device's own stripe and go to the output tensor. Earlier ones are running sums
// for the next device and are staged for the core's sender of their direction:
//   in DRAM: the block is written to our persistent buffer and the sender reads it back from there;
//   in L1 (stage_in_l1): the block stays in the output CB, the sender reads it from there over the NOC, and it is
//                        popped once the sender has taken it.
// Either way the sender learns of the block through the core's ready counter in the sender's L1.
template <
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t ring_size,
    uint32_t stripe_tiles,
    bool stage_in_l1,
    typename OutAccessor,
    typename BufferAccessor>
class RingWriter {
public:
    RingWriter(
        const OutAccessor& out,
        const BufferAccessor& buffer,
        uint32_t tile_bytes,
        uint32_t N_tiles,
        const RingWriterArgs& args) :
        out_(out),
        buffer_(buffer),
        tile_bytes_(tile_bytes),
        N_tiles_(N_tiles),
        args_(args),
        out_base_(CircularBuffer(kOutCb).get_read_ptr()) {
    }

    // Every K block: tell the senders about blocks staged since the last time and, at this core's K block, deal with
    // the block that finished before the current one.
    void at_k_block(uint32_t k_block) {
        signal_ready();
        if (deferred_.pending && k_block == args_.defer_write_k_block) {
            write_deferred();
        }
    }

    // At a block's last K block: from the second ring step on, wait for the previous device's running sum of this
    // block to land and read it in for compute to add.
    void fetch_incoming(uint32_t step, uint32_t dir, const BlockRegion& region) {
        signal_ready();
        if (step == 0) {
            return;
        }
        if (!region.empty()) {  // nothing is sent for an empty block
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args_.landed_sem_addr[dir]), ++consumed_[dir]);
        }
        read_incoming_block<M_block_tiles, N_block_tiles>(buffer_, kIncomingCb, tile_bytes_, N_tiles_, region);
    }

    // A block's inputs are through. The call's last block is written out right away, row by row as compute packs it.
    // Any other block waits for its K block of the next one.
    void end_block(uint32_t step, uint32_t dir, const BlockRegion& region, bool last) {
        if (last) {
            release_held();
            write_block<M_block_tiles, N_block_tiles, true>(
                out_, kOutCb, tile_bytes_, N_tiles_, own_first_row(), region);
            return;
        }
        deferred_ = {.region = region, .dir = dir, .staged = step + 1 < ring_size, .pending = true};
    }

    // End of the call: nothing stays deferred, unsignalled or held, and the semaphores are left as the next call
    // expects them.
    void finish() {
        if (deferred_.pending) {
            write_deferred();
        }
        Noc noc;
        noc.async_write_barrier();
        signal_ready();
        release_held();
        for (uint32_t dir = 0; dir < 2; dir++) {
            // Subtract only this call's counts: a neighbour already in the next call may have bumped these too.
            if (consumed_[dir] > 0) {
                noc_semaphore_inc(get_noc_addr(args_.landed_sem_addr[dir]), -consumed_[dir]);
            }
            if constexpr (stage_in_l1) {  // every held block has been taken, the next call counts from 0
                noc_semaphore_set(taken_sem(dir), 0);
            }
        }
    }

private:
    static constexpr uint32_t kOutCb = tt::CBIndex::c_2;
    static constexpr uint32_t kIncomingCb = tt::CBIndex::c_5;

    // A finished block that waits for its K block.
    struct Deferred {
        BlockRegion region;
        uint32_t dir = 0;
        bool staged = false;  // a running sum for the sender (otherwise our own stripe, for the output tensor).
        bool pending = false;
    };

    // The block that waits in the output CB for the sender (L1 staging).
    struct Held {
        uint32_t dir = 0;
        bool sent = false;  // false: the block is empty and the sender skips it
        bool active = false;
    };

    uint32_t own_first_row() const {
        return args_.ring_index * stripe_tiles;
    }

    volatile tt_l1_ptr uint32_t* taken_sem(uint32_t dir) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args_.taken_sem_addr[dir]);
    }

    // Frees the held block's place in the output CB once the sender has read the block.
    void release_held() {
        if (!held_.active) {
            return;
        }
        if (held_.sent) {
            noc_semaphore_wait_min(taken_sem(held_.dir), ++taken_[held_.dir]);
        }
        CircularBuffer(kOutCb).pop_front(M_block_tiles * N_block_tiles);
        held_.active = false;
    }

    void write_deferred() {
        release_held();  // one block is held at a time
        if (deferred_.staged) {
            if constexpr (stage_in_l1) {
                // The block stays where compute packed it.
                CircularBuffer(kOutCb).wait_front(M_block_tiles * N_block_tiles);
                held_ = {.dir = deferred_.dir, .sent = !deferred_.region.empty(), .active = true};
            } else {
                write_block<M_block_tiles, N_block_tiles, false>(
                    buffer_, kOutCb, tile_bytes_, N_tiles_, 0, deferred_.region);
            }
            unsignalled_[deferred_.dir]++;
        } else {
            write_block<M_block_tiles, N_block_tiles, false>(
                out_, kOutCb, tile_bytes_, N_tiles_, own_first_row(), deferred_.region);
        }
        deferred_.pending = false;
    }

    // Tells the senders about the blocks staged since the last time by bumping this core's ready counter in their L1.
    // The write barrier comes first: a block staged in DRAM must have landed before its sender reads it back.
    void signal_ready() {
        if (unsignalled_[0] == 0 && unsignalled_[1] == 0) {
            return;
        }
        Noc noc;
        noc.async_write_barrier();
        for (uint32_t dir = 0; dir < 2; dir++) {
            if (unsignalled_[dir] == 0) {
                continue;
            }
            if (ready_addr_[dir] == 0) {
                // The first block for this sender: wait until it has published where our record is in its L1.
                auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args_.go_sem_addr[dir]);
                noc_semaphore_wait_min(go, 1);
                ready_addr_[dir] = *go;
                if constexpr (stage_in_l1) {  // tell it where our output CB is
                    noc_inline_dw_write(
                        get_noc_addr(
                            args_.sender_noc_x[dir],
                            args_.sender_noc_y[dir],
                            ready_addr_[dir] + offsetof(mmrs::ProducerRecord, out_base)),
                        out_base_);
                }
            }
            noc_semaphore_inc(
                get_noc_addr(args_.sender_noc_x[dir], args_.sender_noc_y[dir], ready_addr_[dir]), unsignalled_[dir]);
            unsignalled_[dir] = 0;
        }
    }

    const OutAccessor& out_;
    const BufferAccessor& buffer_;
    uint32_t tile_bytes_;
    uint32_t N_tiles_;
    RingWriterArgs args_;
    uint32_t out_base_;  // where the output CB starts
    Deferred deferred_;
    Held held_;
    // Per direction.
    uint32_t taken_[2] = {};        // held blocks the sender has taken so far
    uint32_t consumed_[2] = {};     // running sums read in so far
    uint32_t unsignalled_[2] = {};  // blocks staged since the last signal_ready
    uint32_t ready_addr_[2] = {};   // our ProducerRecord in the sender's L1; 0 until the sender has published it
};
