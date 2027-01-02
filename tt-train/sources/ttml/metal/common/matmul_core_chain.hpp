// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Chain hand-over of the matmuls fused with a CCL (all_gather_minimal_matmul_outer_dim_async and
// minimal_matmul_row_reduce_scatter_async), for their dm_in0.cpp and dm_in1.cpp kernels. An operand's blocks travel
// down a chain of cores. A core with room for a block clears its receiver semaphore and raises the previous core's
// sender semaphore; the previous core then writes the block into this core's CB, which sits at the same address on
// both, and copies VALID into this core's receiver semaphore.

#pragma once

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"

// A chain's semaphores. Every core of the chain has its own copy of each.
struct ChainSemaphores {
    uint32_t sender;     // counts the next core's requests for a block
    uint32_t receiver;   // VALID once a block has landed here
    uint32_t valid = 0;  // holds VALID, which relay_unicast copies into the next core's receiver semaphore
};

// Where a core's blocks of one operand come in: their CB and the previous core of the chain.
class ChainInput {
public:
    ChainInput(
        uint32_t cb_id,
        uint32_t block_tiles,
        const ChainSemaphores& semaphores,
        uint32_t prev_noc_x,
        uint32_t prev_noc_y) :
        cb_(cb_id),
        block_tiles_(block_tiles),
        sender_(semaphores.sender),
        receiver_(semaphores.receiver),
        prev_noc_x_(prev_noc_x),
        prev_noc_y_(prev_noc_y) {
    }

    uint32_t reserve_block() {
        cb_.reserve_back(block_tiles_);
        return cb_.get_write_ptr();
    }

    void request_block() {
        receiver_.set(INVALID);
        sender_.up(noc_, prev_noc_x_, prev_noc_y_, 1);
    }

    void wait_for_block() const {
        receiver_.wait(VALID);
    }

    void push_block() {
        cb_.push_back(block_tiles_);
    }

protected:
    Noc noc_;
    CircularBuffer cb_;
    uint32_t block_tiles_;
    Semaphore<> sender_;
    Semaphore<> receiver_;
    uint32_t prev_noc_x_;
    uint32_t prev_noc_y_;
};

// A core's neighbours in a chain, in the order the factory writes them into the runtime args.
struct ChainNeighbours {
    uint32_t is_sink;     // last core of the chain: nothing to forward
    uint32_t next_noc_x;  // next core in the chain
    uint32_t next_noc_y;
    uint32_t prev_noc_x;  // previous core, which feeds us
    uint32_t prev_noc_y;

    // Reads them from `argidx` on and moves it past them.
    explicit ChainNeighbours(uint32_t& argidx) :
        is_sink(get_arg_val<uint32_t>(argidx++)),
        next_noc_x(get_arg_val<uint32_t>(argidx++)),
        next_noc_y(get_arg_val<uint32_t>(argidx++)),
        prev_noc_x(get_arg_val<uint32_t>(argidx++)),
        prev_noc_y(get_arg_val<uint32_t>(argidx++)) {
    }
};

// A core's link of the chain its data mover runs: the input side and the hand-over to the next core.
class ChainLink : public ChainInput {
public:
    ChainLink(
        uint32_t cb_id, uint32_t block_tiles, const ChainSemaphores& semaphores, const ChainNeighbours& neighbours) :
        ChainInput(cb_id, block_tiles, semaphores, neighbours.prev_noc_x, neighbours.prev_noc_y),
        valid_(semaphores.valid),
        next_noc_x_(neighbours.next_noc_x),
        next_noc_y_(neighbours.next_noc_y),
        is_sink_(neighbours.is_sink != 0) {
        valid_.set(VALID);
    }

    bool is_sink() const {
        return is_sink_;
    }

    void wait_for_room() {
        sender_.wait(1);
        sender_.set(0);
    }

    void forward(uint32_t src, uint32_t dst, uint32_t bytes) const {
        noc_.async_write(
            CoreLocalMem<uint32_t>(src),
            UnicastEndpoint{},
            bytes,
            {},
            {.noc_x = next_noc_x_, .noc_y = next_noc_y_, .addr = dst});
    }

    // Marks the forwarded block valid for the next core. The block must leave before its valid flag.
    void mark_valid() {
        noc_.async_writes_flushed();
        valid_.relay_unicast(noc_, receiver_, next_noc_x_, next_noc_y_);
    }

private:
    Semaphore<> valid_;
    uint32_t next_noc_x_;
    uint32_t next_noc_y_;
    bool is_sink_;
};
