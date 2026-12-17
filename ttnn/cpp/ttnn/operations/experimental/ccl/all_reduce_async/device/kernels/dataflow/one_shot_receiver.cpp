// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// all_reduce_async one_shot: output cores. See create_one_shot_descriptor in the program factory.
//   owner  (this device owns the core's slice): copy the local partial into reduction-buffer slot my_chip, wait for
//          the ring_size - 1 remote reduce-scatter increments, hand the ring_size slots to the reduction kernel (the
//          default path's operand layout), and once the reduced chunk is packed into the output shard, tell this
//          core's link senders (one per direction) that they can multicast it.
//   gather (a peer owns the slice): wait for the owner's all-gather increment (its chunk has landed in the output).
// Both reset the caller's global semaphore to 0 afterwards, as the default path does.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include <cstdint>
#include <optional>

constexpr bool fuse_residual = get_arg(args::fuse_residual) != 0;
constexpr uint32_t num_residual_tiles = get_arg(args::num_residual_tiles);
constexpr uint32_t chunk_tiles = get_arg(args::chunk_tiles);
constexpr uint32_t in_page_size = get_arg(args::in_page_size);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t num_senders = get_arg(args::num_senders);

constexpr uint32_t kRoleNone = 0;
constexpr uint32_t kRoleOwner = 2;

void kernel_main() {
    const uint32_t role = get_arg(args::role);
    if (role == kRoleNone) {
        return;
    }
    const uint32_t wait_value = get_arg(args::wait_value);
    // Device 2.0 migration: legacy primitive retained: the semaphore is a GlobalSemaphore address.
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(GlobalSemaphore(global_sem::semaphore).address());

    if (role != kRoleOwner) {
        noc_semaphore_wait(sem, wait_value);
        noc_semaphore_set(sem, 0);
        return;
    }

    const uint32_t my_chip = get_arg(args::my_chip);
    const auto sender_xy = get_arg(args::sender_xy);  // per sender of this core's link: (noc x << 16 | y)
    // The varargs hold the input segments: num_segs, then (input shard id, first tile, tiles) per segment.
    uint32_t arg_idx = 0;
    const uint32_t num_segs = get_vararg(arg_idx++);

    Noc noc;
    DataflowBuffer cb(dfb::reduction);
    DataflowBuffer cb_out(dfb::out);
    std::optional<DataflowBufferAnyPattern> cb_res;
    Semaphore ag_ready(sem::ag_ready);
    const auto in_tensor = TensorAccessor(tensor::input);
    const ShardView in_shards(in_tensor);

    if constexpr (fuse_residual) {
        // The residual shard is resident in L1 (DFB borrowed from the residual tensor): just publish it.
        cb_res.emplace(*dfb::get_token_if_present<"residual">());
        cb_res->push_back(num_residual_tiles);
    }

    // Local contribution -> slot my_chip (remote devices fill the other slots).
    // Each segment is (input shard id, first tile in that input shard, tiles).
    uint32_t dst_offset = my_chip * chunk_tiles * in_page_size;
    for (uint32_t s = 0; s < num_segs; s++) {
        const uint32_t shard_id = get_vararg(arg_idx++);
        const uint32_t first_tile = get_vararg(arg_idx++);
        const uint32_t tiles = get_vararg(arg_idx++);
        noc.async_read(
            in_shards,
            cb,
            tiles * in_page_size,
            {.shard_id = shard_id, .offset_bytes = first_tile * in_page_size},
            {.offset_bytes = dst_offset});
        dst_offset += tiles * in_page_size;
    }
    noc.async_read_barrier();

    noc_semaphore_wait(sem, wait_value);
    noc_semaphore_set(sem, 0);

    cb.push_back(ring_size * chunk_tiles);

    // Reduced chunk packed into this core's output shard -> this link's senders may multicast it.
    cb_out.wait_front(chunk_tiles);
    for (uint32_t i = 0; i < num_senders; i++) {
        ag_ready.up(noc, sender_xy[i] >> 16, sender_xy[i] & 0xFFFF, 1);
    }
    noc.async_atomic_barrier();
}
