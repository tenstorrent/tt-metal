// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_buffer.h"
#ifdef COMPILE_FOR_TRISC
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#else
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "tp_clock.hpp"
#endif

namespace ink {
#ifdef COMPILE_FOR_TRISC
using namespace ckernel;
// Four ranks in fixed order. Copy directly to FP32 DST to avoid the FPU's
// reduced precision on elementwise source operands. Output stays FP32.
inline void fabric_reduce() {
    DataflowBuffer inputs(4), result(17);
    inputs.wait_front(4);
    tile_regs_acquire();
    reconfig_data_format_srca(4);
    copy_init(4);
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(4, i, i);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    inputs.pop_front(4);
    result.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(17);
    pack_tile(0, 17);
    tile_regs_release();
    result.push_back(1);
}
#else
// The six words starting at arg are Fabric.worker_args(rank, tile_index).
// Only valid tile rows travel. The sampler uses contiguous records for 2, 4 and 8.
inline uint32_t phase_offset(uint32_t phase, uint32_t bytes) {
#ifdef INK_TP_PHASES
    return phase * 4 * 36 * bytes;
#else
    return 0;
#endif
}
inline void fabric_writer(uint32_t arg, uint32_t phase = 0) {
    const Noc noc;
    const auto x = get_arg_val<uint32_t>(arg), y = get_arg_val<uint32_t>(arg + 1);
    const auto slot = get_arg_val<uint32_t>(arg + 2), rank = get_arg_val<uint32_t>(arg + 3);
    const auto bytes = get_arg_val<uint32_t>(arg + 4);
    Semaphore<> submit(3);
    DataflowBuffer src(16);
    src.wait_front(1);
    tp_clock(phase, 3);
    submit.wait_min(1);
    const uint32_t addr = submit.value() + phase_offset(phase, bytes) + (rank * 36 + slot) * bytes;
#ifdef INK_HALF_FACES
    const uint32_t half = bytes / 2;
    noc.async_write(src, UnicastEndpoint{}, half, {}, {.noc_x = x, .noc_y = y, .addr = addr});
    noc.async_write(
        src, UnicastEndpoint{}, half, {.offset_bytes = 1024}, {.noc_x = x, .noc_y = y, .addr = addr + half});
#else
    if (bytes == 128) {
        // A tile's first row is split between two 16x16 faces.
        noc.async_write(src, UnicastEndpoint{}, 64, {}, {.noc_x = x, .noc_y = y, .addr = addr});
        noc.async_write(
            src, UnicastEndpoint{}, 64, {.offset_bytes = 1024}, {.noc_x = x, .noc_y = y, .addr = addr + 64});
    } else {
        noc.async_write(src, UnicastEndpoint{}, bytes, {}, {.noc_x = x, .noc_y = y, .addr = addr});
    }
#endif
#ifdef INK_TP_LOCAL
    // CB4 has exactly four tiles. The producer wraps to the same
    // address each phase and depends on the preceding convolution.
    // Complete this local copy before publishing to the transport.
    const auto saved = DataflowBuffer(4).get_write_ptr() + rank * 4096;
    auto copy = [&](unsigned offset, unsigned n) {
        noc_async_write(src.get_read_ptr() + offset, get_noc_addr(saved + offset), n);
    };
    if (bytes < 2048) {
        copy(0, bytes / 2);
        copy(1024, bytes / 2);
    } else {
        copy(0, bytes);
    }
#endif
    noc.async_write_barrier();
    src.pop_front(1);
    submit.up(noc, x, y, 1);
    noc.async_atomic_barrier();
    tp_clock(phase, 4);
}

inline void fabric_reader(uint32_t arg, uint32_t phase) {
    const Noc noc;
    const auto x = get_arg_val<uint32_t>(arg), y = get_arg_val<uint32_t>(arg + 1);
    const auto slot = get_arg_val<uint32_t>(arg + 2), bytes = get_arg_val<uint32_t>(arg + 4);
    Semaphore<> submit(3), ready(4);
    DataflowBuffer dst(4);
    dst.reserve_back(4);
    tp_clock(phase, 0);
#if defined(INK_TP_EARLY) || defined(INK_TP_LATE)
    ready.wait_min(1);
    tp_clock(phase, 1);
    const uint32_t local = get_arg_val<uint32_t>(arg + 3);
#else
    ready.wait(1);
    tp_clock(phase, 1);
    ready.set(0);
#endif
    const auto scratch = submit.value() + phase_offset(phase, bytes);
#if defined(INK_TP_EARLY) || defined(INK_TP_LATE)
    for (uint32_t i = 0; i < 4; ++i) {
        // Read the local copy and both one-hop arrivals before the
        // diagonal. Always deposit into the original rank order.
        if (i == 3) {
            ready.wait_min(2);
            ready.set(0);
        }
        const uint32_t rank = local ^ (i ^ (i >> 1));
#else
    for (uint32_t rank = 0; rank < 4; ++rank) {
#endif
#ifdef INK_TP_LOCAL
        if (rank == get_arg_val<uint32_t>(arg + 3)) {
            continue;
        }
#endif
        const uint32_t addr = scratch + (rank * 36 + slot) * bytes;
        const uint32_t offset = rank * 4096;
#ifdef INK_HALF_FACES
        const uint32_t half = bytes / 2;
        noc.async_read(UnicastEndpoint{}, dst, half, {.noc_x = x, .noc_y = y, .addr = addr}, {.offset_bytes = offset});
        noc.async_read(
            UnicastEndpoint{},
            dst,
            half,
            {.noc_x = x, .noc_y = y, .addr = addr + half},
            {.offset_bytes = offset + 1024});
#else
        if (bytes == 128) {
            noc.async_read(
                UnicastEndpoint{}, dst, 64, {.noc_x = x, .noc_y = y, .addr = addr}, {.offset_bytes = offset});
            noc.async_read(
                UnicastEndpoint{},
                dst,
                64,
                {.noc_x = x, .noc_y = y, .addr = addr + 64},
                {.offset_bytes = offset + 1024});
        } else {
            noc.async_read(
                UnicastEndpoint{}, dst, bytes, {.noc_x = x, .noc_y = y, .addr = addr}, {.offset_bytes = offset});
        }
#endif
    }
    noc.async_read_barrier();
    tp_clock(phase, 2);
    if (phase + 1 == get_arg_val<uint32_t>(arg + 5)) {
        submit.set(0);
    }
    dst.push_back(4);
}
#endif
}  // namespace ink
