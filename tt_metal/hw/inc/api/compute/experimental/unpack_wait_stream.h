// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common.h"

#if defined(ARCH_QUASAR)
#ifdef TRISC_UNPACK
#include "experimental/llk_wait_tiles_stream_api.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Experimental (Quasar): waits for num_tiles at the front of a dataflow buffer by holding the unpacker's instruction
 * stream only. The unpacks issued after this call wait until the tiles have arrived; the call itself returns at once.
 *
 * DataflowBuffer::wait_front also holds the unpack thread's RISC-V until every unpack issued before the wait has run,
 * so that the thread may read the entries itself: at every wait the unpackers run dry while the thread queues their
 * next instructions. Use this call instead where the thread reads nothing of the entries itself and every use of
 * them is an unpack issued after it, e.g. a wait for the next K tile of a matmul whose unpacks are queued ahead.
 * Pop with DataflowBuffer::pop_front as usual, after at least one unpack of the buffer.
 *
 * Unpack thread only; compiles to nothing on the others. This API is experimental and subject to change.
 *
 * Return value: None
 *
 * | Argument  | Description                                       | Type     | Valid Range               | Required |
 * |-----------|---------------------------------------------------|----------|---------------------------|----------|
 * | dfb_id    | The identifier of the dataflow buffer             | uint32_t | 0 to 31                   | True     |
 * | num_tiles | The tiles to wait for, as DataflowBuffer::wait_front | uint32_t | Up to the buffer's share | True     |
 */
// clang-format on
ALWI void unpack_wait_front_stream(uint32_t dfb_id, uint32_t num_tiles) {
    UNPACK((llk_wait_tiles_stream(dfb_id, num_tiles)));
}

}  // namespace ckernel
#endif  // ARCH_QUASAR
