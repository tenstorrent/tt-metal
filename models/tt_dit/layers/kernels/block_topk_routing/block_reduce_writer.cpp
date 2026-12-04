// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_reduce writer: the pool phase alone (block_pool_writer.cpp), both outputs local to the device: the host passes
// NBGT = NBPT, ring index 0 and no senders.
//
// Named compile-time arg, compile-time args and common runtime args: the pool writer's.

#include "block_pool_writer.cpp"

void kernel_main() { block_pool::write<0>(0); }
