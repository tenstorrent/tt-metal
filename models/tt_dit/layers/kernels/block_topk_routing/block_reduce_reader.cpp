// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_reduce reader: the pool phase alone (block_pool_reader.cpp), for the reduce modes whose reduced K is gathered
// by a separate op. The program has no senders; the unit queue (block_pool_queue.cpp, own_page) runs on the last core.
//
// Named compile-time arg, compile-time args and common runtime args: the pool reader's.

#include "block_pool_reader.cpp"

void kernel_main() { block_pool::read<0>(0); }
