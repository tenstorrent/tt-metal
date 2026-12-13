// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's matmul mcast_tail_reservation compute kernel (matmul/device/kernels/compute/): a blank
// compute kernel, so that the program reserves the multicast destination storage (its CB 0, `reserved`) on cores
// without output work. It runs nothing on any thread. The 1.0 file includes api/compute/blank.h, which only defines
// a MAIN macro no kernel uses; this one includes no compute API at all. Same CBs, compile-time and run-time args
// (none read) as the original, and no CB traffic, as there.

void kernel_main() {}
