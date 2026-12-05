// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk compute kernel — intentionally NOT attached to the program.
//
// op_design.md: g6_chunk is a pure page permutation with no compute kernel. Values never
// pass through unpack/math/pack, so NaN payloads, denormals and -0.0 survive bit for bit
// (spec rule 4). The descriptor launches only the reader (NCRISC) and writer (BRISC);
// this file exists only to complete the requested file layout.

void kernel_main() {}
