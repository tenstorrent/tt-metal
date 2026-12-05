// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split compute kernel — intentionally NOT attached to the program.
//
// op_design.md (Dataflow Strategy): g6_split is a pure page permutation with no
// compute kernel. Values never pass through unpack/math/pack, so NaN payloads,
// denormals and -0.0 survive bit for bit. The program descriptor therefore
// launches only the reader (NCRISC) and the writer (BRISC); this file exists only
// to complete the op's file layout and is a no-op if ever attached.

void kernel_main() {}
