// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar: the 2.0 (id-free) and legacy (DFB-id) compute APIs must never be mixed in one kernel. Both share the legacy
// Dest sync (tile_regs_*), and both reprogram the same fixed per-engine buffer-descriptor slots: legacy from DFB
// metadata, 2.0 from the compile-time descriptor plus the operand base. A mix would leave one API's ops reading a slot
// the other reprogrammed.
//
// Each API's chokepoints claim the kernel with an assembler symbol and stop the build if the other API claimed it
// already, so a thread that uses both fails to build whichever API comes first. Only functions the kernel actually
// uses emit the claim (unused inline/template code emits nothing), and the claim itself emits no instructions or
// data. With -flto the check runs when the kernel is linked.
//   2.0:    the 2.0 unpack / pack hw_configure and every 2.0 unpack / pack op (experimental/2_0/llk_hw_configure.h);
//           on the SFPU thread, every 2.0 SFPU init (experimental/2_0/llk_sfpu.h).
//   legacy: the legacy unpack / pack hw_configure and reconfig_data_format, and the buffer-descriptor programming of
//           every unpack / pack init; on the SFPU thread, every SfpuOp init (api/compute/experimental/sfpu.h).
// The check is per thread: each thread is built as its own ELF, and .ifdef only sees symbols of the same assembler
// run. That holds because jit_build/build.cpp links with -flto-partition=one; with more partitions a mix could go
// unnoticed.
// Extended asm with empty operand lists: GCC treats non-empty basic asm as a memory clobber, which would make it reload
// state around every claim. `inline`: GCC counts the statement as minimum size when it decides what to inline (without
// it, each line of the string counts as an instruction).
#define LLK_COMPUTE_API_CLAIM(api, other)                                                        \
    asm volatile inline(".ifdef __compute_api_" #other                                           \
                        "\n.error \"Quasar: 2.0 and legacy compute APIs mixed in one kernel\"\n" \
                        ".endif\n.set __compute_api_" #api ", 1" ::)
