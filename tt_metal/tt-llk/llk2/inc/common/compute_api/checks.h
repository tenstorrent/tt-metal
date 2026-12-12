// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// One static_assert per Accepts part, so a rejected call names what is wrong.

#include "resolver/resolver.h"

#define LLK2_CHECK_ACCEPTS(OP, ok)                                                                              \
    static_assert((ok).storage, OP ": an operand is in the wrong storage (L1 or Dest)");                        \
    static_assert((ok).tiles, OP ": only 32x32 tiles are ported");                                              \
    static_assert((ok).shapes, OP ": the operands' tile grids do not match");                                   \
    static_assert((ok).layout, OP ": an operand's layout (window, strides, row-major) is not supported");       \
    static_assert((ok).formats, OP ": this format (or format pair) is not supported");                          \
    static_assert((ok).modifiers, OP ": a modifier is not supported");                                          \
    static_assert((ok).dest_mode, OP ": the Dest format does not fit the kernel's Dest mode (LLK2_DEST_FP32)"); \
    static_assert((ok).runtime, OP ": a run-time size is not supported here")
