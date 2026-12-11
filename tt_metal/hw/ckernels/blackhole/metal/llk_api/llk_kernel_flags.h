// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "llk_kernel_formats.h"

// Kernel-kind flags of the Blackhole compute API. A program factory states a fact about its kernel with a define in the compute
// kernel's defines; this header is the one place that reads them and gives each a default. A kernel that sets none (a model or
// custom op outside ttnn) compiles main's code.

// LLK_SIZE_MODE: 1 in a program that sits near the kernel config buffer limit, which then keeps main's code size. Set by the
// factories of ring_joint_sdpa and sliding_ring_sdpa (every program of both), chunk_gdn_prep, chunk_gated_delta_rule and the
// hybrid routed expert merged compute kernels. The margins by which each program clears the limit are in the description of
// the PR that adds this header.
#ifndef LLK_SIZE_MODE
#define LLK_SIZE_MODE 0
#endif

// The chunk gated delta rule kernels, by the 32-CB, HiFi4, fp32 DEST match of llk_kernel_formats.h. Still read by the matmul
// API until its readers take the explicit define; use after the JIT descriptors (chlkc_descriptors.h).
#define LLK_SIZE_MODE_GDN (::ckernel::llk_32cb_hifi4_fp32(unpack_src_format, MATH_FIDELITY, DST_ACCUM_MODE))
