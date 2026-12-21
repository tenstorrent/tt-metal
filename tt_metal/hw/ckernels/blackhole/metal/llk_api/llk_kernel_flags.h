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
// hybrid routed expert merged compute kernels.
#ifndef LLK_SIZE_MODE
#define LLK_SIZE_MODE 0
#endif

// The chunk gated delta rule kernels, by the 32-CB, HiFi4, fp32 DEST match of llk_kernel_formats.h; use after the JIT
// descriptors (chlkc_descriptors.h).
#define LLK_SIZE_MODE_GDN (::ckernel::llk_32cb_hifi4_fp32(unpack_src_format, MATH_FIDELITY, DST_ACCUM_MODE))
// LLK_COPY_KERNEL_HINT: 1 in a program the unary factory lists: identity and bitcast, which copy tiles through, and hardswish,
// logsigmoid and lgamma, which do math in compute kernels of their own. The key does not say that the program copies tiles. It keeps
// main's code where a later step has another form (llk_copy_kernel.h adds the DEST mode and CB format conditions), and a reader may
// rely on this alone: a true key never selects a path that is valid for a copy only.
#ifndef LLK_COPY_KERNEL_HINT
#define LLK_COPY_KERNEL_HINT 0
#endif
// SDPA kernels whose program factory defines DHT_GRANULARITY (sdpa, joint, ring_distributed, ring_joint,
// exp_ring_joint, sliding_ring, sparse_ring, decode) keep the per tile srcA Z stride rewrite; the others (sparse_sdpa,
// sparse_sdpa_msa) skip it.
#if defined(DHT_GRANULARITY)
#define LLK_DATACOPY_SIZE_MODE true
#else
#define LLK_DATACOPY_SIZE_MODE LLK_SIZE_MODE
#endif

// A kernel with a 32-bit DEST and an Int32 or UInt32 CB. unpack_src_format lists every CB, and the control CBs of the
// unary work queue are UInt32, so a Float32 kernel on that path reads true: it keeps main's unpack, losing only the early poll.
#define LLK_U2D_INT_KERNEL (DST_ACCUM_MODE && ::ckernel::llk_int32_cbs(unpack_src_format))
// Unpack to dest takes main's per-tile handshake (the math RISC takes its own post back) at 16-bit DEST, in a size-mode
// or DHT_GRANULARITY kernel and in a kernel with an integer CB (Int32, UInt32, UInt16, UInt8, Int8). Any other 32-bit
// DEST kernel takes the handshake where the unpack thread takes the math post.
#define LLK_U2D_MAIN_HANDSHAKE (LLK_DATACOPY_SIZE_MODE || !DST_ACCUM_MODE || ::ckernel::llk_int_cbs(unpack_src_format))
