// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// GCL4 (C8, DESIGN.md GCL4 section): tt-metal's output chunks. The 2D program writes the output as equal column chunks,
// each its own tensor of the same spec (interleaved, so one accessor's compile-time args serve all). The writers keep
// their page ids in the core's first chunk (row width nf = the chunk's tiles, start = the core's first tile there);
// a core whose block crosses into the next chunk (block width <= nf, so at most two) gets that chunk's address as
// runtime arg AMM_OCHUNK_ARG (host: mm2d_program; the same address when it does not cross). A page whose column in the
// first chunk's row would wrap (id % nf below the start column c0) is in the next chunk at id - nf. Without
// AMM_OCHUNK_ARG every write is the kernel's own (no extra instruction).
#pragma once
#ifdef AMM_OCHUNK_ARG
#define AMM_OCH_SETUP(start, nf)                                                                                        \
    const uint32_t amm_och_c0 = (start) % (nf);                                                                         \
    const auto s_och = TensorAccessor(out_args, get_arg_val<uint32_t>(AMM_OCHUNK_ARG));
#define AMM_OCH_WRITE(pid, nf)                                                                                          \
    do {                                                                                                                \
        const uint32_t q_ = (pid);                                                                                      \
        if (q_ % (nf) < amm_och_c0) {                                                                                   \
            AMM_2D_OWRITE_ACC(s_och, q_ - (nf));                                                                        \
        } else {                                                                                                        \
            AMM_2D_OWRITE_ACC(s, q_);                                                                                   \
        }                                                                                                               \
    } while (0)
#else
#define AMM_OCH_SETUP(start, nf)
#define AMM_OCH_WRITE(pid, nf) AMM_2D_OWRITE_ACC(s, pid)
#endif
