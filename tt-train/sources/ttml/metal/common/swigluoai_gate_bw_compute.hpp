// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Compute for the gradients of the swigluoai activation of a block of tiles. Given gate, up and the upstream grad
// dL/dh of h = (clamp(up, -limit, limit) + 1) * a(g), g = min(gate, limit), a(x) = x * sigmoid(alpha * x):
//   dL/d(up)   = dL/dh * a(g)                where -limit <= up <= limit, else 0
//   dL/d(gate) = dL/dh * (u + 1) * a'(g)     where gate <= limit, else 0
//
// One SFPU pass (swigluoai_gate_bw_tile, swigluoai_gate_bw_sfpu.h) computes both from gate, dL/dh and up in DEST,
// in fp32, and rounds each to BF16 once. It reads three DEST tiles per tile of the block and needs a BF16 DEST, so
// the program runs with fp32_dest_acc_en = false and a block goes through DEST two tiles at a time: the block of
// the SwiGLU-gating backward (glu_gate_bw_block, swiglu_gate_bw_compute.hpp) with this pass.
//
// KERNEL-SIDE ONLY: include this from a compute kernel .cpp; it pulls in the LLK compute API.

#pragma once

#include "tt-train/sources/ttml/metal/common/swiglu_gate_bw_compute.hpp"
#include "tt-train/sources/ttml/metal/common/swigluoai_gate_bw_sfpu.h"

// The SFPU pass of the swigluoai gradients. `Constants` gives alpha and limit (see swigluoai_gate_bw_sfpu.h).
template <class Constants>
struct SwigluOaiGateBwPass {
    static ALWI void init() {
        swigluoai_gate_bw_tile_init<Constants>();
    }
    static ALWI void tile(uint32_t idst) {
        swigluoai_gate_bw_tile<Constants>(idst);
    }
};

// Compute one block of the swigluoai gradients (see glu_gate_bw_block).
template <
    class Constants,
    uint32_t cb_gate,       // gate branch
    uint32_t cb_up,         // up branch
    uint32_t cb_dh,         // upstream grad dL/dh
    uint32_t cb_grad_gate,  // out: grad wrt gate branch
    uint32_t cb_grad_up,    // out: grad wrt up branch
    uint32_t block_size>
inline void swigluoai_gate_bw_block() {
    glu_gate_bw_block<SwigluOaiGateBwPass<Constants>, cb_gate, cb_up, cb_dh, cb_grad_gate, cb_grad_up, block_size>();
}
