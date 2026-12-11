// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Binary FPU op on a DEST tile (moved to SrcA) with a row-broadcast CB operand in SrcB, in the shape of a compute API
// (the thread macros live here, not in the kernel). The key LayerNorm applies * gamma and + beta this way to the fp32
// row it holds in DEST.
//
// TODO: replace with a compute API once one covers this case. api/compute/eltwise_binary.h's DEST-reuse binary has no
// broadcast CB operand, and api/compute/experimental/bcast_dest_reuse.h broadcasts the DEST side (SCALAR / COL,
// DEST -> SrcB); here the CB side is row-broadcast and DEST goes to SrcA.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

namespace indexer_fused {

// Configures unpack (SrcB = row icb broadcast) and math for dest_reuse_bcast_row_tile<op>.
template <EltwiseBinaryType op>
ALWI void dest_reuse_bcast_row_init(uint32_t icb) {
    UNPACK_WORK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH_WORK((llk_math_eltwise_binary_init<op, BroadcastType::ROW, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        icb, icb, 0)));
}

// DEST[idst] = DEST[idst] op row-broadcast(icb[itile]). ELWMUL at the kernel's fidelity, ELWADD at LoFi.
template <EltwiseBinaryType op>
ALWI void dest_reuse_bcast_row_tile(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK_WORK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH_WORK((llk_math_eltwise_binary<
          op,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          (op == EltwiseBinaryType::ELWMUL) ? MATH_FIDELITY : MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, idst, true)));
}

}  // namespace indexer_fused
