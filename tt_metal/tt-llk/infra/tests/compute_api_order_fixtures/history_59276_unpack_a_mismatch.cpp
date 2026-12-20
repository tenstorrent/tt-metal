// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Historical negative pair for #59276: the old transpose_init passed
// acc_to_dest=true to llk_unpack_A_init while transpose_tile executed with
// acc_to_dest=false.  The init/execute template argument check must flag it.
#include "api/compute/common.h"
#include "llk_unpack_A_api.h"

void kernel_main() {
    llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::NONE>(
        true /* transpose_of_faces */, true /* within_face_16x16_transpose */, 0 /* operand */);
    llk_unpack_A<BroadcastType::NONE, false>(0 /* operand */, 0 /* tile_index */, 0 /* dst_tile_index */);
}
