// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cfg_defines.h"
#include "ckernel.h"

// Packer face strides for 16-bit tiles whose faces are 16 rows, set after a pack init that programmed another face
// height (such as an [8, 32] tile's compact 8-row faces). Pack thread only.

namespace ckernel
{

// Z stride one 16 x 16 face and W stride two faces, in bytes of a 16-bit format: a [16, 32] tile of two 16-row faces.
inline void _llk_pack_set_16_row_face_strides_()
{
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(16 * 16 * 2);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(2 * 16 * 16 * 2);
}

} // namespace ckernel
