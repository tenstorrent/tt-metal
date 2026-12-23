// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

// On Quasar an unpack straight to DEST must borrow the DEST section from MATH; no-op elsewhere.
#define PROD_COPY_TILE(dfb_id, dst_idx)                         \
    do {                                                        \
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>(); \
        copy_tile(dfb_id, 0, dst_idx);                          \
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>(); \
    } while (0)
