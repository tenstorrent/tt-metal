// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @brief Quasar L1-to-register unpack HAL (`hal::unpack`).
 *
 * Umbrella header exposing destination handles (@ref hal::unpack::SrcA, @ref hal::unpack::SrcB,
 * @ref hal::unpack::SrcS, @ref hal::unpack::Dest, @ref hal::unpack::SrcBMetadata), argument-FIFO
 * MMIO handles and payload packers (@ref hal::unpack::ArgFifo), and live-register `RV_UNPACR`
 * descriptors (@ref hal::unpack::RvTile, @ref hal::unpack::RvTilize).
 *
 * Unpacker CFG fields (output formats, transpose, `WrapTileDim`, `Unpacker2` auto-loop, stride
 * offsets / masks / fill, and `EnableArgFifo` / `ArgFifoMode`) remain in `hal::cfg::Unpacker0..2`
 * so callers can coalesce sibling fields within each 32-bit CFG word.
 */

#include "unpack/arg_fifo.h"
#include "unpack/transfer.h"
#include "unpack/types.h"
