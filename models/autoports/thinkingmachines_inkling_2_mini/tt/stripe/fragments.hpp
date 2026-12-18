// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The down matrix produces eight FP32 tiles. Each adjacent pair covers
// the low-rank features in increasing order. Four pairs cover successive
// parts of the hidden dimension. Assign each reduction lane to one owner.
namespace ink::stripe::fragment {
#ifdef INK_CTRL_BANDS
constexpr unsigned rows = 8;
#else
constexpr unsigned rows = 16;
#endif
constexpr unsigned owners = 4 * (16 / rows);
constexpr unsigned bytes = rows * 16 * 4;
constexpr unsigned packed = bytes / 2;
// The first 8192 bytes of CB10 can hold all the high and low partials
// for one owner. Follow these by the two complete resolved BF16 tiles.
constexpr unsigned result = 8192;
constexpr unsigned first(unsigned owner) { return (owner & 1) * 2048 + (owner >> 1 & 1) * 512 + (owner >> 2) * packed; }
}  // namespace ink::stripe::fragment
