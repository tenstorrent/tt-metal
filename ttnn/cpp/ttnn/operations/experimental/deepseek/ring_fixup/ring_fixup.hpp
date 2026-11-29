// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::deepseek {

// A speculative-decode round's ring fixup over many layers' sliding rings in one program, in place.
//
// rings[i] and shadows[i] are BFLOAT16 TILE DRAM interleaved [1, 1, R_i, D] (the same D for all; the shadows'
// rows S <= R_i, the same for all). info is INT32 ROW_MAJOR DRAM [1, 1, 1, W >= 3]:
//   info[0] = first row of the span, info[1] = its rows (both multiples of 32, span within [0, S)),
//   info[2..W) = rejected ring rows (any order), -1 for none.
// Every row r of the span: if r is rejected, ring[r] = shadow[r] (restore), else shadow[r] = ring[r] (snapshot).
// Rows outside the span are not touched.
void spec_ring_fixup(const std::vector<Tensor>& rings, const std::vector<Tensor>& shadows, const Tensor& info);

}  // namespace ttnn::experimental::deepseek
