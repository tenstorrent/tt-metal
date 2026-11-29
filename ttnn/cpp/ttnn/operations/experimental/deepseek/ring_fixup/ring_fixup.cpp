// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_fixup.hpp"

#include "device/ring_fixup_device_operation.hpp"

namespace ttnn::experimental::deepseek {

void spec_ring_fixup(const std::vector<Tensor>& rings, const std::vector<Tensor>& shadows, const Tensor& info) {
    ttnn::prim::spec_ring_fixup(rings, shadows, info);
}

}  // namespace ttnn::experimental::deepseek
