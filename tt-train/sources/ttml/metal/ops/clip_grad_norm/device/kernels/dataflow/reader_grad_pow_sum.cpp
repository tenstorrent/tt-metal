// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "grad_segments.hpp"

constexpr uint32_t cb_grad = tt::CBIndex::c_0;

constexpr auto grad_args = TensorAccessorArgs<0>();

// Streams this core's tiles of every gradient into cb_grad, with the padding of partial tiles zeroed, so it adds
// nothing to the sum.
void kernel_main() {
    uint32_t arg = 0;
    read_grad_blocks</* ZeroPadding */ true>(arg, cb_grad, grad_args);
}
