// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/common/thread_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

// What a NEO keeps in L1 for the row it is working on (see the program factory's L1 plan).
enum class SoftmaxResident : uint8_t {
    Auto,  // the factory picks: the most that fits L1
    None,  // nothing: the row is streamed once per pass and exp() runs twice per tile
    Exps,  // the row's exps: exp() runs once per tile
    Row,   // the exps and the input row: the row is also read from DRAM once
};

// Attributes of the Quasar softmax (last dimension only, so no dim is carried).
struct SoftmaxParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
    // False when compute_kernel_config is the op's default: the bulk intermediates then stay 16-bit, as in
    // ttnn.softmax (see the program factory's formats).
    bool has_explicit_compute_kernel_config = false;
    bool numeric_stable = true;
    ThreadPlan threads;
    SoftmaxResident resident = SoftmaxResident::Auto;
};

struct SoftmaxInputs {
    Tensor input;
};

}  // namespace ttnn::prim::qsr
