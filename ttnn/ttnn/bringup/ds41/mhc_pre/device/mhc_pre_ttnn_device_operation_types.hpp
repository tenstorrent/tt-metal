// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <stdexcept>
#include <tuple>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn {

// The op's attributes: everything the program depends on besides the tensors' specs. n is derived from the weight
// (n (n + 2) = its last dim); the compute config is the resolved one (the caller's or default_compute_kernel_config()).
// The refusals keep the Python op's exception types: std::invalid_argument surfaces as ValueError (nanobind's
// built-in translation); UnsupportedAxisError is translated by the binding to
// ttnn.bringup._contract.UnsupportedAxisValue (= ttnn.operations._op_contract's where it exists).
struct ValueErrorCpp : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct UnsupportedAxisError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn
