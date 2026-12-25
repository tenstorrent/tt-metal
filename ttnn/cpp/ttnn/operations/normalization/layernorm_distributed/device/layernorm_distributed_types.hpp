// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::prim {

enum class LayerNormDistributedType { LAYERNORM, RMSNORM };

// The factories use neither packer_l1_acc nor throttle_level, so clear them (for the interleaved path only) before
// hashing to avoid duplicate program cache entries. Remove a field here if a factory ever honors it.
inline DeviceComputeKernelConfig without_unsupported_compute_config_fields(DeviceComputeKernelConfig config) {
    config.packer_l1_acc = false;
    config.throttle_level = ttnn::operations::compute_throttle_utils::ThrottleLevel::NO_THROTTLE;
    return config;
}

}  // namespace ttnn::prim
