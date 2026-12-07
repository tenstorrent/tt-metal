// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "pack_scaled_fp8_kv_cache_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim::qsr::pack_scaled_fp8_kv_cache {

struct PackScaledFp8KvCacheProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PackScaledFp8KvCacheParams& operation_attributes,
        const PackScaledFp8KvCacheInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim::qsr::pack_scaled_fp8_kv_cache
