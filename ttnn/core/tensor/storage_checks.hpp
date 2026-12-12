// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/storage.hpp"

namespace ttnn {

// Throws if `storage` can't be reinterpreted: a per-core allocated buffer has a different address on each core, which
// a reinterpreted buffer can't carry. The reinterpreting DeviceStorage constructor checks it. Code that builds the
// reinterpreted buffer first checks it before, so that the buffer's own checks don't fail with a less clear error.
void validate_reinterpretable(const DeviceStorage& storage);

}  // namespace ttnn
