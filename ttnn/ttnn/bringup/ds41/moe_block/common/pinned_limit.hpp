// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// The pinned host memory limit of the routed-expert weight upload (ttnn/ttnn/bringup/ds41/host/expert_upload.py
// pinned_upload): tt-metal's PinnedMemoryCache keeps at most rtoptions' pinned_memory_cache_limit_bytes pinned (read on
// every pin request; default 4 GiB). The upload raises it while the routed experts upload and restores it after.
// Copied from flat_routed_expert_ttnn/device/flat_pinned.{hpp,cpp} (DS.4: only the two calls DS41 makes).

#pragma once

#include <cstddef>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace ttnn::operations::bringup::ds41::moe_block {

// The pinned-memory cache limit of the mesh device's metal environment (bytes).
size_t pinned_memory_limit(tt::tt_metal::distributed::MeshDevice* mesh);
// Sets it; returns the previous value. Takes effect at the next pin request.
size_t set_pinned_memory_limit(tt::tt_metal::distributed::MeshDevice* mesh, size_t limit_bytes);

}  // namespace ttnn::operations::bringup::ds41::moe_block
