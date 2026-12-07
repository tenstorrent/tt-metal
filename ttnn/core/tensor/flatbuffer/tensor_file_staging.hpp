// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn {

// Loads the tensor file open as `fd` onto `device` by reading each shard with pread into a host buffer that is kept
// for that device and reused across loads, instead of mapping the file.
//
// Mapping a file costs little until it is unmapped: munmap tears down a page table entry for every page the upload
// threads touched, and it stalls every thread of the process while it does. Reading into a reused buffer pays one
// kernel copy instead, and because the buffer's address is stable, the upload pins it once and finds that pin in the
// pin cache on every later load.
//
// Returns std::nullopt when this path does not apply (the tensor is too small or too large to stage, or the device
// cannot pin host memory); the caller then maps the file as before.
std::optional<Tensor> load_tensor_file_staged(
    int fd, size_t file_size, std::string_view file_name, tt::tt_metal::distributed::MeshDevice* device);

// Frees the host buffers kept for `device` by load_tensor_file_staged. A later load allocates and pins new ones.
void release_tensor_file_staging(const tt::tt_metal::distributed::MeshDevice& device);

}  // namespace ttnn
