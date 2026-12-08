// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "inspector.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <tt-metalium/experimental/inspector.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::inspector {

namespace {

// The allocation holding the tensor's memory: its own, or for a view (reshape, narrow, ...) its owner's.
std::optional<uint64_t> allocation_id(const ttnn::Tensor& tensor) {
    return tensor.device_storage().get_root_mesh_buffer().unique_id();
}

// On a device, and its memory (the owner's, for a view) not deallocated.
bool is_allocated_on_device(const ttnn::Tensor& tensor) {
    return tensor.storage_type() == StorageType::DEVICE && tensor.is_allocated() &&
           tensor.device_storage().is_root_allocated();
}

}  // namespace

void bind_inspector_api(nb::module_& mod) {
    mod.def(
        "track_tensor",
        [](const ttnn::Tensor& tensor, const std::string& name) {
            // User errors, so a plain RuntimeError: TT_FATAL would log CRITICAL and can abort.
            constexpr const char* rule = "Only a tensor allocated on a device can be tracked.";
            if (tensor.storage_type() != StorageType::DEVICE) {
                throw std::runtime_error("track_tensor: tensor '" + name + "' is on the host. " + rule);
            }
            if (!is_allocated_on_device(tensor)) {
                throw std::runtime_error("track_tensor: tensor '" + name + "' has been deallocated. " + rule);
            }
            return tt::tt_metal::experimental::inspector::TrackTensor(
                tensor.mesh_tensor(), name, allocation_id(tensor), tensor.device_storage().get_coords());
        },
        nb::arg("tensor"),
        nb::kw_only(),
        nb::arg("name"),
        R"doc(
        Mark a tensor for tt-triage to dump, while its memory is allocated or until :func:`untrack_tensor` is called.
        A view, such as a ``ttnn.reshape`` result, stays tracked while the tensor it views is allocated.

        Args:
            tensor (ttnn.Tensor): a tensor allocated on a device.

        Keyword Args:
            name (str): label of the tensor in the dump.

        Returns:
            bool: ``False`` if the Inspector is disabled, or if the tensor cannot be tracked, for example when it
            was allocated under graph capture; the reason is then logged as a warning.

        Raises:
            RuntimeError: if the tensor is on the host, or its memory has been deallocated.

        Example:
            >>> ttnn.experimental.inspector.track_tensor(metadata, name="my_model.layer0.metadata")
        )doc");

    mod.def(
        "untrack_tensor",
        [](const ttnn::Tensor& tensor) {
            // A tensor on the host or already deallocated is not tracked.
            if (is_allocated_on_device(tensor)) {
                tt::tt_metal::experimental::inspector::UntrackTensor(
                    tensor.mesh_tensor(), allocation_id(tensor), tensor.device_storage().get_coords());
            }
        },
        nb::arg("tensor"),
        R"doc(
        Stop tracking a tensor. Does nothing if the tensor is not tracked.

        Args:
            tensor (ttnn.Tensor): the tensor to stop tracking.
        )doc");
}

}  // namespace ttnn::inspector
