// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "global_semaphore.hpp"

#include <tt_stl/reflection.hpp>
#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>

#include "ttnn/core.hpp"
#include "ttnn/global_semaphore.hpp"
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/experimental/forge_backdoor/global_semaphore.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <nanobind/stl/optional.h>

namespace ttnn::global_semaphore {

void py_module_types(nb::module_& mod) { nb::class_<GlobalSemaphore>(mod, "global_semaphore"); }

void py_module(nb::module_& mod) {
    mod.def(
        "experimental_create_global_semaphore_at_address",
        [](tt::tt_metal::distributed::MeshDevice& mesh,
           const tt::tt_metal::CoreRangeSet& cores,
           std::optional<uint32_t> initial_value,
           tt::tt_metal::BufferType buffer_type,
           uint64_t address) {
            // The Metal entry point validates every destination before initializing storage.
            using namespace tt::tt_metal;
            TT_FATAL(buffer_type == BufferType::L1, "Address-based semaphores require ordinary SRAM");
            return tt::tt_metal::experimental::CreateGlobalSemaphore(
                ttnn::core::current_mesh_command_queue(mesh),
                cores,
                initial_value,
                buffer_type,
                address);
        },
        nb::arg("mesh_device"),
        nb::arg("cores"),
        nb::arg("initial_value"),
        nb::arg("buffer_type"),
        nb::arg("address"),
        nb::keep_alive<0, 1>(),
        "Initialize a non-owning semaphore at one address on all supplied mesh devices and cores. "
        "Metal validates alignment and the padded write range against allocatable SRAM; the caller retains backing.");
    mod.def(
        "create_global_semaphore",
        &ttnn::global_semaphore::create_global_semaphore,
        nb::arg("mesh_device"),
        nb::arg("cores"),
        nb::arg("initial_value"),
        nb::arg("buffer_type") = nb::cast(tt::tt_metal::BufferType::L1),
        R"doc(
            Create a GlobalSemaphore Object on a device.

            Args:
                mesh_device (MeshDevice): The mesh device on which to create the global semaphore.
                cores (CoreRangeSet): The cores on which the global semaphore will be used for synchronization.
                initial_value (int): The initial value of the global semaphore.
                buffer_type (BufferType): The type of buffer to use for the global semaphore.
            )doc");

    mod.def(
        "create_per_core_global_semaphore",
        &ttnn::global_semaphore::create_per_core_global_semaphore,
        nb::arg("mesh_device"),
        nb::arg("cores"),
        nb::arg("initial_value"),
        nb::arg("device_coord") = nb::none(),
        nb::keep_alive<0, 1>(),
        R"doc(
            Create a GlobalSemaphore whose L1 is reserved only where it is used.

            ``create_global_semaphore`` always takes a lockstep buffer. With the hybrid allocator
            (``TT_METAL_ALLOCATOR_MODE_HYBRID=1``) that costs one allocator block on every core of every
            device, also on the cores that never touch the semaphore. This function reserves the block on
            ``cores`` only.

            With the hybrid allocator:

            - ``device_coord=None``: L1 is reserved on ``cores`` of every device of the mesh, at one address
              that is free on all of them. This process must drive every device of the mesh. On a mesh that
              several MPI ranks share the call raises on every rank.
            - ``device_coord`` given: L1 is reserved on ``cores`` of that one device only, and only that device
              is written, at creation and by ``reset_global_semaphore_value``. No other device holds the
              semaphore, so do not pass its address to a kernel on another device. On a mesh that several MPI
              ranks share, every rank must make the call, in the same order. If it fails on the rank that
              drives the device, it raises on every rank.
            - A process that opened the mesh but drives none of its devices, while one other process drives
              all of them, cannot learn the address. There the call raises, with or without ``device_coord``.
              Make the call only on the process that drives the devices in that setup.
            - The semaphore owns the reservation. It is freed when the returned object is destroyed.
            - ``get_global_semaphore_address`` returns the address. It is the same on every core and device
              the semaphore is reserved on.
            - The call raises, and reserves nothing, when no address is free on all of those cores at once.

            Without the hybrid allocator there is no per-core L1. With ``device_coord=None`` the call is then
            the same as ``create_global_semaphore(mesh_device, cores, initial_value, ttnn.BufferType.L1)``.
            With ``device_coord`` the buffer is the same lockstep buffer, but only that device is written.

            Args:
                mesh_device (MeshDevice): The mesh device on which to create the global semaphore.
                cores (CoreRangeSet): The cores that use the global semaphore. Only these reserve L1.
                initial_value (int): The initial value of the global semaphore.
                device_coord (MeshCoordinate, optional): The one device that holds the semaphore. Defaults to
                    None, which means every device of the mesh.

            Returns:
                GlobalSemaphore: The global semaphore object.

            Example:
                >>> cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
                >>> semaphore = ttnn.create_per_core_global_semaphore(mesh_device, cores, 0)
                >>> address = ttnn.get_global_semaphore_address(semaphore)
            )doc");

    mod.def(
        "get_global_semaphore_address",
        &get_global_semaphore_address,
        nb::arg("global_semaphore"),
        R"doc(
            Get the address of the global semaphore.

            Args:
                global_semaphore (GlobalSemaphore): The global semaphore object.
            )doc");

    mod.def(
        "reset_global_semaphore_value",
        &reset_global_semaphore_value,
        nb::arg("global_semaphore"),
        nb::arg("reset_value"),
        R"doc(
            Reset the value of the global semaphore.

            Args:
                global_semaphore (GlobalSemaphore): The global semaphore object.
                reset_value (int): The value to reset the global semaphore to.
            )doc");
}

}  // namespace ttnn::global_semaphore
