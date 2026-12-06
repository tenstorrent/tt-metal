// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "events.hpp"

#include <optional>
#include <sstream>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include "ttnn/common/queue_id.hpp"
#include "ttnn/events.hpp"

using namespace tt::tt_metal;

// NOLINTBEGIN(bugprone-unused-raii)

namespace ttnn::events {

namespace {

// event_synchronize behind a plain C signature, for native code that waits on a mesh event off the Python thread (no
// GIL): the caller passes the MeshEvent address from ``mesh_event_wait_handle``. Returns 0 when the event completed,
// 1 when the wait raised (the completion-queue reader failed).
int mesh_event_synchronize_c(const void* event) noexcept {
    try {
        event_synchronize(*static_cast<const MeshEvent*>(event));
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

void py_module_types(nb::module_& mod) {
    nb::class_<MeshEvent>(mod, "MeshEvent")
        .def("__repr__", [](const MeshEvent& self) {
            std::ostringstream str;
            str << self;
            return str.str();
    });
}

void py_module(nb::module_& mod) {
    // Multi Device APIs
    mod.def(
        "record_event",
        nb::overload_cast<
            MeshDevice*,
            std::optional<QueueId>,
            const std::vector<SubDeviceId>&,
            const std::optional<MeshCoordinateRange>&>(&record_mesh_event),
        nb::arg("mesh_device"),
        nb::arg("cq_id") = nb::none(),
        nb::arg("sub_device_ids") = std::vector<SubDeviceId>(),
        nb::arg("device_range") = nb::none(),
        R"doc(
            Records the completion of commands on this CQ, preceding this call.

            Args:
                mesh_device (ttnn.MeshDevice*): The device on which the event is being recorded.
                cq_id (int): The Command Queue on which event completion will be recorded.
                sub_device_ids (List[ttnn.SubDeviceId], optional): The sub-device IDs to record completion for. Defaults to sub-devices set by set_sub_device_stall_group.
                device_range (ttnn.MeshCoordinateRange, optional): The range of devices to record completion for. Defaults to all devices.

            Returns:
                MeshEvent: The event used to record completion of preceding commands.
        )doc");

    mod.def(
        "wait_for_event",
        nb::overload_cast<std::optional<QueueId>, const MeshEvent&>(&wait_for_mesh_event),
        nb::arg("cq_id") = nb::none(),
        nb::arg("mesh_event"),
        R"doc(
            Inserts a barrier - makes a CQ wait until an event is recorded.

            Args:
                cq_id (int): The Command Queue on which the barrier is being issued.
                mesh_event (MeshEvent): The Command Queue will stall until this event is completed.
            )doc");

    mod.def(
        "mesh_event_wait_handle",
        [](const MeshEvent& event) {
            return std::make_pair(
                reinterpret_cast<uintptr_t>(&mesh_event_synchronize_c), reinterpret_cast<uintptr_t>(&event));
        },
        nb::arg("mesh_event"),
        R"doc(
            A GIL-free wait on a mesh event for native code: (address of ``int fn(const void* event)``, address of
            this event). ``fn(event)`` blocks like ``event_synchronize`` (a host poll, no device command) and returns
            0 when the event completed, 1 when the wait raised. The event object must outlive every call.

            Args:
                mesh_event (MeshEvent): The mesh event to wait on.

            Returns:
                Tuple[int, int]: (function address, event address).
        )doc");

    mod.def(
        "event_synchronize",
        nb::overload_cast<const MeshEvent&>(&event_synchronize),
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("mesh_event"),
        R"doc(
            Synchronizes a mesh event, blocking until the event is completed.

            Args:
                mesh_event (MeshEvent): The mesh event to synchronize.
        )doc");
}

}  // namespace ttnn::events

// NOLINTEND(bugprone-unused-raii)
