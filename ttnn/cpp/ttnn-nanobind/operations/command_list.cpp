// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "command_list.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/command_list.hpp"
#include "ttnn/common/queue_id.hpp"
#include "ttnn/device_operation_detail.hpp"

namespace ttnn::operations::command_list {

using ttnn::command_list::CmdListBind;
using ttnn::command_list::CmdListScalar;
using ttnn::command_list::CmdListValue;
using ttnn::command_list::CommandList;
using ttnn::command_list::CommandListBuilder;

namespace {

CmdListValue to_value(nb::handle value) {
    if (nb::isinstance<ttnn::Tensor>(value)) {
        return nb::cast<ttnn::Tensor>(value);
    }
    if (PyBool_Check(value.ptr())) {
        throw nb::type_error("Command-list values must be ttnn.Tensor, float, int, or a PrefetcherPipe list, not bool");
    }
    if (PyFloat_Check(value.ptr())) {
        return CmdListScalar{nb::cast<double>(value)};
    }
    if (PyLong_Check(value.ptr())) {
        return CmdListScalar{nb::cast<int64_t>(value)};
    }
    if (nb::isinstance<nb::list>(value)) {
        return nb::cast<ttnn::PrefetcherPipeList>(value);
    }
    throw nb::type_error("Command-list values must be ttnn.Tensor, float, int, or a PrefetcherPipe list");
}

// A str, or a ttnn.CmdListParam (read through its name, so the class can stay Python).
std::string to_name(nb::handle key) {
    return nb::isinstance<nb::str>(key) ? nb::cast<std::string>(key) : nb::cast<std::string>(key.attr("name"));
}

}  // namespace

void py_module_types(nb::module_& mod) {
    nb::class_<CommandListBuilder>(mod, "CommandListBuilder", R"doc(
        Records TTNN operations into command lists instead of running them.

        Inside ``with builder:``, every device operation launched on the calling thread is recorded, not executed.
        Outputs are allocated but hold stale data until a built list replays. Host reads and writes, and other calls
        that are not device operations, such as global semaphore resets, still run immediately and are not recorded.
        Calls whose meaning depends on recorded work raise: ``ttnn.record_event``, ``ttnn.wait_for_event``,
        ``CommandList.enqueue()`` and ``ttnn.experimental.queue_tensor_prefetcher_wait_for_signal``.
        ``ttnn.experimental.queue_tensor_prefetcher_request`` is recorded, and every replay re-sends it. Ops on other
        threads run normally.

        Only Metal 2.0 (ProgramSpec) operations can be recorded; any other operation raises, naming the operation.
        No warm-up run is needed: recording compiles each workload and uploads its kernel binaries.

        Only one builder may exist per mesh device, and no trace can be captured while a builder or command list
        exists.

        Any error while recording invalidates the recording, including a rejected operation: a composite op may have
        recorded some of its steps before failing. Do not catch an error and keep recording; call ``clear()`` and
        record again. After an operation fails or an exception leaves ``with builder:``, recording again and
        ``build()`` raise until ``clear()``.

        Args:
            mesh_device (ttnn.MeshDevice): Mesh device to record on.
    )doc")
        .def(nb::init<tt::tt_metal::distributed::MeshDevice&>(), nb::arg("mesh_device"), nb::keep_alive<1, 2>())
        .def(
            "__enter__",
            [](CommandListBuilder& self) -> CommandListBuilder& {
                self.begin_recording();
                return self;
            },
            nb::rv_policy::reference)
        .def(
            "__exit__",
            [](CommandListBuilder& self, nb::handle exc_type, nb::handle, nb::handle) {
                if (!exc_type.is_none()) {
                    self.mark_failed();
                }
                self.end_recording();
                return false;
            },
            nb::arg("exc_type").none(),
            nb::arg("exc_value").none(),
            nb::arg("traceback").none())
        .def(
            "build",
            [](CommandListBuilder& self, std::optional<QueueId> cq_id) {
                std::optional<CommandList> command_list;
                {
                    nb::gil_scoped_release release;
                    command_list.emplace(self.build(cq_id));
                }
                // A list's destructor drains and unregisters through its device, so each list keeps the device
                // alive. Tying it to the builder instead would also hold the builder's per-device reservation.
                nb::object result = nb::cast(std::move(*command_list));
                nb::detail::keep_alive(result.ptr(), nb::find(&self.device()).ptr());
                return result;
            },
            nb::kw_only(),
            nb::arg("cq_id") = nb::none(),
            R"doc(
                Builds an independent command list from everything recorded so far.

                Repeatable: each call allocates a new list in device DRAM. Built lists outlive the builder and keep
                the mesh device alive.

                Keyword Args:
                    cq_id (Optional[ttnn.QueueId]): Command queue the list replays on. Defaults to the current
                        command queue.

                Returns:
                    ttnn.CommandList
            )doc")
        .def(
            "clear",
            &CommandListBuilder::clear,
            nb::call_guard<nb::gil_scoped_release>(),
            "Drops everything recorded so far and keeps the device reservation. Not allowed while recording.")
        .def(
            "deallocate",
            [](CommandListBuilder& self) {
                TT_FATAL(!self.is_recording(), "Cannot deallocate a recording CommandListBuilder");
                [[maybe_unused]] const CommandListBuilder released = std::move(self);
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "Releases the device reservation and invalidates the builder. Not allowed while recording.")
        .def_prop_ro("is_recording", &CommandListBuilder::is_recording);

    nb::class_<CommandList>(mod, "CommandList", R"doc(
        A replayable command list in device DRAM, bound to the command queue it was built for.

        Lists record raw device addresses, not tensors. The list keeps alive only the tensors an op's program factory
        allocated and cached with its program. Replay reads and writes the addresses of every other tensor the recorded
        ops used whether or not it is still allocated; what lives there is the caller's responsibility. That includes
        intermediates an op frees while recording, such as the tensor between the two pads ``ttnn.pad`` records for a
        height-sharded input padded in both width and height. Released when garbage collected or by ``deallocate()``.
    )doc")
        .def(
            "enqueue",
            &CommandList::enqueue,
            nb::kw_only(),
            nb::arg("blocking") = true,
            nb::arg("check_memory_hazards") = false,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Replays the command list on the command queue it was built for.

                Keyword Args:
                    blocking (bool): Whether to wait for the replay to complete. Defaults to ``True``.
                    check_memory_hazards (bool): Before enqueueing, check all recorded memory hazards (DRAM, L1, and
                        L1_SMALL tensor ranges, CrossNodeDFB buffers, static CB/DFB/scratchpad regions, service-core
                        claims, and PrefetcherPipe liveness). For tensor/buffer ranges, a free range passes; an exact
                        match to one live allocation passes (with a warning unless it is the bound buffer's own
                        allocation); any other overlap fails. Any overlap with static CB/DFB/scratchpad regions,
                        newly claimed service cores, or dead PrefetcherPipes fails and nothing is enqueued. For
                        development; scans live allocations. Defaults to ``False``.
            )doc")
        .def(
            "update_args",
            [](CommandList& self, const nb::dict& values, bool blocking) {
                std::unordered_map<std::string, CmdListValue> converted;
                for (auto [key, value] : values) {
                    converted.insert_or_assign(to_name(key), to_value(value));
                }
                nb::gil_scoped_release release;
                self.update_args(converted, blocking);
            },
            nb::arg("values"),
            nb::kw_only(),
            nb::arg("blocking") = false,
            R"doc(
                Sets the values later replays use for TTNN command-list parameters.

                Raises before writing anything if a name is unknown, a value has the wrong kind (tensor, scalar, or
                PrefetcherPipe list), or a value cannot be encoded for its kernel argument. A replacement tensor must
                match the recorded tensor's spec. A replacement PrefetcherPipe list must be as long as the recorded
                one, and each pipe must have its recorded pipe's geometry. The recorded Tensor prefetcher requests on
                the old pipes move with them. A call is rejected if it leaves a recorded sender on a pipe with no
                receiver in the list, or a receiver on a pipe with no sender, when it had one before the call. Senders
                and receivers do not have to keep the partner they were recorded with. Pipes are not retained.

                Args:
                    values (dict): New values keyed by ``ttnn.CmdListParam`` or its name. Each value is
                        a ``ttnn.Tensor``, ``float``, ``int``, or list of ``ttnn.experimental.PrefetcherPipe``.

                Keyword Args:
                    blocking (bool): Whether to wait for the update to reach the device. Defaults to ``False``.
            )doc")
        .def(
            "deallocate",
            [](CommandList& self) { [[maybe_unused]] const CommandList released = std::move(self); },
            nb::call_guard<nb::gil_scoped_release>(),
            "Releases device resources and invalidates the list. Repeated calls have no effect.")
        .def_prop_ro(
            "cq_id", [](const CommandList& self) { return QueueId(static_cast<uint8_t>(self.command_queue().id())); });
}

// Used by ttnn/ttnn/command_list.py.
void py_module(nb::module_& mod) {
    mod.def(
        "is_recording",
        [] { return ttnn::device_operation::detail::is_recording_command_list(); },
        "Whether a TTNN CommandListBuilder is recording on the calling thread.");
    mod.def(
        "push_cmd_list_binds",
        [](std::string op_name, const nb::list& binds) {
            std::vector<CmdListBind> converted;
            converted.reserve(binds.size());
            for (nb::handle item : binds) {
                const auto entry = nb::cast<nb::tuple>(item);  // (name, invoke_name, value)
                converted.push_back(
                    {.name = nb::cast<std::string>(entry[0]),
                     .invoke_name = nb::cast<std::string>(entry[1]),
                     .value = to_value(entry[2])});
            }
            ttnn::command_list::push_cmd_list_binds(std::move(op_name), std::move(converted));
        },
        nb::arg("op_name"),
        nb::arg("binds"),
        "Makes (name, invoke_name, value) binds active for the device operations an op call records.");
    mod.def(
        "pop_cmd_list_binds",
        &ttnn::command_list::pop_cmd_list_binds,
        nb::arg("warn"),
        "Ends the innermost push_cmd_list_binds. With warn, logs a warning if a bind reached no recorded program.");
}

}  // namespace ttnn::operations::command_list
