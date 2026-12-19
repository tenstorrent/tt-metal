// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "compiled_program.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>

#include <tt-metalium/experimental/kernel_config_buffer.hpp>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/compiled_program.hpp"

namespace ttnn::compiled_program {

namespace {

tt::tt_metal::experimental::KernelConfigBuffer create_kernel_config_buffer(
    ttnn::MeshDevice& mesh_device,
    ttnn::device_operation::CompiledProgram& compiled,
    bool bottom_up,
    const std::optional<tt::tt_metal::experimental::KernelConfigBufferAddresses>& addresses) {
    if (!addresses.has_value()) {
        return ttnn::device_operation::create_kernel_config_buffer(mesh_device, compiled, bottom_up);
    }
    TT_FATAL(!bottom_up, "bottom_up chooses where first fit places the shards, so it cannot go with addresses");
    return ttnn::device_operation::create_kernel_config_buffer(mesh_device, compiled, *addresses);
}

}  // namespace

void py_module(nb::module_& mod) {
    using tt::tt_metal::experimental::KernelConfigLayout;
    nb::class_<KernelConfigLayout>(mod, "KernelConfigLayout", R"doc(
            A program's kernel config block for one core type, in bytes from the start of the block: the start of the
            KERNEL_CONFIG window in slow dispatch, a slot of it in fast dispatch. One layout serves every core of the
            type. Unique runtime args run from ``rta_offset``, common ones from
            ``crta_offset`` up to ``sem_offset``. The kernel binaries end the block; when they run from a kernel config
            buffer, the window holds only the ``kernel_text_offset`` bytes before them. Experimental API; may change.
        )doc")
        .def_ro("size", &KernelConfigLayout::size, "The whole block, kernel binaries included.")
        .def_ro("rta_offset", &KernelConfigLayout::rta_offset)
        .def_ro("crta_offset", &KernelConfigLayout::crta_offset)
        .def_ro("sem_offset", &KernelConfigLayout::sem_offset)
        .def_ro("sem_size", &KernelConfigLayout::sem_size)
        .def_ro("cb_offset", &KernelConfigLayout::cb_offset)
        .def_ro("cb_size", &KernelConfigLayout::cb_size, "Local and remote CB configs.")
        .def_ro("dfb_offset", &KernelConfigLayout::dfb_offset)
        .def_ro("dfb_size", &KernelConfigLayout::dfb_size)
        .def_ro("kernel_text_offset", &KernelConfigLayout::kernel_text_offset)
        .def_ro("kernel_text_size", &KernelConfigLayout::kernel_text_size);

    nb::class_<ttnn::device_operation::CompiledProgram>(mod, "CompiledProgram", R"doc(
            An operation's program, compiled and laid out for one set of arguments, outside the program cache.
            Run it with arguments that have the same program cache key, optionally from a kernel config buffer.
            Compiled programs of the same program cache key on the same device share one program.
            Made by an op's compile function, such as ttnn.experimental.compile_generic_op, and run by its run
            function, such as ttnn.experimental.run_compiled_program. Experimental API; may change.
        )doc")
        .def_prop_ro(
            "operation_name",
            &ttnn::device_operation::CompiledProgram::operation_name,
            "The device operation it was compiled from.")
        .def(
            "kernel_config_layout",
            [](ttnn::device_operation::CompiledProgram& self, const ttnn::MeshCoordinate& device_coord) {
                return ttnn::device_operation::kernel_config_layout(self, device_coord);
            },
            nb::arg("device_coord"),
            R"doc(
                The Tensix kernel config block of the program on the device at ``device_coord``: the bytes it takes in
                the KERNEL_CONFIG window, and where each part of it sits there.
            )doc")
        .def(
            "static_circular_buffer_ends",
            [](ttnn::device_operation::CompiledProgram& self,
               ttnn::MeshDevice& device,
               const ttnn::MeshCoordinate& device_coord) {
                return ttnn::device_operation::static_circular_buffer_ends(device, self, device_coord);
            },
            nb::arg("device"),
            nb::arg("device_coord"),
            R"doc(
                Where the statically allocated circular buffers of the program on the device at ``device_coord`` end
                on each core that has one, as a dict mapping the core to the L1 address: where its run placed them or,
                before it has run, where a run places them now. ``device`` must be the device it was compiled for.
            )doc");

    nb::class_<tt::tt_metal::experimental::CoreL1Region>(mod, "CoreL1Region", R"doc(
            ``size`` bytes of one core's L1 from ``address``. Experimental API; may change.
        )doc")
        .def_ro("address", &tt::tt_metal::experimental::CoreL1Region::address)
        .def_ro("size", &tt::tt_metal::experimental::CoreL1Region::size);

    nb::class_<tt::tt_metal::experimental::KernelConfigBuffer>(mod, "KernelConfigBuffer", R"doc(
            L1 that a compiled program's Tensix kernel binaries run from, at a per-core address, instead of the
            KERNEL_CONFIG window. The rest of the kernel configuration stays in the window. Slow dispatch only.
            Experimental API; may change.
        )doc")
        .def_prop_ro(
            "max_size",
            [](const tt::tt_metal::experimental::KernelConfigBuffer& self) { return self.max_size(); },
            "Bytes of the largest shard, aligned to L1 alignment.")
        .def(
            "region",
            &tt::tt_metal::experimental::KernelConfigBuffer::region,
            nb::arg("device_coord"),
            nb::arg("core"),
            R"doc(
                The shard on ``core`` of the device at ``device_coord``, a device of this host: its address and its
                size. Raises if there is none.
            )doc");

    const char* doc = R"doc(
        Allocate a kernel config buffer on a device for a program compiled for it: L1 on the program's Tensix cores,
        each core's shard sized for its own kernel group's Tensix kernel binaries, at a per-core address.

        Pass it to the program's run function to run the binaries from it instead of the KERNEL_CONFIG window, whose
        size then limits only the rest of the kernel configuration: runtime arguments, semaphores, and CB and DFB
        configs. The L1 is freed when the buffer is garbage collected: drop the last reference to free it.

        Needs slow dispatch and the device opened with ``TT_METAL_ALLOCATOR_MODE_HYBRID=1``.

        Args:
            device (ttnn.MeshDevice): The device ``compiled_program`` was compiled for.
            compiled_program (ttnn.experimental.CompiledProgram): The program to size the buffer for.
            bottom_up (bool): Allocate it from the bottom of L1 instead of the top. Defaults to False.
            addresses (dict[ttnn.MeshCoordinate, dict[ttnn.CoreCoord, int]], optional): Each core's shard at this
                address on its device, instead of where first fit puts it. Every core with kernels on this host's
                devices needs one, and no other core of those devices may have one; other hosts' devices are skipped.
                Raises, naming what holds the range, when a shard's range is not free. Not with ``bottom_up``.

        Returns:
            KernelConfigBuffer: The buffer.
        )doc";
    ttnn::bind_function<"create_kernel_config_buffer", "ttnn.experimental.">(
        mod,
        doc,
        &create_kernel_config_buffer,
        nb::arg("device"),
        nb::arg("compiled_program"),
        nb::arg("bottom_up") = false,
        nb::arg("addresses") = nb::none());
}

}  // namespace ttnn::compiled_program
