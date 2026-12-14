// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "compiled_program.hpp"

#include <cstddef>

#include <fmt/format.h>

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>

#include <tt-metalium/experimental/kernel_config_buffer.hpp>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/compiled_program.hpp"

namespace ttnn::compiled_program {

namespace {

tt::tt_metal::experimental::KernelConfigBuffer create_kernel_config_buffer(
    ttnn::MeshDevice& mesh_device, ttnn::device_operation::CompiledProgram& compiled, bool bottom_up) {
    return ttnn::device_operation::create_kernel_config_buffer(mesh_device, compiled, bottom_up);
}

}  // namespace

void py_module(nb::module_& mod) {
    using tt::tt_metal::program_cache::detail::ProgramCacheKey;
    nb::class_<ProgramCacheKey>(mod, "ProgramCacheKey", R"doc(
            An operation's program cache key: a 64-bit hash and a canonical encoding. For an operation with a custom
            program hash, such as generic_op, the canonical encoding is only the operation's name, so two keys with
            equal hashes are equal. The key does not identify the MeshDevice, and a compiled program runs only on the
            MeshDevice it was compiled for: keep a cache of compiled programs per MeshDevice. Experimental API; may
            change.
        )doc")
        .def_ro("hash", &ProgramCacheKey::hash, "The 64-bit hash.")
        .def_prop_ro(
            "canonical",
            [](const ProgramCacheKey& self) { return nb::bytes(self.canonical.data(), self.canonical.size()); },
            "The canonical encoding, as bytes: the operation's name, and for an operation without a custom program "
            "hash, what the hash covers.")
        .def(nb::self == nb::self)  // NOLINT(misc-redundant-expression)
        .def("__hash__", [](const ProgramCacheKey& self) { return static_cast<std::size_t>(self.hash); })
        .def("__repr__", [](const ProgramCacheKey& self) {
            return fmt::format(
                "ProgramCacheKey(hash={:#018x}, canonical=<{} bytes>)", self.hash, self.canonical.size());
        });

    nb::class_<ttnn::device_operation::CompiledProgram>(mod, "CompiledProgram", R"doc(
            An operation's program, compiled and laid out for one set of arguments, outside the program cache.
            Run it with arguments that have the same program cache key, optionally from a kernel config buffer.
            Made by an op's compile function, such as ttnn.experimental.compile_generic_op, and run by its run
            function, such as ttnn.experimental.run_compiled_program. Experimental API; may change.
        )doc")
        .def_prop_ro(
            "operation_name",
            &ttnn::device_operation::CompiledProgram::operation_name,
            "The device operation it was compiled from.")
        .def_prop_ro(
            "key",
            [](const ttnn::device_operation::CompiledProgram& self) { return self.key(); },
            "The program cache key it was compiled for (ProgramCacheKey). It runs only with arguments of this key.");

    nb::class_<tt::tt_metal::experimental::KernelConfigBuffer>(mod, "KernelConfigBuffer", R"doc(
            L1 that a compiled program's Tensix kernel binaries run from, at a per-core address, instead of the
            KERNEL_CONFIG window. The rest of the kernel configuration stays in the window. Slow dispatch only.
            Experimental API; may change.
        )doc")
        .def_prop_ro(
            "max_size",
            [](const tt::tt_metal::experimental::KernelConfigBuffer& self) { return self.max_size(); },
            "Bytes of the largest shard, aligned to L1 alignment.");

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

        Returns:
            KernelConfigBuffer: The buffer.
        )doc";
    ttnn::bind_function<"create_kernel_config_buffer", "ttnn.experimental.">(
        mod,
        doc,
        &create_kernel_config_buffer,
        nb::arg("device"),
        nb::arg("compiled_program"),
        nb::arg("bottom_up") = false);
}

}  // namespace ttnn::compiled_program
