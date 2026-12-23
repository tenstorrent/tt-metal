// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "device/matmul_reduce_scatter_device_operation_types.hpp"
#include "matmul_reduce_scatter.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

namespace {

void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    }
}

}  // namespace

void bind_matmul_reduce_scatter_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"matmul_reduce_scatter">(
        mod,
        R"doc(
        Fused matmul + reduce-scatter (SUM) over the devices along ``cluster_axis``, in one dispatch.

        Each device holds ``A`` ``(..., M, K)`` and ``W`` ``(K, N)``: a K-slice of a row-parallel linear. Device ``p``
        of the group gets block ``p`` of ``sum_g A[g] @ W[g]`` along ``scatter_dim`` (-2: rows, -1: columns), in
        bfloat16, TILE layout.

        Args:
            input_tensor (ttnn.Tensor): A, rank 2-4 with leading dims 1, bfloat16 or bfloat8_b, TILE, DRAM interleaved.
            weight (ttnn.Tensor): W (K, N), bfloat16, bfloat8_b or bfloat4_b, TILE, DRAM interleaved.

        Keyword Args:
            cluster_axis (int): mesh axis of the collective group (0 or 1).
            scatter_dim (int, optional): -2 (rows) or -1 (columns). Defaults to -2.
            topology (ttnn.Topology, optional): Linear or Ring. Defaults to Linear.
            num_links (int, optional): fabric links per hop (1 or 2); None uses every usable link. Defaults to None.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): math fidelity / approx / full sync.
                Defaults to HiFi2, fp32 DEST, half sync.
            memory_config (ttnn.MemoryConfig, optional): interleaved output memory config. Defaults to DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor matching the required output spec.

        Returns:
            ttnn.Tensor: bfloat16 TILE output tensor scattered along ``scatter_dim``.

        Raises:
            ValueError: caller error (mesh shape, group size, shape mismatch, placement, fabric config, links, L1 fit).
            ttnn.operations._op_contract.UnsupportedAxisValue: input outside SUPPORTED axes.
            RuntimeError: invalid preallocated ``output_tensor`` or runtime failure.
        )doc",
        &ttnn::matmul_reduce_scatter,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("scatter_dim") = -2,
        nb::arg("topology") = ttnn::ccl::Topology::Linear,
        nb::arg("num_links") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::matmul_reduce_scatter
