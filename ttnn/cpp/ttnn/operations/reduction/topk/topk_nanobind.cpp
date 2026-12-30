// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "topk_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/reduction/topk/topk.hpp"

namespace ttnn::operations::reduction::detail {

void bind_reduction_topk_operation(nb::module_& mod) {
    mod.def(
        "_sampling_topk_would_route_to_large_indices",
        &ttnn::operations::reduction::topk::detail::sampling_topk_would_route_to_large_indices,
        nb::arg("input_tensor").noconvert(),
        nb::arg("k"),
        R"doc(Return whether the canonical sampling top-k call will use the Blackhole large-indices route.

        This is an internal model helper. It accepts an on-device, four-dimensional tensor and models
        ``ttnn.topk(input_tensor, k, dim=-1, largest=True, stable=False)`` without custom tensors, grids,
        or memory configuration.)doc");

    const auto* doc =
        R"doc(
            Returns the :attr:`k` largest or :attr:`k` smallest elements of the :attr:`input_tensor` along a given dimension :attr:`dim`.

            If :attr:`dim` is not provided, the last dimension of the :attr:`input_tensor` is used.

            If :attr:`largest` is True, the :attr:`k` largest elements are returned. Otherwise, the :attr:`k` smallest elements are returned.

            The boolean option :attr:`sorted` if True, will make sure that the returned :attr:`k` elements are sorted.

            Equivalent PyTorch code:

            .. code-block:: python

                return torch.topk(input_tensor, k, dim=dim, largest=largest, sorted=sorted, *, output_tensor=None)

            Args:
                input_tensor (ttnn.Tensor): the input tensor. Must be on the device.
                k (number): the number of top elements to look for.
                dim (number): the dimension to reduce.
                largest (bool): whether to return the largest or the smallest elements. Defaults to `True`.
                sorted (bool): whether to return the elements in sorted order. Defaults to `True`.

            Keyword Args:
                memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
                output_tensor (tuple[ttnn.Tensor, ttnn.Tensor], optional): A tuple with preallocated output tensors for the values and indices. If specified, must be on the same device as :attr:`input_tensor`. Defaults to (`None`, `None`).
                sub_core_grids (ttnn.CoreRangeSet, optional): Core range set to run the operation on. Defaults to `None`.
                indices_tensor (ttnn.Tensor, optional): Input tensor containing pre-computed index values. When provided, the operation returns the labels held in this tensor for the selected elements instead of generating positional indices. It must have the same logical shape as :attr:`input_tensor`, be in TILE layout, and be UINT16, UINT32, or INT32. Its width must match the resolved output index dtype: a UINT16 tensor is rejected when 32-bit indices are required (tile-padded reduced dimension above 65536, or a `float32` :attr:`input_tensor`), and a UINT32/INT32 tensor widens the output indices to 32-bit. Cannot be combined with :attr:`stable` = `True` (tie-breaking against caller-supplied labels is not defined; the combination is rejected). Defaults to `None`.
                stable (bool, optional): when `True`, exact-value ties are solved by the lowest original index. Supported on Wormhole B0 and Blackhole; other architectures raise. Cost depends on the selected engine: multicore-eligible `bfloat16` inputs with 16-bit indices sort packed value+index keys on the plain network at roughly unstable cost; 32-bit-index shapes (tile-padded reduced dimension above 65536, or 32-bit index outputs) and `float32` inputs use slower networks costing up to roughly 2-3x on the SFPU sort stage. Every stable engine canonicalizes `-0.0` to `+0.0` in the returned values (the two zeros form one tie class, ordered by index as in PyTorch), so bit-exact consumers of signed zeros (`copysign`, `1/x`, `signbit`) see `+0.0`; with `stable=False` signed zeros are returned as given. Defaults to `False`.

                prefetcher_signal_id (int, optional): raise Tensor prefetcher op signal `prefetcher_signal_id` (in [0, 8)) once per call, from the kernel that writes the outputs, after the indices have landed, so a prefetch request can read them, e.g. ``sparse_matmul(..., indices=indices, prefetcher_pipes=...)`` or an INDEX_LIST selector. Pair each call with one ``ttnn.experimental.queue_tensor_prefetcher_wait_for_signal`` on the same id ahead of that request (``capture_into_trace=True`` when topk is captured into a trace). Requires a running Tensor prefetcher (``ttnn.experimental.start_tensor_prefetcher``), an input of rank 2 to 4 reduced along its last dimension with k > 0, and one core writing the outputs: a single tile row (at most 32 rows before the last dimension) or a one-core :attr:`sub_core_grids` unless the multi-core path is selected, and not the Blackhole large-k composite route. Other calls raise. Defaults to `None` (no signal).

            Returns:
                tuple[ttnn.Tensor, ttnn.Tensor]: a tuple of (values_tensor, indices_tensor).

            Note:
                The :attr:`input_tensor` supports the following data type and layout:

                .. list-table:: input_tensor
                    :header-rows: 1

                    * - dtype
                      - layout
                    * - BFLOAT8, BFLOAT16, FLOAT32
                      - TILE

                .. list-table:: index_tensor
                    :header-rows: 1

                    * - dtype
                      - layout
                    * - UINT16, UINT32, INT32
                      - TILE

                The :attr:`output_value_tensor` will have the same data type as :attr:`input_tensor` and will be in TILE layout.
                The :attr:`output_index_tensor` will be in TILE layout. Its data type is UINT16 or UINT32 by default (chosen
                based on the reduced dimension size), widened to 32-bit by a UINT32 or INT32 :attr:`indices_tensor`, or
                matching the preallocated index tensor dtype (UINT16, UINT32, or INT32) when one is provided.

            Memory Support:
                - Interleaved: DRAM and L1

            Limitations:
                - Inputs must be located on-device.
                - The op fundamentally operates on 4D tensors with shape [N, C, H, W], and with :attr:`dim` of -1. The tensor will be manipulated as needed when this is not the case, and restored afterwards.
                - For :attr:`input_tensor`, N*C*H must be a multiple of 32
                - W is ideally ≥64. If this is not the case the op will pad the tensor to satisfy this constraint.
                - The width of :attr:`input_tensor` along :attr:`dim` should be a multiple of tile width, and will be padded to the nearest multiple of tile width if needed.
                - The padding is currently only supported for bfloat16, float32, int32, and uint32.
                - Padded positions are filled with `-inf` (`+inf` when :attr:`largest` is `False`). A padded :attr:`input_tensor` is sorted as if :attr:`stable` = `True`, so a row with fewer than :attr:`k` values other than that fill value never returns padded positions; this can make such calls slower. The stable sort is not applied automatically with an :attr:`indices_tensor` (its padding label, `0` by default, can then be returned), for non-`float32` inputs that need 32-bit indices (tile-padded reduced dimension above 65536, or 32-bit index outputs), or on architectures without stable support; in those cases a warning is logged once per process, and padded positions can still be returned.
                - Multi-core execution is selected automatically when :attr:`k` is at most 64 and the size of :attr:`input_tensor` along :attr:`dim` is a power of two no larger than 65536. That size must normally be at least 8192; the floor drops to 1024 when the input spans at most 2 tile rows after tile padding (64 rows with the default 32x32 tile), and there any size up to 65536 qualifies for `bfloat16` and `float32` inputs without an :attr:`indices_tensor`: it is padded up to a power of two inside the op and sorted as if :attr:`stable` = `True`. Nothing needs to be passed to opt in — shapes outside these bounds, or qualifying shapes that do not fit the available core grid and L1 memory (which can depend on data type), automatically run on a single core with identical results.
                - On Blackhole, wide bfloat16 inputs with :attr:`largest` set and otherwise default arguments may instead be served transparently by a faster composite implementation for certain width and :attr:`k` ranges.
                - All shape validations are performed on padded shapes.
                - Sharded output memory configs are not supported for this operation.
        )doc";

    ttnn::bind_function<"topk">(
        mod,
        doc,
        &ttnn::topk,
        nb::arg("input_tensor").noconvert(),
        nb::arg("k") = 32,
        nb::arg("dim") = -1,
        nb::arg("largest") = true,
        nb::arg("sorted") = true,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("indices_tensor") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("stable") = false,
        nb::arg("prefetcher_signal_id") = nb::none());
}

}  // namespace ttnn::operations::reduction::detail
