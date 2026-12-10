// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_decode_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/matmul_decode/matmul_decode.hpp"
#include "ttnn/operations/experimental/matmul_decode/device/matmul_decode_descriptor.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>

namespace ttnn::operations::experimental::matmul_decode::detail {

void bind_matmul_decode_operation(nb::module_& mod) {
    // The details of one weight packed inside a larger fused weight tensor, for the
    // packed_weight argument below and for MatmulDecodeParams.packed_weight.
    nb::class_<ttnn::experimental::PackedWeightSpec>(mod, "MatmulDecodePackedWeightSpec")
        .def(nb::init<>())
        .def(
            "__init__",
            [](ttnn::experimental::PackedWeightSpec* t,
               uint32_t tile_offset,
               uint32_t K,
               uint32_t N,
               const tt::tt_metal::CoreRangeSet& cores,
               uint32_t k_blocks,
               uint32_t batch,
               uint32_t b_blocks) {
                new (t) ttnn::experimental::PackedWeightSpec{tile_offset, K, N, cores, k_blocks, batch, b_blocks};
            },
            nb::arg("tile_offset"),
            nb::arg("K"),
            nb::arg("N"),
            nb::arg("cores"),
            nb::arg("k_blocks") = 1,
            nb::arg("batch") = 1,
            nb::arg("b_blocks") = 1)
        .def_rw("tile_offset", &ttnn::experimental::PackedWeightSpec::tile_offset)
        .def_rw("K", &ttnn::experimental::PackedWeightSpec::K)
        .def_rw("N", &ttnn::experimental::PackedWeightSpec::N)
        .def_rw("cores", &ttnn::experimental::PackedWeightSpec::cores)
        .def_rw("k_blocks", &ttnn::experimental::PackedWeightSpec::k_blocks)
        .def_rw("batch", &ttnn::experimental::PackedWeightSpec::batch)
        .def_rw("b_blocks", &ttnn::experimental::PackedWeightSpec::b_blocks)
        .def_prop_ro("num_cores", &ttnn::experimental::PackedWeightSpec::num_cores)
        .def_prop_ro("n_blocks", &ttnn::experimental::PackedWeightSpec::n_blocks);

    ttnn::bind_function<"matmul_decode", "ttnn.experimental.">(
        mod,
        R"doc(matmul_decode(input_tensor_a: ttnn.Tensor, input_tensor_b: ttnn.Tensor, *, partial_width_sharded: bool = False, dtype: Optional[ttnn.DataType] = None, output_mem_config: Optional[ttnn.MemoryConfig] = None, prefetcher_pipes: List[ttnn.experimental.PrefetcherPipe] = [], prefetch_k_blocks: int = 1, packed_weight: Optional[ttnn.experimental.MatmulDecodePackedWeightSpec] = None, all_gather: bool = False, mesh_coords: Optional[list[ttnn.MeshCoordinate]] = None, ring_gather: bool = False, output_core_grid: Optional[ttnn.CoreRangeSet] = None, output_mcast_two_hub: bool = False, rms_norm: bool = False, rms_norm_gamma: Optional[Union[float, ttnn.Tensor]] = None, rms_norm_epsilon: float = 1e-6, rms_norm_group_size: int = 0, weight_core_grid: Optional[ttnn.CoreRangeSet] = None, swiglu: bool = False, math_fidelity: Optional[ttnn.MathFidelity] = None, weight_shard_order: Optional[List[int]] = None) -> ttnn.Tensor

        Returns the matrix product of two tensors.

        Args:
            input_tensor_a (ttnn.Tensor): the first tensor to be multiplied. Batched mode is
                selected from the weight: `packed_weight.batch > 1`, or a rank-4 folded B when
                A is rank-4 with leading dims that multiply to a batch > 1. A ROW_MAJOR
                HEIGHT_SHARDED replica is also accepted: shard shape is the actual 2D operand
                (`[M, K]`, or `[batch * M, K]` when batched), M is `shard_height / batch`, and
                compute treats each row as a 1x32 tile. A batched replica's rows are ordered
                `[M][batch]`, i.e. the bytes of a row-major `[M, batch * K]` (row m holds every
                batch's K side by side); at M = 1 that is just `[batch, K]`. That output is
                ROW_MAJOR as well, so it can feed the next decode without a relayout.
                Row blocks: a TILE A whose tile is `[h, 32]` with h in {2, 4, 8} (M padded to a
                multiple of h) runs custom_mm with h rows per in0 tile, on the replicated
                (HEIGHT_SHARDED, shard `[M, K]` / `[batch * M, K]`, a batched replica's tile rows
                ordered `[M / h][batch]`, i.e. the bytes of the `[h, batch * K]` block) and the
                WIDTH_SHARDED paths alike; the output is TILE with the same `[h, 32]` tile on the
                same placement. `rms_norm` then normalizes each row on its own.
            input_tensor_b (ttnn.Tensor): the second tensor to be multiplied. Either L1
                width-sharded on the weight cores, or a DRAM ND-sharded tensor laid out exactly as
                `prefetcher_pipes` requires (one contiguous slab per weight core). A DRAM weight
                without `prefetcher_pipes` is read by the op itself: every weight core loads its
                own slab from DRAM into L1 while the activation is gathered.

        Keyword Args:
            partial_width_sharded (bool, optional): force the partial width-sharded program
                factory, where B is sharded along both K and N and the K-partials are reduced
                across cores. Ignored when the batched factory is selected. Defaults to False.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to None.
            output_mem_config (ttnn.MemoryConfig, optional): memory config for the output tensor.
                Defaults to None.
            prefetcher_pipes (List[ttnn.experimental.PrefetcherPipe], optional): every pipe of one
                ``create_prefetcher_pipes_for_tensor_prefetcher`` call, supplying the weights from the
                tensor prefetcher. Full width-sharded factory only for now (two-hub gather, no
                `ring_gather`, `all_gather` or `mesh_coords`); requires a DRAM ND-sharded
                (receiver-contiguous) weight, whose ND shard is exactly one receiver's slab, shape
                ``[K, N / num_receivers]``. Slab ``idx`` goes to the ``idx``-th receiver in row-major
                order over the union of the pipes' receivers.

                The caller owns this ordering contract and it is not checked at runtime: the
                weight's ND shard order and the prefetcher's ring order must both agree with
                the receiver order. When they disagree the result is silently wrong rather
                than an error -- each core multiplies against another core's weights. Keep the
                pipes alive for as long as the program cache may hold a program built against
                them. Defaults to an empty list (none).
            prefetch_k_blocks (int, optional): how many pipe entries carry one receiver's slab.
                Defaults to 1, one entry per slab, which requires the ring to hold a whole slab.
                A higher value cuts the slab into that many equal K-blocks, which the reader
                streams and the compute kernel accumulates over, so the ring only has to hold
                two entries.

                It must equal the `block_count` of the prefetch request filling these pipes. A
                mismatch is a device hang, not an error, so derive both from
                `ttnn._experimental.tensor_prefetcher_matmul_decode.matmul_decode_k_blocks`
                rather than by hand.
            packed_weight (ttnn.experimental.MatmulDecodePackedWeightSpec, optional): where this
                op's weight lives inside `input_tensor_b` when B is a larger fused weight tensor:
                one HEIGHT_SHARDED L1 tensor packing many weights, one equal one-tile-wide shard
                per core, this weight's slab occupying tiles
                [tile_offset, tile_offset + slab_tiles) of the shard on each of `cores` (slab
                tiles in row-major order, exactly like a dedicated width-sharded weight).

                The fused tensor's shape says nothing about the weight, so the spec carries the
                logical geometry: [K, N], the holding cores (row-major shard order), and the cut
                -- `k_blocks > 1` selects the partial width-sharded factory, `batch > 1` the
                batched factory (with `b_blocks`), otherwise full width-sharded with N split
                across the cores. `partial_width_sharded` is ignored when this is set. Mutually
                exclusive with `prefetcher_pipes`. Defaults to None.
            all_gather (bool, optional): fuse a fabric all-gather of the local N-shard into
                the same program. Every device then holds `[..., M, N_local * ring_size]`,
                where the ring is the full mesh of `input_tensor_a`. Requires a multi-device
                mesh. Not supported with `prefetcher_pipes` or the batched factory. Defaults to False.
            mesh_coords (list[ttnn.MeshCoordinate], optional): dispatch the matmul only on
                these mesh coordinates while retaining output storage on the complete mesh.
                Intended for an explicit point-to-point broadcast of the selected rank's
                result. Not supported with `prefetcher_pipes`, `all_gather`, or the batched factory.
                Defaults to None (all coordinates).
            ring_gather (bool, optional): gather in0 over a pipelined closed ring on the
                union of the source and compute grids instead of the two-hub gather.
                Full- and partial-width L1-resident paths only (plain or packed_weight).
                Not supported with `prefetcher_pipes` or the batched factory. Defaults to False.
            output_core_grid (ttnn.CoreRangeSet, optional): multicast a replica of the
                full output row onto every core of this filled rectangle (HEIGHT_SHARDED).
                Full-width: ``[M, N]``. Batched (``Bc == 1``): packed
                ``[M, b_blocks * N]``. Mutually exclusive with `output_mem_config`,
                `all_gather`, and `ring_gather`.
            output_mcast_two_hub (bool, optional): with `output_core_grid`, gather each
                producer's N-shard onto bbox-corner hubs then mcast; hub0 uses NOC0 and
                hub1 uses NOC1, matching the in0 two-hub gather. Defaults to False.
            rms_norm (bool, optional): fuse distributed RMS normalization of the full
                logical output row before it is written or multicast. Full-width only.
                Defaults to False.
            rms_norm_gamma (float or ttnn.Tensor, optional): RMSNorm gamma. A scalar is
                applied uniformly (folded into the multicast scale). A tensor must be
                WIDTH_SHARDED on the weight core grid, TILE 1x32, shard shape
                ``[1, N / num_weight_cores]``. Required when ``rms_norm`` is True.
            rms_norm_epsilon (float, optional): non-negative RMSNorm epsilon. Defaults
                to 1e-6.
            rms_norm_group_size (int, optional): when nonzero and ``rms_norm`` is True,
                normalize within groups of this many elements along N instead of the
                full row. Must be <= N, divisible by 32, and divide N evenly. ``0``
                (the default) preserves legacy full-row normalization. Requires
                ``rms_norm``; nonzero values are rejected when ``rms_norm`` is False.
            weight_core_grid (ttnn.CoreRangeSet, optional): for a DRAM ND-sharded
                `input_tensor_b` without `prefetcher_pipes`, the cores that each load one weight slab;
                slab ``p`` goes to the ``p``-th core in row-major order:

                    mode     weight cores          slab shape        slab idx -> block
                    full     N_blocks              [K, N/N_blocks]   n_idx = idx
                    partial  K_blocks*N_blocks     [Kc, Nc]          k_idx = idx / N_blocks, n_idx = idx % N_blocks
                    batched  b_blocks*n_blocks     [Bc*K, Nc]        b_idx = idx / n_blocks, n_idx = idx % n_blocks

                Defaults to the first ``num_shards`` cores of the compute grid, row-wise. Rejected
                for any other weight. Not supported with `ring_gather` or `all_gather`.

                When `input_tensor_a` is ROW_MAJOR and HEIGHT_SHARDED, it must be replicated
                on a core grid that contains `input_tensor_b`'s cores (shard width = K,
                shard height = M). Extra replica cores are ignored. That path is full-width
                hub-mode only: each B core already holds the full A, so the reader fills
                `full_in0` from the local shard (treated as 1x32 tiles) instead of gathering
                K-slices. `ring_gather` is rejected.
            swiglu (bool, optional): full-width only: each weight core's slab is its ``[gate | up]``
                column halves and the core writes ``silu(gate) * up``, so the output is ``[M, N / 2]``.
                Defaults to False.
            math_fidelity (ttnn.MathFidelity, optional): the FPU fidelity of the block-matmul fallback
                (no custom_mm, e.g. Wormhole). Defaults to HiFi4. custom_mm always runs LoFi.
            weight_shard_order (List[int], optional): with a DRAM weight read by the op (`weight_core_grid`),
                weight core ``p`` (row-major) reads ND shard ``weight_shard_order[p]`` instead of shard ``p``: a
                permutation of the shard ids that lets the host place each core's slab in a DRAM bank near it.

        Returns:
            ttnn.Tensor: the output tensor.
        )doc",
        &ttnn::experimental::matmul_decode,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("partial_width_sharded") = false,
        nb::arg("dtype") = nb::none(),
        nb::arg("output_mem_config") = nb::none(),
        nb::arg("prefetcher_pipes") = ttnn::PrefetcherPipeList{},
        nb::arg("prefetch_k_blocks") = 1,
        nb::arg("packed_weight") = nb::none(),
        nb::arg("all_gather") = false,
        nb::arg("mesh_coords") = nb::none(),
        nb::arg("ring_gather") = false,
        nb::arg("output_core_grid") = nb::none(),
        nb::arg("output_mcast_two_hub") = false,
        nb::arg("rms_norm") = false,
        nb::arg("rms_norm_gamma") = nb::none(),
        nb::arg("rms_norm_epsilon") = 1.0e-6F,
        nb::arg("rms_norm_group_size") = 0,
        nb::arg("weight_core_grid") = nb::none(),
        nb::arg("swiglu") = false,
        nb::arg("math_fidelity") = nb::none(),
        nb::arg("weight_shard_order") = nb::none());

    ttnn::bind_function<"matmul_decode_large_k", "ttnn.experimental.">(
        mod,
        R"doc(matmul_decode_large_k(input_tensor_a: ttnn.Tensor, input_tensor_b: ttnn.Tensor, *, dtype: Optional[ttnn.DataType] = None, reduce_fan_in: int = 2, rms_norm: bool = False, rms_norm_epsilon: float = 1e-6, fold_rows: int = 1) -> ttnn.Tensor

        Decode matmul ``A @ B`` for a large K and a small N. K is split across cores and the
        per-core partials are summed up a reduction tree, with no gather of A and no global
        synchronization: each core waits only on its own children and signals only its parent.

        Core ``i`` of A's grid (row-major shard order) holds the ``i``-th K-slice of both
        operands, multiplies them locally, and its partial joins the tree. At level ``l``
        (stride ``s = reduce_fan_in ** l``) each core whose index is a multiple of
        ``s * reduce_fan_in`` adds the running sums of cores ``i + j * s``
        (``j = 1 .. reduce_fan_in - 1``). The result ends up on the first core of the grid.

        Args:
            input_tensor_a (ttnn.Tensor): ``[M, K]`` BFLOAT16, ROW_MAJOR, WIDTH_SHARDED in L1 with
                ROW_MAJOR shard orientation and shard ``[M, Kc]``. ``M <= 32`` and ``Kc`` must be
                a multiple of 32. Each row is consumed as a 1x32 tile.
            input_tensor_b (ttnn.Tensor): ``[K, N]`` TILE (32x32), HEIGHT_SHARDED in L1 on the
                same cores and orientation as ``input_tensor_a``, shard ``[Kc, N]``. BFLOAT16,
                BFLOAT8_B or BFLOAT4_B. ``N`` must be a multiple of 32.

        Keyword Args:
            dtype (ttnn.DataType, optional): BFLOAT16 or FLOAT32 output. Defaults to the dtype
                of ``input_tensor_a``. FLOAT32 also accumulates the reduction in fp32.
            reduce_fan_in (int, optional): partials summed per tree node, at least 2. A larger
                fan-in makes the tree shallower, so fewer serial hops, at the cost of more adds
                per node. Defaults to 2.
            rms_norm (bool, optional): fuse an unweighted RMSNorm of each row of
                ``input_tensor_a`` over the full K ahead of the multiply, so the result is
                ``(A / sqrt(mean(A^2, dim=-1) + rms_norm_epsilon)) @ B``. A weighted norm folds
                its gamma into ``input_tensor_b``. Each core's share of ``sum(A^2)`` rides the
                reduction tree with its partial and the root applies the scale. Blackhole only.
                Defaults to False.
            rms_norm_epsilon (float, optional): non-negative RMSNorm epsilon. Defaults to 1e-6.
            fold_rows (int, optional): consume ``input_tensor_a`` ``[..., R, W]`` as
                ``[R / fold_rows, W * fold_rows]`` (leading dims folded into the rows): each group
                of ``fold_rows`` consecutive rows is one row, and core ``i``'s K-slice is its whole
                ``[fold_rows * M, Kc / fold_rows]`` shard read row by row, so ``input_tensor_b``'s
                K must be ordered core-major the same way. The shard height must be
                ``fold_rows * M``. Lets a ``[hc, D]``-per-token tensor feed the matmul as its
                ``[1, hc * D]`` row without a reshard. Defaults to 1.

        Returns:
            ttnn.Tensor: ``[M, N]`` ROW_MAJOR, WIDTH_SHARDED in L1 on the first core of
            ``input_tensor_a``'s grid, shard ``[M, N]``.
        )doc",
        &ttnn::experimental::matmul_decode_large_k,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("reduce_fan_in") = 2,
        nb::arg("rms_norm") = false,
        nb::arg("rms_norm_epsilon") = 1.0e-6F,
        nb::arg("fold_rows") = 1);
}

// Descriptor-level bindings for models/experimental/ops/descriptors/matmul_decode.py, mirroring
// the ttnn::prim::MatmulDeviceOperation block in matmul_nanobind.cpp. Bound onto the same
// "ttnn.experimental" submodule as bind_matmul_decode_operation above, so these appear as
// ttnn._ttnn.operations.experimental.MatmulDecode{Params,Inputs,DeviceOperation,...}.
void bind_matmul_decode_descriptor(nb::module_& mod) {
    nb::class_<ttnn::prim::MatmulDecodeParams>(mod, "MatmulDecodeParams")
        .def(nb::init<>())
        .def_rw("M", &ttnn::prim::MatmulDecodeParams::M)
        .def_rw("N", &ttnn::prim::MatmulDecodeParams::N)
        .def_rw("K", &ttnn::prim::MatmulDecodeParams::K)
        .def_rw("output_mem_config", &ttnn::prim::MatmulDecodeParams::output_mem_config)
        .def_rw("output_dtype", &ttnn::prim::MatmulDecodeParams::output_dtype)
        .def_rw("partial_width_sharded", &ttnn::prim::MatmulDecodeParams::partial_width_sharded)
        .def_rw("batch", &ttnn::prim::MatmulDecodeParams::batch)
        .def_rw("b_blocks", &ttnn::prim::MatmulDecodeParams::b_blocks)
        .def_rw("n_blocks", &ttnn::prim::MatmulDecodeParams::n_blocks)
        .def_rw("packed_weight", &ttnn::prim::MatmulDecodeParams::packed_weight)
        .def_rw("all_gather", &ttnn::prim::MatmulDecodeParams::all_gather)
        .def_rw("ring_size", &ttnn::prim::MatmulDecodeParams::ring_size)
        .def_rw("ring_gather", &ttnn::prim::MatmulDecodeParams::ring_gather)
        .def_rw("in0_row_major_height_sharded", &ttnn::prim::MatmulDecodeParams::in0_row_major_height_sharded)
        .def_rw("output_core_grid", &ttnn::prim::MatmulDecodeParams::output_core_grid)
        .def_rw("output_mcast_two_hub", &ttnn::prim::MatmulDecodeParams::output_mcast_two_hub)
        .def_rw("rms_norm", &ttnn::prim::MatmulDecodeParams::rms_norm)
        .def_rw("rms_norm_gamma", &ttnn::prim::MatmulDecodeParams::rms_norm_gamma)
        .def_rw("rms_norm_epsilon", &ttnn::prim::MatmulDecodeParams::rms_norm_epsilon)
        .def_rw("rms_norm_group_size", &ttnn::prim::MatmulDecodeParams::rms_norm_group_size)
        .def_rw("dram_weight_grid", &ttnn::prim::MatmulDecodeParams::dram_weight_grid);

    nb::class_<ttnn::prim::MatmulDecodeInputs>(mod, "MatmulDecodeInputs")
        .def(
            "__init__",
            [](ttnn::prim::MatmulDecodeInputs* t,
               const Tensor& a,
               const Tensor& b,
               const std::optional<Tensor>& rms_norm_gamma) {
                new (t) ttnn::prim::MatmulDecodeInputs{a, b, rms_norm_gamma};
            },
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::arg("rms_norm_gamma") = nb::none())
        .def_rw("input_tensor_a", &ttnn::prim::MatmulDecodeInputs::input_tensor_a)
        .def_rw("input_tensor_b", &ttnn::prim::MatmulDecodeInputs::input_tensor_b)
        .def_rw("rms_norm_gamma", &ttnn::prim::MatmulDecodeInputs::rms_norm_gamma);

    nb::class_<ttnn::prim::MatmulDecodeDeviceOperation>(mod, "MatmulDecodeDeviceOperation")
        .def_static(
            "create_output_tensors",
            &ttnn::prim::MatmulDecodeDeviceOperation::create_output_tensors,
            nb::arg("operation_attributes"),
            nb::arg("tensor_args"))
        .def_static(
            "compute_output_specs",
            &ttnn::prim::MatmulDecodeDeviceOperation::compute_output_specs,
            nb::arg("operation_attributes"),
            nb::arg("tensor_args"))
        .def_static(
            "compute_program_hash",
            &ttnn::prim::MatmulDecodeDeviceOperation::compute_descriptor_program_hash,
            nb::arg("operation_attributes"),
            nb::arg("tensor_args"));

    // Each program factory's create_descriptor, mirroring the MatmulMultiCoreReuse*ProgramFactory
    // bindings in matmul_nanobind.cpp. matmul_decode has no "core_range_set" override argument --
    // unlike plain matmul, core placement is entirely derived from where the caller already
    // sharded input_tensor_a / input_tensor_b / the output tensor, so there is nothing extra to pass
    // here. The two-hub full and partial width-sharded factories and the batched one are Metal 2.0
    // ProgramSpecs with no descriptor; they are bound only so matmul_decode_select_program_factory
    // can return them.
    nb::class_<ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::FullWidthSharded>(
        mod, "MatmulDecodeFullWidthShardedProgramFactory");

    nb::class_<ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::FullWidthRingGather>(
        mod, "MatmulDecodeFullWidthRingGatherProgramFactory")
        .def_static(
            "create_descriptor",
            &ttnn::prim::matmul_decode_full_width_ring_gather_create_descriptor,
            nb::arg("operation_attributes"),
            nb::arg("tensor_args"),
            nb::arg("tensor_return_value"),
            nb::arg("mesh_dispatch_coordinate") = nb::none());

    nb::class_<ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::PartialWidthSharded>(
        mod, "MatmulDecodePartialWidthShardedProgramFactory");

    nb::class_<ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::PartialWidthRingGather>(
        mod, "MatmulDecodePartialWidthRingGatherProgramFactory")
        .def_static(
            "create_descriptor",
            &ttnn::prim::matmul_decode_partial_width_ring_gather_create_descriptor,
            nb::arg("operation_attributes"),
            nb::arg("tensor_args"),
            nb::arg("tensor_return_value"),
            nb::arg("mesh_dispatch_coordinate") = nb::none());

    nb::class_<ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::BatchedWidthSharded>(
        mod, "MatmulDecodeBatchedWidthShardedProgramFactory");

    mod.def(
        "matmul_decode_select_program_factory",
        &ttnn::prim::matmul_decode_select_program_factory,
        nb::arg("operation_attributes"),
        nb::arg("tensor_args"));
}

}  // namespace ttnn::operations::experimental::matmul_decode::detail
