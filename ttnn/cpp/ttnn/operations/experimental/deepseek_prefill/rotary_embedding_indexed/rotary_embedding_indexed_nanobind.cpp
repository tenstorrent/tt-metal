// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_indexed_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "rotary_embedding_indexed.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed::detail {

void bind_rotary_embedding_indexed(nb::module_& mod) {
    using ttnn::Tensor;
    using ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed::rotary_embedding_indexed;
    using MemCfg = std::optional<tt::tt_metal::MemoryConfig>;
    using SubshardAxis = std::optional<uint32_t>;
    using KCfg = std::optional<const ttnn::DeviceComputeKernelConfig>;
    ttnn::bind_function<"rotary_embedding_indexed", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            KV-pad-aware indexed rotary embedding for chunked prefill.

            Applies rotary embedding to a per-chip input chunk, indexing into SP-sharded cos/sin
            caches at a per-device offset derived on-device from a single global valid-KV length
            (`kv_actual_global`) and the device's coordinate along `cluster_axis`. The boundary
            chip's older-then-wrap token layout is read with a single contiguous offset because the
            wrap is absorbed by the block-cyclic cos/sin shard layout. `kv_actual_global` stays out of
            the program hash, so successive chunks reuse one cached program.

            Two call forms (identical results):
              - scalar: ``(input, cos, sin, trans_mat, kv_actual_global, cluster_axis, ...)`` — host
                scalar patched on cache hits.
              - metadata: ``(input, cos, sin, trans_mat, kv_actual_global, cluster_axis, ...)`` where the
                ``kv_actual_global`` argument is a 1-element uint32 tensor instead of an int — the reader
                reads the value on-device from element [0] of that tensor, so it never touches the host
                dispatch path. This form is trace-safe. Both overloads bind this 5th argument as
                ``kv_actual_global`` (pass an int for the scalar form, a 1-element uint32 tensor for the
                metadata form).

            Args:
                input (ttnn.Tensor): 4D per-chip input chunk on device, normally TILE layout
                    [1, n_heads, chunk_local, head_dim]. All four tensor operands must use the
                    standard 32x32 tile. On Blackhole a BF16 row-major input with 512 channels
                    and 64 rotary channels at the end is tilized while grouping output heads.
                cos (ttnn.Tensor): 4D cos cache on device, TILE layout, SP-sharded over
                    `cluster_axis` in block-cyclic order keyed by `chunk_local`.
                sin (ttnn.Tensor): 4D sin cache, same layout/shape as `cos`.
                trans_mat (ttnn.Tensor): rotation transformation matrix (one tile), replicated.
                kv_actual_global (int | ttnn.Tensor): prior valid global KV length in tokens
                    (tile-aligned). Scalar form: an int. Metadata (trace-safe) form: a dedicated
                    1-element uint32 DRAM tensor, replicated across the mesh, holding the value directly
                    at element [0]; the reader reads it on-device. Same argument name/position in both
                    forms.
                cluster_axis (int): mesh axis the cos/sin caches are SP-sharded along (0 or 1).
                seq_subshard_axis (int, optional): other mesh axis subdividing the input query rows.
                    The caller must supply input equivalent to an exact mesh_partition of the full
                    SP slab with dim=-2 and cluster_axis=seq_subshard_axis. Cos/sin must remain
                    replicated on this axis and be built for
                    chunk_local = input sequence length * subshard axis size.
                    The op cannot validate these layout preconditions: replicated or differently
                    partitioned input, or mismatched cache slab geometry, produces incorrect per-rank
                    rotation offsets without an error. Each rank reads its contiguous query window
                    within the original (possibly rotated) slab.
                    This structural option is hashed and works with both scalar and metadata forms.

                rotary_dim (int, optional): width of the rotary region; defaults to the full per-head
                    width. Must match cos/sin width and be a positive multiple of 32.
                rotary_offset (int): first rotary channel (default 0), a multiple of 32. The region
                    must fit within each head. Other channels are copied without conversion.
                concat_prefix (ttnn.Tensor, optional): rank-4 TILE tensor on the same device and
                    with the same dtype as input. Uses ordinary 32x32 tiles (no face transposition).
                    Logical and padded leading dimensions must match input. Width must be a multiple
                    of 32 with no extra width padding. Its channels are copied before the rotated
                    input in the output.
                row_major_output (bool): write the output row-major, each row the concat_prefix channels then
                    the rotated ones (default False: TILE). Needs concat_prefix, a bfloat16 input rotated across its
                    whole width, and a prefix width that is a multiple of it. Also supported when
                    splitting packed BF16 heads on Blackhole with a 64-channel rotary tail in each 512 channels.
                sub_core_grids (ttnn.CoreRangeSet, optional): the cores the program may run on, e.g. one sub-device's
                    (default: every worker core).
                input_heads_per_group (int): consecutive heads packed into each input row
                    (default 1). For H heads of width D and packing P, shape is [B, H/P, S, P*D].
                output_heads_per_group (int): same convention for output (default 1). Grouping
                    requires unpadded tiles, D divisible by 32, and no external prefix.
                round_bfp4 (bool): nearest-even BFP4_B output for 128-channel Flash index heads.
                pack_bfp8 (bool): pack grouped heads from BF16 into BFP8_B like typecast.
                    Blackhole only, with 512-channel heads and 64 rotary channels at the end.

            Returns:
                ttnn.Tensor: a rotary-embedded tensor, with concat_prefix channels first when supplied.
        )doc",
        // Scalar form.
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                uint32_t,
                uint32_t,
                const MemCfg&,
                const KCfg&,
                const SubshardAxis&,
                const std::optional<uint32_t>&,
                uint32_t,
                const std::optional<Tensor>&,
                bool,
                const std::optional<tt::tt_metal::CoreRangeSet>&,
                uint32_t,
                uint32_t,
                bool,
                bool>(&rotary_embedding_indexed),
            nb::arg("input").noconvert(),
            nb::arg("cos").noconvert(),
            nb::arg("sin").noconvert(),
            nb::arg("trans_mat").noconvert(),
            nb::arg("kv_actual_global"),
            nb::arg("cluster_axis"),
            nb::arg("memory_config") = std::nullopt,
            nb::arg("compute_kernel_config") = std::nullopt,
            nb::arg("seq_subshard_axis") = std::nullopt,
            nb::arg("rotary_dim") = std::nullopt,
            nb::arg("rotary_offset") = 0,
            nb::arg("concat_prefix") = std::nullopt,
            nb::arg("row_major_output") = false,
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("input_heads_per_group") = 1,
            nb::arg("output_heads_per_group") = 1,
            nb::arg("pack_bfp8") = false,
            nb::arg("round_bfp4") = false),
        // Metadata form (traceable).
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                uint32_t,
                const MemCfg&,
                const KCfg&,
                const SubshardAxis&,
                const std::optional<uint32_t>&,
                uint32_t,
                const std::optional<Tensor>&,
                bool,
                const std::optional<tt::tt_metal::CoreRangeSet>&,
                uint32_t,
                uint32_t,
                bool,
                bool>(&rotary_embedding_indexed),
            nb::arg("input").noconvert(),
            nb::arg("cos").noconvert(),
            nb::arg("sin").noconvert(),
            nb::arg("trans_mat").noconvert(),
            nb::arg("kv_actual_global").noconvert(),
            nb::arg("cluster_axis"),
            nb::arg("memory_config") = std::nullopt,
            nb::arg("compute_kernel_config") = std::nullopt,
            nb::arg("seq_subshard_axis") = std::nullopt,
            nb::arg("rotary_dim") = std::nullopt,
            nb::arg("rotary_offset") = 0,
            nb::arg("concat_prefix") = std::nullopt,
            nb::arg("row_major_output") = false,
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("input_heads_per_group") = 1,
            nb::arg("output_heads_per_group") = 1,
            nb::arg("pack_bfp8") = false,
            nb::arg("round_bfp4") = false));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed::detail

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_rotary_embedding_indexed(::nanobind::module_& mod) {
    rotary_embedding_indexed::detail::bind_rotary_embedding_indexed(mod);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
