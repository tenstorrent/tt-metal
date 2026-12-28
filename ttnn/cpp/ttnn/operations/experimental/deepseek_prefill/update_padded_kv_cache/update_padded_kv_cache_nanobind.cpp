// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "update_padded_kv_cache_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "update_padded_kv_cache.hpp"
#include "read_padded_kv_cache.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::detail {

void bind_update_padded_kv_cache(nb::module_& mod) {
    using ttnn::Tensor;
    using ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::update_padded_kv_cache;
    ttnn::bind_function<"update_padded_kv_cache", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Write a chunk_local-row input slab into a KV cache at a per-device start offset
            derived from a single global token count.

            Each device participating in the mesh derives its own write offset from
            `kv_actual_global` and its coordinate along `cluster_axis`, so that new tokens
            overwrite the trailing pad cells of the prior cache before spilling into the
            next slab. When `kv_actual_global` aligns to a chunk-global boundary the math
            degenerates to a uniform per-device offset (the chunked-natural case).

            In place: returns a handle to `cache`.

            Cache slot is linearized users-outer, layers-inner — internally the op composes
            ``batch_idx = slot_idx * num_layers + layer_idx``. ``slot_idx`` and ``kv_actual_global``
            stay out of the program hash, so successive users/chunks reuse one cached program (per
            layer).

            Two call forms (identical results):
              - scalar: ``(cache, input, slot_idx, layer_idx, num_layers, kv_actual_global,
                cluster_axis)`` — the per-call values are host scalars patched on cache hits.
              - per-element-tensor: ``(cache, input, slot_idx, kv_actual_global, layer_idx,
                num_layers, cluster_axis)`` — ``slot_idx`` and ``kv_actual_global`` are 1-element
                uint32 tensors; the writer kernel reads element [0] of each on-device, so they never
                touch the host dispatch path. This form is trace-safe (one captured program replays
                across chunks/users).

            Args:
                cache (ttnn.Tensor): 4D KV cache tensor on device, TILE or ROW_MAJOR layout. Sharded
                    across `cluster_axis` with `sp_factor` slots per chip. Outermost dim equals
                    ``num_slots * num_layers``. Layout/dtype must match ``input``: block-float
                    (bfloat8_b/bfloat4_b) requires TILE; FP8_E4M3 requires ROW_MAJOR (Blackhole).
                    Seq dims stay 32-aligned in both layouts, and TILE layout requires the standard
                    32x32 tile.
                input (ttnn.Tensor): 4D input slab on device, same layout, dtype and head dim as
                    cache. Per-chip seq length = chunk_local.
                slot_idx (int | ttnn.Tensor): scalar form: user slot in the batched prefill cache.
                    per-element-tensor form: a 1-element uint32 DRAM tensor ([1,1,1,1], ROW_MAJOR,
                    replicated across the mesh) whose element [0] is the user slot; read on-device.
                kv_actual_global (int | ttnn.Tensor): scalar form: prior valid global KV length in
                    tokens (tile-aligned). per-element-tensor form: a 1-element uint32 DRAM tensor
                    (same layout as ``slot_idx``) whose element [0] is that length; read on-device.
                    The caller packs valid values for the tensor form (host-side validation).
                layer_idx (int): Transformer layer index for this call. Structural (hashed): one
                    cached program per layer is reused across users and chunks.
                num_layers (int): Total layers folded into the cache batch dim. Structural —
                    fixed for the lifetime of the workload.
                cluster_axis (Optional[int]): Cluster axis along which the cache is sharded (0 or 1).
                    Explicit None means that sequence shards span the complete 2D mesh in canonical
                    row-major coordinate order.
                valid_global (int | ttnn.Tensor, optional): end of this chunk's REAL tokens — an int
                    (scalar form) or a 1-element uint32 tensor read on-device (tensor form). Given it,
                    only the rows holding real tokens are written, so the cache must fit
                    ``ceil32(valid_global)`` rather than ``kv_actual_global + chunk_global``. The
                    32-token block holding the last real token is still written; clear it with
                    ``zero_padded_kv_cache``. Omitted: the whole padded slab is written.
                tp_axis (int, optional): Second axis to also shard the cache across (KV dedup).
                    ``input`` must then be TP-replicated and single-head, and each chip persists only
                    its own ``1/tp`` seq window. Must differ from ``cluster_axis``.

                rope (ttnn.Tensor, optional): Separate TILE BF16 RoPE values. When supplied,
                    input is TILE BF16 latent and cache is ROW_MAJOR BF16, with width equal to
                    the sum of the two input widths. Packing and untilization are fused into
                    the cache write; both inputs must be interleaved, single-batch, single-head.
                    With a scaled-FP8 cache (ROW_MAJOR FP8_E4M3, 656-byte rows), the op quantizes
                    the TILE BF16 latent (512 values) itself, per token and 128-value block with
                    power-of-two scales, as ``per_token_cast_to_fp8(round_scale_to_power_of_two=True)``
                    does.
                input_row_offset (int, optional, tensor form): first input row (token, multiple of 32)
                    to write; with ``input_rows``, write rows ``[input_row_offset, input_row_offset +
                    input_rows)`` of every head as if that slice were the input. Plain page copy only.
                input_rows (int, optional, tensor form): rows in the window (multiple of 32).
                sub_core_grids (ttnn.CoreRangeSet, optional): the cores the program may run on, e.g. one sub-device's
                    (default: every worker core).
                key_limit (float, optional): write index keys: ``input`` is TILE bfloat16 and ``cache`` TILE bfloat4_b
                    of the same width. Each value is clamped to +-key_limit and rounded to the nearest bfloat4_b
                    value (ties to even) inside the write, where a typecast truncates.

            Returns:
                ttnn.Tensor: handle to `cache` with the new slab written in place.
        )doc",
        // Scalar form (original signature preserved).
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                uint32_t,
                uint32_t,
                uint32_t,
                uint32_t,
                std::optional<uint32_t>,
                std::optional<uint32_t>,
                std::optional<uint32_t>,
                const std::optional<Tensor>&,
                const std::optional<tt::tt_metal::CoreRangeSet>&,
                std::optional<float>>(&update_padded_kv_cache),
            nb::arg("cache").noconvert(),
            nb::arg("input").noconvert(),
            nb::arg("slot_idx"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("kv_actual_global"),
            nb::arg("cluster_axis"),
            nb::arg("valid_global") = nb::none(),
            nb::arg("tp_axis") = nb::none(),
            nb::arg("rope").noconvert() = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("key_limit") = nb::none()),
        // Per-element-tensor form (traceable).
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                uint32_t,
                uint32_t,
                std::optional<uint32_t>,
                const std::optional<Tensor>&,
                std::optional<uint32_t>,
                const std::optional<Tensor>&,
                uint32_t,
                std::optional<uint32_t>,
                const std::optional<tt::tt_metal::CoreRangeSet>&,
                std::optional<float>>(&update_padded_kv_cache),
            nb::arg("cache").noconvert(),
            nb::arg("input").noconvert(),
            nb::arg("slot_idx").noconvert(),
            nb::arg("kv_actual_global").noconvert(),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("cluster_axis"),
            nb::arg("valid_global").noconvert() = nb::none(),
            nb::arg("tp_axis") = nb::none(),
            nb::arg("rope").noconvert() = nb::none(),
            nb::arg("input_row_offset") = 0,
            nb::arg("input_rows") = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("key_limit") = nb::none()));
}

void bind_read_padded_kv_cache(nb::module_& mod) {
    using ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::read_padded_kv_cache;
    ttnn::bind_function<"read_padded_kv_cache", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Read back the rows ``update_padded_kv_cache`` stored for one chunk: the read mirror of the write.

            Each chip copies the page-rows it wrote for the chunk starting at ``kv_actual_global`` (same per-chip
            offset, same block-cyclic math as the write) for layers ``[first_layer, first_layer +
            num_read_layers)`` of user ``slot_idx`` into ``[1, 1, num_read_layers * chunk_local, width]``,
            layer-major, with ``chunk_local = chunk_size_global / (sp * tp)``. Writing those rows back with
            ``update_padded_kv_cache(cluster_axis=None, input_row_offset=l * chunk_local, input_rows=chunk_local)``
            at the same slot / kv_actual_global / valid_global reproduces the cache bit for bit on a mesh of the same
            shape when the source was written with SP on mesh axis 0 (``cluster_axis=0``): only then is its sp*tp chip
            order the complete-mesh row-major order. Rows past the cache end are not read and stay unwritten in ``output``. An FP8_E4M3 cache is read
            as UINT8 rows of the same width (its bytes; FP8 has no D2D stream or host-mapper path), which
            ``update_padded_kv_cache`` accepts as the input of a plain copy into an FP8 cache.

            Args:
                cache (ttnn.Tensor): ROW_MAJOR KV cache ``[num_slots * num_layers, 1, rows, width]``.
                slot_idx (ttnn.Tensor): 1-element uint32 DRAM tensor, the user slot; read on device.
                kv_actual_global (ttnn.Tensor): 1-element uint32 DRAM tensor, the chunk start in tokens (the
                    ``kv_actual_global`` its write was given); read on device, so the read is trace-safe.
                first_layer (int): first cache layer read.
                num_read_layers (int): number of consecutive layers read.
                num_layers (int): layers per slot in the cache.
                chunk_size_global (int): tokens one chunk spans across the mesh.
                cluster_axis (Optional[int]): SP axis the cache was written with, or None for complete-mesh.
                tp_axis (Optional[int]): TP dedup axis the cache was written with.
                output (ttnn.Tensor, optional): preallocated destination with the read's spec.

            Returns:
                ttnn.Tensor: the rows, distributed like the cache's sequence dim.
        )doc",
        &read_padded_kv_cache,
        nb::arg("cache").noconvert(),
        nb::arg("slot_idx").noconvert(),
        nb::arg("kv_actual_global").noconvert(),
        nb::kw_only(),
        nb::arg("first_layer"),
        nb::arg("num_read_layers"),
        nb::arg("num_layers"),
        nb::arg("chunk_size_global"),
        nb::arg("cluster_axis"),
        nb::arg("tp_axis") = nb::none(),
        nb::arg("output").noconvert() = nb::none());
}

void bind_write_sliding_window_kv_cache(nb::module_& mod) {
    using ttnn::Tensor;
    using ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::write_sliding_window_kv_cache;
    ttnn::bind_function<"write_sliding_window_kv_cache", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Write the trailing tokens of a replicated TILE bfloat8_b chunk into a fixed-size circular
            ring cache of height ``ring_size = cache.shape[-2]`` at ``token_position % ring_size``.

            Tokens older than ``valid_global - ring_size`` are skipped, and when ``valid_global > ring_size``
            and ``valid_global % 32 != 0``, the shared boundary tile is spliced bit-exact in bfloat8_b so
            neither older in-window tokens nor newer tokens are clobbered. In place: returns ``cache``.

            Use sp_factor=1 for natural token order. For an SP all-gather of rotated prefill rows,
            pass the number of gathered shards so a mid-chunk resume is mapped back to token order.
            Supports both scalar (eager) and 1-element uint32 DRAM tensor (traceable) metadata overloads.
        )doc",
        // Scalar form (eager).
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(
                &write_sliding_window_kv_cache),
            nb::arg("cache").noconvert(),
            nb::arg("input").noconvert(),
            nb::arg("slot_idx"),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("kv_actual_global"),
            nb::arg("valid_global"),
            nb::arg("sp_factor") = 1),
        // Tensor form (traceable).
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const Tensor&,
                uint32_t,
                uint32_t,
                uint32_t>(&write_sliding_window_kv_cache),
            nb::arg("cache").noconvert(),
            nb::arg("input").noconvert(),
            nb::arg("slot_idx").noconvert(),
            nb::arg("kv_actual_global").noconvert(),
            nb::arg("valid_global").noconvert(),
            nb::arg("layer_idx"),
            nb::arg("num_layers"),
            nb::arg("sp_factor") = 1));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::detail

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_update_padded_kv_cache(::nanobind::module_& mod) {
    update_padded_kv_cache::detail::bind_update_padded_kv_cache(mod);
    update_padded_kv_cache::detail::bind_read_padded_kv_cache(mod);
    update_padded_kv_cache::detail::bind_write_sliding_window_kv_cache(mod);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
