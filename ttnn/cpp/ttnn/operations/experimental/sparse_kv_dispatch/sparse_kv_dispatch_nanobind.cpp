// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "plan/sparse_kv_plan.hpp"
#include "dispatch/sparse_kv_dispatch.hpp"
#include "dispatch/window_history_transfer.hpp"
#include "common/sparse_kv_dispatch_common.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch::detail {

void bind_experimental_sparse_kv_dispatch_operations(nb::module_& mod) {
    nb::enum_<WindowTransfer>(mod, "WindowTransfer")
        .value("RESTORE", WindowTransfer::RESTORE)
        .value("SAVE", WindowTransfer::SAVE)
        .value("SAVE_RESTORE", WindowTransfer::SAVE_RESTORE);
    ttnn::bind_function<"sparse_sdpa_with_history", "ttnn.experimental.">(
        mod,
        "Run compact sparse SDPA and a chip-local SAVE_RESTORE on disjoint cores in one program. "
        "Returns the attention output. Mutates workspace and history for the given layer and its successor.",
        &sparse_sdpa_with_history,
        nb::arg("q"),
        nb::arg("kv"),
        nb::arg("indices"),
        nb::kw_only(),
        nb::arg("v_dim"),
        nb::arg("kv_format"),
        nb::arg("scale"),
        nb::arg("k_chunk_size"),
        nb::arg("memory_config"),
        nb::arg("attention_grid"),
        nb::arg("history_core"),
        nb::arg("workspace"),
        nb::arg("history"),
        nb::arg("slot"),
        nb::arg("start"),
        nb::arg("end"),
        nb::arg("layer"),
        nb::arg("layers"),
        nb::arg("slots"),
        nb::arg("sp_axis"));

    ttnn::bind_function<"window_history_transfer", "ttnn.experimental.">(
        mod,
        "Restore or save a 128-row pass-2 history across a 32-chip mesh. "
        "SAVE_RESTORE saves layer and restores layer + 1. RESTORE clears the selected history at start zero. All peers "
        "must provide identical metadata. Fixed owners require a dedicated persistent gather semaphore initialized "
        "to zero. With local_history, omit the semaphore and reserve 128 rows per slot and layer on each chip. "
        "local_core optionally selects a worker for local SAVE_RESTORE alongside bank A dispatch.",
        &window_history_transfer,
        nb::arg("workspace"),
        nb::arg("history"),
        nb::arg("slot"),
        nb::arg("start"),
        nb::arg("end"),
        nb::kw_only(),
        nb::arg("mode"),
        nb::arg("layer"),
        nb::arg("layers"),
        nb::arg("slots"),
        nb::arg("sp_axis"),
        nb::arg("semaphore") = nb::none(),
        nb::arg("local_history") = false,
        nb::arg("local_core") = nb::none());

    nb::enum_<SparseKvDispatchPart>(
        mod,
        "SparseKvDispatchPart",
        "Which of a requester's needed rows a sparse KV dispatch sends.",
        nb::is_arithmetic())
        .value("ALL", SparseKvDispatchPart::kAll, "Every needed row.")
        .value(
            "PREFIX",
            SparseKvDispatchPart::kPrefix,
            "The rows of the blocks before the one holding the plan's chunk start: rows earlier chunks wrote, so they "
            "can be sent before this chunk's KV is written.")
        .value("REST", SparseKvDispatchPart::kRest, "Every needed row after the prefix.");

    ttnn::bind_function<"sparse_kv_dispatch_create_output_buffer", "ttnn.experimental.">(
        mod,
        R"doc(
            Allocates the compact buffer ``sparse_kv_dispatch`` lands rows in for up to ``distinct_rows`` needed rows
            per chip (a requester's query rows x top-k bounds them), for a cache of ``max_rows`` rows in blocks of
            ``stripe_chunk`` with rows of ``row_width`` ``dtype`` elements: [1, 1, rows, row_width] ROW_MAJOR
            interleaved DRAM, labelled sharded over its rows across every chip: each chip's buffer holds the rows its
            own top-k needs. Create it once and pass it as
            ``output_tensor`` on every dispatch. Contents are undefined until a dispatch writes them; only landed rows
            are read.

            Returns:
                ttnn.Tensor
        )doc",
        &sparse_kv_dispatch_create_output_buffer,
        nb::arg("mesh_device"),
        nb::kw_only(),
        nb::arg("distinct_rows"),
        nb::arg("max_rows"),
        nb::arg("stripe_chunk"),
        nb::arg("row_width"),
        nb::arg("dtype"));

    ttnn::bind_function<"sparse_kv_dispatch_inbox_slot_bytes", "ttnn.experimental.">(
        mod,
        R"doc(Bytes of one chip's slot in ``sparse_kv_dispatch``'s inbox ([1, 1, chips, bytes / 4] uint32).)doc",
        &sparse_kv_dispatch_inbox_slot_bytes,
        nb::arg("max_rows"),
        nb::arg("stripe_chunk"),
        nb::arg("num_devices"));

    ttnn::bind_function<"sparse_kv_plan", "ttnn.experimental.">(
        mod,
        R"doc(
            Builds one chip's plan for ``ttnn.experimental.sparse_kv_dispatch`` from its top-k indices, and rewrites
            the indices to compact-buffer pages: owner ``o``'s needed rows, in row order, at pages
            ``run_base[o] + rank``, the owners' runs back to back in owner order. Every chip of the mesh, at most 32,
            owns a share of the cache: block ``b`` of ``stripe_chunk`` rows lives on owner ``b % chips``; the
            dispatch's ``sp_axis`` maps owners to chips.

            Args:
                indices: The requester's top-k cache rows, per device uint32 ROW_MAJOR DRAM [1, 1, rows, topk]
                    with ``topk`` a multiple of 16; 0xFFFFFFFF = masked. Rows are global cache rows below
                    ``max_rows``.
                stripe_chunk: Rows per block-cyclic block of the cache, a positive multiple of 32. The
                    dispatch must use the same value.
                max_rows: Cache rows covered, a multiple of ``stripe_chunk`` and of 512. The dispatch must use the
                    same value.
                chunk_start: Optional current chunk's first row, below ``max_rows``. Blocks before the one holding
                    it are the prefix (``SparseKvDispatchPart.PREFIX``), the rest ``REST``: that block isn't fully written
                    until this chunk's KV is. Without a chunk start, every row is in the prefix. A runtime arg: one
                    program serves every chunk, but a trace replays the captured value, so use ``chunk_start_tensor``
                    there.
                chunk_start_tensor: Trace-safe form of ``chunk_start``: a 1-element uint32 DRAM tensor holding the
                    row, read on device. Mutually exclusive with ``chunk_start``.

            Returns:
                List[ttnn.Tensor]: ``[table, compact_indices, rank_table]``: the plan table (uint32 [1, 1, chips,
                slot words], one slot per owner) the dispatch exchanges through its inbox, ``indices`` rewritten to
                pages of the requester's compact buffer, and the rank table the dispatch lands rows by.
        )doc",
        &sparse_kv_plan,
        nb::arg("indices").noconvert(),
        nb::kw_only(),
        nb::arg("stripe_chunk"),
        nb::arg("max_rows"),
        nb::arg("chunk_start") = nb::none(),
        nb::arg("chunk_start_tensor") = nb::none());

    ttnn::bind_function<"sparse_kv_dispatch", "ttnn.experimental.">(
        mod,
        R"doc(
            Sends the KV rows every chip's top-k needs over sparse_dispatch_2d-style trees (one copy per tree edge,
            store-and-forward through relay chips) into ``output_tensor``, the requester's compact buffer, at the
            pages ``sparse_kv_plan``'s compact indices address. Each port (direction, link) has a TX core and up to 3
            worker cores next to its Ethernet core; the worker cores also plan this chip's own rows.

            Args:
                input_tensor: The KVPE cache, sharded over its rows (dim 2) across every chip.
                output_tensor: The compact buffer (``sparse_kv_dispatch_create_output_buffer``), with the input's row
                    page, for every distinct row a chip's top-k names (its query rows x top-k bound them); rows past a
                    smaller buffer are dropped.
                table: This chip's ``sparse_kv_plan`` table.
                rank_table: ``sparse_kv_plan``'s rank table: where each row lands.
                inbox: One slot per chip, [1, 1, chips, ``sparse_kv_dispatch_inbox_slot_bytes`` / 4] uint32.
                stripe_chunk, max_rows: As the plan's; max_rows a whole number of slabs.
                fence_semaphore, arrived_semaphore, barrier_semaphore, inbox_semaphore: Distinct global semaphores
                    on the core grid, zero-initialised; the op leaves them at zero.
                num_links: 1 or 2.
                batch_index, batch_index_tensor, batch_slot_num_layers, batch_slot_layer_idx: The cache slot:
                    ``batch_index``, or read from ``batch_index_tensor`` (a 1-element uint32) as
                    ``batch_slot_num_layers`` x value + ``batch_slot_layer_idx``.
                part: 0 ALL, 1 PREFIX, 2 REST (``SparseKvDispatchPart``): which of each requester's rows this call sends.
                skip_exchange: The inbox already holds this plan build's slices (an earlier call exchanged them).
                sp_axis: The mesh axis the cache's blocks stripe along first (0 or 1), as the plan's.
                replay, replay_buffer: Plan once, dispatch many: 1 records the routing of this chip's own rows (every
                    part) into ``replay_buffer`` (``sparse_kv_dispatch_replay_spec``), 2 replays it (with
                    ``skip_exchange``): no slice reads and no routing. 0: off. replay_generation: the plan build's
                    number: replay=1 records it, replay=2 routes instead (exact) when the record's differs. Give each
                    plan build sharing a record buffer its own number, after its slices are exchanged.
                workspace: optional batch-zero suffix. The input row capacity defines the slab-aligned split.
                    Plan over both capacities and set chunk_start to the split for PREFIX/REST.
                single_program: one program for the mesh (the same cores on every chip) rather than a program per
                    chip: less host time on a large mesh, slower ports on some chips; a program per chip when the
                    chips' cores do not fit one placement.
                core_grid: At least 2 cores a port (8 ports on a 2-link torus); 4 a port (32) for the default 3
                    workers a port.
        )doc",
        &sparse_kv_dispatch,
        nb::arg("input_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("output_tensor").noconvert(),
        nb::arg("table").noconvert(),
        nb::arg("rank_table").noconvert(),
        nb::arg("inbox").noconvert(),
        nb::arg("stripe_chunk"),
        nb::arg("max_rows"),
        nb::arg("fence_semaphore"),
        nb::arg("arrived_semaphore"),
        nb::arg("barrier_semaphore"),
        nb::arg("inbox_semaphore"),
        nb::arg("num_links") = 2,
        nb::arg("batch_index") = 0,
        nb::arg("batch_index_tensor") = nb::none(),
        nb::arg("batch_slot_num_layers") = 1,
        nb::arg("batch_slot_layer_idx") = 0,
        nb::arg("core_grid") = nb::none(),
        nb::arg("part") = 0,
        nb::arg("skip_exchange") = false,
        nb::arg("sp_axis") = 0,
        nb::arg("replay") = 0,
        nb::arg("replay_buffer") = nb::none(),
        nb::arg("replay_generation") = 0,
        nb::arg("single_program") = false,
        nb::arg("workspace") = nb::none());

    ttnn::bind_function<"is_sparse_kv_dispatch_supported", "ttnn.experimental.">(
        mod,
        R"doc(
            Whether ``sparse_kv_dispatch`` (and the plan it reads) can serve a cache of ``max_rows`` rows in blocks of
            ``stripe_chunk`` rows on ``mesh_device`` with ``num_links`` links: a 2D fabric (FABRIC_2D or a torus on
            either or both axes) on a 2D mesh of 2 to 8 chips an axis that every chip can route on with
            ``num_links`` links, every chip reaching distinct neighbours, a cache geometry the plan fits, and
            ``max_rows`` a whole number of slabs (chips x stripe_chunk).
        )doc",
        &is_sparse_kv_dispatch_supported,
        nb::arg("mesh_device"),
        nb::arg("stripe_chunk"),
        nb::arg("max_rows"),
        nb::arg("num_links") = 2);

    ttnn::bind_function<"sparse_kv_dispatch_replay_spec", "ttnn.experimental.">(
        mod,
        R"doc(The spec of ``sparse_kv_dispatch``'s routing record (``replay_buffer``) for this mesh and cache.)doc",
        &sparse_kv_dispatch_replay_spec,
        nb::arg("mesh_device"),
        nb::arg("max_rows"),
        nb::arg("stripe_chunk"));
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch::detail
