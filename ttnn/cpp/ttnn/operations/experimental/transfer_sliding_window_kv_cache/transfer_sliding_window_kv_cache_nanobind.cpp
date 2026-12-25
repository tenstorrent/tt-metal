// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "transfer_sliding_window_kv_cache_nanobind.hpp"

#include <nanobind/nanobind.h>

#include "transfer_sliding_window_kv_cache.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache::detail {

void bind_transfer_sliding_window_kv_cache(nb::module_& mod) {
    nb::enum_<WindowTransfer>(mod, "WindowTransfer")
        .value("RESTORE", WindowTransfer::RESTORE)
        .value("SAVE", WindowTransfer::SAVE)
        .value("SAVE_RESTORE", WindowTransfer::SAVE_RESTORE);
    ttnn::bind_function<"transfer_sliding_window_kv_cache", "ttnn.experimental.">(
        mod,
        "Transfer a KV history ring of history_rows rows between its owner and a striped workspace on a 4x4 or 32-chip "
        "mesh. "
        "Quasar is unsupported. "
        "SAVE writes up to history_rows rows and RESTORE reads the 127 rows before start. "
        "SAVE_RESTORE saves layer and restores layer + 1. RESTORE clears the selected history at start zero. All peers "
        "must provide identical slot, start and exclusive end metadata and serialize calls "
        "using a dedicated persistent gather semaphore initialized to zero.",
        &transfer_sliding_window_kv_cache,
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
        nb::arg("history_rows"),
        nb::arg("sp_axis"),
        nb::arg("semaphore"));
}
}  // namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache::detail
