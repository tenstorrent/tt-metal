// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_expert_slot_nanobind.hpp"

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "move_expert_slot.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot::detail {

void bind_move_expert_slot(nb::module_& mod) {
    ttnn::bind_function<"move_expert_slot", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Copies the shard of `src` on chip `src_coord` into the shard of `dst` on chip `dst_coord`, byte for
            byte per DRAM bank, and returns `dst`. Shards on every other chip are untouched and no memory is
            allocated, so the op can run inside a captured trace.

            Args:
                * :attr:`src`: DRAM tensor (interleaved, or sharded over every DRAM bank).
                * :attr:`dst`: a different DRAM tensor with the same spec as `src`.
                * :attr:`src_coord`: source chip.
                * :attr:`dst_coord`: destination chip: `src_coord`, or a chip on its row or column (1D fabric).
                * :attr:`ready_semaphore`: GlobalSemaphore at 0 on cores (0..num_links-1, 0) of every chip.
                * :attr:`done_semaphore`: GlobalSemaphore at 0 on the same cores.
                * :attr:`num_links`: fabric links (lanes) of a remote move; a local move uses one core per bank.

            Returns:
                `dst`.
        )doc",
        &move_expert_slot,
        nb::arg("src").noconvert(),
        nb::arg("dst").noconvert(),
        nb::arg("src_coord"),
        nb::arg("dst_coord"),
        nb::arg("ready_semaphore"),
        nb::arg("done_semaphore"),
        nb::arg("num_links") = 2);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot::detail
