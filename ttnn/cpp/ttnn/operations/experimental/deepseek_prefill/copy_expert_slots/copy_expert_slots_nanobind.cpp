// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_expert_slots_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "copy_expert_slots.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots::detail {

void bind_copy_expert_slots(nb::module_& mod) {
    ttnn::bind_function<"copy_expert_slots", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Copies any number of expert slots between the chips of each mesh column at once, byte for byte per DRAM
            bank, over both directions of the column. The copies are data, so one cached program serves every list, and
            no memory is allocated. Copies have no order: no slot may be both read and written, or written twice.

            Args:
                * :attr:`copies`: UINT32 row-major DRAM tensor, one shard per chip, with a page for the copies this
                  chip sends toward the next chip of its column and a page for the previous: the count, then
                  (hops, kind, source buffer address, destination buffer address) per copy.
                * :attr:`slots`: one DRAM tensor per kind, with the spec of every slot of that kind.
                * :attr:`ready_semaphore`: GlobalSemaphore at 0 on cores (0..2 * num_links - 1, 0) of every chip.
                * :attr:`done_semaphore`: GlobalSemaphore at 0 on the same cores.
                * :attr:`num_links`: fabric links per direction.
                * :attr:`topology`: Ring sends up to half the column either way, Linear to its ends.

            Returns:
                `copies`.
        )doc",
        &copy_expert_slots,
        nb::arg("copies").noconvert(),
        nb::arg("slots"),
        nb::arg("ready_semaphore"),
        nb::arg("done_semaphore"),
        nb::arg("num_links") = 2,
        nb::arg("topology") = ttnn::ccl::Topology::Ring);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots::detail
