// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route) — the reader kernel (NCRISC, NoC0): sender half 0, the first
// ceil(s_count / 2) of this core's index tiles (scatter_route_sender.hpp); then, in the dense owner regime, its share
// of the owner role (scatter_route_owner.hpp: half the senders' buckets and half the round's x tiles, after the
// writer's "go"). The writer kernel (BRISC) runs half 1, the barrier and the other owner share
// (scatter_route_writer.cpp).
//
// Helper note: no kernel_lib helper applies — element routing is RISC-V integer work on raw bits, never unpacked
// (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "scatter_route_owner.hpp"
#include "scatter_route_sender.hpp"

void kernel_main() {
    scatter_route::run_sender_half();
    if constexpr (get_compile_time_arg_val(scatter_route::ct::dense) != 0) {
        scatter_route::run_owner</*role=*/0, /*riscs=*/2>();
    }
}
