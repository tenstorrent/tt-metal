// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route) — the router kernel (R8): the three TRISCs as extra routers of
// the sender's counting sort (scatter_route_route.hpp), routers 2 + i (i = 0 unpack, 1 math, 2 pack), then (dense
// owners, ct::appliers) as extra appliers of the owners' flushes (scatter_route_apply.hpp). Built once per TRISC with
// one of TRISC_UNPACK / TRISC_MATH / TRISC_PACK defined. A TRISC with no role returns at once. No Tensix-engine work:
// element routing and applying are RISC-V integer work on raw bits in L1.
//
// Helper note: no kernel_lib helper applies — the routers run scalar loads / stores on L1 and never touch the
// unpacker, the math engine or the packer (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/compute/common.h"
#include "scatter_route_apply.hpp"
#include "scatter_route_route.hpp"

#if defined(TRISC_UNPACK)
constexpr uint32_t TRISC_ID = 0;
#elif defined(TRISC_MATH)
constexpr uint32_t TRISC_ID = 1;
#elif defined(TRISC_PACK)
constexpr uint32_t TRISC_ID = 2;
#else
#error "scatter_route_router.cpp built for an unknown TRISC"
#endif

void kernel_main() {
    constexpr uint32_t P = get_compile_time_arg_val(scatter_route::ct::routers);
    constexpr uint32_t appliers = get_compile_time_arg_val(scatter_route::ct::appliers);
    constexpr uint32_t router = scatter_route::DM_ROUTERS + TRISC_ID;
    if constexpr (router < P) {
        scatter_route::zero_acks<appliers>(TRISC_ID);  // before this router's "counted"
        scatter_route::run_trisc_router<P, router>();
    }
    if constexpr (TRISC_ID < appliers) {  // then a helper of the dense owners' apply (after the global barrier)
        scatter_route::run_trisc_applier<TRISC_ID>();
    }
}
