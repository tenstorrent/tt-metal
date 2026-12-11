// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// spd_probe: SP dispatch placement probe - the Ethernet core (NoC x | y << 16) behind each of N fabric connections of
// this chip, read from this core's fabric connection table (filled at device init), into N words at OUT on this core.
// The host puts each sender core under its link's Ethernet core (as sparse_dispatch_2d's port placement).
// CT: 0 N, 1 OUT (L1); RT: the N connections' eth channels
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0), OUT = get_compile_time_arg_val(1);
    tt_l1_ptr tt::tt_fabric::tensix_fabric_connections_l1_info_t* info =
        reinterpret_cast<tt_l1_ptr tt::tt_fabric::tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(OUT);
    for (uint32_t i = 0; i < N; ++i) {
        const auto* c = &info->read_only[get_arg_val<uint32_t>(i)];
        out[i] = static_cast<uint32_t>(c->edm_noc_x) | static_cast<uint32_t>(c->edm_noc_y) << 16;
    }
}
