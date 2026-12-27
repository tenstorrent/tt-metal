// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve hub: once every item's gated rows landed in this core's stage, one multicast of all of them to the
// stage of the grid's cores, then the call number to their flag words (the out-projection workers wait for it).
// Runtime args: 0 stage, 1 landed count (the flag word on the other cores), 2 calls, 3-6 the grid's NoC rectangle,
//   7 its cores without this one, 8 arrivals (of SOLVE_READERS) that this program does not have.  Define SOLVE_READERS:
//   the cores beside the solve that read the stage first and count as arrivals (every program with this count has as
//   many).

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"
#include "solve.h"

using namespace gdn_solve;

#ifndef SOLVE_READERS
#define SOLVE_READERS 0
#endif

void kernel_main() {
    const uint32_t stage = get_arg_val<uint32_t>(0), flag = get_arg_val<uint32_t>(1);
    const uint32_t x0 = get_arg_val<uint32_t>(3), y0 = get_arg_val<uint32_t>(4);
    const uint32_t x1 = get_arg_val<uint32_t>(5), y1 = get_arg_val<uint32_t>(6), cores = get_arg_val<uint32_t>(7);
    const auto grid = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };
    const fused_started::Started landed{flag, get_arg_val<uint32_t>(2)};
    const uint32_t call = landed.begin();
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0] = call;
    settle(scratch);
    if (SOLVE_READERS != 0 && get_arg_val<uint32_t>(8) != 0) {
        noc_semaphore_inc(get_noc_addr(flag), get_arg_val<uint32_t>(8));
    }
#if defined(SOLVE_OUT)
    const uint32_t reads_flag = get_arg_val<uint32_t>(9);
    const fused_started::Started reads{reads_flag, get_arg_val<uint32_t>(10)};
    const uint32_t reads_call = reads.begin();
    reads.wait(reads_call, CORE_LANES * ITEMS);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[4] = reads_call;
    settle(scratch + 16);
    noc_async_write_barrier();
    noc_semaphore_set_multicast(scratch + 16, grid(reads_flag), cores);
#endif
    landed.wait(call, LANES * ITEMS + SOLVE_READERS);
    noc_async_write_barrier();
    noc_async_write_multicast(stage, grid(stage), ITEMS * STAGE16, cores);
    noc_async_write_barrier();
    noc_semaphore_set_multicast(scratch, grid(flag), cores);
    noc_async_full_barrier();
}
