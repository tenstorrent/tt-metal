// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "api/compute/compute_kernel_hw_startup.h"
#else
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#endif
#include "fabric_worker.h"
#ifdef COMPILE_FOR_TRISC
using namespace ckernel;
#endif

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup(0, 0, 16);
    DataflowBuffer src(0), partial(16);
    for (uint32_t p = 0; p < PHASES; ++p) {
        src.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_init(0);
        copy_tile(0, 0, 0);
        tile_regs_commit();
        src.pop_front(1);
        partial.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(16);
        pack_tile(0, 16);
        tile_regs_release();
        partial.push_back(1);
        ink::fabric_reduce();
    }
#else
    constexpr auto args = TensorAccessorArgs<0>();
    const auto tensor = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t tile = get_arg_val<uint32_t>(1);
    const Noc noc;
    for (uint32_t p = 0; p < PHASES; ++p) {
#if defined(COMPILE_FOR_BRISC)
        ink::fabric_writer(2, p);
        DataflowBuffer result(17);
        result.wait_front(1);
        noc.async_write(result, tensor, 4096, {}, {.page_id = p * 72 + tile});
        noc.async_write_barrier();
        result.pop_front(1);
#else
        DataflowBuffer src(0);
        src.reserve_back(1);
        noc.async_read(tensor, src, 4096, {.page_id = p * 72 + tile}, {});
        noc.async_read_barrier();
        src.push_back(1);
        ink::fabric_reader(2, p);
#endif
    }
#endif
}
