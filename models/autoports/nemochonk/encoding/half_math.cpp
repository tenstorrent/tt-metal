// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"

namespace {
template <uint32_t a, uint32_t b, uint32_t dest>
ALWI void product() {
    mul_init(a, b);
    cb_wait_front(a, 1);
    cb_wait_front(b, 1);
    cb_reserve_back(dest, 1);
    tile_regs_acquire();
    mul_tiles(a, b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dest);
    tile_regs_release();
    cb_push_back(dest, 1);
}
}  // namespace

void kernel_main() {
    constexpr auto mode = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 1, 16);
#ifdef TRISC_PACK
    if constexpr (mode == 2) {
        // Specify both formats, as in the fp32_dest_acc_en Float16 case in data_format.cpp.
        _llk_pack_reconfig_data_format_<true>(
            pack_src_format[0], pack_dst_format[16], get_local_cb_interface(16).fifo_page_size, 32, 4, false);
    }
#endif
    product<0, 1, 16>();
    pack_reconfig_data_format(17);
    reconfig_data_format(2, 3);
    product<2, 3, 17>();
    product<16, 3, 17>();
    for (uint32_t i = 0; i < 4; ++i) {
        cb_pop_front(i, 1);
    }
}
