// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

using namespace ckernel;
#ifdef TRISC_MATH
// The hardware packer increments on every midpoint. Quantize only
// the first product to nearest-even before it reaches the packer.
template <uint32_t Drop>
inline void nearest_product() {
    for (uint32_t row = 0; row < 8; ++row) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(val);
        sfpi::vUInt odd = (bits >> Drop) & 1;
        bits = (bits + ((1U << (Drop - 1)) - 1) + odd) & (0xffffffffU << Drop);
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits);
        sfpi::dst_reg++;
    }
}
#endif

namespace {
template <uint32_t a, uint32_t b, uint32_t dest>
ALWI void product() {
    constexpr auto style = get_compile_time_arg_val(1);
    constexpr auto mode = get_compile_time_arg_val(0);
    // With HiFi4 the first FPU operand loses bit ten. For the
    // convolution, taps originate as BF16 and fit the shorter operand.
    constexpr bool reverse = style == 1 && dest == 17;
    constexpr bool sfpu_product = style == 2 && dest == 17;
    constexpr uint32_t left = reverse ? b : a, right = reverse ? a : b;
    if constexpr (sfpu_product) {
        copy_init(a);
    } else {
        mul_init(left, right);
    }
    cb_wait_front(a, 1);
    cb_wait_front(b, 1);
    cb_reserve_back(dest, 1);
    tile_regs_acquire();
    if constexpr (sfpu_product) {
        copy_tile(a, 0, 0);
        copy_tile(b, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    } else {
        mul_tiles(left, right, 0, 0, 0);
    }
    if constexpr (style != 0 && dest == 16) {
        binop_with_scalar_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(nearest_product < mode == 0 ? 16 : 13 >, 0, VectorMode::RC)));
    }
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
