// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../gdp/prefill/common.hpp"

namespace {
constexpr uint32_t products = 18, partial = 19;
#if defined(NEMO_SUM_TRIPLETS) && defined(TRISC_MATH)
// Four FP32 DST tiles. Retain the ordered sum in tile zero. Keep
// multiplication and addition separate as in mul_unary + add_binary.
inline void triplet_face(uint32_t a, uint32_t b, uint32_t c) {
    using namespace sfpi;
    const auto x = vFloat(__builtin_bit_cast(float, a));
    const auto y = vFloat(__builtin_bit_cast(float, b));
    const auto z = vFloat(__builtin_bit_cast(float, c));
    for (uint32_t i = 0; i < 8; ++i) {
        const auto left = vFloat(dst_reg[32]) * x;
        const auto mid = vFloat(dst_reg[64]) * y;
        const auto right = vFloat(dst_reg[96]) * z;
        const auto first = vFloat(dst_reg[0]) + sfpi::copysgn(left, left);
        const auto second = first + sfpi::copysgn(mid, mid);
        dst_reg[0] = second + sfpi::copysgn(right, right);
        dst_reg++;
    }
}
#endif
void sum_projections() {
    cb_wait_front(products, 10);
    cb_reserve_back(partial, 1);
    compute_kernel_hw_startup(products, products, partial);
    tile_regs_acquire();
#ifdef NEMO_SUM_TRIPLETS
    copy_init(products);
    copy_tile(products, 0, 0);
    uint32_t weight = 0;
    MATH(weight = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    binop_with_scalar_tile_init();
    mul_unary_tile(0, weight);
    for (uint32_t i = 1; i < 10; i += 3) {
        copy_init(products);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(products, i + j, 1 + j);
        }
        binop_with_scalar_tile_init();
        MATH(({
            const auto a = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
            const auto b = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
            const auto c = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
            _llk_math_eltwise_unary_sfpu_params_(triplet_face, 0, VectorMode::RC, a, b, c);
        }));
    }
#else
    for (uint32_t i = 0; i < 10; ++i) {
        copy_init(products);
        copy_tile(products, i, i != 0);
        uint32_t weight = 0;
        MATH(weight = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
        binop_with_scalar_tile_init();
        mul_unary_tile(i != 0, weight);
        if (i) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
#endif
    emit(partial, 1);
    cb_push_back(partial, 1);
    cb_pop_front(products, 10);
}

}  // namespace
