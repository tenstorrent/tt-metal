// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "compute.hpp"
#include "api/compute/compute_kernel_hw_startup.h"

#ifdef INK_DOT_STRIDED
// Write the transposed sparse activation directly from the ordinary
// token-major tile. The destination is pre-cleared once per launch.
inline void transpose_rows(uint32_t addr, uint32_t dst) {
#ifdef TRISC_PACK
    const auto* src = reinterpret_cast<const uint16_t*>(addr);
    auto* out = reinterpret_cast<uint16_t*>(dst);
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = (i % 2) * 2 + i / 2;
        for (unsigned k = 0; k < 16; ++k) {
            auto v = __riscv_vlse16_v_u16m2(src + 256 * i + k, 32, 16);
            __riscv_vse16_v_u16m2(out + (k % 8) * 1024 + j * 256 + k * 16, v, 16);
        }
    }
#else
    (void)addr;
    (void)dst;
#endif
}

inline void transposed_product(uint32_t k, uint32_t dst) {
    DataflowBuffer split(60);
    static uint32_t start;
    if (!k) {
        start = DataflowBuffer(0).get_tile_address(0);
    }
    split.reserve_back(8);
    transpose_rows(start + 2048 * k, split.get_write_ptr() << 4);
    split.push_back(8);
    split.wait_front(8);
    masked_block<1, 1>(k, dst);
    split.pop_front(8);
}
#endif

void kernel_main() {
    using namespace ink::moe;
    const uint32_t groups = get_arg_val<uint32_t>(0);
    const uint32_t size = 72 / groups;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer x(0), weights(1);
    x.wait_front(72);
    weights.wait_front(72);
#ifdef INK_MOE_WEIGHT_MASK
    clear_masks<24>();
#endif
    for (uint32_t start = 0; start < groups;) {
        tile_regs_acquire();
        // Keep up to four FP32 sums in DEST. For more groups, bring
        // forward one FP32 tile and form up to three additional sums.
        uint32_t dst = 0;
        if (start > 0) {
            load_scalar_tile<49>(0);
            dst = 1;
        }
#ifdef INK_DOT_LEFT
        // The inner expert coefficient has at most six fractional
        // bits and fits in the first HiFi2 multiplier path on the left.
        init_precise<1, 0>();
#else
        init_precise<0, 1>();
#endif
        for (; dst < 4 && start < groups; ++dst, ++start) {
            for (uint32_t j = 0; j < size; ++j) {
                const uint32_t k = start * size + j;
#ifdef INK_DOT_STRIDED
                transposed_product(k, dst);
#elif defined(INK_DOT_LEFT)
                precise_product<1, 0>(k, k, dst);
#else
                precise_product<0, 1>(k, k, dst);
#endif
            }
        }
        if (dst > 1) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (dst == 4) {
                add_binary_tile(2, 3, 2);
            }
            if (dst >= 3) {
                add_binary_tile(0, 2, 0);
            }
        }
        if (start < groups) {
            store_tiles<49>();
        } else {
            // Leave high and low accumulators separate for error attribution.
            store_tiles<16>();
        }
    }
    x.pop_front(72);
    weights.pop_front(72);
}
