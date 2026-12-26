// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_state {
// Each page forms five new tiles per head, a denominator and four
// numerators. Apply the same scale and add to all five while keeping
// the unpacker and packer configured once for full-precision state.
// The previous and current banks each hold exactly one state.
template <uint32_t heads, VectorMode mode>
inline void accumulate(uint32_t prev, uint32_t factor, uint32_t next) {
    const uint32_t l = prev + 1, o = prev + 2;
    const uint32_t new_l = next + 1, new_o = next + 2;
    cb_wait_front(factor, heads);
    cb_wait_front(l, heads);
    cb_wait_front(o, heads * 4);
    cb_wait_front(new_l, heads);
    cb_wait_front(new_o, heads * 4);
    reconfig_data_format_srca(l);
    copy_init(l);
    pack_reconfig_data_format(new_l);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t t = 0; t < 5; ++t) {
            const uint32_t index = t ? h * 4 + t - 1 : h;
            const uint32_t source = t ? o : l, target = t ? new_o : new_l;
            tile_regs_acquire();
            copy_tile(source, index, 0);
            copy_tile(factor, h, 1);
            copy_tile(target, index, 2);
            sfpu_bcast_col_init();
#if (CASCADE_GQA_PAIR & 2)
            static_assert(mode == VectorMode::R);
            ckernel::cascade_pair<false>();
#else
            sfpu_mul_bcast_col(0, 1, mode);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0, mode);
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, target);
            tile_regs_release();
        }
    }
    cb_pop_front(l, heads);
    cb_pop_front(o, heads * 4);
    cb_pop_front(factor, heads);
    cb_pop_front(new_l, heads);
    cb_pop_front(new_o, heads * 4);
    cb_reserve_back(new_l, heads);
    cb_reserve_back(new_o, heads * 4);
    cb_push_back(new_l, heads);
    cb_push_back(new_o, heads * 4);
}
}  // namespace cascade_state
