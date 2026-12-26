// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// The input is the rescaling factor from score_page, with valid
// values only down the first column of one FP32 tile per head.
// Check the exact 32 bit patterns once on UNPACK and multicast one
// decision to MATH and PACK. Issue after starting P @ V so most of
// the reads can overlap the matrix product.
inline uint32_t unity_mask(uint32_t factor, uint32_t start, uint32_t count) {
    uint32_t mask = 0;
#ifdef TRISC_UNPACK
    for (uint32_t h = start; h < start + count; ++h) {
        const auto addr = get_tile_l1_byte_address(get_operand_id(factor), h);
        auto values = reinterpret_cast<volatile uint32_t*>(addr);
        uint32_t difference = 0;
#pragma GCC unroll 16
        for (uint32_t row = 0; row < 16; ++row) {
            constexpr uint32_t one = delayed ? 0 : 0x3f800000u;
            difference |= values[row * 16] ^ one;
            difference |= values[512 + row * 16] ^ one;
        }
        if constexpr (delayed) {
            difference &= 0x7fffffffu;
        }
        mask |= static_cast<uint32_t>(difference == 0) << h;
    }
    mailbox_write(ckernel::ThreadId::MathThreadId, mask);
    mailbox_write(ckernel::ThreadId::PackThreadId, mask);
#endif
    MATH(mask = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(mask = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return mask;
}

// Given the first PV in slots 0..3, issue the second in 4..7.
// Reuse the same MOP for the second pair. The prior numerator and
// all column sums receive one FP32 addition, with no scale changes.
template <uint32_t scores, uint32_t v>
inline void unchanged_group(uint32_t state, uint32_t next, uint32_t out) {
    for (uint32_t pair = 0; pair < heads / 2; ++pair) {
        if (pair) {
            tile_regs_acquire();
            matmul_block_k<true>(scores, v, pair * 8, 0, 0, false, 4, 1, 4, 4, 4);
        }
        matmul_block_k<true>(scores, v, pair * 8 + 4, 0, 4, false, 4, 1, 4, 4, 4);
        tile_regs_commit();
        tile_regs_wait();
        if (!pair) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t j = 0; j < 8; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    reconfig_data_format_srca(state + 1);
    copy_init(state + 1);
    tile_regs_acquire();
    for (uint32_t h = 0; h < heads; ++h) {
        copy_tile(state + 1, h, h);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t h = 0; h < heads; ++h) {
        pack_tile(h, next + 1);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_release();
}

// Keep the P @ V product in DEST while applying the rescaled
// numerator from the preceding pages. Apply the same rescaling to
// the full tile of column sums before their final row reduction.
template <uint32_t scores, uint32_t v, uint32_t factor>
inline void output_page(uint32_t state, uint32_t next, bool initial, uint32_t out) {
    const auto old = out;
    cb_wait_front(v, 16);
    cb_wait_front(scores, heads * 4);
    if (!initial) {
        cb_wait_front(factor, heads);
        cb_wait_front(old, heads * 4);
        cb_wait_front(state + 1, heads);
        cb_wait_front(next + 1, heads);
    }
    if (initial) {
        cb_reserve_back(out, heads * 4);
    }
    pack_reconfig_data_format(out);
    constexpr bool grouped = all_pv && heads % 2 == 0;
    uint32_t mask = 0;
    for (uint32_t h = 0; h < heads; ++h) {
        reconfig_data_format(v, scores);
        matmul_block_init<true>(scores, v, false, 4, 1, 4);
        tile_regs_acquire();
        matmul_block_k<true>(scores, v, h * 4, 0, 0, false, 4, 1, 4, 4, 4);
        if (!initial && (!grouped || h == 0)) {
            mask = unity_mask(factor, h, grouped ? heads : 1);
        }
        if (grouped && h == 0 && mask == ((1u << heads) - 1)) {
            unchanged_group<scores, v>(state, next, out);
            break;
        }
        const bool unchanged = (mask >> h) & 1;
        const bool direct = !add_only && unchanged;
        if (!initial) {
            reconfig_data_format_srca(factor);
            copy_init(factor);
            if (add_only && unchanged) {
                // The SFPU add fallback keeps the original arithmetic
                // unit, avoiding any pack-adder rounding assumption.
                for (uint32_t j = 0; j < 4; ++j) {
                    copy_tile(old, h * 4 + j, 4 + j);
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < 4; ++j) {
                    add_binary_tile(4 + j, j, j);
                }
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                add_binary_tile_init();
                add_binary_tile(5, 6, 6);
            } else if (direct && direct_sum) {
                copy_tile(state + 1, h, 6);
            } else {
                copy_tile(factor, h, 4);
                if constexpr (delayed) {
                    exp_tile_init<false>();
                    MATH((exp_tile_first_column<false, 0x3F80>(4)));
                }
                if (!direct) {
                    for (uint32_t j = 0; j < 4; j += 2) {
                        copy_tile(old, h * 4 + j, 5);
                        copy_tile(old, h * 4 + j + 1, 6);
                        sfpu_bcast_col_init();
                        ckernel::cascade_rescale_add<2>(j);
                    }
                }
                // Slots 5 and 6 retire after the last numerator update.
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                sfpu_bcast_col_init();
                ckernel::cascade_rescale_add<1>(6);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if (direct) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, out);
        }
        if (direct && !direct_sum) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
        if (!initial) {
            pack_tile(6, next + 1);
        }
        if (direct && direct_sum) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
        tile_regs_release();
    }
    cb_pop_front(v, 16);
    cb_pop_front(scores, heads * 4);
    if (!initial) {
        cb_pop_front(old, heads * 4);
        cb_reserve_back(out, heads * 4);
        cb_pop_front(state + 1, heads);
        cb_pop_front(factor, heads);
        cb_pop_front(next + 1, heads);
        cb_reserve_back(next + 1, heads);
        cb_push_back(next + 1, heads);
    }
    cb_push_back(out, heads * 4);
}
