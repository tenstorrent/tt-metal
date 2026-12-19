// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both placements consume the same panels from the six scans.
template <uint32_t input, uint32_t down, uint32_t chunk>
ALWI void project_down(uint32_t rows, bool last = true) {
#if defined(NEMO_SHORT_W2) || defined(NEMO_GDP_WIDE_GATE)
    // The packed loop already computes each tile row independently.
    static_assert(input == 15 && down == 3 && chunk == 12);
    constexpr uint32_t n = 1;
#else
    constexpr uint32_t n = 2;
#endif
    reconfig_data_format<SrcOrder::Reverse>(input, 19);
#ifdef NEMO_PACK_STRIPES
    matmul_block_init<true>(input, 19, 0, 1, 1, chunk);
    pack_untilize_dest_init<down>(17);
#else
    matmul_block_init<true>(input, 19, 0, 1, n, chunk);
#endif
    cb_wait_front(19, down * chunk);
    for (uint32_t start = 0; start < rows; start += 32 * n) {
        cb_wait_front(input, n * chunk);
#ifdef NEMO_PACK_STRIPES
        for (uint32_t i = 0; i < n; ++i) {
            cb_reserve_back(17, down);
            tile_regs_acquire();
            for (uint32_t c = 0; c < down; ++c) {
                matmul_block_k<true>(input, 19, i * chunk, c * chunk, c, 0, 1, 1, chunk, chunk, 1);
            }
#ifdef NEMO_GDP_PROMPT_TP
            // Unscaled binary16 via the decode wire format. Here all
            // four faces are live, including the lower halves of tiles.
            static_assert(input == 15 && down == 3 && chunk == 12);
            binop_with_scalar_tile_init();
            for (uint32_t c = 0; c < down; ++c) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ffn_tp::encode_face<8>, c, VectorMode::RC)));
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<down>(17);
            tile_regs_release();
            cb_push_back(17, down);
        }
#else
        for (uint32_t c = 0; c < down; ++c) {
            cb_reserve_back(16, n);
            tile_regs_acquire();
            matmul_block_k<true>(input, 19, 0, c * chunk, 0, 0, 1, n, chunk, chunk, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, 16);
            }
            tile_regs_release();
            cb_push_back(16, n);
        }
#endif
        cb_pop_front(input, n * chunk);
    }
#ifdef NEMO_PACK_STRIPES
    pack_untilize_uninit(17);
#endif
    if (last) {
        cb_pop_front(19, down * chunk);
    }
}
