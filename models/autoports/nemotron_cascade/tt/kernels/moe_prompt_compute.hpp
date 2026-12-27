// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef GROUPED_SHARED
// Each shared up column serves all valid blocks. CB58 is immutable after
// publication and is consumed by the writer on another set of workers.
inline void shared_projection(uint32_t core, uint32_t count, bool pad) {
    constexpr uint32_t step = GROUPED_SHARED == 1 ? 1 : 2;
    if (core < 30) {
        cb_reserve_back(58, 4);
        cb_wait_front(3, 84);
        reconfig_data_format<SrcOrder::Reverse>(2, 3);
        pack_reconfig_data_format(58);
        for (uint32_t b = 0; b < count; b++) {
            cb_wait_front(2, 90);
            tile_regs_acquire();
            matmul_init(2, 3);
            for (uint32_t k = 0; k < 84; k++) {
                matmul_tiles(2, 3, k, k, 0);
            }
            relu_tile_init();
            relu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 58);
            tile_regs_release();
            cb_pop_front(2, 90);
        }
        cb_pop_front(3, 84);
        cb_push_back(58, 4);
    }
    if (core < 84) {
        if (pad) {
            cb_wait_front(15, 15);
            cb_pop_front(15, 15);
        }
        cb_wait_front(15, 30);
        pack_reconfig_data_format(20);
        for (uint32_t b = 0; b < count; b++) {
            if (b % step == 0) {
                cb_wait_front(5, 90);
            }
            cb_wait_front(19, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(19);
            copy_init(19);
            copy_tile(19, 0, 0);
            cb_pop_front(19, 1);
            reconfig_data_format<SrcOrder::Reverse>(5, 15);
            matmul_init(5, 15);
            for (uint32_t k = 0; k < 30; ++k) {
                matmul_tiles(5, 15, k * step + b % step, k, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(20, 1);
            pack_tile(0, 20);
            cb_push_back(20, 1);
            tile_regs_release();
            if ((b + 1) % step == 0 || b + 1 == count) {
                cb_pop_front(5, 90);
            }
        }
        cb_pop_front(15, 30);
    }
}
#endif

#ifdef LAUNCH_TILES
template <bool hold>
inline void early_up() {
    cb_wait_front(59, LAUNCH_TILES);
    reconfig_data_format<SrcOrder::Reverse>(2, expert_up);
    tile_regs_acquire();
    matmul_init(2, expert_up);
    if constexpr (hold) {
        cb_wait_front(expert_up, 84);
    }
    // Both activation buffers have identical unpack format. Issue
    // four FMAs per weight burst and retain the same DST accumulator.
    auto range = []<uint32_t input>(uint32_t start, uint32_t stop) {
        for (uint32_t k = start; k < stop; k += 4) {
            if constexpr (!hold) {
                cb_wait_front(expert_up, 4);
            }
            for (uint32_t j = 0; j < 4; ++j) {
                matmul_tiles(input, expert_up, k + j, hold ? k + j : j, 0);
            }
            if constexpr (!hold) {
                cb_pop_front(expert_up, 4);
            }
        }
    };
    range.template operator()<59>(0, LAUNCH_TILES);
    cb_pop_front(59, LAUNCH_TILES);
    cb_wait_front(2, 90);
    range.template operator()<2>(LAUNCH_TILES, 84);
}
#endif

inline void prompt_compute(uint32_t core) {
#ifdef LONG_PROMPT
    constexpr uint32_t blocks = LONG_PROMPT;
#ifdef SINGLE_PAGE_BUCKETS
#if !defined(BATCH_ROUTER) || !defined(PARALLEL_BUCKET) || RETAIN_DOWN != 2
#error "Independent page buckets need paired router blocks and retained down columns"
#endif
    static_assert(blocks == 4);
#else
    static_assert(blocks == 8 || blocks == 16 || blocks == 32);
#endif
#else
    constexpr uint32_t blocks = 4;
#endif
#ifdef BATCH_ROUTER
    for (uint32_t b = 0; b < blocks; b += 4) {
        normalize(core);
        if (core >= 84) {
#else
    for (uint32_t b = 0; b < blocks; b++) {
        normalize(core);
#ifdef PIPELINE_ROUTER
        if (core >= 96) {
#else
        if (core < 4) {
#endif
#endif
            cb_wait_front(2, 90);
            reconfig_data_format<SrcOrder::Reverse>(2, 3);
            router_score();
            cb_pop_front(2, 90);
        }
    }
#ifdef BATCH_ROUTER
    if (core >= 84) {
#ifndef GATE_PLANES
        cb_pop_front(3, 84);
#endif
    } else {
        cb_pop_front(1, 1);
    }
#endif
    cb_wait_front(18, 1);
#ifdef LONG_PROMPT
    const uint32_t count = read_tile_value(18, 0, 0);
    const uint32_t groups = (count + 5) / 6;
#else
    const auto groups = read_tile_value(18, 0, 0);
#if SHARED_TAIL & 1
    const auto shared_start = read_tile_value(18, 0, 96);
    const auto pad = read_tile_value(18, 0, 97);
#endif
#endif
    for (uint32_t g = 0; g < groups; g++) {
#ifdef GROUPED_SHARED
        if (g == shared_start) {
            shared_projection(core, groups - g, pad);
            break;
        }
#endif
#ifdef LONG_PROMPT
        const uint32_t steps = count - 6 * g > 6 ? 6 : count - 6 * g;
        constexpr uint32_t ktiles = 15;
        const uint32_t width = steps * 15;
#else
        constexpr uint32_t steps = 1;
#ifdef CARRY_EXPERT
        const auto descriptor = read_tile_value(18, 0, g + 1);
        const auto width = (descriptor & 7) * 15;
        const auto column = descriptor >> 8;
        const bool repeat = descriptor & 8;
#else
        const auto width = read_tile_value(18, 0, g + 1) * 15;
#endif
        const auto ktiles = width;
#endif
#ifdef CARRY_EXPERT
        if (column < width) {
#else
        if (core < width) {
#endif
#ifdef LAUNCH_TILES
            if (read_tile_value(18, 0, 96 + g)) {
                early_up<true>();
            } else {
                early_up<false>();
            }
#else
            cb_wait_front(2, 90);
            reconfig_data_format<SrcOrder::Reverse>(2, expert_up);
#ifdef ABLATE_EXPERT
            if (get_arg_val<uint32_t>(19) & 4) {
                tile_regs_acquire();
                matmul_init(2, expert_up);
#if (DENSE_TILES & 2) || (SHARED_TAIL & 1)
#if SHARED_TAIL & 1
                if (g >= shared_start && g + 1 < groups) {
#else
                if (read_tile_value(18, 0, 96 + g)) {
#endif
                    cb_wait_front(expert_up, 84);
                } else
#endif
                {
                    for (uint32_t k = 0; k < 84; k += 4) {
                        cb_wait_front(expert_up, 4);
                        cb_pop_front(expert_up, 4);
                    }
                }
            } else
#endif
            {
#if (DENSE_TILES & 2) || (SHARED_TAIL & 1)
#if SHARED_TAIL & 1
                bool hold = g >= shared_start && g + 1 < groups;
#if CARRY_EXPERT & 2
                hold |= repeat && column >= width - 15;
#endif
#else
                const auto hold = read_tile_value(18, 0, 96 + g);
#endif
                if (hold) {
                    tile_regs_acquire();
                    matmul_init(2, expert_up);
                    cb_wait_front(expert_up, 84);
                    for (uint32_t k = 0; k < 84; k++) {
                        matmul_tiles(2, expert_up, k, k, 0);
#ifdef WIDE_EXPERT
                        matmul_tiles(60, expert_up, k, k, 0);
#endif
                    }
                } else
#endif
                {
#ifdef PAIRED_EXPERT_UP
                    tile_regs_acquire();
                    matmul_init(2, expert_up);
                    for (uint32_t k = 0; k < 84; k += 6) {
                        cb_wait_front(expert_up, 12);
                        for (uint32_t j = 0; j < 6; ++j) {
                            matmul_tiles(2, expert_up, k + j, 2 * j, 0);
                            matmul_tiles(2, expert_up, k + j, 2 * j + 1, 0);
                            matmul_tiles(60, expert_up, k + j, 2 * j, 0);
                            matmul_tiles(60, expert_up, k + j, 2 * j + 1, 0);
                        }
                        cb_pop_front(expert_up, 12);
                    }
#else
                    product<2, expert_up, 84, 4>();
#endif
                }
            }
#endif
            relu_tile_init();
            relu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            cb_wait_front(13, 1);
#ifdef BFP8_UP
            reconfig_data_format_srca(13);
#endif
            copy_init(13);
            copy_tile(13, 0, 1);
#ifdef WIDE_EXPERT
            unpack_gate();
#endif
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            cb_pop_front(13, 1);
#ifdef WIDE_EXPERT
            emit_pair<21>();
#else
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(21, 1);
            pack_reconfig_data_format(21);
            pack_tile(0, 21);
            cb_push_back(21, 1);
            tile_regs_release();
#endif
            cb_pop_front(2, 90);
        }
        if (core < 84) {
#ifdef RETAIN_DOWN
            const auto retire = read_tile_value(18, 0, g + 1);
#endif
            for (uint32_t s = 0; s < steps; s++) {
                cb_wait_front(19, 1);
                tile_regs_acquire();
                reconfig_data_format_srca(19);
                copy_init(19);
                copy_tile(19, 0, 0);
                cb_pop_front(19, 1);
                cb_wait_front(5, 90);
                reconfig_data_format<SrcOrder::Reverse>(5, 15);
                matmul_init(5, 15);
#ifdef PAIRED_EXPERT_DOWN
                for (uint32_t k = 0; k < ktiles; k += 15) {
                    cb_wait_front(15, 30);
                    for (uint32_t j = 0; j < 15; ++j) {
                        const uint32_t a = s * 15 + k + j;
                        matmul_tiles(5, 15, a, 2 * j, 0);
                        matmul_tiles(60, 15, a, 2 * j, 0);
                        matmul_tiles(5, 15, a, 2 * j + 1, 0);
                        matmul_tiles(60, 15, a, 2 * j + 1, 0);
                    }
#ifdef RETAIN_DOWN
                    if ((retire >> s) & 1)
#endif
                    {
                        cb_pop_front(15, 30);
                    }
                }
#elif defined(RETAIN_DOWN)
                cb_wait_front(15, 15);
#ifdef ABLATE_EXPERT
                if (!(get_arg_val<uint32_t>(19) & 4))
#endif
                    for (uint32_t k = 0; k < 15; ++k) {
                        matmul_tiles(5, 15, s * 15 + k, k, 0);
#ifdef WIDE_EXPERT
                        matmul_tiles(60, 15, s * 15 + k, k, 0);
#endif
                    }
                if ((retire >> s) & 1) {
                    cb_pop_front(15, 15);
                }
#else
#if SHARED_TAIL & 1
                if (g >= shared_start) {
                    if (g == shared_start && pad) {
                        cb_wait_front(15, 15);
                        cb_pop_front(15, 15);
                    }
                    cb_wait_front(15, 30);
#ifdef ABLATE_EXPERT
                    if (!(get_arg_val<uint32_t>(19) & 4))
#endif
                        for (uint32_t k = 0; k < 30; ++k) {
                            matmul_tiles(5, 15, k, k, 0);
#ifdef WIDE_EXPERT
                            matmul_tiles(60, 15, k, k, 0);
#endif
                        }
                    if (g + 1 == groups) {
                        cb_pop_front(15, 30);
                    }
                } else
#endif
#if CARRY_EXPERT & 1
                    for (uint32_t k = 0; k < ktiles; k += 15) {
                        cb_wait_front(15, 15);
                        for (uint32_t j = 0; j < 15; j++) {
                            matmul_tiles(5, 15, k + j, j, 0);
#ifdef WIDE_EXPERT
                            matmul_tiles(60, 15, k + j, j, 0);
#endif
                        }
                        if (k + 15 < ktiles || !repeat) {
                            cb_pop_front(15, 15);
                        }
                    }
#else
                for (uint32_t k = 0; k < ktiles; k += 5) {
                    cb_wait_front(15, 5);
#ifdef ABLATE_EXPERT
                    if (!(get_arg_val<uint32_t>(19) & 4))
#endif
                        for (uint32_t j = 0; j < 5; ++j) {
                            matmul_tiles(5, 15, s * 15 + k + j, j, 0);
#ifdef WIDE_EXPERT
                            matmul_tiles(60, 15, s * 15 + k + j, j, 0);
#endif
                        }
                    cb_pop_front(15, 5);
                }
#endif
#endif

                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(20, 1);
                pack_reconfig_data_format(20);
                pack_tile(0, 20);
                cb_push_back(20, 1);
                tile_regs_release();
            }
            cb_pop_front(5, 90);
        }
    }
    cb_pop_front(18, 1);
    if (core < 84) {
        cb_wait_front(16, blocks);
        reconfig_data_format_srca(16);
        pack_reconfig_data_format(6);
        copy_init(16);
        for (uint32_t i = 0; i < blocks; i++) {
            tile_regs_acquire();
            copy_tile(16, i, 0);
            emit();
#ifdef EXPERT_TP
            if ((i & 3) == 3) {
                for (uint32_t r = 0; r < 4; ++r) {
#if TP_OWNER
                    if (r != get_arg_val<uint32_t>(13)) {
                        cb_wait_front(35, 1);
                        cb_pop_front(35, 1);
                        continue;
                    }
#endif
                    collective_sum(core);
                }
                // The source and destination now both hold FP32 data.
                reconfig_data_format_srca(16);
                pack_reconfig_data_format(6);
                copy_init(16);
            }
#endif
        }
        cb_pop_front(16, blocks);
    }
}
