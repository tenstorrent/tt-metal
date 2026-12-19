// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "local.hpp"
#include "../kernels/residual.hpp"

#ifdef INK_FOLD_RUN
namespace ckernel {
// UNPACK keeps the two operands for each weight adjacent in time.
// The two masks of WO and down are consecutive tiles. QKV uses the
// same offset in two distinct banks. MATH sees one K run in either case.
template <unsigned X, unsigned Y, unsigned W, unsigned Block>
ALWI void folded_run(unsigned first, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(W, X, call_line);
    if constexpr (X != Y) {
        state_configure(W, Y, call_line);
    }
    UNPACK(({
        for (unsigned j = 0; j < Block; ++j) {
            const unsigned offset = first + (X == Y ? 2 * j : j);
            llk_unpack_AB_matmul(X, W, offset, j, 1, 1, 1);
            llk_unpack_AB_matmul(Y, W, offset + (X == Y), j, 1, 1, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(X, W, 0, 0, 1, 1, 2 * Block)));
}
}  // namespace ckernel
#endif

namespace ink::local {
#ifdef INK_QKV_PIPE
// Each 24-tile interval of CB2 receives its own eight compact
// stripes. Expanding one interval never touches an earlier product.
constexpr unsigned fold_wave = 24;
#else
constexpr unsigned fold_wave = 72;
#endif

#if defined(TRISC_PACK) && defined(__riscv_vector)
// Mask two of sixteen elements. The position repeats every eight K
// lanes in both faces. Each value is moved once, with no casts.
template <unsigned Lane>
inline void masked_row(uint16_t* dst, vuint16m2_t src, vuint16m2_t col) {
    auto zero = __riscv_vmv_v_x_u16m2(0, 16);
    auto keep = __riscv_vmseq_vx_u16m2_b8(col, Lane, 16);
    __riscv_vse16_v_u16m2(dst + (Lane % 4) * 16, __riscv_vmerge_vvm_u16m2(zero, src, keep, 16), 16);
}
inline void split_row(uint16_t* first, uint16_t* second, vuint16m2_t src, vuint16m2_t col) {
    masked_row<0>(first, src, col);
    masked_row<1>(first, src, col);
    masked_row<2>(first, src, col);
    masked_row<3>(first, src, col);
    masked_row<4>(second, src, col);
    masked_row<5>(second, src, col);
    masked_row<6>(second, src, col);
    masked_row<7>(second, src, col);
}

#ifdef INK_MASK_QKV_ROWS
static_assert(INK_FOLD_ROWS == INK_COMPACT_ROWS && (INK_FOLD_ROWS == 2 || INK_FOLD_ROWS == 4));
// A compact stripe holds each token's 96 high words and 96 low
// words together. Collect the same 16 columns from every token into
// one vector so each K lane needs only one store per face.
static __attribute__((noinline)) void expand(uint16_t* first, uint16_t* landing) {
    constexpr unsigned n = INK_FOLD_ROWS * 16;
    const auto col = __riscv_vand_vx_u16m8(__riscv_vid_v_u16m8(n), 7, n);
#ifdef INK_MASK_QKV_FACES
    // Reading each complete face before its stores lets even face
    // zero overlap the destination without a separate scratch copy.
    for (unsigned face = fold_wave * 4; face != 0;) {
        --face;
        auto x = first + face * 256;
        auto y = landing + face * 256;
        auto v = __riscv_vle16_v_u16m8(landing + face * n, n);
#else
    // CB2 writes descend through the compact input bank. Only the
    // first tile overlaps an unread face. Save its sources in CB0.
#pragma GCC unroll 1
    for (unsigned f = 0; f < 4; ++f) {
#pragma GCC unroll 1
        for (unsigned r = 0; r < INK_FOLD_ROWS; ++r) {
            auto input = landing + r * 192 + (f / 2) * 96 + (f % 2) * 16;
            __riscv_vse16_v_u16m2(first + f * 256 + r * 16, __riscv_vle16_v_u16m2(input, 16), 16);
        }
    }
    auto v = __riscv_vundefined_u16m8();
    for (unsigned face = fold_wave * 4; face != 0;) {
        --face;
        const unsigned k = face / 4;
        const unsigned f = face % 4;
        auto x = first + face * 256;
        auto y = landing + face * 256;
        if (k == 0) {
            v = __riscv_vle16_v_u16m8(x, n);
        } else {
            auto input = landing + (k / 3) * 192 * INK_FOLD_ROWS + (k % 3) * 32 + (f / 2) * 96 + (f % 2) * 16;
            v = __riscv_vset_v_u16m2_u16m8(v, 0, __riscv_vle16_v_u16m2(input, 16));
            v = __riscv_vset_v_u16m2_u16m8(v, 1, __riscv_vle16_v_u16m2(input + 192, 16));
            if constexpr (INK_FOLD_ROWS == 4) {
                v = __riscv_vset_v_u16m2_u16m8(v, 2, __riscv_vle16_v_u16m2(input + 384, 16));
                v = __riscv_vset_v_u16m2_u16m8(v, 3, __riscv_vle16_v_u16m2(input + 576, 16));
            }
        }
#endif
#pragma GCC unroll 8
        for (unsigned lane = 0; lane < 8; ++lane) {
#ifdef INK_MASK_QKV_FACES
            auto skip = __riscv_vmsne_vx_u16m8_b2(col, lane, n);
#else
            vbool2_t skip;
            if (lane == 0) {
                // Regenerate lane zero from a repeating skip bitmap.
                // Hoisting eight predicates spills one mask per face.
                unsigned bits = 0xfe;
                asm volatile("" : "+r"(bits));
                skip = __riscv_vreinterpret_v_u8m1_b2(__riscv_vmv_v_x_u8m1(bits, n / 8));
            } else {
                skip = __riscv_vmsne_vx_u16m8_b2(col, lane, n);
            }
#endif
            const auto data = __riscv_vmerge_vxm_u16m8(v, 0, skip, n);
            __riscv_vse16_v_u16m8((lane < 4 ? x : y) + lane % 4 * n, data, n);
            asm volatile("" ::: "memory");
        }
    }
}
#elif defined(INK_EXPAND_MASK) || defined(INK_EXPAND_UNROLL) || defined(INK_FOLD_BATCH)
static __attribute__((noinline)) void expand(uint16_t* first, uint16_t* landing) {
    // One pair of live words per mask. Reuse each register across the wave.
    const auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
    const auto zero = __riscv_vmv_v_x_u16m2(0, 16);
    auto mask = [&](unsigned n) {
        return __riscv_vmerge_vxm_u16m2(zero, 65535, __riscv_vmseq_vx_u16m2_b8(col, n, 16), 16);
    };
    const auto m0 = mask(0);
    const auto m1 = mask(1);
    const auto m2 = mask(2);
    const auto m3 = mask(3);
    const auto m4 = mask(4);
    const auto m5 = mask(5);
    const auto m6 = mask(6);
    const auto m7 = mask(7);

#ifdef INK_FOLD_COMPACT
    static_assert(INK_FOLD_ROWS == INK_COMPACT_ROWS && INK_FOLD_ROWS <= 4);
    // Copy only column zero's four face fragments into the first
    // output tile. For all other tiles, descending order keeps the
    // second bank above every unread compact fragment in CB2.
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned r = 0; r < INK_FOLD_ROWS; ++r) {
            auto src = landing + r * 192 + (j / 2) * 96 + (j % 2) * 16;
            __riscv_vse16_v_u16m2(first + j * 256 + r * 16, __riscv_vle16_v_u16m2(src, 16), 16);
        }
    }
    for (unsigned face = fold_wave * 4; face != 0;) {
        --face;
        const unsigned k = face / 4;
        const unsigned j = face % 4;
        const auto src = landing + (k / 3) * 192 * INK_FOLD_ROWS + (k % 3) * 32 + (j / 2) * 96 + (j % 2) * 16;
#pragma GCC unroll 4
        for (int row = INK_FOLD_ROWS - 1; row >= 0; --row) {
            auto input = k == 0 ? first + face * 256 + row * 16 : src + row * 192;
            auto v = __riscv_vle16_v_u16m2(input, 16);
            auto x = first + face * 256 + row * 64;
            auto y = landing + face * 256 + row * 64;
#elif defined(INK_FOLD_BATCH)
    // Each input face already contains one high or low component.
    // Expand the last row first to keep the remaining sources intact.
    for (unsigned face = 0; face < 72 * 4; ++face) {
#pragma GCC unroll 4
        for (int row = INK_FOLD_ROWS - 1; row >= 0; --row) {
            auto v = __riscv_vle16_v_u16m2(first + face * 256 + row * 16, 16);
            auto x = first + face * 256 + row * 64;
            auto y = landing + face * 256 + row * 64;
#else
    // Process faces in descending order. At k=0, writing face zero
    // in landing overwrites the source of face one.
    for (unsigned k = fold_wave; k != 0;) {
        --k;
        auto src = landing + (k / 3) * 192 + (k % 3) * 32;
#ifdef INK_EXPAND_UNROLL
#pragma GCC unroll 4
#else
#pragma GCC unroll 1
#endif
        for (int j = 3; j >= 0; --j) {
            auto v = __riscv_vle16_v_u16m2(src + (j / 2) * 96 + (j % 2) * 16, 16);
            auto x = first + k * 1024 + j * 256;
            auto y = landing + k * 1024 + j * 256;
#endif
            __riscv_vse16_v_u16m2(x + 0, __riscv_vand_vv_u16m2(v, m0, 16), 16);
            __riscv_vse16_v_u16m2(x + 16, __riscv_vand_vv_u16m2(v, m1, 16), 16);
            __riscv_vse16_v_u16m2(x + 32, __riscv_vand_vv_u16m2(v, m2, 16), 16);
            __riscv_vse16_v_u16m2(x + 48, __riscv_vand_vv_u16m2(v, m3, 16), 16);
            __riscv_vse16_v_u16m2(y + 0, __riscv_vand_vv_u16m2(v, m4, 16), 16);
            __riscv_vse16_v_u16m2(y + 16, __riscv_vand_vv_u16m2(v, m5, 16), 16);
            __riscv_vse16_v_u16m2(y + 32, __riscv_vand_vv_u16m2(v, m6, 16), 16);
            __riscv_vse16_v_u16m2(y + 48, __riscv_vand_vv_u16m2(v, m7, 16), 16);
        }
    }
}
#elif defined(INK_EXPAND_LOOP)
static __attribute__((noinline)) void expand(uint16_t* first, uint16_t* landing) {
    auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
    // The compact stripes start at the bottom of the CB2
    // interval. Expand backwards so that the new second
    // bank never overwrites unread inputs.
    for (unsigned k = fold_wave; k != 0;) {
        --k;
        auto src = landing + (k / 3) * 192 + (k % 3) * 32;
        auto x = first + k * 1024;
        auto y = landing + k * 1024;
        // At k == 0 the outputs overlap the source of all four faces.
        // Write that first stripe in reverse face order too.
#pragma GCC unroll 1
        for (int j = 3; j >= 0; --j) {
            auto v = __riscv_vle16_v_u16m2(src + (j / 2) * 96 + (j % 2) * 16, 16);
            split_row(x + j * 256, y + j * 256, v, col);
        }
    }
}

#elif defined(INK_EXPAND_GATHER)
// For each pair of contraction classes, generate a 32-element
// gather index. Read positions outside VLMAX to produce exact zeros.
template <unsigned Start>
inline vuint16m4_t slots() {
    auto position = __riscv_vid_v_u16m4(32);
    auto row = __riscv_vadd_vx_u16m4(__riscv_vsrl_vx_u16m4(position, 4, 32), Start, 32);
    auto indices = __riscv_vand_vx_u16m4(position, 15, 32);
    auto keep = __riscv_vmseq_vv_u16m4_b4(__riscv_vand_vx_u16m4(indices, 7, 32), row, 32);
    return __riscv_vmerge_vvm_u16m4(__riscv_vmv_v_x_u16m4(65535, 32), indices, keep, 32);
}

static __attribute__((noinline)) void expand(uint16_t* first, uint16_t* landing) {
    const auto s0 = slots<0>();
    const auto s1 = slots<2>();
    const auto s2 = slots<4>();
    const auto s3 = slots<6>();
    // Descending face order preserves every source on the last step,
    // where the second result bank and the four inputs overlap.
    for (unsigned k = fold_wave; k != 0;) {
        --k;
        auto src = landing + (k / 3) * 192 + (k % 3) * 32;
        auto x = first + k * 1024;
        auto y = landing + k * 1024;
#pragma GCC unroll 1
        for (int j = 3; j >= 0; --j) {
            auto v = __riscv_vle16_v_u16m2(src + (j / 2) * 96 + (j % 2) * 16, 16);
            auto full = __riscv_vlmul_ext_v_u16m2_u16m4(v);
            __riscv_vse16_v_u16m4(x + j * 256, __riscv_vrgather_vv_u16m4(full, s0, 32), 32);
            __riscv_vse16_v_u16m4(x + j * 256 + 32, __riscv_vrgather_vv_u16m4(full, s1, 32), 32);
            __riscv_vse16_v_u16m4(y + j * 256, __riscv_vrgather_vv_u16m4(full, s2, 32), 32);
            __riscv_vse16_v_u16m4(y + j * 256 + 32, __riscv_vrgather_vv_u16m4(full, s3, 32), 32);
        }
    }
}
#else
static __attribute__((noinline)) void expand(uint16_t* first, uint16_t* landing) {
    auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
    // The compact stripes start at the bottom of the CB2
    // interval. Expand backwards so that the new second
    // bank never overwrites unread inputs. Load all four faces
    // before writing any of them, including on the last iteration.
    for (unsigned k = fold_wave; k != 0;) {
        --k;
        auto src = landing + (k / 3) * 192 + (k % 3) * 32;
        auto a = __riscv_vle16_v_u16m2(src, 16);
        auto b = __riscv_vle16_v_u16m2(src + 16, 16);
        auto c = __riscv_vle16_v_u16m2(src + 96, 16);
        auto d = __riscv_vle16_v_u16m2(src + 112, 16);
        auto x = first + k * 1024;
        auto y = landing + k * 1024;
        split_row(x, y, a, col);
        split_row(x + 256, y + 256, b, col);
        split_row(x + 512, y + 512, c, col);
        split_row(x + 768, y + 768, d, col);
    }
}

#endif
inline rv::Vec reduce_rows(const float* bank) {
    using namespace rv;
    return add(add(read(bank), read(bank + 16)), add(read(bank + 32), read(bank + 48)));
}
inline rv::Vec reduce_qkv(const float* bank) {
    using namespace rv;
#ifdef INK_MASK_QKV_ROWS
    constexpr unsigned stride = INK_FOLD_ROWS * 16;
#else
    constexpr unsigned stride = 16;
#endif
#ifdef INK_QKV_SIGNS
    return add(sub(read(bank), read(bank + stride)), sub(read(bank + 2 * stride), read(bank + 3 * stride)));
#else
    return add(add(read(bank), read(bank + stride)), add(read(bank + 2 * stride), read(bank + 3 * stride)));
#endif
}
#endif

inline void folded_input() {
    DataflowBuffer landing(2), x(0);
    landing.wait_front(72);
    x.reserve_back(fold_wave);
    [[maybe_unused]] const auto input = landing.get_tile_address(0);
    for (unsigned k = 0; k < 72; k += fold_wave) {
        if (k != 0) {
            x.reserve_back(fold_wave);
        }
#if defined(TRISC_PACK) && defined(__riscv_vector)
        expand(reinterpret_cast<uint16_t*>(x.get_write_ptr() << 4), reinterpret_cast<uint16_t*>(input + k * 2048));
#endif
        // CB0 publishes both banks for this wave. CB2 stays reserved
        // until UNPACK consumes all 72 tiles of the second bank.
        x.push_back(fold_wave);
    }
}

#ifdef INK_FOLD_BATCH
inline void fold_tiled() {
    DataflowBuffer landing(2), x(0);
    x.wait_front(72);
    landing.reserve_back(72);
    [[maybe_unused]] const auto input = x.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    expand(reinterpret_cast<uint16_t*>(input), reinterpret_cast<uint16_t*>(landing.get_write_ptr() << 4));
#endif
    // PACK writes both banks. UNPACK must see its new reservation
    // before using even the first bank, which was modified in place.
    landing.push_back(72);
    landing.wait_front(72);
}
#endif

inline void folded_product() {
    DataflowBuffer x(0), w(48);
#ifndef INK_QKV_PIPE
    x.wait_front(72);
#endif
    reconfig_data_format<SrcOrder::Reverse>(0, 48);
#ifdef INK_FOLD_RUN
    matmul_block_init<true>(0, 48);
#else
    matmul_block_init(0, 48);
#endif
#ifdef INK_HALF_QKV
    attn::half_inputs<false>();
#endif
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += 24) {
#ifdef INK_QKV_PIPE
        x.wait_front(k + 24);
#endif
        w.wait_front(24);
#ifdef INK_FOLD_RUN
        ckernel::folded_run<0, 2, 48, 24>(k);
#else
        for (unsigned j = 0; j < 24; ++j) {
            matmul_block(0, 48, k + j, j, 0, 0, 1, 1, 1);
            matmul_block(2, 48, k + j, j, 0, 0, 1, 1, 1);
        }
#endif
        w.pop_front(24);
    }
    x.pop_front(72);
}
}  // namespace ink::local
