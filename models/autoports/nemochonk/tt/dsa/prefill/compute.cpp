// SPDX-License-Identifier: Apache-2.0
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "common.hpp"
#ifdef NEMO_FOUR_CONSUME
#include "four_consume.hpp"
#endif
#ifdef NEMO_TEAM_REFINE
#include "refine_team.hpp"
#endif
#ifdef NEMO_FOUR_SCATTER
#include "four_scatter.hpp"
#endif
#ifdef KEY_MASKS
#include "key_masks.hpp"
#endif
#include "../cache_compute.hpp"
#include "norm.hpp"

namespace pf {
ALWI void configure(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
}

template <uint32_t In, uint32_t Out, uint32_t Width, uint32_t Height = 1>
ALWI void tilize_rows([[maybe_unused]] bool expanded = false) {
#ifdef BFP8_CACHE
#ifdef EXPAND_COMPACT
    if (In == DATA && !expanded) {
#else
    if constexpr (In == DATA) {
#endif
        cb_reserve_back(Out, Width * Height);
#ifdef KV_PAIRS
        constexpr uint32_t rows = Height % 2 ? 1 : 2;
#else
        constexpr uint32_t rows = 1;
#endif
        for (uint32_t i = 0; i < Height; i += rows) {
#ifdef SPLIT_KV
            packed_kv::convert<47, DATA, 8, SECOND_DATA, rows>();
#else
            packed_kv::convert<47, DATA, 8>();
#endif
            configure(In, In, Out);
#ifdef FAST_PACKED_TILES
            // Conversion has already expanded these tiles to BF16.
            // The compact split queues are retired by convert().
            fast_tilize_init<true>(In, Width, Out);
#else
            tilize_init(In, Width, Out);
#endif
            for (uint32_t j = 0; j < rows; ++j) {
                cb_wait_front(In, Width);
#ifdef FAST_PACKED_TILES
                fast_tilize_block<true>(In, Width, Out, 0, (i + j) * Width);
#else
                tilize_block(In, Width, Out, 0, (i + j) * Width);
#endif
                cb_pop_front(In, Width);
            }
#ifdef FAST_PACKED_TILES
            fast_tilize_uninit<true>(In, Out, Width);
#else
            tilize_uninit(In, Out);
#endif
        }
        cb_push_back(Out, Width * Height);
        cb_wait_front(Out, Width * Height);
        return;
    }
#endif
    configure(In, In, Out);
#ifdef FAST_TILES
    if constexpr (In == IK_RM || In == DATA) {
        fast_tilize_init<true>(In, Width, Out);
        cb_reserve_back(Out, Width * Height);
        for (uint32_t i = 0; i < Height; ++i) {
            cb_wait_front(In, Width);
#ifdef SPLIT_KV
            if constexpr (In == DATA) {
                cb_wait_front(SECOND_DATA, Width);
            }
#endif
            fast_tilize_block<true>(In, Width, Out, 0, i * Width);
            cb_pop_front(In, Width);
#ifdef SPLIT_KV
            if constexpr (In == DATA) {
                cb_pop_front(SECOND_DATA, Width);
            }
#endif
        }
        fast_tilize_uninit<true>(In, Out, Width);
        cb_push_back(Out, Width * Height);
        cb_wait_front(Out, Width * Height);
        return;
    }
#endif
#ifdef EXPAND_COMPACT
    constexpr auto secondary = EXPANDED_PEER;
#else
    [[maybe_unused]] constexpr auto secondary = SECOND_DATA;
#endif
    tilize_init(In, Width, Out);
    cb_reserve_back(Out, Width * Height);
    for (uint32_t i = 0; i < Height; ++i) {
        cb_wait_front(In, Width);
#ifdef SPLIT_KV
        if constexpr (In == DATA) {
            cb_wait_front(secondary, Width);
        }
#endif
        tilize_block(In, Width, Out, 0, i * Width);
        cb_pop_front(In, Width);
#ifdef SPLIT_KV
        if constexpr (In == DATA) {
            cb_pop_front(secondary, Width);
        }
#endif
    }
    tilize_uninit(In, Out);
    cb_push_back(Out, Width * Height);
    cb_wait_front(Out, Width * Height);
}

template <uint32_t Out, uint32_t N = 1>
ALWI void pack_result() {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < N; ++i) {
        pack_tile(i, Out);
    }
    tile_regs_release();
}

#if defined(TRISC_MATH) || (defined(TRISC_PACK) && (defined(NEMO_PROBE_PACK_BLEND) || defined(NEMO_PACK_BLEND)))
#ifdef SFPU_KEYS
// Retire the second and third head slots after blending. The raw score
// remains available to the partial-row, boundary and suffix selectors.
inline void encode_key(sfpi::vFloat score) {
    static_assert(PITCH == 4 && QUERIES == 4);
    using namespace sfpi;
    const vUInt bits = as<vUInt>(score);
    const vUInt flipped = bits ^ vUInt(0x80000000u);
    vUInt key = flipped;
    v_if((bits >> 31) != 0u) { key = ~bits; }
    v_endif;
    v_if(flipped == 0u) { key = vUInt(0x80000000u); }
    v_endif;
    // No ordered key is packed as a float directly. Exponent bits
    // 24:23 of a are 01 and bits 30:29 of b are 10. Both operands
    // are normal FP32 and their XOR recovers all 32 bits exactly.
    const vUInt a = (key & vUInt(0xfe7fffffu)) ^ vUInt(0x40800000u);
    const vUInt b = key ^ a;
    dst_reg[PITCH / 2] = as<vFloat>(a);
    dst_reg[PITCH] = as<vFloat>(b);
}
#endif

template <uint32_t W>
inline void blend() {
    // Four rows per SFPU register pair. With eight queries the last two
    // index heads occupy the bottom two faces of each tile.
    constexpr uint32_t second = PITCH / 2;
    constexpr uint32_t third = QUERIES == 8 ? 16 : 4;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < second; ++i) {
        auto v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[0]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[W]);
        v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[second]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[W + second]) + v;
        v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[third]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[W + third]) + v;
        const sfpi::vFloat score = sfpi::max(sfpi::vFloat(sfpi::dst_reg[third + second]), 0.0f) *
                                       sfpi::vFloat(sfpi::dst_reg[W + third + second]) +
                                   v;
        sfpi::dst_reg[0] = score;
#ifdef SFPU_KEYS
        encode_key(score);
#endif
        sfpi::dst_reg++;
    }
}
#ifdef MAX_SCORES
// Preserve all 32 mixed scores and reuse the second head for
// rejection bounds. Combine both faces before reducing each
// eight-instance SFPU lane independently.
template <uint32_t Distance>
ALWI sfpi::vFloat compare_shift(sfpi::vFloat a) {
    auto b = a;
#pragma GCC unroll 4
    for (uint32_t j = 0; j < Distance; ++j) {
        b = sfpi::subvec_shflror1(b);
    }
    return sfpi::max(a, b);
}
#ifdef BLEND_AND_SCREEN
// One register for each face is live across the rejection reduction.
// Every store targets either its original slot or an already read head.
template <uint32_t W, uint32_t Face, bool ShareWeights = false>
ALWI sfpi::vFloat mixed_register() {
    // When mix and threshold share a tile, one copy in the left
    // faces serves both score columns. Arithmetic order is unchanged.
    constexpr uint32_t w = W + (ShareWeights ? 0 : Face);
    auto v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[Face]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[w]);
    v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[Face + 4]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[w + 4]) + v;
    v = sfpi::max(sfpi::vFloat(sfpi::dst_reg[Face + 16]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[w + 16]) + v;
    return sfpi::max(sfpi::vFloat(sfpi::dst_reg[Face + 20]), 0.0f) * sfpi::vFloat(sfpi::dst_reg[w + 20]) + v;
}

#ifdef PILOT_BINS
// The pilot only needs an 11-bit histogram bin. Encode it in the low
// halfword of a normal FP32 value, avoiding any pack-time rounding.
ALWI sfpi::vFloat pilot_bin(sfpi::vFloat a) {
    using namespace sfpi;
    const auto bits = as<vUInt>(a);
    const auto top = (bits >> 18) & vUInt(8191);
    vInt digit = as<vInt>(top) - 3680;
    v_if(digit < 0) { digit = 0; }
    v_endif;
    v_if(digit > 1023) { digit = 1023; }
    v_endif;
    vInt bin = digit + 1024;
    v_if((bits >> 31) != 0u) { bin = 1023 - digit; }
    v_endif;
    v_if(bits == 0x80000000u) { bin = 1024; }
    v_endif;
    return as<vFloat>(as<vUInt>(bin) | vUInt(0x3f800000u));
}

template <uint32_t W>
inline void blend_and_bin() {
    static_assert(QUERIES == 8);
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        sfpi::dst_reg[0] = pilot_bin(mixed_register<W, 0>());
        sfpi::dst_reg[8] = pilot_bin(mixed_register<W, 8>());
        sfpi::dst_reg++;
    }
}
#endif

#ifdef KEY_MASKS
template <uint32_t Distance>
ALWI sfpi::vFloat add_shift(sfpi::vFloat a) {
    auto b = a;
#pragma GCC unroll 4
    for (uint32_t s = 0; s < Distance; ++s) {
        b = sfpi::subvec_shflror1(b);
    }
    return a + b;
}

#ifdef NEMO_FOLD_MASK
#include "fold_mask.hpp"
#else
template <uint32_t W, bool Shared = false>
inline void blend_and_mask() {
    static_assert(QUERIES == 8);
    // Packed layout places the threshold in the top-right face
    // followed by two basis blocks, skipping the bottom-left face.
    constexpr uint32_t t = W + (Shared ? 8 : 32);
    constexpr uint32_t x0 = W + (Shared ? 12 : 40);
    constexpr uint32_t y0 = W + (Shared ? 24 : 48);
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        auto a = mixed_register<W, 0, Shared>();
        auto b = mixed_register<W, 8, Shared>();
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[8] = b;
        const sfpi::vFloat lower = sfpi::dst_reg[t];
        sfpi::vFloat x = sfpi::dst_reg[x0];
        sfpi::vFloat y = sfpi::dst_reg[y0];
        v_if(a < lower) { x = 0.0f; }
        v_endif;
        v_if(b < lower) { y = 0.0f; }
        v_endif;
        // The eight disjoint bit pairs sum exactly. Adding 2^23 moves
        // the integer into the low 16 mantissa bits of a normal FP32.
        auto m = add_shift<1>(x + y);
        m = add_shift<2>(m);
        sfpi::dst_reg[4] = add_shift<4>(m) + 8388608.0f;
        sfpi::dst_reg++;
    }
}
#endif
#endif
template <uint32_t W>
inline void blend_and_screen() {
    static_assert(QUERIES == 8);
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        auto a = mixed_register<W, 0>();
        auto b = mixed_register<W, 8>();
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[8] = b;
        auto m = compare_shift<1>(sfpi::max(a, b));
        m = compare_shift<2>(m);
        sfpi::dst_reg[4] = compare_shift<4>(m);
        sfpi::dst_reg++;
    }
}
#endif

inline void score_maxima() {
#ifdef ROW_MAX
    // Combine both registers of each face, then reduce all eight
    // SFPU instances. All lanes of this row now carry its maximum.
#pragma GCC unroll 2
    for (uint32_t r = 0; r < PITCH / 4; ++r) {
        auto a = sfpi::max(sfpi::vFloat(sfpi::dst_reg[0]), sfpi::vFloat(sfpi::dst_reg[8]));
        auto b = sfpi::max(sfpi::vFloat(sfpi::dst_reg[1]), sfpi::vFloat(sfpi::dst_reg[9]));
        auto m = compare_shift<1>(sfpi::max(a, b));
        m = compare_shift<2>(m);
        m = compare_shift<4>(m);
        sfpi::dst_reg[PITCH / 2] = m;
        sfpi::dst_reg[PITCH / 2 + 1] = m;
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
#else
#pragma GCC unroll 4
    for (uint32_t r = 0; r < PITCH / 2; ++r) {
        auto m = sfpi::max(sfpi::vFloat(sfpi::dst_reg[0]), sfpi::vFloat(sfpi::dst_reg[8]));
#ifndef SCREEN_OCTETS
        m = compare_shift<1>(m);
#endif
        // A two-instance stride preserves the second column bit.
        m = compare_shift<2>(m);
        sfpi::dst_reg[PITCH / 2] = compare_shift<4>(m);
        sfpi::dst_reg++;
    }
#endif
}
#endif
#endif

#ifdef PAIR_STREAM
#ifdef RETAINED_PAIRS
}  // namespace pf
#include "retained.hpp"
namespace pf {
#endif

#ifdef NEMO_PACK_BLEND
static_assert(QUERIES == 8 && SHARDS == 6 && SPLIT_INDEX_ROWS && DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
#if defined(RETAINED_PAIRS) || !defined(KEY_MASKS)
#error "PACK blending requires masked pairs and normal destination clears"
#endif

// As in resident/math.cpp, two empty exchanges drain every old packet
// before changing SFPU owner. The second half-credit can only be acquired
// after the last old packet is released. No CB is consumed or published,
// both exchanges clear normally and the original half parity survives.
ALWI void score_owner_fence() {
    for (uint32_t i = 0; i < 2; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}

ALWI void pack_mask_pair() {
    tile_regs_commit();
#ifdef TRISC_PACK
    // Wait for the whole MATH packet before targeting PACK's half.
    // Include CFG, SYNC and SFPU, then retire SFPU before either pack.
    TTI_SEMWAIT(p_stall::STALL_THREAD, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    SFPU_UNARY_INIT(unused);
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom);
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom);
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
    pack_tile(0, LOGITS);
    pack_tile(1, LOGITS);
    tile_regs_release();
}
#endif

#ifdef NEMO_TWIN_SCORE
}  // namespace pf
#if defined(TRISC_MATH) || (defined(TRISC_PACK) && defined(NEMO_TWIN_PACK))
#include "twin.hpp"
#endif
namespace pf {

#ifdef NEMO_TWIN_PACK
// Transfer SFPU ownership only at the edges of the masked tiled
// interval. Acquiring both empty packets retires all old payloads
// without changing the next half, pack program or LOGITS credits.
ALWI void score_owner_fence() {
    static_assert(DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
    for (uint32_t i = 0; i < 2; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}

// The gate includes CFG, SYNC and SFPU. PACK must use its own half
// and must not begin packing before both score vectors are complete.
ALWI void twin_pack(uint32_t output = LOGITS) {
    tile_regs_commit();
#ifdef TRISC_PACK
    TTI_SEMWAIT(p_stall::STALL_THREAD, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    SFPU_UNARY_INIT(unused);
    _llk_math_eltwise_unary_sfpu_params_(twin::scores, 0, VectorMode::RC_custom);
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
    pack_tile(0, output);
    pack_tile(1, output);
    tile_regs_release();
}
#endif
#endif

ALWI void score_pages(uint32_t source) {
    for (uint32_t tile = 0; tile < 2; ++tile) {
        cb_wait_front(source, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            matmul_tiles(IQ, source, d, d, tile);
        }
        cb_pop_front(source, 4);
    }
}
#endif

#ifdef NEMO_RESIDENT_FOUR
}  // namespace pf
#include "resident_four_compute.hpp"
namespace pf {
#endif

// Input Q and IQ share the first sixteen rows of each full tile
// through CB53. CB54 provides the same view of PROBS. A full tile
// advances the half-height descriptor by two pages. Only srcB changes
// shape. Destination addresses, K traversal and pack formats stay full.
template <uint32_t Input, bool Half>
struct LeftOperand {
    static constexpr uint32_t view = Half ? (Input == PROBS ? 54 : 53) : Input;
    static constexpr uint32_t step = Half ? 2 : 1;

    static ALWI void init(uint32_t right, uint32_t transpose = 0) {
        if constexpr (Half) {
            reconfig_tile_shape_srcb(view);
        }
        matmul_init(view, right, transpose);
    }
    static ALWI void restore() {
        if constexpr (Half) {
            reconfig_tile_shape_srcb(Input);
        }
    }
};

ALWI void rank_scores(
    uint32_t count,
    bool both,
#ifdef NEMO_FOUR_CONSUME
    [[maybe_unused]] bool four,
#endif
    [[maybe_unused]] uint32_t shared_lo = 0,
    [[maybe_unused]] uint32_t shared_hi = 0,
    [[maybe_unused]] uint32_t mask_total = 0,
    [[maybe_unused]] uint32_t pilot = 0,
    [[maybe_unused]] uint32_t sample_begin = 0,
    [[maybe_unused]] uint32_t initial_begin = 0,
    [[maybe_unused]] uint32_t width = 0,
    [[maybe_unused]] bool from_ring = false) {
    tilize_rows<IQ_RM, IQ, 4>();
    cb_wait_front(WEIGHTS, 1);
#ifdef NEMO_PILOT_TILES
    if (width) {
        // The first 64 tiles of PILOT_TABLE hold two live 64 KiB
        // histogram buffers. PACK writes only the upper half before
        // the reader announces availability to its fifteen peers.
        configure(PILOT_RING, PILOT_RING, PILOT_TABLE);
        cb_wait_front(PILOT_RING, 64);
        cb_reserve_back(PILOT_TABLE, 128);
        tilize_init(PILOT_RING, 4, PILOT_TABLE);
        for (uint32_t i = 0; i < PILOT_SHARED / (READERS * 32); ++i) {
            tilize_block(PILOT_RING, 4, PILOT_TABLE, i * 4, 64 + i * 4);
        }
        tilize_uninit(PILOT_RING, PILOT_TABLE);
        cb_pop_front(PILOT_RING, 64);
        cb_push_back(PILOT_TABLE, 128);
    }
#endif
#if defined(NEMO_FOUR_CONSUME) && (defined(TRISC_PACK) || defined(TRISC_UNPACK))
    four_consume::Previous previous{};
#endif
    uint32_t k = 0;
#ifdef PAIRED_SCORES
#ifdef MULTICAST_INDEX
    // The 16-tile IK ring is idle until the score scan. Its two
    // eight-tile halves can be reused without a separate K_T buffer.
    constexpr uint32_t pair_source = IK;
#else
    constexpr uint32_t pair_source = K_T;
#endif
    static_assert(EPOCH >= TOKENS);
    for (; k + 32 < count; k += 64) {
        tilize_rows<IK_RM, pair_source, 4, 2>();
        configure(pair_source, IQ, LOGITS);
        cb_reserve_back(LOGITS, 2);
        if (both) {
            cb_reserve_back(SECOND_LOGITS, 2);
        }
        tile_regs_acquire();
        matmul_init(IQ, pair_source, 1);
        for (uint32_t n = 0; n < 2; ++n) {
            for (uint32_t d = 0; d < 4; ++d) {
                matmul_tiles(IQ, pair_source, d, 4 * n + d, n);
            }
        }
        copy_init(WEIGHTS);
        copy_tile(WEIGHTS, 0, 2);
        binop_with_scalar_tile_init();
#ifdef BLEND_AND_SCREEN
        MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_screen<64>, 0, VectorMode::RC_custom)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_screen<32>, 1, VectorMode::RC_custom)));
#else
        MATH((_llk_math_eltwise_unary_sfpu_params_(blend<64>, 0, VectorMode::R)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(blend<32>, 1, VectorMode::R)));
#ifdef MAX_SCORES
        MATH((_llk_math_eltwise_unary_sfpu_params_(score_maxima, 0, VectorMode::RC_custom)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(score_maxima, 1, VectorMode::RC_custom)));
#endif
#endif
        pack_result<LOGITS, 2>();
        cb_push_back(LOGITS, 2);
        if (both) {
            cb_push_back(SECOND_LOGITS, 2);
        }
        cb_pop_front(pair_source, 8);
    }
#endif
    for (; k < count; k += 32) {
#ifdef KEY_MASKS
        const bool masked = mask_total && k >= pilot;
        const bool refresh = masked && (k == pilot || key_filter::update(mask_total, k - pilot, !from_ring));
        if (refresh) {
            if (k != pilot) {
                cb_pop_front(key_filter::FIRST, 1);
                cb_pop_front(key_filter::SECOND, 1);
            }
            cb_wait_front(key_filter::FIRST, 1);
            cb_wait_front(key_filter::SECOND, 1);
        }
#endif
#if defined(MULTICAST_TILES) || defined(STRIPED_TAIL) || defined(SHARED_TILES)
        const auto tiled = shared_lo <= k && k < shared_hi;
#if defined(NEMO_PILOT_BURST) || defined(NEMO_PILOT_TILES)
        const bool sample = k - sample_begin < width;
        const auto source = tiled ? RING_INPUT : sample ? PILOT_RING : IK;
#elif defined(RELAY_PILOT)
        const auto source = tiled ? RING_INPUT : (k - sample_begin < width ? IK_RM : IK);
#elif defined(FLOW_RING)
        const auto source = tiled ? RING_INPUT : IK;
#elif defined(RING_PAIRS)
        const auto source = tiled ? (from_ring ? RING_INPUT : IK_RM) : IK;
#elif defined(SHARE_STARTUP)
        const auto source = tiled || k - sample_begin < width || k - initial_begin < width ? IK_RM : IK;
#else
        const auto source = tiled ? IK_RM : IK;
#endif
#ifdef PAIR_STREAM
        // Only complete, pretilized pairs starting on even LOGITS
        // slots. IK_RM and RING_INPUT can wrap between the two pages.
        // Unpack each page in turn, retaining both results in DST.
#ifdef NEMO_PILOT_PAIR
        if (sample && !(k & 32u) && k + 64 <= sample_begin + width) {
            // Only even LOGITS slots. An odd private prefix leaves a
            // leading and trailing single, even across input ring wraps.
            if (k < sample_begin + 64) {
#ifdef NEMO_SHORT_PACKET
                reconfig_data_format(PILOT_RING, IQ);
                pack_reconfig_data_format<true>(LOGITS);
#else
                configure(PILOT_RING, IQ, LOGITS);
#endif
            }
            cb_reserve_back(LOGITS, 2);
            cb_reserve_back(SECOND_LOGITS, 2);
            tile_regs_acquire();
            matmul_init(IQ, PILOT_RING, 1);
            score_pages(PILOT_RING);
            copy_init(WEIGHTS);
            copy_tile(WEIGHTS, 0, 2);
            binop_with_scalar_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_bin<64>, 0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_bin<32>, 1, VectorMode::RC_custom)));
            pack_result<LOGITS, 2>();
            cb_push_back(LOGITS, 2);
            cb_push_back(SECOND_LOGITS, 2);
            k += 32;
            continue;
        }
#endif
#ifdef NEMO_RESIDENT_FOUR
        if (tiled && k == shared_lo) {
            const auto worker = get_arg_val<uint32_t>(0);
            const auto rank = get_arg_val<uint32_t>(1);
            const auto start = mask_total - group_start(0, worker) - (rank + 1) * QUERIES;
            if (mask_total && resident_four::active(start, TOKENS)) {
                resident_four::compute(resident_four::plan(worker, rank, start));
                k = shared_hi - 32;
                continue;
            }
        }
#endif
        if (tiled && !(k & 32u) && k + 64 <= shared_hi) {
            static_assert(QUERIES == 8 && SPLIT_INDEX_ROWS);
#ifdef NEMO_PACK_BLEND
            // Exactly one contiguous run of full pairs, after the pilot
            // and any odd leading single. Threshold changes stay on even
            // pages inside the run. No fence for an empty run.
            if (masked && k < shared_lo + 64) {
                score_owner_fence();
            }
#endif
#ifdef RETAINED_PAIRS
            // The shared span follows the pilot. Complete even-aligned
            // pairs form one interval, possibly between two single pages.
            // Threshold changes occur only before an even page.
            if (masked) {
                const bool first = k < shared_lo + 64;
                if (first) {
                    MATH((retained::drain()));
                }
                if (first || refresh) {
                    retained::start(source, key_filter::FIRST, 0);
                }
                cb_reserve_back(LOGITS, 2);
                cb_reserve_back(SECOND_LOGITS, 2);
                retained::acquire();
                score_pages(source);
                retained::finish_pair();
                if (k + 128 > shared_hi) {
                    MATH((retained::stop()));
                }
                cb_push_back(LOGITS, 2);
                cb_push_back(SECOND_LOGITS, 2);
                k += 32;
                continue;
            }
#endif
#ifdef NEMO_SHORT_PACKET
            // A leading single may precede the first aligned pair.
            // All following pairs have exactly the same full-tile
            // BF16 sources and the same two-face FP32 destination.
            if (k < shared_lo + 64) {
#ifdef NEMO_TWIN_PACK
                if (masked) {
                    score_owner_fence();
                }
#endif
                reconfig_data_format(source, IQ);
                pack_reconfig_data_format<true>(LOGITS);
            }
#else
            configure(source, IQ, LOGITS);
#endif
            cb_reserve_back(LOGITS, 2);
            cb_reserve_back(SECOND_LOGITS, 2);
            tile_regs_acquire();
            matmul_init(IQ, source, 1);
            score_pages(source);
            copy_init(WEIGHTS);
#ifdef NEMO_TWIN_SCORE
            if (masked) {
                static_assert(key_filter::DELAY % 64 == 0);
                copy_tile(key_filter::FIRST, 0, 2);
#ifdef NEMO_TWIN_PACK
                twin_pack();
                if (k + 128 > shared_hi) {
                    score_owner_fence();
                }
#else
                binop_with_scalar_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(twin::scores, 0, VectorMode::RC_custom)));
                pack_result<LOGITS, 2>();
#endif
                cb_push_back(LOGITS, 2);
                cb_push_back(SECOND_LOGITS, 2);
                k += 32;
                continue;
            }
#endif
            copy_tile(WEIGHTS, 0, 2);
#if defined(KEY_MASKS) && !defined(NEMO_TWIN_SCORE)
            // Threshold updates are on even page boundaries, including
            // the pilot offset and the lag after each cutoff.
            static_assert(key_filter::DELAY % 64 == 0);
            if (masked) {
                copy_tile(key_filter::FIRST, 0, 3);
#ifdef NEMO_PACK_BLEND
                pack_mask_pair();
                cb_push_back(LOGITS, 2);
                cb_push_back(SECOND_LOGITS, 2);
                if (k + 128 > shared_hi) {
                    score_owner_fence();
                }
                k += 32;
                continue;
#endif
            }
#endif
            binop_with_scalar_tile_init();
#if defined(KEY_MASKS) && !defined(NEMO_TWIN_SCORE)
            if (masked) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom)));
            } else
#endif
            {
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_screen<64>, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_screen<32>, 1, VectorMode::RC_custom)));
            }
            pack_result<LOGITS, 2>();
            cb_push_back(LOGITS, 2);
            cb_push_back(SECOND_LOGITS, 2);
            k += 32;
            continue;
        }
#endif
        if (source != IK) {
            cb_wait_front(source, 4);
        } else {
            tilize_rows<IK_RM, IK, 4>();
        }
#elif defined(CONSUME_MULTICAST)
        constexpr uint32_t source = IK;
        if (shared_lo <= k && k < shared_hi) {
            tilize_rows<SOURCE_RM, IK, 4>();
        } else {
            tilize_rows<IK_RM, IK, 4>();
        }
#elif defined(TILED_INDEX_CACHE)
        constexpr uint32_t source = IK_RM;
        cb_wait_front(source, 4);
#else
        constexpr uint32_t source = IK;
        tilize_rows<IK_RM, IK, 4>();
#endif
#if defined(NEMO_FOUR_CONSUME) && defined(TRISC_PACK)
        if (four && k) {
            previous.run(k, count);
        }
        if (four) {
            cb_reserve_back(four_consume::ring_id, 1);
        }
#endif
#ifdef NEMO_SHORT_PACKET
        // Raw single pages run a full-tile tilizer between scores.
        reconfig_data_format(source, IQ);
        pack_reconfig_data_format<true>(LOGITS);
#else
        configure(source, IQ, LOGITS);
#endif
        cb_reserve_back(LOGITS, 1);
        if (both) {
            cb_reserve_back(SECOND_LOGITS, 1);
        }
        tile_regs_acquire();
#ifdef HALF_INDEX
        static_assert(QUERIES == 4 && TOKENS == EPOCH);
        using Left = LeftOperand<IQ, true>;
#else
        using Left = LeftOperand<IQ, false>;
#endif
        Left::init(source, 1);
        for (uint32_t d = 0; d < 4; ++d) {
            matmul_tiles(Left::view, source, d * Left::step, d, 0);
        }
        Left::restore();
        copy_init(WEIGHTS);
#ifdef NEMO_TWIN_SCORE
        copy_tile(masked ? key_filter::FIRST : WEIGHTS, 0, 1);
#else
        copy_tile(WEIGHTS, 0, 1);
#ifdef KEY_MASKS
        if (masked) {
            copy_tile(key_filter::FIRST, 0, 2);
        }
#endif
#endif
        binop_with_scalar_tile_init();
#ifdef BLEND_AND_SCREEN
#ifdef PILOT_BINS
        if (k < pilot) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_bin<32>, 0, VectorMode::RC_custom)));
        } else {
#endif
#ifdef KEY_MASKS
            if (masked) {
#ifdef NEMO_TWIN_SCORE
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32, true>, 0, VectorMode::RC_custom)));
#else
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 0, VectorMode::RC_custom)));
#endif
            } else
#endif
            {
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_screen<32>, 0, VectorMode::RC_custom)));
            }
#ifdef PILOT_BINS
        }
#endif
#else
        MATH((_llk_math_eltwise_unary_sfpu_params_(blend<32>, 0, VectorMode::R)));
#ifdef MAX_SCORES
        MATH((_llk_math_eltwise_unary_sfpu_params_(score_maxima, 0, VectorMode::RC_custom)));
#endif
#endif
        pack_result<LOGITS>();
        cb_push_back(LOGITS, 1);
        if (both) {
            cb_push_back(SECOND_LOGITS, 1);
        }
#if defined(NEMO_FOUR_CONSUME) && defined(TRISC_PACK)
        if (four) {
            cb_push_back(four_consume::ring_id, 1);
        }
#endif
        cb_pop_front(source, 4);
#if defined(NEMO_FOUR_CONSUME) && (defined(TRISC_PACK) || defined(TRISC_UNPACK))
        if (four && !k) {
            previous.start();
        }
#ifdef TRISC_UNPACK
        if (four && k) {
            cb_wait_front(four_consume::ring_id, 1);
            previous.run(k, count);
            cb_pop_front(four_consume::ring_id, 1);
            if (k + 32 >= count) {
                // BRISC consumes the final page of all helper rows.
                cb_wait_front(four_consume::ring_id, 1);
                cb_pop_front(four_consume::ring_id, 1);
            }
        }
#endif
#endif
    }
#ifdef KEY_MASKS
    if (mask_total) {
        cb_pop_front(key_filter::FIRST, 1);
        cb_pop_front(key_filter::SECOND, 1);
    }
#endif
#ifdef NEMO_SHORT_PACKET
    // QK and later consumers use full-tile pack programs.
    pack_reconfig_data_format<true>(SCORES);
#endif
    cb_pop_front(WEIGHTS, 1);
    cb_pop_front(IQ, 4);
}

template <bool Half = false>
ALWI void qk(uint32_t n, bool expanded = false, [[maybe_unused]] bool tiled = false) {
    using Left = LeftOperand<Q, Half>;
    tilize_rows<Q_RM, Q, 8>();
    cb_wait_front(MASK, 1);
    cb_reserve_back(SCORES, 64);
    uint32_t i = 0;
#ifdef BLOCK_QK
    // SORT has no readers after the selected IDs are published and
    // PROBS is still empty. Use its two 32-tile halves alternately.
    constexpr auto block = K_BLOCK;
    for (; i + 4 <= n; i += 4) {
        tilize_rows<DATA, block, 8, 4>(expanded);
        configure(block, Q, SCORES);
        tile_regs_acquire();
#ifdef NEMO_QK_ROW
        static_assert(!Half);
        // Input is key-major. The 4 outputs read rows 0/8/16/24
        // at step 0, advancing both operands by one tile per step.
        matmul_block_init<true>(Q, block, 1, 4, 1, 8);
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(block, 8)));
        matmul_block_k<true>(Q, block, 0, 0, 0, 1, 4, 1, 8, 8, 1);
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(block, 1)));
#else
        Left::init(block, 1);
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t k = 0; k < 8; ++k) {
                matmul_tiles(Left::view, block, k * Left::step, 8 * j + k, j);
            }
        }
        Left::restore();
#endif
        if (i + 4 == n) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(MASK);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(MASK, 0, 3);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_unary_tile(j, 0x3d800000);
        }
        pack_result<SCORES, 4>();
        cb_pop_front(block, 32);
    }
#endif
    for (; i < n; ++i) {
#ifdef NEMO_DENSE_PAGES
        if (tiled) {
            cb_wait_front(K_T, 8);
            cb_wait_front(dense_page::key_peer, 8);
        } else
#endif
        {
            tilize_rows<DATA, K_T, 8>(expanded);
        }
        configure(K_T, Q, SCORES);
        tile_regs_acquire();
        Left::init(K_T, 1);
        for (uint32_t k = 0; k < 8; ++k) {
            matmul_tiles(Left::view, K_T, k * Left::step, k, 0);
        }
        Left::restore();
        if (i + 1 == n) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(MASK);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(MASK, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3d800000);
        pack_result<SCORES>();
        cb_pop_front(K_T, 8);
#ifdef NEMO_DENSE_PAGES
        if (tiled) {
            cb_pop_front(dense_page::key_peer, 8);
        }
#endif
    }
    // A full CB cycle per query. Only n occupied tiles are reduced.
    cb_push_back(SCORES, 64);
    cb_pop_front(Q, 8);
    cb_pop_front(MASK, 1);
}

ALWI void softmax(uint32_t n, [[maybe_unused]] bool dense) {
    cb_wait_front(SCORES, 64);
    configure(SCORES, ONES, MAXIMUM);
    cb_reserve_back(MAXIMUM, 1);
    tile_regs_acquire();
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(SCORES, ONES, MAXIMUM);
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(SCORES, ONES, i, 0, 0);
    }
    reduce_uninit(SCORES);
    pack_result<MAXIMUM>();
    cb_push_back(MAXIMUM, 1);

    cb_wait_front(MAXIMUM, 1);
    configure(SCORES, MAXIMUM, PROBS);
    cb_reserve_back(PROBS, 64);
    sub_bcast_cols_init(SCORES, MAXIMUM);
    exp_tile_init();
#ifdef NEMO_ROW_EXP
    // A sparse worker owns one row of 16 heads across TP4. Only
    // grouped dense queries use the lower two faces of a 32-row tile.
    static_assert(ALL_HEADS && HEADS == 16 && LOCAL_ROWS == 1);
    [[maybe_unused]] const auto mode = dense ? VectorMode::RC : VectorMode::R;
#elif defined(DENSE_GROUPS)
    [[maybe_unused]] constexpr auto mode = VectorMode::RC;
#else
    [[maybe_unused]] constexpr auto mode = VectorMode::R;
#endif
    uint32_t first = 0;
#ifdef BLOCK_QK
    for (; first + 4 <= n; first += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            sub_tiles_bcast_cols(SCORES, MAXIMUM, first + j, 0, j);
            exp_tile(j, mode);
        }
        pack_result<PROBS, 4>();
    }
#endif
    for (uint32_t i = first; i < n; ++i) {
        tile_regs_acquire();
        sub_tiles_bcast_cols(SCORES, MAXIMUM, i, 0, 0);
        exp_tile(0, mode);
        pack_result<PROBS>();
    }
    cb_push_back(PROBS, 64);
    cb_pop_front(SCORES, 64);
    cb_pop_front(MAXIMUM, 1);
    cb_wait_front(PROBS, 64);
    configure(ONES, PROBS, INV);
    cb_reserve_back(INV, 1);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(PROBS, ONES, INV);
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(PROBS, ONES, i, 0, 0);
    }
    reduce_uninit(PROBS);
    recip_tile_init();
    recip_tile(0);
    pack_result<INV>();
    cb_push_back(INV, 1);
}

template <bool Half = false>
ALWI void pv(uint32_t n, bool expanded = false, [[maybe_unused]] bool tiled = false) {
#ifdef NEMO_DENSE_PAGES
    const auto values = tiled ? dense_page::values : TILES;
#else
    constexpr auto values = TILES;
#endif
    for (uint32_t base = 0; base < n; base += 8) {
#ifdef NEMO_DENSE_PAGES
        if (tiled) {
            cb_wait_front(values, 64);
            cb_wait_front(dense_page::value_peer, 64);
        } else
#endif
        {
            tilize_rows<DATA, TILES, 8, 8>(expanded);
        }
        const auto active = base + 8 <= n ? 8 : n - base;
        if (base) {
            cb_wait_front(SUMS, 8);
        }
        cb_reserve_back(SUMS, 8);
        for (uint32_t col = 0; col < 8; col += 4) {
            tile_regs_acquire();
            if (base) {
                configure(SUMS, SUMS, SUMS);
                copy_init(SUMS);
                for (uint32_t d = 0; d < 4; ++d) {
                    copy_tile(SUMS, col + d, d);
                }
            }
            configure(values, PROBS, SUMS);
#ifdef NEMO_PV_ROW
            static_assert(!Half);
            // The score row is contiguous. V is stored as 8 columns
            // per 32 tokens. Accumulate only the active tiles, in order.
            matmul_block_init<true>(PROBS, TILES, 0, 4, 1, 8);
            matmul_block_k<true>(PROBS, TILES, base, col, 0, 0, 4, 1, 8, active, 8);
#else
            using Left = LeftOperand<PROBS, Half>;
            Left::init(values);
            for (uint32_t j = 0; j < active; ++j) {
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(Left::view, values, (base + j) * Left::step, 8 * j + col + d, d);
                }
            }
            Left::restore();
#endif
            pack_result<SUMS, 4>();
        }
        if (base) {
            cb_pop_front(SUMS, 8);
        }
        cb_push_back(SUMS, 8);
        cb_pop_front(values, 64);
#ifdef NEMO_DENSE_PAGES
        if (tiled) {
            cb_pop_front(dense_page::value_peer, 64);
        }
#endif
    }
    cb_pop_front(PROBS, 64);
    cb_wait_front(SUMS, 8);
    cb_wait_front(INV, 1);
    configure(SUMS, INV, OUT);
    cb_reserve_back(OUT, 8);
    mul_bcast_cols_init(SUMS, INV);
    for (uint32_t col = 0; col < 8; col += 4) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles_bcast_cols(SUMS, INV, col + d, 0, d);
        }
        pack_result<OUT, 4>();
    }
    cb_push_back(OUT, 8);
    cb_pop_front(SUMS, 8);
    cb_pop_front(INV, 1);
}
}  // namespace pf

void kernel_main() {
    using namespace pf;
    compute_kernel_hw_startup(Q_RM, Q);
    uint32_t start = 0;
    UNPACK(start = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(start = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(start = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    uint32_t live = TOKENS;
#ifdef DYNAMIC_ROWS
    UNPACK(live = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(live = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(live = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#endif
    const auto id = get_arg_val<uint32_t>(0);
#ifdef NEMO_COLD_SEGMENTS
    const auto segment_queries = live >> 16;
    live &= 65535;
#endif
    cb_wait_front(ONES, 1);
    using Norm = index_norm::LayerNorm<24, 1>;
    if constexpr (KEY_NORM) {
        Norm::parameters();
    }
    for (uint32_t i = id; i < live; i += WORKERS) {
#ifdef BFP8_CACHE
        packed_kv::convert<45, 46, 1>();
#endif
        if constexpr (KEY_NORM) {
            Norm::row();
        }
    }
#ifdef NEMO_DENSE_PAGES
    // Dense skips rank_scores. Publish the whole [K|V] page to the
    // reader on IK, including on workers without any local queries.
    if (live && grouped_dense(start, live) && dense_page::page(id) * 32 < start + live) {
        constexpr auto raw = dense_page::raw;
        configure(raw, raw, IK);
        tilize_init(raw, 16, IK);
        cb_reserve_back(IK, 16);
        cb_wait_front(raw, 16);
        tilize_block(raw, 16, IK);
        cb_pop_front(raw, 16);
        tilize_uninit(raw, IK);
        cb_push_back(IK, 16);
    }
#endif
    const auto rank = get_arg_val<uint32_t>(1);
#ifdef EXPAND_COMPACT
    const auto steps = expand_steps(start, live);
    if (steps) {
        // Advance past the physical page table without writing any bytes.
        cb_reserve_back(EXPANDED, EXPAND_TILES);
        cb_push_back(EXPANDED, EXPAND_TILES);
        for (uint32_t group = 0; group < steps; ++group) {
            packed_kv::convert<47, EXPANDED, EXPAND_TILES>();
        }
    }
#else
    [[maybe_unused]] constexpr uint32_t steps = 0;
#endif
    for (uint32_t epoch = 0; epoch < TOKENS; epoch += EPOCH) {
        const auto i = group_start(epoch, id);
        const bool dense = grouped_dense(start, live);
#ifdef NEMO_COLD_SEGMENTS
        const auto packed = segment_queries;
#else
        const auto packed = rows(id * 8, 8, live);
#endif
        const auto nr = dense ? uint32_t(packed != 0) : live_rows(i, id, live, rank);
        const auto s = scan(id, i + rank * QUERIES, start, live);
        const auto end = start + s.mine + s.count;
        if (s.count && end > TOP) {
#ifdef MULTICAST_TILES
            const auto lo = shared_begin(start, id % SHARDS);
            const auto hi = shared_end(start, live, id % SHARDS);
            rank_scores(s.hi - s.lo, SPLIT_INDEX_ROWS || split_direct(end, s.count), lo - s.lo, hi - s.lo);
#else
#ifdef SAMPLE_THRESHOLD
#if defined(CONSUME_MULTICAST) || defined(STRIPED_TAIL) || defined(SHARED_TILES) || defined(KEY_MASKS) || \
    defined(PILOT_BINS)
            // Pilot pages come from IK_RM before the first true shard page.
            const auto pilot = sample_keys(end, s.count);
            const auto lo = shared_begin(start, id % SHARDS);
            const auto hi = shared_end(start, live, id % SHARDS);
            const auto first = lo < hi ? pilot + lo - s.lo : 0;
#if defined(STRIPED_TAIL) && !defined(SHARED_TILES)
            const auto span = id % SHARDS == SHARDS - 1 ? hi - lo : 0;
#else
            const auto span = hi - lo;
#endif
#ifdef KEY_MASKS
            const auto mask_total = key_filter::enabled(end, s.count) ? end : 0;
#else
            constexpr uint32_t mask_total = 0;
#endif
#ifdef NEMO_PILOT_TILES
            const auto width = tiled_pilot(start, live) ? PILOT_SHARED : 0;
            const auto offset =
                width ? pilot_origin(start + TOKENS, id % SHARDS, pilot) - pilot_origin(end, id % SHARDS, pilot) : 0;
            rank_scores(
                s.hi - s.lo + pilot,
                true,
                first,
                first + span,
                mask_total,
                pilot,
                offset,
                0,
                width,
                id % SHARDS != SHARDS - 1);
#elif defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
            const auto stream = shared_stream(start, live, id % SHARDS);
            const auto sample_begin = stream.width ? stream.sample - pilot_origin(end, id % SHARDS, pilot) : 0;
            rank_scores(
                s.hi - s.lo + pilot, true, first, first + span, mask_total, pilot, sample_begin, 0, stream.width);
#elif defined(RING_PAIRS)
            rank_scores(
                s.hi - s.lo + pilot, true, first, first + span, mask_total, pilot, 0, 0, 0, id % SHARDS != SHARDS - 1);
#elif defined(SHARE_STARTUP)
            const auto stream = shared_stream(start, live, id % SHARDS);
            const auto sample_begin = stream.sample - pilot_origin(end, id % SHARDS, pilot);
            const auto initial_begin = pilot + stream.initial - s.lo;
            rank_scores(
                s.hi - s.lo + pilot,
                true,
                first,
                first + span,
                mask_total,
                pilot,
                sample_begin,
                initial_begin,
                stream.width);
#else
            rank_scores(s.hi - s.lo + pilot, true, first, first + span, mask_total, pilot);
#endif
#else
            rank_scores(s.hi - s.lo + sample_keys(end, s.count), true);
#endif
#else
#ifdef NEMO_FOUR_CONSUME
            rank_scores(
                s.hi - s.lo, split_scores(end, s.count), four_consume::active(split_direct(end, s.count), s.hi - s.lo));
#else
            rank_scores(s.hi - s.lo, split_scores(end, s.count));
#endif
#endif
#endif
        }
#ifdef NEMO_TEAM_REFINE
        if (refine::team::active(id, start + s.mine, s.count)) {
            const auto task = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
            asm volatile("fence" ::: "memory");
            UNPACK(refine::team::run(task, 2));
            MATH(refine::team::run(task, 3));
            PACK(refine::team::run(task, 4));
            asm volatile("fence" ::: "memory");
            ckernel::mailbox_write(ckernel::ThreadId::BriscThreadId, 1);
        }
#endif
#if defined(NEMO_FOUR_SCATTER) && (defined(TRISC_UNPACK) || defined(TRISC_PACK))
        // Exactly the full direct groups which exchange_short dispatches
        // to parallel_select. Partial groups still use the serial merge.
        if (split_direct(end, s.count) && start + s.mine + id % SHARDS >= TOP) {
            const auto task = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
            asm volatile("fence" ::: "memory");
            quarters::run(task);
            asm volatile("fence" ::: "memory");
            ckernel::mailbox_write(ckernel::ThreadId::BriscThreadId, 1);
        }
#endif
        for (uint32_t r = 0; r < nr; ++r) {
            const auto row = dense ? id * 8 + packed - 1 : query_row(i, id, r, rank);
            const auto n = index_tiles(length(attention_count(start + row + 1)));
#ifdef HALF_ATTENTION
            static_assert(ALL_HEADS && HEADS == 16 && LOCAL_ROWS == 1 && TOKENS == EPOCH);
            if (dense) {
                qk(n);
            } else {
                qk<true>(n);
            }
            softmax(n, dense);
            if (dense) {
                pv(n);
            } else {
                pv<true>(n);
            }
#else
            qk(n, steps != 0, dense);
            softmax(n, dense);
            pv(n, steps != 0, dense);
#endif
        }
    }
}
