// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included only by the experimental LingBot JIT overlay. One 32-row tile per group.
// Each column is a token. Use the biased selection keys and leave the independent
// sigmoid scores in cb_logits intact for final normalization.
#ifdef TRISC_UNPACK
namespace lingbot {
inline uint32_t ordered(uint32_t raw) { return raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u); }

// Undo the ordering and drop the ID bits. Q23 with saturation outside [-64,64].
inline int32_t fixed(uint32_t key) {
    const uint32_t bits = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
    const int shift = routing_rows::fp32_exponent(bits) - 127;
    const uint32_t m = routing_rows::fp32_mantissa(bits & ~255u);
    const int32_t x = shift >= 6 ? 1u << 29 : shift >= 0 ? m << shift : shift <= -24 ? 0 : m >> -shift;
    return (bits >> 31) ? -x : x;
}

// SFPU sorts each pair of groups in alternating directions.
inline uint32_t index_of(uint32_t g, uint32_t rank, uint32_t col) {
    return g * 1024 + routing_rows::face_offset((g & 1) ? 31 - rank : rank, col);
}

inline void select(volatile uint32_t* keys) {
    for (uint32_t col = 0; col < 32; ++col) {
        int32_t best = -0x7fffffff, second = best;
        uint32_t first_group = 4, second_group = 4;
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t a = ordered(keys[index_of(g, 0, col)]);
            const uint32_t b = ordered(keys[index_of(g, 1, col)]);
            const int32_t score = fixed(a) + fixed(b);
            if (score > best) {
                second = best;
                second_group = first_group;
                best = score;
                first_group = g;
            } else if (score > second) {
                second = score;
                second_group = g;
            }
        }
        // Merge the two selected lists. Stage before storing in case group 0 won.
        uint32_t out[8], i = 0, j = 0;
        uint32_t a = keys[index_of(first_group, i, col)], b = keys[index_of(second_group, j, col)];
        for (uint32_t k = 0; k < 8; ++k) {
            if (ordered(a) > ordered(b)) {
                out[k] = a;
                a = keys[index_of(first_group, ++i, col)];
            } else {
                out[k] = b;
                b = keys[index_of(second_group, ++j, col)];
            }
        }
        for (uint32_t k = 0; k < 8; ++k) {
            keys[routing_rows::face_offset(k, col)] = out[k];
        }
    }
}
}  // namespace lingbot
#endif

// cb_scores starts full and holds exactly four tiles. Leave it full on exit.
// The caller packs the eight selected keys from DEST 0 for the joint row builders.
inline void lingbot_top8() {
    static_assert(expert_tiles == 4 && top_k == 8, "LingBot requires 128 experts, top 8");
    reconfig_data_format_srca(cb_scores);
    copy_init(cb_scores);
    key_topk_init();
    pack_reconfig_data_format(cb_scores);
    // Rotate each pair through DEST 0 and 1. The Blackhole fused sort
    // resets the DEST address when it advances to the next face.
    for (uint32_t pair = 0; pair < 2; ++pair) {
        tile_regs_acquire();
        copy_tile(cb_scores, 0, 0);
        copy_tile(cb_scores, 1, 1);
        key_local_sort(0, 0, 4);
        tile_regs_commit();
        cb_pop_front(cb_scores, 2);
        cb_reserve_back(cb_scores, 2);
        tile_regs_wait();
        pack_tile<true>(0, cb_scores, 0);
        pack_tile<true>(1, cb_scores, 1);
        tile_regs_release();
        cb_push_back(cb_scores, 2);
    }
    cb_wait_front(cb_scores, 4);
#ifdef TRISC_UNPACK
    lingbot::select(reinterpret_cast<volatile uint32_t*>(get_tile_l1_byte_address(get_operand_id(cb_scores), 0)));
#endif
    tile_regs_acquire();
    copy_init(cb_scores);
    copy_tile(cb_scores, 0, 0);
    tile_regs_commit();
}
