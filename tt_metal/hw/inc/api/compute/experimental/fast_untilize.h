// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/pack_untilize.h"

#ifdef ARCH_BLACKHOLE
#include "experimental/llk_fast_untilize_common.h"
#endif
#ifdef TRISC_MATH
#ifdef ARCH_BLACKHOLE
#include "experimental/llk_math_fast_untilize_api.h"
#endif
#endif
#ifdef TRISC_UNPACK
#ifdef ARCH_BLACKHOLE
#include "experimental/llk_unpack_fast_untilize_api.h"
#endif
#endif
#ifdef TRISC_PACK
#ifdef ARCH_BLACKHOLE
#include "experimental/llk_pack_fast_untilize_api.h"
#endif
#endif

namespace ckernel {

// BH fast-untilize is the row-major counterpart to fast-tilize. Regular
// pack_untilize first loads/copies tiles into DEST tile-by-tile, then the
// packer reads two interfaces per PACR for a 4-face tile row. This path groups
// the row into 2/3/4-tile chunks (up to 8 tiles with a 16-bit DEST), has math place the chunk in the exact order
// pack needs, and packs with ALL_INTF_ACTIVE + STRIDED_MODE so full-width PACRs
// emit wider row-major strips. That reduces pack-side PACR count and improves
// output bandwidth. The real unpack payload is unchanged, but the common 16-bit
// DEST path also avoids the generic zero-SrcB sideband; native fp32 DEST keeps
// that sideband because math copies with ELWADD. Compressed BFP input is the
// exception on the unpack side because each tile must still be addressed around
// its exponent section.

// four_tile_chunks keeps the four-tile chunks with a 16-bit DEST too; allow_face_passes lets rows wider than eight
// tiles take face-pair passes, block_float_input selects their per-tile unpack, bank_per_tile (single chunk of 4 to 8
// tiles, 16-bit DEST) hands off per tile. Init, block and uninit must agree on all four.
template <
    std::uint32_t full_ct_dim,
    bool configure_remap,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool four_tile_chunks = false,
    bool allow_face_passes = false,
    bool block_float_input = false,
    bool bank_per_tile = false>
ALWI void fast_untilize_init_impl(uint32_t icb, uint32_t ocb, uint32_t call_line = __builtin_LINE()) {
    static_assert(full_ct_dim > 0, "fast_untilize full_ct_dim must be greater than 0");

#ifdef ARCH_BLACKHOLE
    static_assert(
        !bank_per_tile || (!is_fp32_dest_acc_en && full_ct_dim >= 4 &&
                           full_ct_dim <= FAST_UNTILIZE_MAX_UNIT_DIM_16BIT_DEST && !four_tile_chunks),
        "fast_untilize bank_per_tile needs a single chunk of 4 to 8 tiles with a 16-bit DEST");
    if constexpr (full_ct_dim == 1) {
        if constexpr (configure_remap) {
            pack_untilize_init<1, 1, is_fp32_dest_acc_en>(icb, ocb, call_line);
        } else {
            pack_untilize_init_skip_remap<1, 1, is_fp32_dest_acc_en>(icb, ocb, call_line);
        }
        return;
    }

    state_configure<Operand::SRCA, Operand::PACK>(icb, ocb, call_line);

    constexpr bool row_passes_32bit =
        allow_face_passes && !four_tile_chunks &&
        fast_untilize_row_passes_32bit<full_ct_dim, is_fp32_dest_acc_en, block_float_input>();
    constexpr bool face_passes = row_passes_32bit || (allow_face_passes && !four_tile_chunks &&
                                                      fast_untilize_face_passes<full_ct_dim, is_fp32_dest_acc_en>());
    constexpr std::uint32_t max_unit_dim = face_passes ? FAST_UNTILIZE_MAX_PASS_UNIT_DIM
                                           : four_tile_chunks
                                               ? FAST_UNTILIZE_MAX_UNIT_DIM
                                               : fast_untilize_max_unit_dim<full_ct_dim, is_fp32_dest_acc_en>();
    constexpr std::uint32_t first_unit_dim = row_passes_32bit ? fast_untilize_next_pass_row_unit_32bit(full_ct_dim)
                                             : face_passes    ? fast_untilize_first_pass_unit(full_ct_dim)
                                                              : fast_untilize_next_unit_dim<max_unit_dim>(full_ct_dim);

    // Fast-untilize can run immediately after other LLKs (for example matmul
    // bias pack_tile into the same CB). Re-enter a known math/pack sync
    // contract so stale dest offset/semaphore state cannot leak into the fast
    // packer.
    MATH((_llk_math_pack_sync_init_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));
    PACK((_llk_pack_dest_init_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));
    if constexpr (face_passes) {
        UNPACK((llk_unpack_fast_untilize_pass_init<block_float_input, is_fp32_dest_acc_en>(icb, first_unit_dim)));
    } else {
        UNPACK((llk_unpack_fast_untilize_init<is_fp32_dest_acc_en, bank_per_tile>(icb, first_unit_dim)));
    }
    if constexpr (configure_remap) {
        MATH((llk_math_fast_untilize_init()));
    } else {
        MATH((llk_math_fast_untilize_init_skip_remap()));
    }
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(ocb)));
    PACK((llk_pack_fast_untilize_init<
          max_unit_dim,
          full_ct_dim,
          row_passes_32bit ? FAST_UNTILIZE_MAX_PASS_UNIT_DIM_32BIT : max_unit_dim>(ocb)));
    PACK((_llk_init_packer_dest_offset_registers_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
#else
    if constexpr (configure_remap) {
        pack_untilize_init<full_ct_dim, full_ct_dim, is_fp32_dest_acc_en>(icb, ocb, call_line);
    } else {
        pack_untilize_init_skip_remap<full_ct_dim, full_ct_dim, is_fp32_dest_acc_en>(icb, ocb, call_line);
    }
#endif
}

// Default fast-untilize init configures BH DEST remap. Use the skip-remap variant
// only when the caller has already configured remap and no intervening op changes it.
template <
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool four_tile_chunks = false,
    bool allow_face_passes = false,
    bool block_float_input = false,
    bool bank_per_tile = false>
ALWI void fast_untilize_init(uint32_t icb, uint32_t ocb, uint32_t call_line = __builtin_LINE()) {
    fast_untilize_init_impl<
        full_ct_dim,
        true,
        is_fp32_dest_acc_en,
        four_tile_chunks,
        allow_face_passes,
        block_float_input,
        bank_per_tile>(icb, ocb, call_line);
}

template <
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool four_tile_chunks = false,
    bool allow_face_passes = false,
    bool block_float_input = false,
    bool bank_per_tile = false>
ALWI void fast_untilize_init_skip_remap(uint32_t icb, uint32_t ocb, uint32_t call_line = __builtin_LINE()) {
    fast_untilize_init_impl<
        full_ct_dim,
        false,
        is_fp32_dest_acc_en,
        four_tile_chunks,
        allow_face_passes,
        block_float_input,
        bank_per_tile>(icb, ocb, call_line);
}

template <
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool four_tile_chunks = false,
    bool allow_face_passes = false,
    bool block_float_input = false,
    bool bank_per_tile = false>
ALWI void fast_untilize_block(
    uint32_t icb, uint32_t ocb, uint32_t input_tile_index = 0, uint32_t output_tile_index = 0) {
    static_assert(full_ct_dim > 0, "fast_untilize full_ct_dim must be greater than 0");

#ifdef ARCH_BLACKHOLE
    if constexpr (full_ct_dim == 1) {
        pack_untilize_block<1, 1, is_fp32_dest_acc_en>(icb, 1, ocb, 0);
        return;
    }

    constexpr std::uint32_t max_unit_dim =
        four_tile_chunks ? FAST_UNTILIZE_MAX_UNIT_DIM : fast_untilize_max_unit_dim<full_ct_dim, is_fp32_dest_acc_en>();

    if constexpr (
        allow_face_passes && !four_tile_chunks &&
        fast_untilize_row_passes_32bit<full_ct_dim, is_fp32_dest_acc_en, block_float_input>()) {
        // One unit of up to eight tiles fills a 32-bit DEST half with two face-pair passes; a row of one unit is one L1
        // stream per pass.
        constexpr std::uint32_t first_unit_dim = fast_untilize_next_pass_row_unit_32bit(full_ct_dim);
        [[maybe_unused]] std::uint32_t prev_unpack_unit_dim = first_unit_dim | FAST_UNTILIZE_PASS_MOP_KEY;
        [[maybe_unused]] std::uint32_t prev_pack_unit_dim = 0;
        PACK((prev_pack_unit_dim = ckernel::pack_fast_untilize_mop_key));

        for (std::uint32_t tiles_done = 0; tiles_done < full_ct_dim;) {
            const std::uint32_t unit_dim = fast_untilize_next_pass_row_unit_32bit(full_ct_dim - tiles_done);
            for (std::uint32_t pass = 0; pass < 2; ++pass) {
                MATH((_llk_math_wait_for_dest_available_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
                UNPACK((llk_unpack_fast_untilize_pass_block<false, is_fp32_dest_acc_en>(
                    icb, input_tile_index + tiles_done, unit_dim, pass, prev_unpack_unit_dim)));
                MATH((llk_math_fast_untilize_pass_block<is_fp32_dest_acc_en>(0, unit_dim)));
                MATH((_llk_math_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));

                PACK((llk_packer_wait_for_math_done()));
                PACK((llk_pack_fast_untilize_pass_block<full_ct_dim, FAST_UNTILIZE_MAX_PASS_UNIT_DIM_32BIT>(
                    ocb, output_tile_index, tiles_done, unit_dim, pass, prev_pack_unit_dim)));
                PACK((_llk_pack_dest_section_done_<
                      FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE,
                      is_fp32_dest_acc_en,
                      true,
                      true>()));
            }
            tiles_done += unit_dim;
        }

        UNPACK((
            llk_unpack_fast_untilize_pass_restore_unit_dim<is_fp32_dest_acc_en>(first_unit_dim, prev_unpack_unit_dim)));
        PACK((ckernel::pack_fast_untilize_mop_key = prev_pack_unit_dim));
        return;
    } else if constexpr (
        allow_face_passes && !four_tile_chunks && fast_untilize_face_passes<full_ct_dim, is_fp32_dest_acc_en>()) {
        constexpr std::uint32_t first_unit_dim = fast_untilize_first_pass_unit(full_ct_dim);
        [[maybe_unused]] std::uint32_t prev_unpack_unit_dim = first_unit_dim | FAST_UNTILIZE_PASS_MOP_KEY;
        [[maybe_unused]] std::uint32_t prev_pack_unit_dim = 0;
        PACK((prev_pack_unit_dim = ckernel::pack_fast_untilize_mop_key));

        for (std::uint32_t tiles_done = 0; tiles_done < full_ct_dim;) {
            const std::uint32_t unit_dim = fast_untilize_next_pass_row_unit(full_ct_dim - tiles_done);
            if (fast_untilize_unit_uses_passes(unit_dim)) {
                for (std::uint32_t pass = 0; pass < 2; ++pass) {
                    MATH((_llk_math_wait_for_dest_available_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
                    UNPACK((llk_unpack_fast_untilize_pass_block<block_float_input>(
                        icb, input_tile_index + tiles_done, unit_dim, pass, prev_unpack_unit_dim)));
                    MATH((llk_math_fast_untilize_pass_block(0, unit_dim)));
                    MATH((_llk_math_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));

                    PACK((llk_packer_wait_for_math_done()));
                    PACK((llk_pack_fast_untilize_pass_block<full_ct_dim>(
                        ocb, output_tile_index, tiles_done, unit_dim, pass, prev_pack_unit_dim)));
                    PACK((_llk_pack_dest_section_done_<
                          FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE,
                          is_fp32_dest_acc_en,
                          true,
                          true>()));
                }
            } else if constexpr (full_ct_dim > FAST_UNTILIZE_MAX_PASS_UNIT_DIM) {
                MATH((_llk_math_wait_for_dest_available_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
                UNPACK((llk_unpack_fast_untilize_rest_block<block_float_input>(
                    icb, input_tile_index + tiles_done, unit_dim)));
                MATH((llk_math_fast_untilize_block<is_fp32_dest_acc_en, FAST_UNTILIZE_MAX_UNIT_DIM_16BIT_DEST>(
                    0, unit_dim)));
                MATH((_llk_math_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));

                PACK((llk_packer_wait_for_math_done()));
                PACK((llk_pack_fast_untilize_block_strided<FAST_UNTILIZE_MAX_UNIT_DIM_16BIT_DEST, full_ct_dim>(
                    ocb, output_tile_index, tiles_done, unit_dim, prev_pack_unit_dim)));
                PACK((_llk_pack_dest_section_done_<
                      FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE,
                      is_fp32_dest_acc_en,
                      true,
                      true>()));
            }
            tiles_done += unit_dim;
        }

        UNPACK((llk_unpack_fast_untilize_pass_restore_unit_dim(first_unit_dim, prev_unpack_unit_dim)));
        PACK((ckernel::pack_fast_untilize_mop_key = prev_pack_unit_dim));
        return;
    }

    // Keep the common 2/3/4-tile case as a direct path. Routing it through the
    // generic decomposition loop materializes unit_dims state in the hot kernel
    // and costs enough instructions to erase the small-width fast-path gain.
    if constexpr (full_ct_dim <= max_unit_dim) {
        constexpr std::uint32_t unit_dim = full_ct_dim;

        MATH((_llk_math_wait_for_dest_available_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
        UNPACK((llk_unpack_fast_untilize_block(icb, input_tile_index, unit_dim)));
        MATH((llk_math_fast_untilize_block<is_fp32_dest_acc_en, max_unit_dim, bank_per_tile>(0, unit_dim)));
        MATH((_llk_math_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));

        PACK((llk_packer_wait_for_math_done()));
        PACK((llk_pack_fast_untilize_block<max_unit_dim>(ocb, output_tile_index, unit_dim)));
        PACK((_llk_pack_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en, true, true>()));
    } else {
        std::uint32_t tiles_done = 0;
        constexpr std::uint32_t first_unpack_unit_dim = fast_untilize_next_unit_dim<max_unit_dim>(full_ct_dim);
        [[maybe_unused]] std::uint32_t prev_unpack_unit_dim = first_unpack_unit_dim;
        [[maybe_unused]] std::uint32_t prev_pack_unit_dim = 0;
        PACK((prev_pack_unit_dim = ckernel::pack_fast_untilize_mop_key));

        while (tiles_done < full_ct_dim) {
            const std::uint32_t remaining_tiles = full_ct_dim - tiles_done;
            const std::uint32_t unit_dim = fast_untilize_next_unit_dim<max_unit_dim>(remaining_tiles);

            MATH((_llk_math_wait_for_dest_available_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE>()));
            UNPACK((llk_unpack_fast_untilize_block<is_fp32_dest_acc_en>(
                icb, input_tile_index + tiles_done, unit_dim, prev_unpack_unit_dim)));
            MATH((llk_math_fast_untilize_block<is_fp32_dest_acc_en, max_unit_dim>(0, unit_dim)));
            MATH((_llk_math_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en>()));

            PACK((llk_packer_wait_for_math_done()));
            PACK((llk_pack_fast_untilize_block_strided<max_unit_dim, full_ct_dim>(
                ocb, output_tile_index, tiles_done, unit_dim, prev_pack_unit_dim)));
            PACK((
                _llk_pack_dest_section_done_<FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE, is_fp32_dest_acc_en, true, true>()));

            tiles_done += unit_dim;
        }

        // Preserve the init-time first-unit MOP invariant for the next stateless block call.
        UNPACK((llk_unpack_fast_untilize_restore_unit_dim<is_fp32_dest_acc_en>(
            icb, first_unpack_unit_dim, prev_unpack_unit_dim)));
        PACK((ckernel::pack_fast_untilize_mop_key = prev_pack_unit_dim));
    }
#else
    pack_untilize_block<full_ct_dim, full_ct_dim, is_fp32_dest_acc_en>(icb, 1, ocb, 0);
#endif
}

template <
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool four_tile_chunks = false,
    bool bank_per_tile = false>
ALWI void fast_untilize_uninit(uint32_t ocb) {
    static_assert(full_ct_dim > 0, "fast_untilize full_ct_dim must be greater than 0");

#ifdef ARCH_BLACKHOLE
    if constexpr (full_ct_dim == 1) {
        pack_untilize_uninit<is_fp32_dest_acc_en>(ocb);
        return;
    }

    UNPACK((llk_unpack_fast_untilize_uninit<bank_per_tile>()));
    MATH((llk_math_fast_untilize_uninit()));
    // Leave the math/pack semaphore in the mode requested by the kernel so
    // a following LLK does not inherit fast-untilize's private half-sync.
    if constexpr (DST_SYNC_MODE != FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE) {
        MATH((_llk_math_pack_sync_init_<DST_SYNC_MODE, is_fp32_dest_acc_en>()));
    }
    PACK((llk_init_packer_dest_offset_registers<PackMode::Default>(ocb)));
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(ocb)));
    PACK((llk_pack_init(ocb)));
    PACK((llk_pack_fast_untilize_uninit(ocb)));
#else
    pack_untilize_uninit<is_fp32_dest_acc_en>(ocb);
#endif
}

}  // namespace ckernel
