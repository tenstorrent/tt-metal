// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// lean_compute_startup bake-off: the per-TRISC start-up of the tilize datapath, written out once.
//
// RAW LLK (bypasses compute_kernel_hw_startup + the init half of compute_kernel_lib::tilize, i.e.
// tilize_init): hw_startup programs the PACK thread for PackMode::Default (llk_pack_init<Default>:
// ADDR_MODs, pack MOP, packer strides, SETADCXX) and tilize_init then programs every one of those again
// for PackMode::Tilize (ADDR_MODs, replay buffer + MOP, strides). The Default-mode programming is dead on
// arrival (overwritten before the first PACR), and pack is the last TRISC to reach its first tile, so the
// pack thread here issues: hw configure, dest init, Tilize pack init -- each once. UNPACK and MATH issue
// exactly what hw_startup + tilize_init issue (nothing there is overwritten wholesale). The helper still
// runs the block loop (InitUninitMode::Neither); only the init is hand-written. Capability, not
// ergonomics: no helper/API entry point offers "hw configure straight into tilize mode".
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

// strides_once: program the packer strides once, in hw configure, already for PackMode::Tilize, and
// skip them in the pack init (llk_pack_init skip_packer_strides). Valid because no input format of
// this op is 8-bit (the 8-bit tilize pack uses Default-mode strides) -- static_assert'ed below.
template <uint32_t cb_in, uint32_t cb_out, uint32_t block, bool strides_once>
ALWI void lean_tilize_startup() {
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(cb_in, cb_in)));
    UNPACK((llk_unpack_tilize_init(cb_in, block)));

    MATH((llk_math_pack_sync_init<DST_ACCUM_MODE>()));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(cb_in, cb_in)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false /*is_int_en*/,
          PackMode::Tilize>(cb_in)));

#ifdef TRISC_PACK
    if constexpr (strides_once) {
        static_assert(
            !IS_8BIT_FORMAT(static_cast<std::uint32_t>(unpack_src_format[cb_in])),
            "8-bit tilize pack runs in Default mode: keep strides_once=false");
        const std::uint32_t output_id = get_output_id(cb_out);
        _llk_pack_hw_configure_<DST_ACCUM_MODE, PackMode::Tilize>(
            pack_src_format[output_id],
            pack_dst_format[output_id],
            get_local_cb_interface(output_id).fifo_page_size,
            get_output_face_r_dim(output_id),
            get_output_tile_c_dim(output_id),
            get_output_num_faces(output_id),
            get_output_partial_face(output_id),
            0 /*relu_config*/);
        llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(cb_out);
        llk_pack_init<PackMode::Tilize, false, false, true /*skip_packer_strides*/>(cb_out, 1, cb_in);
    } else {
        llk_pack_hw_configure<DST_ACCUM_MODE>(cb_out);
        llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(cb_out);
        llk_pack_init<PackMode::Tilize, false>(cb_out, 1, cb_in);
    }
#endif
}
