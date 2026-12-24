// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Pack of Dst tiles to L1 (llk_pack.h): the plain pack, a face after another, and the pack that follows a tilize,
//! which puts the rows of a tile unpacked as one wide face back in face order.
//!
//! Of the C++ kernel's forms these are `PackMode::Default` and `PackMode::Tilize`; untilize, zeroed output and the
//! mutexed counters are not here.
use super::pack_common::*;
use crate::llk::helpers::addr_mod;
use crate::llk::helpers::defs::*;
use crate::llk::helpers::hw::push;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;
use crate::llk::helpers::mop::{self, Template1};

fn configure_addrmod(pack_mode: PackMode) {
    use addr_mod::Pack;
    const NEXT_4_ROWS: Pack = Pack { y_src_incr: 4, y_src_clr: 0, z_src_incr: 0, z_src_clr: 0 };
    const REWIND_ROWS: Pack = Pack { y_src_incr: 0, y_src_clr: 1, z_src_incr: 0, z_src_clr: 0 };
    const REWIND_TILE: Pack = Pack { y_src_incr: 0, y_src_clr: 1, z_src_incr: 0, z_src_clr: 1 };
    const NEXT_FACE: Pack = Pack { y_src_incr: 0, y_src_clr: 1, z_src_incr: 1, z_src_clr: 0 };
    if pack_mode == PackMode::Tilize {
        set_pack_addr_mod!(0, NEXT_4_ROWS);
        set_pack_addr_mod!(1, REWIND_ROWS);
        // Z steps two faces here (the Z stride of tilize mode).
        set_pack_addr_mod!(2, NEXT_FACE);
    } else {
        set_pack_addr_mod!(0, NEXT_4_ROWS);
        set_pack_addr_mod!(1, REWIND_TILE);
        set_pack_addr_mod!(2, NEXT_FACE);
    }
}

fn mop_config(pack_mode: PackMode, face_r_dim: u32, tile_c_dim: u32, num_faces: u32, num_tiles: u32) {
    llk_assert!(matches!(num_faces, 1 | 2 | 4));
    if pack_mode == PackMode::Tilize {
        llk_assert!(tile_c_dim == TILE_C_DIM);
        llk_assert!(matches!(face_r_dim, 2 | 4 | 8 | 16));
        let outer_loop = if num_faces > 1 { num_faces >> 1 } else { 1 };
        // After a tilize a row of the tile takes two Dst rows: its left half (a row of the left face), then its
        // right half. The packer reads four Dst rows through its four interfaces, so interfaces 0 and 2 see rows of
        // the left face and 1 and 3 rows of the right one: the left face is packed first, each PACR appending to
        // the open row, then the right face. A replay holds a half-tile but its last pack, which closes the tile in
        // the second half.
        const FACE0_ROW: PacrFields = pack_rows(0, PACR_ROW0_AND_2, 0, 1, 0);
        const FACE0_LAST_ROW: PacrFields = pack_rows(1, PACR_ROW0_AND_2, 0, 1, 0);
        const FACE1_ROW: PacrFields = pack_rows(0, PACR_ROW1_AND_3, 0, 1, 0);
        const HALF_TILE_END: u32 = pack_rows(2, PACR_ROW1_AND_3, 0, 0, 0).word();
        const TILE_CLOSE: u32 = pack_rows(2, PACR_ROW1_AND_3, 0, 0, 1).word();
        let replay_buf_len = face_r_dim - 1;
        let num_instrs_per_face = (face_r_dim >> 1) - 1;
        push(Replay { start: 0, len: replay_buf_len, execute_while_loading: false, load: true });
        let mut i = 0;
        while i < num_instrs_per_face {
            tti!(FACE0_ROW);
            i += 1;
        }
        tti!(FACE0_LAST_ROW);
        i = 0;
        while i < num_instrs_per_face {
            tti!(FACE1_ROW);
            i += 1;
        }
        let replay = Replay { start: 0, len: replay_buf_len, execute_while_loading: false, load: false }.word();
        Template1::new(outer_loop, 1, replay).alternate(HALF_TILE_END).last_outer(TILE_CLOSE).program();
    } else {
        // Four rows a pack through all four interfaces; fewer for faces of one or two rows.
        let intf = if face_r_dim == 1 {
            PACR_ROW0
        } else if face_r_dim == 2 {
            PACR_ROW0_TO_1
        } else {
            PACR_ALL_INTF
        };
        let inner_loop = if face_r_dim < 4 { 1 } else { face_r_dim >> 2 };
        let outer_loop = num_faces * num_tiles;
        let rows = pack_rows(0, intf, 0, 0, 0).word();
        let last_row = pack_rows(2, intf, 0, 0, 0).word(); // a face's last rows: on to the next face
        let last_face = pack_rows(1, intf, 0, 0, 1).word(); // the tile's last rows: close the tile
        let config = Template1::new(outer_loop, inner_loop, rows).last_outer(last_face);
        (if outer_loop > 1 { config.last_inner(last_row) } else { config }).program();
    }
}

/// Configures the packer for an operation (_llk_pack_hw_configure_).
pub fn hw_configure(
    is_fp32_dest_acc_en: bool,
    pack_mode: PackMode,
    pack_src_format: u32,
    pack_dst_format: u32,
    tile_size: u32,
    tile_c_dim: u32,
    num_faces: u32,
    partial_face: bool,
    relu_config: u32,
) {
    configure_pack(
        is_fp32_dest_acc_en,
        pack_mode,
        pack_src_format,
        pack_dst_format,
        tile_size,
        tile_c_dim,
        num_faces,
        partial_face,
        relu_config,
    );
    // SFPU ops run from this thread too.
    addr_mod::set_invariants();
}

/// Prepares the pack (the test wrapper's `_llk_pack_init_wrapper_`: `llk_pack_internal_bh::pack_init_apply` without
/// the strides, which `hw_configure` set).
pub fn init(pack_mode: PackMode, face_r_dim: u32, tile_c_dim: u32, num_faces: u32, num_tiles: u32) {
    // A narrow tile leaves the tilizing unpacker in face order already.
    let pack_mode =
        if pack_mode == PackMode::Tilize && tile_c_dim < TILE_C_DIM { PackMode::Default } else { pack_mode };
    configure_addrmod(pack_mode);
    mop_config(pack_mode, face_r_dim, tile_c_dim, num_faces, num_tiles);
    // The packer's X range: one row of a face.
    tti!(SetAdcXx { adcs: ADC_PACK, x_end: FACE_C_DIM - 1, x_start: 0 });
}

/// Packs Dst tile `tile_index` of the section to L1 `address` (_llk_pack_).
pub fn pack(tile_index: u32, address: u32) {
    set_dst_write_addr(tile_index);
    program_packer_destination(address);
    mop::run_template1();
    // Z of both channels back to the first face.
    tti!(SetAdcZw { adcs: ADC_PACK, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: 0, set: CH0_Z | CH1_Z });
}
