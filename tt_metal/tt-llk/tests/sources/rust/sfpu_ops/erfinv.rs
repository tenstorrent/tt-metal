// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::erfinv, as sfpu_operations.h dispatches it: calculate_erfinv, once per face of the tile whatever the
// variant's vector mode, behind erfinv_init (the init with a callback: the SFPU control write and a counter reset,
// then the operation's own init).

pub fn init(_c: &Config) {
    sfpu_frame::init();
    sfpu::erfinv::init();
}

pub fn calculate(_c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, VectorMode::RC, sfpu::erfinv::calculate);
}
