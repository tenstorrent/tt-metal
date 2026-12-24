// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuType::logical_not_unary, as sfpu_operations.h dispatches it on a float math format: calculate_logical_not with
// InstrModLoadStore::DEFAULT, behind the init with no part of its own. The dispatcher's other two branches, the
// kernel's UInt16 and Int32 layouts for the integer math formats, have no Rust form.

pub fn init(_c: &Config) {
    sfpu_frame::init();
}

pub fn calculate(c: &Config, dst_index: u32) {
    sfpu_frame::apply(dst_index, vector_mode(c), || sfpu::logical_not::calculate(c.iterations));
}
