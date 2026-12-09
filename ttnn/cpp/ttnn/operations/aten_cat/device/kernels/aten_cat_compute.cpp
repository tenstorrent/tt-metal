// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cat compute — intentionally NOT part of the program.
//
// op_design.md classifies aten_cat as data_movement: every byte moves by NoC transfer (reader: DRAM -> the
// cb_output_tiles slot it becomes; writer: slot -> output page). Nothing may pass the unpacker / packer (bfloat16
// -0.0 / subnormals -> +0.0, NaN -> +-inf; float32 through 19-bit source registers), so the ProgramDescriptor
// (aten_cat_program_descriptor.py) has no compute kernel and no TRISC is launched. This file exists only to keep the
// op's reader / compute / writer file layout; it is never compiled or dispatched.

void kernel_main() {}
