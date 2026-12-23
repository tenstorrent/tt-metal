/* SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC */
/* SPDX-License-Identifier: Apache-2.0 */

/* Bring-up stubs: one code section at address 0, no data and no C runtime. */
ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : { *(.start) *(.text*) *(.rodata*) *(.srodata*) }
    .data : { *(.data*) *(.sdata*) *(.bss*) *(.sbss*) *(COMMON) }
    /DISCARD/ : { *(.note*) *(.comment*) *(.eh_frame*) *(.riscv.attributes) }
}

ASSERT(SIZEOF(.data) == 0, "bring-up stubs must not have data or bss")
