// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Quasar bring-up TRISC stub (RV32, position independent, no stack). TRISC k = 4 * NEO_ID + TRISC_ID reports in
// slot 8 + k through the uncached L1 view, then reports and parks, counts, or parks, as its mode word says. The L5
// modes node-id, port-read and port-write do their step, put its result at DATA, then end as report.

#include "bringup_layout.h"

	.section .start, "ax", @progbits
	.globl	_start
	.type	_start, @function
	// 4-byte instructions only, so the marker word stays at entry+4.
	.option	norvc
	.option	norelax
_start:
	j	1f
	// Marker of this copy; the host patches it.
	.word	BRINGUP_MARK_T
1:
	// The TRISC read cache is not bypassed by the uncached view; a fence drops it (risc_common.h).
	fence
	// s1 = engine, s2 = TRISC, s4 = k, s0 = uncached slot 8 + k.
	csrr	s1, BRINGUP_CSR_NEO_ID
	csrr	s2, BRINGUP_CSR_TRISC_ID
	slli	s4, s1, 2
	add	s4, s4, s2
	andi	s4, s4, BRINGUP_NUM_TRISCS - 1
	slli	t0, s4, 6
	li	s0, BRINGUP_UNCACHED + BRINGUP_SLOT_BASE + BRINGUP_TRISC_SLOT_FIRST * BRINGUP_SLOT_BYTES
	add	s0, s0, t0

	li	t1, BRINGUP_ALIVE_TRISC
	sw	t1, BRINGUP_OFF_ALIVE(s0)
	fence

	// s5 = the address this copy started at; postcode = its marker word, read through the uncached view.
	lla	s5, _start
	li	t2, BRINGUP_UNCACHED
	add	t2, t2, s5
	lw	s3, 4(t2)
	sw	s3, BRINGUP_OFF_POSTCODE(s0)
	sw	s5, BRINGUP_OFF_START_PC(s0)

	// id = BASE | marker low byte << 16 | engine << 8 | TRISC.
	andi	t1, s3, 0xFF
	slli	t1, t1, 16
	andi	t2, s1, 0xFF
	slli	t2, t2, 8
	or	t1, t1, t2
	andi	t2, s2, 0xFF
	or	t1, t1, t2
	li	t2, BRINGUP_ID_TRISC_BASE
	or	t1, t1, t2
	sw	t1, BRINGUP_OFF_ID(s0)

	// Mode word of TRISC k, uncached, after a fence; echo it as read.
	fence
	slli	t0, s4, 3
	li	t2, BRINGUP_UNCACHED + BRINGUP_TRISC_MODE_BASE
	add	t2, t2, t0
	lw	s6, 0(t2)
	sw	s6, BRINGUP_OFF_MODE_ECHO(s0)
	fence

	li	t1, BRINGUP_TRISC_MODE_PARK
	beq	s6, t1, park
	li	t1, BRINGUP_TRISC_MODE_COUNT
	beq	s6, t1, count
	beqz	s6, report
	li	t1, BRINGUP_TRISC_MODE_NODE_ID
	beq	s6, t1, node_id
	li	t1, BRINGUP_TRISC_MODE_PORT_READ
	beq	s6, t1, port_read
	li	t1, BRINGUP_TRISC_MODE_PORT_WRITE
	beq	s6, t1, port_write

	// Unknown mode.
	li	t1, BRINGUP_FINAL_BADMODE
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

report:
	li	t1, BRINGUP_FINAL_TRISC
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

count:
	li	t1, BRINGUP_FINAL_TRISC
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	li	a0, 0
3:
	// Delay, then store the 32-bit counter in the low half; the high half stays as the host cleared it.
	li	t2, BRINGUP_COUNT_DELAY
4:
	addi	t2, t2, -1
	bnez	t2, 4b
	addi	a0, a0, 1
	sw	a0, BRINGUP_OFF_COUNT_LO(s0)
	fence
	j	3b

node_id:
	// NOC_NODE_ID as this TRISC reads it, at DATA.
	li	t2, BRINGUP_NOC_NODE_ID
	lw	t1, 0(t2)
	sw	t1, BRINGUP_OFF_DATA(s0)
	fence
	j	report

port_read:
	// Rotate-left-1-then-xor checksum of the pattern at its plain L1 address, after a fence drops the read cache.
	fence
	li	t4, BRINGUP_PORT_BASE
	li	t3, BRINGUP_PORT_WORDS
	li	a1, 0
5:
	lw	t1, 0(t4)
	slli	t5, a1, 1
	srli	a1, a1, 31
	or	a1, a1, t5
	xor	a1, a1, t1
	addi	t4, t4, 4
	addi	t3, t3, -1
	bnez	t3, 5b
	sw	a1, BRINGUP_OFF_DATA(s0)
	fence
	j	report

port_write:
	// Words 4e..4e+3 of the third pattern line, each tag | e << 16 | its L1 address, at the plain L1 address.
	andi	t0, s1, BRINGUP_NUM_ENGINES - 1
	slli	t4, t0, 4
	li	t1, BRINGUP_PORT_BASE + 0x80
	add	t4, t4, t1
	slli	a2, t0, 16
	li	t1, BRINGUP_PORT_TAG_TRISC
	or	a2, a2, t1
	or	a2, a2, t4
	li	t3, 4
6:
	sw	a2, 0(t4)
	addi	t4, t4, 4
	addi	a2, a2, 4
	addi	t3, t3, -1
	bnez	t3, 6b
	fence
	j	report

park:
	j	park

	.size	_start, . - _start
