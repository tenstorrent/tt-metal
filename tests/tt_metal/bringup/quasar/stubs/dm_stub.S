// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Quasar bring-up DM stub (RV64, position independent; a stack only in rocc mode).
// DM n reports in slot n through the uncached L1 view, then runs the mode from its mode word:
// report (store final, park), count (store final, then count), park (park right away),
// partial (byte and half-word stores into its L2_3 window, then as report); the L5 modes node-id, atomic, port-read,
// port-write and start-TRISCs do their step, put its result at DATA, then end as report; rocc, pinger, multicast and
// NOC atomic call the C part (dm_stub_modes.cpp) and store the final code it returns. The qsr.s1 build
// (BRINGUP_QSR_S1_STUB) takes the pinger as mode PINGER_ATT and has no multicast or NOC-atomic mode.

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
	.word	BRINGUP_MARK_A
1:
	// s1 = DM index n, s0 = uncached slot n.
	csrr	s1, mhartid
	andi	t0, s1, 7
	slli	t0, t0, 6
	li	s0, BRINGUP_UNCACHED + BRINGUP_SLOT_BASE
	add	s0, s0, t0

	li	t1, BRINGUP_ALIVE_DM
	sw	t1, BRINGUP_OFF_ALIVE(s0)
	fence

	li	t1, BRINGUP_ID_DM_BASE
	or	t1, t1, s1
	sw	t1, BRINGUP_OFF_ID(s0)

	// Postcode = the marker word, read back through the uncached view.
	lla	t2, _start
	li	t3, BRINGUP_UNCACHED
	add	t2, t2, t3
	lw	s3, 4(t2)
	sw	s3, BRINGUP_OFF_POSTCODE(s0)

	// Mode word of DM n, uncached; echo it as read.
	andi	t0, s1, 7
	slli	t0, t0, 3
	li	t2, BRINGUP_UNCACHED + BRINGUP_DM_MODE_BASE
	add	t2, t2, t0
	lwu	s2, 0(t2)
	sw	s2, BRINGUP_OFF_MODE_ECHO(s0)
	fence

	// Bit 31 set: also write the postcode to SCRATCH_2n (emulator only).
	li	t3, BRINGUP_MODE_SCRATCH_FLAG
	and	t4, s2, t3
	beqz	t4, 2f
	andi	t0, s1, 7
	slli	t0, t0, 3
	li	t2, BRINGUP_SCRATCH_BASE
	add	t2, t2, t0
	sw	s3, 0(t2)
	fence
2:
	not	t3, t3
	and	s2, s2, t3

	li	t1, BRINGUP_DM_MODE_PARK
	beq	s2, t1, park
	li	t1, BRINGUP_DM_MODE_COUNT
	beq	s2, t1, count
	beqz	s2, report
	li	t1, BRINGUP_DM_MODE_PARTIAL
	beq	s2, t1, partial
	li	t1, BRINGUP_DM_MODE_NODE_ID
	beq	s2, t1, node_id
	li	t1, BRINGUP_DM_MODE_ATOMIC
	beq	s2, t1, atomic
	li	t1, BRINGUP_DM_MODE_PORT_READ
	beq	s2, t1, port_read
	li	t1, BRINGUP_DM_MODE_PORT_WRITE
	beq	s2, t1, port_write
	li	t1, BRINGUP_DM_MODE_START_TRISCS
	beq	s2, t1, start_triscs
	li	t1, BRINGUP_DM_MODE_ROCC
	beq	s2, t1, rocc
#ifdef BRINGUP_QSR_S1_STUB
	li	t1, BRINGUP_DM_MODE_PINGER_ATT
	beq	s2, t1, pinger
#else
	li	t1, BRINGUP_DM_MODE_PINGER
	beq	s2, t1, pinger
	li	t1, BRINGUP_DM_MODE_MULTICAST
	beq	s2, t1, multicast
	li	t1, BRINGUP_DM_MODE_NOC_ATOMIC
	beq	s2, t1, noc_atomic
#endif

	// Unknown mode.
	li	t1, BRINGUP_FINAL_BADMODE
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

report:
	li	t1, BRINGUP_FINAL_DM
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

count:
	li	t1, BRINGUP_FINAL_DM
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	li	a0, 0
3:
	// Delay, then store the 64-bit counter as two 32-bit halves.
	li	t2, BRINGUP_COUNT_DELAY
4:
	addi	t2, t2, -1
	bnez	t2, 4b
	addi	a0, a0, 1
	sw	a0, BRINGUP_OFF_COUNT_LO(s0)
	srli	a1, a0, 32
	sw	a1, BRINGUP_OFF_COUNT_HI(s0)
	fence
	j	3b

	// Bytes into lanes 0-3 of words 1-4, halves into words 5 and 6 (lanes 0 and 2), four bytes into word 7 and two
	// halves into word 8 (l3_dm.cpp's table). Highest address first: a too-wide store overwrites a byte already final.
	.macro	partial_stores base
	sh	a7, 0x22(\base)
	sh	a6, 0x20(\base)
	sb	a5, 0x1F(\base)
	sb	a4, 0x1E(\base)
	sb	a3, 0x1D(\base)
	sb	a2, 0x1C(\base)
	sh	a7, 0x1A(\base)
	sh	a6, 0x14(\base)
	sb	a5, 0x13(\base)
	sb	a4, 0x0E(\base)
	sb	a3, 0x09(\base)
	sb	a2, 0x04(\base)
	.endm

partial:
	li	a2, BRINGUP_PARTIAL_B0
	li	a3, BRINGUP_PARTIAL_B1
	li	a4, BRINGUP_PARTIAL_B2
	li	a5, BRINGUP_PARTIAL_B3
	li	a6, BRINGUP_PARTIAL_H0
	li	a7, BRINGUP_PARTIAL_H1
	// t2 = window of DM n (stride 0x80); t3 = its first line through the uncached view.
	andi	t0, s1, 7
	slli	t0, t0, 7
	li	t2, BRINGUP_PARTIAL_BASE
	add	t2, t2, t0
	li	t3, BRINGUP_UNCACHED
	add	t3, t3, t2
	partial_stores t3
	fence
	// t4 = the second line, cached. Drop any old copy first, so the stores fill the line from L1; then flush it
	// (the fence, sd, fence pattern of quasar/cache.h).
	addi	t4, t2, BRINGUP_PARTIAL_LINE
	li	t5, BRINGUP_L2_INVALIDATE
	sd	t4, 0(t5)
	fence
	partial_stores t4
	fence
	li	t5, BRINGUP_L2_FLUSH64
	sd	t4, 0(t5)
	fence
	j	report

node_id:
	// The node's own NOC_NODE_ID, read as tt-metal's risc_init reads it, at DATA.
	li	t2, BRINGUP_NOC_NODE_ID
	lw	t1, 0(t2)
	sw	t1, BRINGUP_OFF_DATA(s0)
	fence
	j	report

	// Between two polls of a wait: count mode's delay, so a hold seldom catches a load in flight (holding a DM then
	// trips a simulation assertion). After POLL_LIMIT polls (\counter counts down): flush line \flush if given,
	// final = \code | \who, park. Uses t1, t6.
	.macro	poll_delay counter, code, who=zero, flush
	addi	\counter, \counter, -1
	bnez	\counter, 20f
	.ifnb	\flush
	fence
	li	t1, BRINGUP_L2_FLUSH64
	sd	\flush, 0(t1)
	fence
	.endif
	li	t1, \code
	or	t1, t1, \who
	sw	t1, BRINGUP_OFF_FINAL(s0)
	fence
	j	park
20:
	li	t6, BRINGUP_COUNT_DELAY
21:
	addi	t6, t6, -1
	bnez	t6, 21b
	.endm

atomic:
	// DM0 drops the atomic line from L2, so the adds start from L1, then writes GO; DM1-DM7 wait for GO.
	li	t2, BRINGUP_ATOMIC_WORD
	andi	t0, s1, 7
	bnez	t0, 6f
	li	t5, BRINGUP_L2_INVALIDATE
	sd	t2, 0(t5)
	fence
	li	t1, BRINGUP_ATOMIC_GO
	sw	t1, BRINGUP_OFF_DATA + 4(s0)
	fence
	j	7f
6:
	li	t4, BRINGUP_UNCACHED + BRINGUP_SLOT_BASE + BRINGUP_OFF_DATA + 4
	li	t5, BRINGUP_ATOMIC_GO
	li	a0, BRINGUP_POLL_LIMIT
	// The first GO_TIGHT_POLLS misses poll again with no delay, so DM1-DM7 start adding in step with DM0.
	li	a1, BRINGUP_GO_TIGHT_POLLS
8:
	fence
	lwu	t1, 0(t4)
	beq	t1, t5, 7f
	addi	a1, a1, -1
	bgez	a1, 8b
	poll_delay a0, BRINGUP_FINAL_GAVE_UP_GO
	j	8b
7:
	// ATOMIC_ADDS adds of 1 through the cached view.
	li	t3, BRINGUP_ATOMIC_ADDS
	li	t4, 1
9:
	amoadd.w	t1, t4, (t2)
	addi	t3, t3, -1
	bnez	t3, 9b
	fence
	bnez	t0, report
	// DM0: wait for the final codes of DM1-DM7, flush the line, and report the word read back uncached at DATA.
	li	t3, 1
	li	a0, BRINGUP_POLL_LIMIT
10:
	slli	t4, t3, 6
	li	t1, BRINGUP_UNCACHED + BRINGUP_SLOT_BASE + BRINGUP_OFF_FINAL
	add	t4, t4, t1
11:
	fence
	lw	t1, 0(t4)
	bnez	t1, 19f
	// Giving up flushes DM0's adds first, so no dirty atomic line is left behind.
	poll_delay a0, BRINGUP_FINAL_GAVE_UP_FINAL, t3, t2
	j	11b
19:
	addi	t3, t3, 1
	li	t1, 8
	bne	t3, t1, 10b
	fence
	li	t5, BRINGUP_L2_FLUSH64
	sd	t2, 0(t5)
	fence
	li	t4, BRINGUP_UNCACHED + BRINGUP_ATOMIC_WORD
	lw	t1, 0(t4)
	sw	t1, BRINGUP_OFF_DATA(s0)
	fence
	j	report

	// a1 = rotate-left-1-then-xor checksum of the BRINGUP_PORT_WORDS words at \base (32-bit arithmetic).
	.macro	port_checksum base
	mv	t4, \base
	li	t3, BRINGUP_PORT_WORDS
	li	a1, 0
12:
	lw	t1, 0(t4)
	slliw	t6, a1, 1
	srliw	a1, a1, 31
	or	a1, a1, t6
	xor	a1, a1, t1
	addi	t4, t4, 4
	addi	t3, t3, -1
	bnez	t3, 12b
	.endm

	// Drops the three pattern lines from L2 (each written back first if dirty).
	.macro	port_drop_lines
	li	t2, BRINGUP_PORT_BASE
	li	t5, BRINGUP_L2_INVALIDATE
	sd	t2, 0(t5)
	addi	t1, t2, 0x40
	sd	t1, 0(t5)
	addi	t1, t2, 0x80
	sd	t1, 0(t5)
	fence
	.endm

	// Stores \val, \val + 4, ... at \ptr, \ptr + 4, ... for one 64 B line.
	.macro	port_fill_line ptr, val
	li	t3, 16
13:
	sw	\val, 0(\ptr)
	addi	\ptr, \ptr, 4
	addi	\val, \val, 4
	addi	t3, t3, -1
	bnez	t3, 13b
	.endm

port_read:
	// Checksum of the pattern through the cached view at DATA, then through the uncached view at DATA + 4.
	port_drop_lines
	port_checksum t2
	sw	a1, BRINGUP_OFF_DATA(s0)
	li	t2, BRINGUP_UNCACHED + BRINGUP_PORT_BASE
	port_checksum t2
	sw	a1, BRINGUP_OFF_DATA + 4(s0)
	fence
	j	report

port_write:
	// Line 0 through the cached view, then flushed; line 1 through the uncached view.
	port_drop_lines
	mv	t4, t2
	li	a2, BRINGUP_PORT_TAG_DM_CACHED | BRINGUP_PORT_BASE
	port_fill_line t4, a2
	fence
	li	t5, BRINGUP_L2_FLUSH64
	sd	t2, 0(t5)
	fence
	li	t4, BRINGUP_UNCACHED + BRINGUP_PORT_BASE + 0x40
	li	a2, BRINGUP_PORT_TAG_DM_UNCACHED | (BRINGUP_PORT_BASE + 0x40)
	port_fill_line t4, a2
	fence
	j	report

start_triscs:
	// As dm.cc does at boot: each engine's four RESET_PCs (TRISC k's override copy) and PC_OVERRIDE = 0xF, then every
	// TRISC bit of SOFT_RESET_0 set, again until engine 0's PC_OVERRIDE reads 0xF (dm.cc _start1).
	li	a0, BRINGUP_POLL_LIMIT
14:
	li	a3, BRINGUP_TRISC_RESET_PC
	li	a4, BRINGUP_TRISC_OVR_BASE
	li	a5, BRINGUP_NUM_ENGINES
	li	a6, BRINGUP_ENGINE_STRIDE
15:
	sw	a4, 0(a3)
	addi	a4, a4, BRINGUP_TRISC_OVR_STRIDE
	sw	a4, 4(a3)
	addi	a4, a4, BRINGUP_TRISC_OVR_STRIDE
	sw	a4, 8(a3)
	addi	a4, a4, BRINGUP_TRISC_OVR_STRIDE
	sw	a4, 12(a3)
	addi	a4, a4, BRINGUP_TRISC_OVR_STRIDE
	li	t1, BRINGUP_TRISC_PC_OVERRIDE_MASK
	sw	t1, BRINGUP_TRISC_PC_OVERRIDE - BRINGUP_TRISC_RESET_PC(a3)
	add	a3, a3, a6
	addi	a5, a5, -1
	bnez	a5, 15b
	li	a3, BRINGUP_TRISC_RESET_PC
	li	a5, BRINGUP_NUM_ENGINES
	li	t3, BRINGUP_SOFT_RESET_0_TRISC_MASK
16:
	lw	t1, BRINGUP_SOFT_RESET_0 - BRINGUP_TRISC_RESET_PC(a3)
	or	t1, t1, t3
	sw	t1, BRINGUP_SOFT_RESET_0 - BRINGUP_TRISC_RESET_PC(a3)
	add	a3, a3, a6
	addi	a5, a5, -1
	bnez	a5, 16b
	li	a3, BRINGUP_TRISC_RESET_PC
	lw	t1, BRINGUP_TRISC_PC_OVERRIDE - BRINGUP_TRISC_RESET_PC(a3)
	li	t3, BRINGUP_TRISC_PC_OVERRIDE_MASK
	beq	t1, t3, 22f
	// Giving up leaves every TRISC bit set, so the TRISCs stay held.
	poll_delay a0, BRINGUP_FINAL_GAVE_UP_OVERRIDE
	j	14b
22:
	// Then the TRISC bits cleared, engine by engine (risc_common.h deassert_trisc_reset).
	li	a5, BRINGUP_NUM_ENGINES
	li	t3, ~BRINGUP_SOFT_RESET_0_TRISC_MASK
17:
	lw	t1, BRINGUP_SOFT_RESET_0 - BRINGUP_TRISC_RESET_PC(a3)
	and	t1, t1, t3
	sw	t1, BRINGUP_SOFT_RESET_0 - BRINGUP_TRISC_RESET_PC(a3)
	add	a3, a3, a6
	addi	a5, a5, -1
	bnez	a5, 17b
	fence
	// For the host: SOFT_RESET_0 of engines 0-3 at DATA + 4e, PC_OVERRIDE at DATA + 0x10 + 4e, as read back.
	li	a3, BRINGUP_TRISC_RESET_PC
	li	a5, BRINGUP_NUM_ENGINES
	mv	t4, s0
18:
	lw	t1, BRINGUP_SOFT_RESET_0 - BRINGUP_TRISC_RESET_PC(a3)
	sw	t1, BRINGUP_OFF_DATA(t4)
	lw	t1, BRINGUP_TRISC_PC_OVERRIDE - BRINGUP_TRISC_RESET_PC(a3)
	sw	t1, BRINGUP_OFF_DATA + 0x10(t4)
	add	a3, a3, a6
	addi	t4, t4, 4
	addi	a5, a5, -1
	bnez	a5, 18b
	fence
	j	report

rocc:
	// The C part on DM n's own stack. A trap in it goes to rocc_trap.
	lla	t1, rocc_trap
	csrw	mtvec, t1
	andi	a0, s1, 7
	addi	t1, a0, 1
	slli	t1, t1, BRINGUP_DM_STACK_SHIFT
	li	sp, BRINGUP_DM_STACK_BASE
	add	sp, sp, t1
	mv	a1, s0
	call	dm_stub_rocc
	sw	a0, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

pinger:
	// The C part, as rocc: own stack, a trap goes to rocc_trap.
	lla	t1, rocc_trap
	csrw	mtvec, t1
	andi	a0, s1, 7
	addi	t1, a0, 1
	slli	t1, t1, BRINGUP_DM_STACK_SHIFT
	li	sp, BRINGUP_DM_STACK_BASE
	add	sp, sp, t1
	mv	a1, s0
	call	dm_stub_pinger
	sw	a0, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

	// mcause at DATA, mepc at DATA + 4, then the trap final; the slot comes from mhartid again. 256-byte aligned, as
	// tt-metal's trap table (risc_common.h setup_isr_csrs), so the mtvec base needs no rounding.
	.p2align 8
rocc_trap:
	csrr	t1, mhartid
	andi	t1, t1, 7
	slli	t1, t1, 6
	li	t2, BRINGUP_UNCACHED + BRINGUP_SLOT_BASE
	add	t2, t2, t1
	csrr	t1, mcause
	sw	t1, BRINGUP_OFF_DATA(t2)
	csrr	t1, mepc
	sw	t1, BRINGUP_OFF_DATA + 4(t2)
	li	t1, BRINGUP_FINAL_TRAP
	sw	t1, BRINGUP_OFF_FINAL(t2)
	fence
	j	park

park:
	j	park

#ifndef BRINGUP_QSR_S1_STUB
	// After park, so rocc_trap keeps its 256-byte slot: the C part, as pinger.
multicast:
	lla	t1, rocc_trap
	csrw	mtvec, t1
	andi	a0, s1, 7
	addi	t1, a0, 1
	slli	t1, t1, BRINGUP_DM_STACK_SHIFT
	li	sp, BRINGUP_DM_STACK_BASE
	add	sp, sp, t1
	mv	a1, s0
	call	dm_stub_multicast
	sw	a0, BRINGUP_OFF_FINAL(s0)
	fence
	j	park

noc_atomic:
	lla	t1, rocc_trap
	csrw	mtvec, t1
	andi	a0, s1, 7
	addi	t1, a0, 1
	slli	t1, t1, BRINGUP_DM_STACK_SHIFT
	li	sp, BRINGUP_DM_STACK_BASE
	add	sp, sp, t1
	mv	a1, s0
	call	dm_stub_noc_atomic
	sw	a0, BRINGUP_OFF_FINAL(s0)
	fence
	j	park
#endif

	.size	_start, . - _start
