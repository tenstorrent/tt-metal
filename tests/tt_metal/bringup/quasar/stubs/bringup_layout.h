// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// L1 map and report codes shared by the device stubs (.S) and the host harness.
// Plain #defines only: the assembler reads this file too, so no suffixes or casts.

#pragma once

// L1 byte addresses as the host sees them. A core adds BRINGUP_UNCACHED for the uncached view.
#define BRINGUP_UNCACHED 0x400000
#define BRINGUP_STUB_A 0x000000
#define BRINGUP_STUB_MAX_BYTES 0x1000
#define BRINGUP_DM_MODE_BASE 0x002000
#define BRINGUP_MODE_STRIDE 8
#define BRINGUP_MODE_AREA_BYTES 0xC0
#define BRINGUP_SLOT_BASE 0x003000
#define BRINGUP_SLOT_BYTES 64
#define BRINGUP_NUM_SLOTS 24
#define BRINGUP_FREE 0x100000
// TRISC k = 4 * engine + TRISC: mode word at TRISC_MODE_BASE + 8k, report slot 8 + k.
#define BRINGUP_TRISC_MODE_BASE 0x002040
#define BRINGUP_TRISC_SLOT_FIRST 8
#define BRINGUP_NUM_TRISCS 16
// TRISC stub copies: k's default copy at the RTL default start 0x6000 + 0x4000k; its override copy at
// 0x46000 + 0x400k. Only L2_2 and L2_4 also write here: they skip the copies of TRISCs released earlier in this
// process (a TRISC may keep old code in its cache) and mark every copy not loaded.
#define BRINGUP_TRISC_STUB_BASE 0x006000
#define BRINGUP_TRISC_STUB_STRIDE 0x4000
#define BRINGUP_TRISC_OVR_BASE 0x046000
#define BRINGUP_TRISC_OVR_STRIDE 0x400
#define BRINGUP_TRISC_STUB_MAX_BYTES 0x400

// Report slot offsets.
#define BRINGUP_OFF_ALIVE 0x00
#define BRINGUP_OFF_ID 0x04
#define BRINGUP_OFF_POSTCODE 0x08
#define BRINGUP_OFF_FINAL 0x0C
#define BRINGUP_OFF_COUNT_LO 0x10
#define BRINGUP_OFF_COUNT_HI 0x14
#define BRINGUP_OFF_MODE_ECHO 0x18
// TRISC only: the address the stub started at.
#define BRINGUP_OFF_START_PC 0x1C
// Words a mode reports beyond the common fields (L5 modes), from here to the end of the slot.
#define BRINGUP_OFF_DATA 0x20

// Report codes.
#define BRINGUP_ALIVE_DM 0xA11E0D00
#define BRINGUP_FINAL_DM 0xF1A10D00
#define BRINGUP_FINAL_BADMODE 0xF1A1BAD0
// Final of a DM wait loop that gave up, then parked: no GO (L5_4), PC_OVERRIDE never 0xF (L5_6), and for DM0 in
// L5_4 no final from DM n (GAVE_UP_FINAL | n).
#define BRINGUP_FINAL_GAVE_UP_GO 0xF1A1E001
#define BRINGUP_FINAL_GAVE_UP_OVERRIDE 0xF1A1E002
#define BRINGUP_FINAL_GAVE_UP_FINAL 0xF1A1E010
// Rocc mode (L5_7): no RoCC write ack, the v1 command buffer never ready, no v1 write ack (the NIU write-ack counter
// never 2 above its value before the RoCC write); a trap in the C part. ROCC_NIU_ACK: the RoCC write acked, but the
// counter never rose to 1 above it.
#define BRINGUP_FINAL_GAVE_UP_ROCC_ACK 0xF1A1E003
#define BRINGUP_FINAL_GAVE_UP_V1_READY 0xF1A1E004
#define BRINGUP_FINAL_GAVE_UP_V1_ACK 0xF1A1E005
#define BRINGUP_FINAL_GAVE_UP_ROCC_NIU_ACK 0xF1A1E00D
#define BRINGUP_FINAL_TRAP 0xF1A1E020
// Pinger mode (L6): the read-back differs from the pattern; no write ack; the read never done; a bad length.
#define BRINGUP_FINAL_PING_MISMATCH 0xF1A1E006
#define BRINGUP_FINAL_GAVE_UP_PING_WRITE 0xF1A1E007
#define BRINGUP_FINAL_GAVE_UP_PING_READ 0xF1A1E008
#define BRINGUP_FINAL_PING_BAD_LENGTH 0xF1A1E009
// Multicast and NOC-atomic modes (L6_6, L6_7): no multicast write ack; no atomic ack; no atomic return value. A bad
// command ends with PING_BAD_LENGTH.
#define BRINGUP_FINAL_GAVE_UP_MCAST_ACK 0xF1A1E00A
#define BRINGUP_FINAL_GAVE_UP_ATOMIC_ACK 0xF1A1E00B
#define BRINGUP_FINAL_GAVE_UP_ATOMIC_RETURN 0xF1A1E00C
#define BRINGUP_ID_DM_BASE 0x1D000000
#define BRINGUP_MARK_A 0x5778A000
#define BRINGUP_PARK_WORD 0x0000006F
#define BRINGUP_ALIVE_TRISC 0xA11E0C00
#define BRINGUP_FINAL_TRISC 0xF1A10C00
// TRISC id: BASE | kp << 16 | engine << 8 | TRISC, kp = the low byte of the copy's marker.
#define BRINGUP_ID_TRISC_BASE 0x1C000000
// TRISC copy marker at entry+4: MARK_T | k, plus MARK_T_OVR in the override copies.
#define BRINGUP_MARK_T 0x5778C000
#define BRINGUP_MARK_T_OVR 0x100

// DM modes: low bits of the mode word. Bit 31 asks for the emulator-only SCRATCH postcode.
#define BRINGUP_DM_MODE_REPORT 0
#define BRINGUP_DM_MODE_COUNT 1
#define BRINGUP_DM_MODE_PARK 2
#define BRINGUP_DM_MODE_PARTIAL 3
#define BRINGUP_DM_MODE_NODE_ID 4
#define BRINGUP_DM_MODE_ATOMIC 5
#define BRINGUP_DM_MODE_PORT_READ 6
#define BRINGUP_DM_MODE_PORT_WRITE 7
#define BRINGUP_DM_MODE_START_TRISCS 8
#define BRINGUP_DM_MODE_ROCC 9
#define BRINGUP_DM_MODE_PINGER 10
#define BRINGUP_DM_MODE_MULTICAST 11
#define BRINGUP_DM_MODE_NOC_ATOMIC 12
// Only in the qsr.s1 build, dm_stub_qsr.bin, which has no mode 10, 11 or 12: the pinger with ATT operands (L6_8).
#define BRINGUP_DM_MODE_PINGER_ATT 13
#define BRINGUP_MODE_SCRATCH_FLAG 0x80000000
#define BRINGUP_COUNT_DELAY 256
// A DM's wait loops delay COUNT_DELAY between polls and together give up after POLL_LIMIT polls (about 19 s on the
// emulator, 0.5 M ticks on ttsim), before the host's own wait ends.
#define BRINGUP_POLL_LIMIT 1024

// TRISC modes, numbered as the DM modes.
#define BRINGUP_TRISC_MODE_REPORT 0
#define BRINGUP_TRISC_MODE_COUNT 1
#define BRINGUP_TRISC_MODE_PARK 2
#define BRINGUP_TRISC_MODE_NODE_ID 4
#define BRINGUP_TRISC_MODE_PORT_READ 6
#define BRINGUP_TRISC_MODE_PORT_WRITE 7

// L5_4 atomic mode: each DM adds 1 to this word ATOMIC_ADDS times through the cached view (own 64 B line). DM0 first
// drops the line from L2 and writes GO at its slot's DATA + 4; DM1-DM7 wait for GO before adding.
#define BRINGUP_ATOMIC_WORD 0x002100
#define BRINGUP_ATOMIC_ADDS 64
#define BRINGUP_ATOMIC_GO 0x60600D00
// DM1-DM7 poll for GO this many times with no delay before the delayed, bounded polls.
#define BRINGUP_GO_TIGHT_POLLS 64
// L5_5 port-check: a 48-word pattern in 3 lines. Port-write puts tag | L1 address in each word: line 0 by DM0 cached,
// line 1 by DM0 uncached, words 4e..4e+3 of line 2 by TRISC0 of engine e (tag | e << 16).
#define BRINGUP_PORT_BASE 0x002140
#define BRINGUP_PORT_WORDS 48
#define BRINGUP_PORT_TAG_DM_CACHED 0xDCCA0000
#define BRINGUP_PORT_TAG_DM_UNCACHED 0xDC0A0000
#define BRINGUP_PORT_TAG_TRISC 0x7C000000

// L2_3 partial mode: DM n's 128 B window at BASE + STRIDE * n; line 0 stored uncached, line 1 cached, then flushed.
#define BRINGUP_PARTIAL_BASE 0x04A040
#define BRINGUP_PARTIAL_STRIDE 0x80
#define BRINGUP_PARTIAL_LINE 0x40
// Store registers: sb keeps bits 7:0, sh bits 15:0. The top kept bit is set and the bytes above are not 0, so a
// sign-extended or too-wide store shows.
#define BRINGUP_PARTIAL_B0 0x6A594881
#define BRINGUP_PARTIAL_B1 0x6A594892
#define BRINGUP_PARTIAL_B2 0x6A5948A3
#define BRINGUP_PARTIAL_B3 0x6A5948B4
#define BRINGUP_PARTIAL_H0 0x6A59C5D6
#define BRINGUP_PARTIAL_H1 0x6A59E7F8
// Grendel L2 cache controller, 8-byte writes of a line address: FLUSH64 writes the line back to L1;
// INVALIDATEFLUSHDIRTY writes it back if dirty, then drops it from L2 and every DM's D$.
#define BRINGUP_L2_FLUSH64 0x04010200
#define BRINGUP_L2_INVALIDATE 0x04010340

// Cluster-control SCRATCH_0; DM n writes SCRATCH_2n at +8n. Never touched on ttsim.
#define BRINGUP_SCRATCH_BASE 0x03000040

// Engine e's SOFT_RESET_0 is at +0x10000*e. Only the TRISC bits 11-14 may be written.
#define BRINGUP_SOFT_RESET_0 0x018000B8
#define BRINGUP_ENGINE_STRIDE 0x10000
#define BRINGUP_NUM_ENGINES 4
#define BRINGUP_SOFT_RESET_0_TRISC_MASK 0x7800
#define BRINGUP_SOFT_RESET_0_TRISC_SHIFT 11
// Engine e's TRISC t starts at RESET_PC + 0x10000*e + 4*t when bit t of its PC_OVERRIDE is set.
#define BRINGUP_TRISC_RESET_PC 0x01800100
#define BRINGUP_TRISC_PC_OVERRIDE 0x01800110
#define BRINGUP_TRISC_PC_OVERRIDE_MASK 0xF

// Rocc mode (L5_7, C part in dm_stub_modes.cpp). DM n's stack: the 2 KiB below STACK_BASE + 0x800 * (n + 1), cached
// view; no stub writes there and only the L2_2 / L2_4 whole-L1 sweeps also do.
#define BRINGUP_DM_STACK_BASE 0x04B000
#define BRINGUP_DM_STACK_SHIFT 11
// DM n's 256 B block at ROCC_BASE + ROCC_STRIDE * n: one 64 B line each for the RoCC source and target, then the v1
// source and target. The host writes the sources and pre-fills the targets.
#define BRINGUP_ROCC_BASE 0x002200
#define BRINGUP_ROCC_STRIDE 0x100
#define BRINGUP_ROCC_SRC 0x00
#define BRINGUP_ROCC_DST 0x40
#define BRINGUP_ROCC_V1_SRC 0x80
#define BRINGUP_ROCC_V1_DST 0xC0
#define BRINGUP_ROCC_BYTES 64
// RoCC write command buffer 0: register byte offsets (tt-2.0.0 tt_rocc_accel_reg.h CMD_BUF_R_*; the builtins take
// offset / 8) and the values noc_cmd_buf_common.h writes for a non-posted unicast write.
#define BRINGUP_ROCC_WR_SENT_TR_ID 0x10
#define BRINGUP_ROCC_TR_ACK_TR_ID 0x18
#define BRINGUP_ROCC_SRC_ADDR 0x20
#define BRINGUP_ROCC_SRC_COORD 0x38
#define BRINGUP_ROCC_DEST_ADDR 0x40
#define BRINGUP_ROCC_DEST_COORD 0x58
#define BRINGUP_ROCC_LEN_BYTES 0x60
#define BRINGUP_ROCC_REQ_VC 0x68
#define BRINGUP_ROCC_RESP_VC 0x80
#define BRINGUP_ROCC_TR_ID 0x98
#define BRINGUP_ROCC_MAX_BYTES_IN_PACKET 0x100
#define BRINGUP_ROCC_MISC 0x140
#define BRINGUP_ROCC_MISC_WRITE 0x200
#define BRINGUP_ROCC_WR_REQ_VC 1
#define BRINGUP_ROCC_WR_RESP_VC 13
#define BRINGUP_ROCC_MAX_PACKET 8192
// Transaction IDs: 1 for the RoCC write (cmdbuff_api.hpp CMDBUF_0_TRID_STATIC), 0 for the v1 write. ttsim stops when a
// RoCC buffer uses an ID that an NIU register write has used.
#define BRINGUP_ROCC_TRID 1
#define BRINGUP_NIU_TRID 0
// NIU command buffer 0 (v1 API, shared by the 8 DMs) and the NIU's write-ack counter.
#define BRINGUP_NIU_TARG_ADDR_LO 0x02000000
#define BRINGUP_NIU_TARG_ADDR_MID 0x02000004
#define BRINGUP_NIU_TARG_ADDR_HI 0x02000008
#define BRINGUP_NIU_RET_ADDR_LO 0x0200000C
#define BRINGUP_NIU_RET_ADDR_MID 0x02000010
#define BRINGUP_NIU_RET_ADDR_HI 0x02000014
#define BRINGUP_NIU_CTRL_LO 0x02000018
#define BRINGUP_NIU_CTRL_HI 0x0200001C
#define BRINGUP_NIU_AT_LEN 0x02000028
#define BRINGUP_NIU_CMD_CTRL 0x02000060
#define BRINGUP_NIU_WR_ACK_RECEIVED 0x02000204
// NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_STATIC_VC(1) | NOC_RESP_STATIC_VC(14), as
// noc_nonblocking_api_v1.h ncrisc_noc_fast_write builds it for a non-posted unicast write.
#define BRINGUP_NIU_WRITE_CMD 0x00E04022
#define BRINGUP_NIU_SEND_REQ 1
// The node's own NOC coordinate (y << 6 | x) is the low 12 bits of NOC_NODE_ID.
#define BRINGUP_NODE_COORD_MASK 0xFFF

// Pinger mode (L6): DM n's block at PINGER_BASE + PINGER_STRIDE * n holds the command, SRC (written to the target),
// BACK (the target read back) and WINDOW (where a ping to this node lands).
#define BRINGUP_PINGER_BASE 0x004000
#define BRINGUP_PINGER_STRIDE 0x400
#define BRINGUP_PINGER_CMD_COORD 0x00
#define BRINGUP_PINGER_CMD_ADDR 0x04
#define BRINGUP_PINGER_CMD_LEN 0x08
#define BRINGUP_PINGER_SRC 0x100
#define BRINGUP_PINGER_BACK 0x200
#define BRINGUP_PINGER_WINDOW 0x300
#define BRINGUP_PINGER_BYTES 0x100
// A DRAM target's window (inside the 64 MiB the emulator images back).
#define BRINGUP_PINGER_DRAM_WINDOW 0x00F00000
// The read runs on RoCC command buffer 1 (ID 7, cmdbuff_api.hpp CMDBUF_1_TRID_STATIC) with MISC at its reset value
// (CMD_BUF_MISC_READ); the write on buffer 0 as rocc mode does. Neither uses the NIU registers' ID 0.
#define BRINGUP_PINGER_READ_TRID 7
#define BRINGUP_ROCC_MISC_READ 0x20
#define BRINGUP_ROCC_RD_REQ_VC 1
#define BRINGUP_ROCC_RD_RESP_VC 12
// The NIU's read-response counter, NOC_STATUS(NIU_MST_RD_RESP_RECEIVED).
#define BRINGUP_NIU_RD_RESP_RECEIVED 0x02000208

// Multicast mode (L6_6): the command's coordinate is a rectangle (NOC_MULTICAST_COORD) and CMD_COUNT its number of
// destinations; SRC goes to every one on buffer 0, the source included, as ncrisc_noc_fast_write_loopback_src does.
#define BRINGUP_PINGER_CMD_COUNT 0x0C
#define BRINGUP_MCAST_COORD_MASK 0xFFFFFF
#define BRINGUP_ROCC_MCAST_DESTS 0x108
#define BRINGUP_ROCC_MISC_MCAST_WRITE 0x228
#define BRINGUP_ROCC_MCAST_REQ_VC 8
#define BRINGUP_ROCC_MCAST_RESP_VC 14
// ATT pinger mode (L6_8): the target is named only by the command's 64-bit flat address, and the local operand is
// ATT_LOCAL_BASE | the L1 address, as tt-metal forms them with the NOC ATT on (noc_nonblocking_api_v3.h).
#define BRINGUP_PINGER_CMD_FLAT_LO 0x10
#define BRINGUP_PINGER_CMD_FLAT_HI 0x14
#define BRINGUP_ATT_LOCAL_BASE 0x1800000000
// NOC-atomic mode (L6_7): CMD_COUNT increments of the command's word as noc_fast_atomic_increment does, each old value
// back in BACK word 0 (first set to RET_UNSET); its own ID, as ttsim stops on a RoCC ID an NIU request used.
#define BRINGUP_ROCC_INLINE_DATA 0xF8
#define BRINGUP_ROCC_MISC_ATOMIC 0x420
#define BRINGUP_NOC_ATOMIC_TRID 2
#define BRINGUP_NOC_ATOMIC_INCR_LEN 0x107C
#define BRINGUP_NOC_ATOMIC_MAX_COUNT 16
#define BRINGUP_NOC_ATOMIC_RET_UNSET 0x5E7A5E7A
// The NIU's atomic-response counter, NOC_STATUS(NIU_MST_ATOMIC_RESP_RECEIVED).
#define BRINGUP_NIU_ATOMIC_RESP_RECEIVED 0x02000200

// TRISC CSRs: NEO_ID is the engine, TRISC_ID the TRISC within it.
#define BRINGUP_CSR_NEO_ID 0xBC2
#define BRINGUP_CSR_TRISC_ID 0xBC3

// ttsim only: the SMN tile-reset register. 8-byte access only.
#define BRINGUP_TTSIM_TILE_RESET 0x030179B0

// The node's NOC_NODE_ID register: x in bits 5:0, y in bits 11:6.
#define BRINGUP_NOC_NODE_ID 0x02000064
#define BRINGUP_NODE_ID_BITS 6
