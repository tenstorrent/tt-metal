// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// AMM_OUT_POSTED (KRN, DESIGN.md 2.41): DRAM output pages are written posted (no acknowledgement), so no program has an
// acked DRAM write next to a DRAM read > 1 KiB on one NoC (AGENT_RULES "Response-VC lock", rule (b)). The writer
// completes its own writes before it ends (fence A of the ORD probe, exabox 285744: 0 stale of 48 M checked reps where
// the unfenced control was stale on up to every rep and on earlier writes):
//   per bank this core wrote, one 64 B read of the last 64 B of its last write to that bank, through the same door (the
//   same bank-id address, built for this NoC) on the same static VC, then the read barrier.
// Why it covers every earlier write: on one NoC and one static VC from one source to one door, packets neither reorder
// nor interleave, and the receiving NIU commits a write before a later read on the same VC starts (tt-isa-documentation
// NoC/Ordering.md "Ordering properties of two packets"); the Rambus AXI Interface Core services a port's writes in AW
// order and issues a read to the controller only after every write ordered before it (AXI Interface Core User Guide
// 1.38 §5.5); the GDDR6 controller keeps a read behind an earlier write to the same region from any port (GDDR6
// Controller Core V2 User Guide 1.03 §9.2.4). The read of the last address returns only after that write, and every
// earlier write of this core to this door, is in the controller, where any later reader through any door sees it.
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

// the static VC of a 2D writer's page p (AMM_OUT_WVC, ISR-7: banks 4-7 on VC 3 where the writer writes on NoC1; else
// NOC_UNICAST_WRITE_VC, the stock Noc::async_write VC): one VC per bank for a given kernel
#ifdef AMM_OUT_WVC
#define AMM_OWVC(p) ((noc_index == 1 && ((p) % NUM_DRAM_BANKS) >= 4) ? 3 : NOC_UNICAST_WRITE_VC)
#else
#define AMM_OWVC(p) NOC_UNICAST_WRITE_VC
#endif

// KRN7 zone stamps (device-profiler builds only, PROFILE_KERNEL; nothing otherwise): a kernel that defines AMM_OW_ZONES
// before including this header (astream_out.cpp; it includes kernel_profiler.hpp first) gets F_ISS (issue()), F_FLUSH
// (the posted flush), F_RD (finish()'s read issue) and F_RBAR (the read barrier) around the fence's steps (DESIGN.md
// 2.41, the BANDS probe)
#if defined(AMM_OW_ZONES) && defined(PROFILE_KERNEL)
#define AMM_OWZ(n) DeviceZoneScopedN(n)
#else
#define AMM_OWZ(n)
#endif

// Fence-early (KRN, DESIGN.md 2.41 "The fence's cost"): issue() sends the reads without waiting for the posted flush,
// and close() is the only barrier, at the writer's exit. Ordering is unchanged: the posted write and the later fence read
// are both NOC_CMD_VC_STATIC on vc[b] from this NIU to one door, and requests that get the same VC number leave an NIU
// in the order software wrote their NOC_CMD_CTRL (tt-isa-documentation NoC/Ordering.md, "Ordering properties of two
// packets", virtual channel assignment item 3), so the read leaves after the whole write packet, and from there the
// three steps above hold as before. The posted flush ("sent") only ever guarded L1 source reuse. Landing: the read for
// bank b lands on the last 64 B of the L1 source of that bank's last landable write (land[b]). That write is on the
// same VC, so it has left this NIU before the read leaves, and the read's response arrives later still. The caller
// guarantees that nothing writes those source bytes, or sends from them, until close() returns (1D: the out CB holds
// the core's whole block and is never refilled in a run; BANDS / ROWS: the out CB is popped after close()).
#if defined(AMM_OUT_RM) && defined(AMM_FENCE_EARLY)
#error "AMM_OUT_RM: the row segments have no fence-early landing"
#endif
// NAT15 (DESIGN.md 2.75, §4 NAT8-2): AMM_OW_A64 (host: output pages whose bytes are not a multiple of 64, the [32, 16]
// bf8 / bf4 tiles of 544 / 288 B). A Blackhole NoC read from DRAM needs its L1 address equal to its DRAM address modulo
// 64 (NOC_DRAM_READ_ALIGNMENT_BYTES 64; the watcher's DebugSanitizeNocAlignment check). The DRAM pages are 64 B-aligned
// (576 / 320 B stride) but the out CB's slots step by 544 / 288 B from a 64 B-aligned base, so `dst + bytes - 64` is 32
// mod 64 while the slot's `src + bytes - 64` is 32 or 0 mod 64 by slot parity: on the odd slots the 64 B response
// lands 32 B off, over the next slot's first 32 B, the bf8 / bf4 tile's shared exponents (Galaxy 292436: PCC 0.004,
// die- and timing-dependent; QB2 292611 float32-in / bf4-out). With AMM_OW_A64 the read takes the last 64 B-aligned
// 64 B of DRAM holding written bytes (dst + ((bytes - 1) & ~63): the write's tail and the page's padding, same bank,
// door and VC, so the ordering argument above is unchanged) and lands on the last 64 B-aligned 64 B inside the source
// slot (fence-early), or on finish()'s scratch rounded up to 64 B (inside the free CB space: every caller's scratch is
// a slot boundary with at least one page, >= 128 B, before the CB's end). 32x32 tiles (multiples of 64 B) compile as
// before.
struct AmmOwFence {
    uint64_t last[8];  // per bank: the NoC address of the last 64 B of this core's last write to it
#ifdef AMM_FENCE_EARLY
    // KRN7: fence-early's state and code exist only in kernels built with AMM_FENCE_EARLY, so the flush-first writers
    // (BANDS / ROWS / 2D / GATHER / collectives) compile exactly as in 22c9168b6ff (exabox 288291: the unused land
    // store and the zone restructure cost up to 0.8 % on flush-first BANDS / ROWS cells)
    uint32_t land[8];  // per bank: the last 64 B of the L1 source of its last landable write (issue()'s landing)
#endif
    uint8_t vc[8];      // the static VC of that write
    uint32_t mask = 0;  // banks written since the last issue()

    // a posted write of `bytes` (>= 64) from L1 `src` to `dst` (bank `bank`, built for noc_index) on static VC `v`
    FORCE_INLINE void write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t bank, uint32_t v) {
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src, dst, bytes, noc_index, v);
#ifdef AMM_OW_A64
        last[bank] = dst + ((bytes - 1u) & ~63u);
#ifdef AMM_FENCE_EARLY
        land[bank] = ((src + bytes) & ~63u) - 64u;
#endif
#else
        last[bank] = dst + bytes - 64;
#ifdef AMM_FENCE_EARLY
        land[bank] = src + bytes - 64;
#endif
#endif
        vc[bank] = static_cast<uint8_t>(v);
        mask |= 1u << bank;
    }
    // as write() from a source the fence must not land on (MEM_ZEROS): the bank's landing stays that of an earlier
    // write() to it on the same VC (the caller writes the page's data to that bank first)
    FORCE_INLINE void write_keep_land(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t bank, uint32_t v) {
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src, dst, bytes, noc_index, v);
#ifdef AMM_OW_A64
        last[bank] = dst + ((bytes - 1u) & ~63u);
#else
        last[bank] = dst + bytes - 64;
#endif
        vc[bank] = static_cast<uint8_t>(v);
        mask |= 1u << bank;
    }
    // NAT12b: a row page's segment (amm_rm.h): any length; the fence reads the 64 B block holding its last byte (the
    // row pages are 64 B aligned, so it lies inside the segment's page). No fence-early landing (AMM_OUT_RM excludes it)
    FORCE_INLINE void write_rm(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t bank, uint32_t v) {
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src, dst, bytes, noc_index, v);
        last[bank] = (dst + bytes - 1) & ~uint64_t(63);
        vc[bank] = static_cast<uint8_t>(v);
        mask |= 1u << bank;
    }
    // NAT19: row segments the caller issued (amm_rm.h: posted, set_state / with_state on static VC v through bank b's
    // door); last_blk = the NoC address of the 64 B block holding the last byte of its last write to the bank
    FORCE_INLINE void note_rm(uint64_t last_blk, uint32_t bank, uint32_t v) {
        last[bank] = last_blk;
        vc[bank] = static_cast<uint8_t>(v);
        mask |= 1u << bank;
    }
    // the slot can be reused once the posted data has left L1
    FORCE_INLINE void flushed() const { noc_async_posted_writes_flushed(); }
#ifdef AMM_FENCE_EARLY
    // fence-early: one 64 B read per bank written since the last issue(), at land[b], no flush wait, no barrier. One
    // command-buffer poll per read (set_state + with_state poll twice): the read's static VC, then
    // ncrisc_noc_fast_read (dedicated NoC: no NOC_CTRL write of its own, MID 0 for a DRAM bank, the issued count), and
    // the read VC back once the buffer has taken the last read, so no other read of this RISC ever takes the fence's
    // VC (KRN7: dropping that trailing wait saved ~15 cycles in the BANDS zone probe, exabox 288345, and is not worth
    // the invariant it needs: kept)
    FORCE_INLINE void issue() {
        AMM_OWZ("F_ISS");
        if (mask == 0) {
            return;
        }
        for (uint32_t b = 0; b < 8; ++b) {
            if (mask & (1u << b)) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                                      NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC |
                                          NOC_CMD_STATIC_VC(vc[b]));
                ncrisc_noc_fast_read(noc_index, read_cmd_buf, last[b], land[b], 64);
            }
        }
        // the firmware's read VC back on this RISC's read command buffer (noc_init: static VC 1), once the buffer has
        // taken the last read
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                              NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
        mask = 0;
    }
    // the exit: the banks still unfenced, then the one read barrier (every fence read's response is in: every write
    // of this core is in its bank's controller), then the posted flush (already satisfied: kept as the L1 guard)
    FORCE_INLINE void close() {
        issue();
        {
            AMM_OWZ("F_RBAR");
            noc_async_read_barrier();
        }
        {
            AMM_OWZ("F_FLUSH");
            noc_async_posted_writes_flushed();
        }
    }
#endif
    // the completion: `scratch` is 64 B of free L1 (aligned to 64 B); the fence reads land there
    FORCE_INLINE void finish(uint32_t scratch) {
#ifdef AMM_OW_A64
        scratch = (scratch + 63u) & ~63u;  // NAT15: the landing 64 B-aligned, as the DRAM side
#endif
        {
            AMM_OWZ("F_FLUSH");
            noc_async_posted_writes_flushed();
        }
        if (mask == 0) {
            return;
        }
        {
            AMM_OWZ("F_RD");
            for (uint32_t b = 0; b < 8; ++b) {
                if (mask & (1u << b)) {
                    noc_async_read_one_packet_set_state<true>(last[b], 64, vc[b]);
                    noc_async_read_one_packet_with_state<true>(static_cast<uint32_t>(last[b]), scratch);
                }
            }
        }
        {
            AMM_OWZ("F_RBAR");
            noc_async_read_barrier();
        }
        // the firmware's read VC back on this RISC's read command buffer (noc_init: static VC 1)
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                              NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
        mask = 0;
    }
};
