// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// tile_store_issue bake-off: g6_arange's writer with the TILE store stage swappable (CT arg VARIANT).
//
// Value making is the op's own code (STUB=0) or a stub (STUB=1: a 16-unit pattern filled once, so the
// kernel time is the store stage alone). The stub is identical for every variant.
//
// Variants (TILE store of one 32-element unit = two 64-B writes: face0 row0 @ +0, face1 row0 @ +face_bytes):
//   0 BASE     the op today: noc_async_write(src, out.get_noc_addr(page, off), 64) x2 per unit.
//   1 INCR     same helper, destination from an incremental (bank, in-bank offset) walk.
//   2 STATE    API stateful: noc_async_write_one_packet_set_state per page + 2 x _with_state.
//   3 RAW      raw cmd-buf regs (bypasses noc_async_write*_with_state helpers: the helpers re-write
//              CTRL/RET_MID/LEN per page and bump the two global counters per write; here CTRL/LEN/RET_MID
//              are set once, per page only NOC_RET_ADDR_COORDINATE changes, per write only
//              TARG_ADDR_LO + RET_ADDR_LO + CMD_CTRL, counters added once per block).
//   4 DUAL     RAW, face0 on write_cmd_buf, face1 on write_reg_cmd_buf (two cmd bufs: one write can
//              be accepted while the other is still being taken by the NIU).
//   5 POSTED   RAW with posted (unacked) writes; drain = posted flush.
//   6 GROUPED  RAW, bank-major order inside a block (RET_ADDR_COORDINATE once per bank per block).
//   7 DIAG_L1  diagnostic: RAW issue to this core's own L1 (no DRAM) - issue floor; output NOT written.
//   8 DIAG_NONE diagnostic: no stores at all - fixed launch + make cost.
//   9 DIAG_SAME diagnostic: RAW, every write of a core to its first page (DRAM address-pattern effect).
//  11 STAGGER  RAW, each block's walk rotated so core c starts on bank c % NB (cores spread over all
//              banks at every step instead of all on the same parity: 298 units/core => even start banks).
//  12 STAGGER_DUAL  STAGGER with the DUAL two-cmd-buf issue.
//  13 STAGGER_API   STAGGER issue order with the plain noc_async_write helper (no raw regs).
//  14 SPLIT_EP RAW, writes alternate between the bank's two worker NoC2AXI endpoints (the one the
//              table assigns to this NoC and the one it assigns to the other NoC; same DRAM channel,
//              same address): face0 row via endpoint A, face1 row via endpoint B.
//  15 SPLIT_EP_PAGE  as 14 but whole pages alternate (even pages endpoint A, odd pages endpoint B).
//  16 SPLIT_EP_DUAL  14 with the DUAL two-cmd-buf issue (face0 on buf0 -> A, face1 on buf2 -> B).
//  17 DIAG_ROW  diagnostic: RAW, banks walked as normal but the in-bank offset frozen at the core's
//              first page (max DRAM row locality, same 8-channel spread). Output NOT fully written.
//  18 BOTHNOC  RAW, face0 row on this kernel's NoC, face1 row on the other NoC (other NoC's write
//              cmd buf + its own endpoint table); both NoCs drained at the end.
//  19 BOTHNOC_PAGE  RAW, every 3rd page (both rows) on the other NoC, the rest on this NoC.
//  20 QUAD     RAW over all four cmd bufs of this NoC (write, write_reg, read, atomic) round-robin per
//              write; the read/atomic bufs' registers are saved before and restored after the drain.
//  21 DUAL_LEAN  the drop-in candidate: DUAL issue, destination from out.get_noc_addr(page, 0) once per
//              page (no bank table, no setup loop), face1 = same coordinate, lo + face_bytes.
//  10 DIAG_HALF diagnostic: RAW, only every other core stores (chip-wide vs per-core bound).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t STORE_TILE = 0;
constexpr uint32_t ENCODE_FLOAT32 = 0;

inline uint32_t encode_float32(int64_t v) {
    if (v == 0) {
        return 0u;
    }
    const uint32_t sign = v < 0 ? 1u : 0u;
    uint64_t m = sign ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    int32_t e = 63 - __builtin_clzll(m);
    uint32_t mant;
    if (e <= 23) {
        mant = (uint32_t)(m << (23 - e));
    } else {
        const uint32_t sh = (uint32_t)(e - 23);
        uint64_t mm = m >> sh;
        const uint64_t rem = m & ((((uint64_t)1) << sh) - 1);
        const uint64_t half = ((uint64_t)1) << (sh - 1);
        if (rem > half || (rem == half && (mm & 1))) {
            mm += 1;
        }
        if (mm == (((uint64_t)1) << 24)) {
            mm >>= 1;
            e += 1;
        }
        mant = (uint32_t)mm;
    }
    return (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant & 0x7FFFFFu);
}

FORCE_INLINE void raw_issue(uint32_t buf, uint32_t src, uint32_t dst_lo) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

FORCE_INLINE void raw_issue_coord(uint32_t buf, uint32_t src, uint32_t coord, uint32_t dst_lo) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_COORDINATE, coord);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

FORCE_INLINE void raw_issue_coord_n(uint32_t noc, uint32_t buf, uint32_t src, uint32_t coord, uint32_t dst_lo) {
    while (!noc_cmd_buf_ready(noc, buf));
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_COORDINATE, coord);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_LO, dst_lo);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_value_staging = get_compile_time_arg_val(0);
    constexpr uint32_t unit_elems = get_compile_time_arg_val(1);
    constexpr uint32_t block_units = get_compile_time_arg_val(2);
    constexpr uint32_t staging_depth = get_compile_time_arg_val(3);
    constexpr uint32_t store_mapping = get_compile_time_arg_val(4);
    constexpr uint32_t value_encoding = get_compile_time_arg_val(5);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t VARIANT = get_compile_time_arg_val(8);
    constexpr uint32_t STUB = get_compile_time_arg_val(9);
    constexpr auto out_args = TensorAccessorArgs<10>();
    static_assert(store_mapping == STORE_TILE, "bench covers the TILE store only");

    constexpr uint32_t faces_per_tile = 4;
    constexpr uint32_t unit_bytes = unit_elems * elem_bytes;
    constexpr uint32_t half_unit_bytes = unit_bytes / 2;
    constexpr uint32_t slot_bytes = block_units * unit_bytes;
    constexpr uint32_t page_bytes = face_bytes * faces_per_tile;
    constexpr uint32_t NB = NUM_DRAM_BANKS;
    constexpr bool posted = VARIANT == 5;
    constexpr bool raw = (VARIANT >= 3 && VARIANT <= 7) || (VARIANT >= 9 && VARIANT <= 12) || VARIANT >= 14;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t start = ((uint64_t)get_common_arg_val<uint32_t>(2) << 32) | get_common_arg_val<uint32_t>(1);
    const uint64_t step = ((uint64_t)get_common_arg_val<uint32_t>(4) << 32) | get_common_arg_val<uint32_t>(3);
    const uint32_t seed = get_common_arg_val<uint32_t>(6);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units_this_core = get_arg_val<uint32_t>(1);
    const uint32_t core_seq = get_arg_val<uint32_t>(2);
    const uint32_t frozen_off = (first_unit / NB) * page_bytes;

    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    const uint32_t staging_base = get_write_ptr(cb_value_staging);
    const uint32_t num_blocks = (units_this_core + block_units - 1) / block_units;

    // ---- stub pattern: 16 units, filled once (all variants) ----
    if constexpr (STUB) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging_base);
        for (uint32_t k = 0; k < 16 * unit_elems; ++k) {
            w[k] = seed + k;
        }
    }

    // ---- per-bank destination table (incremental variants) ----
    uint32_t bank_coord[NB];
    uint32_t bank_lo[NB];
    uint32_t bank_coord_b[NB];  // the other NoC's endpoint of the same bank
    if constexpr (VARIANT >= 1 && VARIANT != 21) {
        for (uint32_t b = 0; b < NB; ++b) {
            const uint64_t a = get_noc_addr_from_bank_id<true>(b, out_addr);
            bank_coord[b] = (uint32_t)(a >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
            bank_lo[b] = (uint32_t)a;
            const uint64_t a2 = get_noc_addr_from_bank_id<true>(b, out_addr, 1 - noc_index);
            bank_coord_b[b] = (uint32_t)(a2 >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        }
    }
    uint32_t cur_bank = first_unit % NB;
    uint32_t cur_off = (first_unit / NB) * page_bytes;

    constexpr uint32_t buf0 = write_cmd_buf;
    constexpr uint32_t buf1 =
        (VARIANT == 4 || VARIANT == 12 || VARIANT == 16 || VARIANT == 21) ? write_reg_cmd_buf : write_cmd_buf;
    uint32_t self_coord = 0;
    if constexpr (raw) {
        // CTRL (posted/acked, unicast VC), RET_ADDR_MID = 0, LEN = 64 B once.
        noc_async_write_one_packet_set_state<posted>(get_noc_addr_from_bank_id<true>(0, out_addr), half_unit_bytes);
        self_coord = NOC_CMD_BUF_READ_REG(noc_index, buf0, NOC_TARG_ADDR_COORDINATE);
        if constexpr (VARIANT == 4 || VARIANT == 12 || VARIANT == 16 || VARIANT == 21) {
            const uint32_t ctrl = NOC_CMD_BUF_READ_REG(noc_index, buf0, NOC_CTRL);
            while (!noc_cmd_buf_ready(noc_index, buf1));
            NOC_CMD_BUF_WRITE_REG(noc_index, buf1, NOC_CTRL, ctrl);
            NOC_CMD_BUF_WRITE_REG(noc_index, buf1, NOC_TARG_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, buf1, NOC_TARG_ADDR_COORDINATE, self_coord);
            NOC_CMD_BUF_WRITE_REG(noc_index, buf1, NOC_RET_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, buf1, NOC_AT_LEN_BE, half_unit_bytes);
        }
    }
    const uint32_t onoc = 1 - noc_index;
    if constexpr (VARIANT == 18 || VARIANT == 19) {
        noc_async_write_one_packet_set_state<false>(
            get_noc_addr_from_bank_id<true>(0, out_addr, onoc), half_unit_bytes, onoc);
    }
    uint32_t other_issued = 0;
    constexpr uint32_t NSAVE = 8;
    constexpr uint32_t save_regs[NSAVE] = {
        NOC_CTRL,
        NOC_TARG_ADDR_LO,
        NOC_TARG_ADDR_MID,
        NOC_TARG_ADDR_COORDINATE,
        NOC_RET_ADDR_LO,
        NOC_RET_ADDR_MID,
        NOC_RET_ADDR_COORDINATE,
        NOC_AT_LEN_BE};
    uint32_t saved[2][NSAVE];
    constexpr uint32_t qbuf[4] = {write_cmd_buf, write_reg_cmd_buf, read_cmd_buf, write_at_cmd_buf};
    if constexpr (VARIANT == 20) {
        const uint32_t ctrl = NOC_CMD_BUF_READ_REG(noc_index, buf0, NOC_CTRL);
        for (uint32_t q = 1; q < 4; ++q) {
            while (!noc_cmd_buf_ready(noc_index, qbuf[q]));
            if (q >= 2) {
                for (uint32_t r = 0; r < NSAVE; ++r) {
                    saved[q - 2][r] = NOC_CMD_BUF_READ_REG(noc_index, qbuf[q], save_regs[r]);
                }
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], NOC_CTRL, ctrl);
            NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], NOC_TARG_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], NOC_TARG_ADDR_COORDINATE, self_coord);
            NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], NOC_RET_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], NOC_AT_LEN_BE, half_unit_bytes);
        }
    }
    const uint32_t diag_dst = staging_base + 16 * unit_bytes;  // DIAG_L1 scratch (local)

    uint64_t v = start + (uint64_t)first_unit * (uint64_t)unit_elems * step;

    uint32_t unit0 = first_unit;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t this_units = (units_this_core - block * block_units) < block_units
                                        ? (units_this_core - block * block_units)
                                        : block_units;
        const uint32_t slot_addr = staging_base + (block % staging_depth) * slot_bytes;

        if constexpr (!STUB) {
            if (block >= staging_depth) {
                if constexpr (posted) {
                    noc_async_posted_writes_flushed();
                } else {
                    noc_async_writes_flushed();
                    if constexpr (VARIANT == 18 || VARIANT == 19) {
                        noc_async_writes_flushed(onoc);
                    }
                }
            }
            const uint32_t block_elems = this_units * unit_elems;
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            for (uint32_t k = 0; k < block_elems; ++k) {
                if constexpr (value_encoding == ENCODE_FLOAT32) {
                    words[k] = encode_float32((int64_t)v);
                } else {
                    words[k] = (uint32_t)v;
                }
                v += step;
            }
        }

        auto src_of = [&](uint32_t j) -> uint32_t {
            if constexpr (STUB) {
                return staging_base + (((unit0 + j) & 15) * unit_bytes);
            } else {
                return slot_addr + j * unit_bytes;
            }
        };

        if constexpr (VARIANT == 0) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t page = unit0 + j;
                noc_async_write(src, out.get_noc_addr(page, 0), half_unit_bytes);
                noc_async_write(src + half_unit_bytes, out.get_noc_addr(page, face_bytes), half_unit_bytes);
            }
        } else if constexpr (VARIANT == 1 || VARIANT == 2) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint64_t dst =
                    ((uint64_t)bank_coord[cur_bank] << NOC_ADDR_COORD_SHIFT) | (uint64_t)(bank_lo[cur_bank] + cur_off);
                if constexpr (VARIANT == 1) {
                    noc_async_write(src, dst, half_unit_bytes);
                    noc_async_write(src + half_unit_bytes, dst + face_bytes, half_unit_bytes);
                } else {
                    noc_async_write_one_packet_set_state(dst, half_unit_bytes);
                    const uint32_t lo = (uint32_t)dst;
                    noc_async_write_one_packet_with_state(src, lo);
                    noc_async_write_one_packet_with_state(src + half_unit_bytes, lo + face_bytes);
                }
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT == 3 || VARIANT == 5) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t lo = bank_lo[cur_bank] + cur_off;
                raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT == 4) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t lo = bank_lo[cur_bank] + cur_off;
                raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                raw_issue_coord(buf1, src + half_unit_bytes, bank_coord[cur_bank], lo + face_bytes);
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT == 6) {
            const uint32_t nstart = this_units < NB ? this_units : NB;
            for (uint32_t r = 0; r < nstart; ++r) {
                uint32_t b = cur_bank + r;
                uint32_t off = cur_off;
                if (b >= NB) {
                    b -= NB;
                    off += page_bytes;
                }
                const uint32_t coord = bank_coord[b];
                uint32_t lo = bank_lo[b] + off;
                bool first = true;
                for (uint32_t j = r; j < this_units; j += NB) {
                    const uint32_t src = src_of(j);
                    if (first) {
                        raw_issue_coord(buf0, src, coord, lo);
                        first = false;
                    } else {
                        raw_issue(buf0, src, lo);
                    }
                    raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                    lo += page_bytes;
                }
            }
            cur_bank += this_units;
            cur_off += (cur_bank / NB) * page_bytes;
            cur_bank %= NB;
        } else if constexpr (VARIANT >= 11 && VARIANT <= 13) {
            // rotation: first page of the walk sits in bank core_seq % NB
            uint32_t rot = (core_seq + NB - (unit0 % NB)) % NB;
            if (rot >= this_units) {
                rot = 0;
            }
            uint32_t j = rot;
            for (uint32_t n = 0; n < this_units; ++n) {
                const uint32_t src = src_of(j);
                const uint32_t page = unit0 + j;
                const uint32_t b = page % NB;
                const uint32_t lo = bank_lo[b] + (page / NB) * page_bytes;
                if constexpr (VARIANT == 13) {
                    const uint64_t dst = ((uint64_t)bank_coord[b] << NOC_ADDR_COORD_SHIFT) | (uint64_t)lo;
                    noc_async_write(src, dst, half_unit_bytes);
                    noc_async_write(src + half_unit_bytes, dst + face_bytes, half_unit_bytes);
                } else {
                    raw_issue_coord(buf0, src, bank_coord[b], lo);
                    if constexpr (VARIANT == 12) {
                        raw_issue_coord(buf1, src + half_unit_bytes, bank_coord[b], lo + face_bytes);
                    } else {
                        raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                    }
                }
                if (++j == this_units) {
                    j = 0;
                }
            }
        } else if constexpr (VARIANT == 21) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint64_t dst = out.get_noc_addr(unit0 + j, 0);
                const uint32_t coord = (uint32_t)(dst >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                const uint32_t lo = (uint32_t)dst;
                raw_issue_coord(buf0, src, coord, lo);
                raw_issue_coord(buf1, src + half_unit_bytes, coord, lo + face_bytes);
            }
        } else if constexpr (VARIANT == 20) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t lo = bank_lo[cur_bank] + cur_off;
                const uint32_t q0 = (j & 1) ? qbuf[2] : qbuf[0];
                const uint32_t q1 = (j & 1) ? qbuf[3] : qbuf[1];
                raw_issue_coord(q0, src, bank_coord[cur_bank], lo);
                raw_issue_coord(q1, src + half_unit_bytes, bank_coord[cur_bank], lo + face_bytes);
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT == 18 || VARIANT == 19) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t lo = bank_lo[cur_bank] + cur_off;
                if constexpr (VARIANT == 18) {
                    raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                    raw_issue_coord_n(
                        onoc, write_cmd_buf, src + half_unit_bytes, bank_coord_b[cur_bank], lo + face_bytes);
                    other_issued += 1;
                } else {
                    if ((unit0 + j) % 3 == 2) {
                        raw_issue_coord_n(onoc, write_cmd_buf, src, bank_coord_b[cur_bank], lo);
                        raw_issue_coord_n(
                            onoc, write_cmd_buf, src + half_unit_bytes, bank_coord_b[cur_bank], lo + face_bytes);
                        other_issued += 2;
                    } else {
                        raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                        raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                    }
                }
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT >= 14) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                const uint32_t lo = bank_lo[cur_bank] + cur_off;
                if constexpr (VARIANT == 17) {
                    const uint32_t flo = bank_lo[cur_bank] + frozen_off;
                    raw_issue_coord(buf0, src, bank_coord[cur_bank], flo);
                    raw_issue(buf0, src + half_unit_bytes, flo + face_bytes);
                } else if constexpr (VARIANT == 15) {
                    const uint32_t c = ((unit0 + j) & 1) ? bank_coord_b[cur_bank] : bank_coord[cur_bank];
                    raw_issue_coord(buf0, src, c, lo);
                    raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                } else {
                    raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                    raw_issue_coord(buf1, src + half_unit_bytes, bank_coord_b[cur_bank], lo + face_bytes);
                }
                if (++cur_bank == NB) {
                    cur_bank = 0;
                    cur_off += page_bytes;
                }
            }
        } else if constexpr (VARIANT == 9) {
            const uint32_t lo = bank_lo[cur_bank] + cur_off;
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
            }
        } else if constexpr (VARIANT == 10) {
            if (((first_unit / units_this_core) & 1) == 0) {
                for (uint32_t j = 0; j < this_units; ++j) {
                    const uint32_t src = src_of(j);
                    const uint32_t lo = bank_lo[cur_bank] + cur_off;
                    raw_issue_coord(buf0, src, bank_coord[cur_bank], lo);
                    raw_issue(buf0, src + half_unit_bytes, lo + face_bytes);
                    if (++cur_bank == NB) {
                        cur_bank = 0;
                        cur_off += page_bytes;
                    }
                }
            } else {
                noc_nonposted_writes_num_issued[noc_index] -= 2 * this_units;  // net zero below
                noc_nonposted_writes_acked[noc_index] -= 2 * this_units;
            }
        } else if constexpr (VARIANT == 7) {
            for (uint32_t j = 0; j < this_units; ++j) {
                const uint32_t src = src_of(j);
                raw_issue_coord(buf0, src, self_coord, diag_dst);
                raw_issue(buf0, src + half_unit_bytes, diag_dst + half_unit_bytes);
            }
        }

        if constexpr (raw) {
            if constexpr (posted) {
                noc_posted_writes_num_issued[noc_index] += 2 * this_units;
            } else {
                noc_nonposted_writes_num_issued[noc_index] += 2 * this_units - other_issued;
                noc_nonposted_writes_acked[noc_index] += 2 * this_units - other_issued;
                noc_nonposted_writes_num_issued[onoc] += other_issued;
                noc_nonposted_writes_acked[onoc] += other_issued;
                other_issued = 0;
            }
        }
        unit0 += this_units;
    }

    if constexpr (posted) {
        noc_async_posted_writes_flushed();
    } else {
        noc_async_write_barrier();
        if constexpr (VARIANT == 18 || VARIANT == 19) {
            noc_async_write_barrier(onoc);
        }
    }
    if constexpr (VARIANT == 20) {
        for (uint32_t q = 2; q < 4; ++q) {
            while (!noc_cmd_buf_ready(noc_index, qbuf[q]));
            for (uint32_t r = 0; r < NSAVE; ++r) {
                NOC_CMD_BUF_WRITE_REG(noc_index, qbuf[q], save_regs[r], saved[q - 2][r]);
            }
        }
    }
}
