// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// WS_ROWTS (scratch; stream.py passes STREAM_ROWTS = the stamps tensor's L1 address): per-row time stamps along the
// stream's chain, for 16 row tiles from the middle of the stream (rts_r0 = total_rows / 2, the same on every core of a
// group). Event e of row q (q - rts_r0 in [0, 16)) at stamp word 256 + 16 e + (q - rts_r0), the core's wall clock:
//   0 gate/up start (unpacker: x row in)        1 gate/up end (packer: partials pushed)
//   2 fold start (owners, unpacker: landings in) 3 fold end (owners, packer: h tile pushed)
//   4 down start (unpacker: h row in)            5 down end (packer: result row pushed)
//   6 partials sent, NCRISC's share (NOC1)       14 partials sent, BRISC's share (NOC0)
//   7 landings complete (owners, NCRISC)         8 x row in (NCRISC, CB 0 pushed)
//   9 h row in (NCRISC, CB 2 pushed)             10 result row written (NCRISC, posted writes sent)
//   11 h tile sent to the hub (owners)           12 hub multicast start (h tiles in, ring slot free)
//   13 hub multicast sent                      15 (unpacker) a new expert entered, before its weights
#pragma once

#include <cstdint>

#ifdef STREAM_ROWTS
inline uint32_t rts_r0 = 0xFFFFFFFF;
inline __attribute__((always_inline)) void rowts(uint32_t e, uint32_t q) {
    if (q >= rts_r0 && q < rts_r0 + 16) {
        reinterpret_cast<volatile uint32_t*>(STREAM_ROWTS)[256 + e * 16 + (q - rts_r0)] =
            *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
}
#define RTS(e, q) rowts((e), (q))
#ifndef STREAM_ROWTS_AT
#define STREAM_ROWTS_AT 1
#endif
// (the window: STREAM_ROWTS_AT 0 the stream's first 16 rows, 1 the middle, 2 the last 16)
#define RTS_INIT(total) \
    (rts_r0 = STREAM_ROWTS_AT == 0 ? 0 : (STREAM_ROWTS_AT == 1 ? (total) / 2 : ((total) > 16 ? (total) - 16 : 0)))
#else
#define RTS(e, q)
#define RTS_INIT(total)
#endif
