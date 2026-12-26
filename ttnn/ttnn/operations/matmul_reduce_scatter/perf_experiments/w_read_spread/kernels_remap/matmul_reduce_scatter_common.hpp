// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — definitions shared by the host plan (mirrored in matmul_reduce_scatter_program_descriptor.py)
// and every kernel: CB indices, the step word, the common-runtime-arg layout of the matmul cores.

#pragma once

#include <cstdint>

// Stage zones (permanent; compiled in only when the host sets MRS_ZONES=1 in the environment, so the default build
// adds no profiler markers to the per-call device time the perf protocol measures).
#ifndef MaybeDeviceZoneScope
#if defined(MRS_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

namespace mrs {

namespace cb {
constexpr uint32_t ACT = 0;       // A K-blocks (resident slab or streamed windows)
constexpr uint32_t WGT = 1;       // W K-blocks
constexpr uint32_t SPILL = 2;     // fp32 partial between K-blocks (UnpackToDestFp32)
constexpr uint32_t PARTIAL = 3;   // fp32 partials that are summed later in the round
constexpr uint32_t SEND = 4;      // fp32 pieces the ports pull (scratch-backed)
constexpr uint32_t LAND_FWD = 5;  // fp32 arrivals travelling forward (scratch-backed, written by the fabric)
constexpr uint32_t LAND_BWD = 6;  // fp32 arrivals travelling backward
constexpr uint32_t SUM1 = 7;      // fp32 add(P, F) of the final step, before + B
constexpr uint32_t STAGE = 8;     // port: fabric packets
constexpr uint32_t OUT = 16;      // final pieces (output dtype)
}  // namespace cb

// Step word (common runtime args of the matmul cores, one per step, G steps, in MM order = step order).
namespace step {
constexpr uint32_t SEND_RAW = 0;    // chain start: the matmul packs straight into cb_send
constexpr uint32_t SEND_RELAY = 1;  // add(P, arrival of `dir`) -> cb_send
constexpr uint32_t FINAL = 2;       // out = add(add(P, F), B) (forward first, then backward) -> cb_out
inline uint32_t slice(uint32_t w) { return w & 0xFF; }
inline uint32_t kind(uint32_t w) { return (w >> 8) & 0x3; }
inline uint32_t dir(uint32_t w) { return (w >> 10) & 0x1; }  // 0 = forward (toward p+1), 1 = backward
inline bool has_f(uint32_t w) { return ((w >> 11) & 0x1) != 0; }
inline bool has_b(uint32_t w) { return ((w >> 12) & 0x1) != 0; }
}  // namespace step

// Matmul-core common runtime args (identical on every core of a chip's program).
namespace common {
enum : uint32_t {
    A_ADDR,
    W_ADDR,
    OUT_ADDR,
    MT,         // A rows in tiles (all of M)
    NT,         // W cols in tiles (all of N)
    MS,         // slice rows in tiles
    NS,         // slice cols in tiles
    SCATTER_M,  // 1: slices are row bands (scatter_dim -2); 0: column stripes
    RM,         // rounds along m
    RN,         // rounds along n
    N_STEPS,    // = G
    STEPS,      // N_STEPS step words follow
};
}

// Output tile (r, c) of a bm x bn piece packed SubblockMajor with subblocks h x w.
inline void piece_tile_rc(uint32_t i, uint32_t sb_h, uint32_t sb_w, uint32_t bn, uint32_t& r, uint32_t& c) {
    const uint32_t per_sb = sb_h * sb_w;
    const uint32_t sb = i / per_sb, within = i % per_sb;
    const uint32_t nsb_n = bn / sb_w;
    r = (sb / nsb_n) * sb_h + within / sb_w;
    c = (sb % nsb_n) * sb_w + within % sb_w;
}

// bank-run column remap (w_read_spread experiment). NB = DRAM banks.
#ifndef NUM_DRAM_BANKS
#define NUM_DRAM_BANKS 8
#endif
inline uint32_t mrs_colmap_q(uint32_t Ns, uint32_t bn) {
    const uint32_t g = NUM_DRAM_BANKS * bn;
    return (Ns / g) * g;
}
// c_in: nominal piece start (multiple of bn) inside [0, q); returns the slice-local column of piece tile c.
inline uint32_t mrs_colmap(uint32_t c_in, uint32_t c, uint32_t bn) {
    const uint32_t g = NUM_DRAM_BANKS * bn;
    const uint32_t blk = c_in / g, i = (c_in % g) / bn;
    return blk * g + i + NUM_DRAM_BANKS * c;
}
inline uint32_t mrs_colmap_any(uint32_t c_in, uint32_t c, uint32_t bn, uint32_t Ns) {
    return c_in < mrs_colmap_q(Ns, bn) ? mrs_colmap(c_in, c, bn) : c_in + c;
}
}  // namespace mrs
