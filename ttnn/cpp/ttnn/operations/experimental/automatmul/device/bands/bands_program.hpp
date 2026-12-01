// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The BANDS program (port of _bands.AutoMatmulWeight.program5): config + weight + call -> ProgramDescriptor.

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "../automatmul_program_config.hpp"
#include "../automatmul_weight_layout.hpp"

namespace ttnn::experimental::prim::automatmul::bands {

// A per-core runtime arg holding an io tensor's address + offset (io: 0 activation, 1 weight, 2 output).
struct IoSlot {
    uint32_t kernel = 0;
    Core core;
    uint32_t index = 0;
    uint32_t io = 0;
    uint32_t offset = 0;
};

struct BandsProgram {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<IoSlot> io_slots;
    uint32_t cb_bytes = 0;
    uint32_t cores = 0;
    uint32_t members = 0;  // cores with a strip (program5's info["members"])
};

// A sharded tensor's shard geometry (_l1s.shard_geom): shard s = r * ncol + q holds tile rows [r mh, (r+1) mh) and
// tile columns [q kw, (q+1) kw), row-major [mh][kw] tiles on cores[s].
struct ShardGeom {
    uint32_t mh = 0, kw = 0, ncol = 0, nrow = 0, nsh = 0;
    std::vector<Core> cores;
    bool operator==(const ShardGeom&) const = default;
};

// The L1S GATHER variant of the BANDS program (_l1s.program_gather): activation senders read a sharded input in
// contiguous shard runs (l1s_astream.cpp), writers write a sharded or interleaved output.
struct GatherIo {
    std::optional<ShardGeom> ig;  // sharded input (else interleaved)
    std::optional<ShardGeom> og;  // sharded output (else interleaved)
    std::optional<uint32_t> s_force;
};

// `epi.act` is the call's final activation key (hw::act_variant applied). gather: the L1S variant.
// What a BANDS program of this config runs with (the builder's prologue, no program): the slot-padded weight ring
// (AMM_WSLOT, 0: a common LCM ring), the fp32 partial spill, the band rows and the activation / weight blocks; nullopt
// when the config does not build. For the call path's last_info.
struct BandsGeomInfo {
    uint32_t wslot = 0, m_r = 0, kb = 0, NB = 0, D = 0, Da = 0, th = 32;
    bool spill = false;
};
std::optional<BandsGeomInfo> bands_geom_info(
    const WeightLayout& w, const Epilogue& epi, uint32_t M, std::optional<uint32_t> cb_room,
    const AutomatmulBandsProgramConfig& cfg);

BandsProgram build_bands_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const AutomatmulBandsProgramConfig& cfg,
    const GatherIo* gather = nullptr);

}  // namespace ttnn::experimental::prim::automatmul::bands
