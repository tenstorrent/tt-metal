// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul GCB (DESIGN.md 2.64): a matmul whose weight arrives through tt-metal's global circular buffer, fed by
// tt-metal's DRAM prefetcher (ttnn.dram_prefetcher on its own sub-device). The call semantics are tt-metal's gather_in0
// matmul with a global_cb: ring core i (the i-th core of the activation's shard grid, row-major) holds activation shard
// i (K block i, [MR][KB] tiles) and computes output shard i from the weight slice the prefetcher delivers into its GCB
// ([K][W] tiles, one GCB page per K block, K order). automatmul's program on those cores: the activation gathered by
// direct L1 reads (kernels/gcb_in0.cpp), the GCB consumed page by page with each page acked once compute has drained it
// (kernels/gcb_in1.cpp), and compute.cpp (the BANDS compute: the whole output block in Dst across K when MR x W <= 8,
// AMM_KV skipping the padded K rows). No DRAM traffic of its own; the prefetcher's DRAM reads are tt-metal's.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

#include "../automatmul_weight_layout.hpp"

namespace ttnn::experimental::prim::automatmul::gcb {

// The call as the planner sees it (no device handles): ring R cores, the activation's shard [MR][KB] tiles, KV real K
// tiles, W output (and GCB) columns per core, the dtypes and tile bytes, the GCB's pages of one K block, the weight's
// receivers per prefetcher sender (rpb: one sender streams its bank's block to rpb receivers).
struct GcbShape {
    uint32_t R = 0, MR = 1, KB = 1, KV = 1, W = 1;
    uint32_t a_tb = 2048, w_tb = 1088, o_tb = 2048;  // tile bytes: activation, weight, output
    tt::DataFormat w_fmt = tt::DataFormat::Bfp8_b;  // the weight's (the GCB's) tile format
    uint32_t gcb_pages = 0;                          // whole K-block pages the GCB holds per receiver
    uint32_t rpb = 1;
    uint32_t n_rects = 1;  // GCB5: the ring's core rectangles (one kernel group each: the dispatch's launches)
    Fidelity fid = Fidelity::HiFi2;
    bool dst32 = true;
    Epilogue epi;
};

// The plan and its price (closed form; DESIGN.md 2.64 "Price").
struct GcbPlan {
    uint32_t spill = 0, sbh = 1, sbw = 1, kcb = 1, ahead = 1;
    // price terms, us at the price clock: the gather (all shards landed), compute (every block's tile pairs + per-block
    // handshake + the final pack and epilogue), the matmul with its weight already resident (gather then compute, as
    // the K-order compute waits for each block's activation), the prefetcher's delivery of this weight (its senders'
    // streams: DRAM channel or the sender's NoC egress, whichever binds), and the price: the slower of the two paths
    double f_ghz = 1.35;
    double t_gather_us = 0, t_compute_us = 0, t_resident_us = 0, t_stream_us = 0, price_us = 0;
    double t_disp_us = 0;  // GCB5: the launch's dispatch (dispatch.hpp; a floor of the period)
};

GcbPlan plan_gcb(const GcbShape& s);

// One program: kernels / CBs on the ring cores (logical), the GCB-backed in1 CB, the output CB on the output buffer.
struct GcbProgramIo {
    std::vector<tt::tt_metal::CoreCoord> ring;       // logical ring cores, ring order
    std::vector<tt::tt_metal::CoreCoord> ring_noc;   // their NoC coordinates (virtual: both NoCs)
    uint32_t a_addr = 0;
    tt::DataFormat a_fmt = tt::DataFormat::Float16_b, w_fmt = tt::DataFormat::Bfp8_b, o_fmt = tt::DataFormat::Float16_b;
    const tt::tt_metal::experimental::GlobalCircularBuffer* gcb = nullptr;
    tt::tt_metal::Buffer* out_buffer = nullptr;
    std::string kernel_dir;
};
inline constexpr uint32_t kCbIn0 = 0, kCbIn1 = 1, kCbOut = 2, kCbPart = 3, kCbRemote = 31;
tt::tt_metal::ProgramDescriptor build_gcb_program(const GcbShape& s, const GcbPlan& p, const GcbProgramIo& io);

}  // namespace ttnn::experimental::prim::automatmul::gcb
