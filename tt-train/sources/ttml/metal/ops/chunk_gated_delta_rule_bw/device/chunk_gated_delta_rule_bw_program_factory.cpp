// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_bw_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <variant>

#include "chunk_gated_delta_rule_bw_device_operation.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/ops/chunk_gated_delta_rule_common/chunk_gated_delta_rule_common.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/dataflow/"
    "reader_chunk_gated_delta_rule_bw.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/dataflow/"
    "writer_chunk_gated_delta_rule_bw.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/compute/"
    "chunk_gated_delta_rule_bw_kernel.cpp";

using chunk_gated_delta_rule_common::kL1KernelConfigReserve;

// Named-block counts inside the three multi-slot CBs; the kernels derive every slot offset from the
// same values (chunk_gated_delta_rule_bw_common.hpp).
constexpr uint32_t kNumConstMasks = 5U;  // LT, NSTRICT, UT, SLT, SUT
constexpr uint32_t kNumVecASlots = 5U;   // decay, gamma, w, beta, dc1
constexpr uint32_t kNumVecBSlots = 9U;   // stage-G column accumulators

// The most scan units (value head, V block) the V split aims for.  Measured on Blackhole (110 cores) at K = V = 64
// and 128, BH = 1 .. 32, T = 4096 and 8192, chunk 32 and 64: within 2% of the best split everywhere; capping at 2
// blocks instead is 7-9% slower at BH = 1 and 2, keeping BH * NVB within the grid is 13-18% slower at BH = 12 and 24.
constexpr uint32_t kMaxScanUnits = 24U;

constexpr uint32_t kBlockDepth = 1U;   // a resident block CB
constexpr uint32_t kAccumDepth = 2U;   // a block CB updated in place (push the new block, pop the old)
constexpr uint32_t kEgressDepth = 2U;  // blocks in flight to the writer

// Semaphore ids, in the order legacy CreateSemaphore handed them out; the kernels get them as compile-time args.
constexpr uint32_t kSemPrepId = 0U;
constexpr uint32_t kSemScanId = 1U;

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels.
constexpr uint32_t kReaderKernelIdx = 0U;
constexpr uint32_t kWriterKernelIdx = 1U;
constexpr uint32_t kComputeKernelIdx = 2U;

// Runtime arg slots that override_runtime_arguments() rewrites on every cache hit: the reader's twelve buffer
// addresses (q, k, v, g, beta, d_out, initial_state, d_final_state, scratch, h, v_new, a) and scale, and the
// writer's seven (scratch, dq, dk, dv, dg, dbeta, dh0), each from slot 0.
constexpr uint32_t kReaderNumAddresses = 12U;
constexpr uint32_t kReaderScaleIdx = 15U;
constexpr uint32_t kWriterNumAddresses = 7U;

// Circular-buffer indices; must mirror chunk_gated_delta_rule_bw_common.hpp.
enum Cb : uint32_t {
    kCbConst = 0,
    kCbColOnes,
    kCbStage,
    kCbQIn,
    kCbKIn,
    kCbVIn,
    kCbDoIn,
    kCbGateIn,
    kCbLoadItem,
    kCbLoadVb,
    kCbKA,
    kCbKB,
    kCbKC,
    kCbKD,
    kCbKE,
    kCbKF,
    kCbKTr,
    kCbVA,
    kCbVB,
    kCbVC,
    kCbCA,
    kCbL,
    kCbCC,
    kCbCD,
    kCbCE,
    kCbSA,
    kCbSB,
    kCbVecA,
    kCbVecB,
    kCbVecC,
    kCbEgress,
    kCbGradEgress,
    kNumCbs
};

// The uniform push size of every CB whose block is not a plain product of the block extents.  A
// CB pushed with two different sizes would wrap its fifo, so where a stage needs fewer tiles than
// the block it leaves the tail unused.
struct CbBlocks {
    uint32_t nconst, ncol, maxv, lvb, litem, maxblk, maxblk_g;
};

CbBlocks cb_blocks(uint32_t Ct, uint32_t Kt, uint32_t Vb) {
    return {
        .nconst = kNumConstMasks * Ct * Ct + 2U,  // masks + scale + zero
        .ncol = std::max({Ct, Kt, Vb}),
        .maxv = std::max(Ct, Kt) * Vb,
        .lvb = std::max(
            2U * Ct * Kt + Ct * Vb + Kt * Vb + 1U,  // stage-S reverse step
            2U * Ct * Vb + 2U * Kt * Vb),           // stage-G V slice
        .litem = Ct * Ct + 4U * Ct,
        .maxblk = std::max({Ct * Ct, Ct * Kt, Ct * Vb, Kt * Vb, 4U * Ct}),
        // The gradient egress carries only dq, dk (Ct*Kt) and dv (Ct*Vb); dg, dbeta and dh0 leave as fp32
        // through the f32 egress (maxblk).
        .maxblk_g = std::max(Ct * Kt, Ct * Vb),
    };
}

std::array<uint32_t, kNumCbs> cb_pages(uint32_t Ct, uint32_t Kt, uint32_t Vb, uint32_t load_vb_depth) {
    const auto blk = cb_blocks(Ct, Kt, Vb);
    std::array<uint32_t, kNumCbs> pages{};
    pages[kCbConst] = blk.nconst;
    pages[kCbColOnes] = blk.ncol;
    pages[kCbStage] = 1U;
    pages[kCbQIn] = kBlockDepth * Ct * Kt;
    pages[kCbKIn] = kBlockDepth * Ct * Kt;
    pages[kCbVIn] = kBlockDepth * blk.maxv;
    pages[kCbDoIn] = kBlockDepth * Ct * Vb;
    pages[kCbGateIn] = kBlockDepth * 2U * Ct;
    pages[kCbLoadItem] = blk.litem;
    pages[kCbLoadVb] = load_vb_depth * blk.lvb;
    for (const uint32_t cb : {kCbKA, kCbKB, kCbKC, kCbKD, kCbKE, kCbKF, kCbKTr}) {
        pages[cb] = kAccumDepth * Ct * Kt;
    }
    for (const uint32_t cb : {kCbVA, kCbVB, kCbVC}) {
        pages[cb] = kAccumDepth * Ct * Vb;
    }
    for (const uint32_t cb : {kCbCA, kCbCC, kCbCD, kCbCE}) {
        pages[cb] = kAccumDepth * Ct * Ct;
    }
    pages[kCbL] = Ct * Ct;  // L is never updated in place
    pages[kCbSA] = kAccumDepth * Kt * Vb;
    pages[kCbSB] = kAccumDepth * Kt * Vb;
    pages[kCbVecA] = kNumVecASlots * Ct;
    pages[kCbVecB] = kNumVecBSlots * Ct;
    pages[kCbVecC] = kAccumDepth * Ct;
    pages[kCbEgress] = kEgressDepth * blk.maxblk;
    pages[kCbGradEgress] = kEgressDepth * blk.maxblk_g;
    return pages;
}

bool is_input_dtype_cb(uint32_t cb) {
    return cb == kCbQIn || cb == kCbKIn || cb == kCbVIn || cb == kCbDoIn || cb == kCbGradEgress;
}

// Tile sizes of the three data formats a circular buffer can hold: the q/k/v/d_out dtype, the g/beta
// dtype (BF16 or FP32, independent of q's), and the FP32 intermediates.
struct TileSizes {
    uint32_t in;
    uint32_t gate;
    uint32_t f32;
};

uint32_t cb_tile_bytes(uint32_t cb, const TileSizes& tiles) {
    if (cb == kCbGateIn) {
        return tiles.gate;
    }
    return is_input_dtype_cb(cb) ? tiles.in : tiles.f32;
}

// The staging CB holds one input or gate tile read for the g/beta gather, at a 64-byte-aligned offset.
uint32_t stage_bytes(const TileSizes& tiles) {
    return std::max(tiles.in, tiles.gate) + 64U;
}

uint64_t cb_bytes(uint32_t Ct, uint32_t Kt, uint32_t Vb, uint32_t load_vb_depth, const TileSizes& tiles) {
    const auto pages = cb_pages(Ct, Kt, Vb, load_vb_depth);
    uint64_t total = 0;
    for (uint32_t cb = 0; cb < kNumCbs; ++cb) {
        if (cb == kCbStage) {
            total += stage_bytes(tiles);
        } else {
            total += static_cast<uint64_t>(pages[cb]) * cb_tile_bytes(cb, tiles);
        }
    }
    return total;
}

// One core's (head, chunk) items: [start, start + count).
struct Assignment {
    tt::tt_metal::CoreCoord core;
    uint32_t start;
    uint32_t count;
};

// The cores of split_work_to_cores(grid, num_items, row_wise=true) in its order, without building CoreRangeSets: core
// i of the row-major walk takes the next items, the leading cores one more than the rest. create_descriptor() and
// override_runtime_arguments() both walk it, so a cache hit patches the cores the program was built for.
template <typename Fn>
void for_each_assignment(const tt::tt_metal::CoreCoord& grid, uint32_t num_items, Fn&& fn) {
    const auto counts =
        tt::tt_metal::experimental::split_work_to_cores_counts(static_cast<uint32_t>(grid.x * grid.y), num_items);
    uint32_t start = 0U;
    for (uint32_t i = 0; i < counts.num_cores; ++i) {
        const uint32_t count =
            i < counts.num_leading_cores ? counts.units_per_leading_core : counts.units_per_trailing_core;
        fn(Assignment{{i % grid.x, i / grid.x}, start, count});
        start += count;
    }
}

}  // namespace

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

Geometry make_geometry(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto qs = as_rank4(tensor_args.q.logical_shape());
    const auto vs = as_rank4(tensor_args.v.logical_shape());
    const auto gs = as_rank4(tensor_args.g.logical_shape());

    Geometry geo;
    geo.B = qs[0];
    geo.T = qs[2];
    geo.HV = gs[3];
    geo.K = args.key_head_dim;
    geo.V = vs[3] / geo.HV;
    geo.HK = qs[3] / geo.K;
    geo.G = geo.HV / geo.HK;
    geo.Ct = args.chunk_size / tt::constants::TILE_HEIGHT;
    // The validator guarantees K and V are multiples of 32 and T a multiple of chunk_size (32 or 64).
    geo.Kt = geo.K / tt::constants::TILE_WIDTH;
    geo.Vt = geo.V / tt::constants::TILE_WIDTH;
    geo.Tt = geo.T / tt::constants::TILE_HEIGHT;
    geo.NC = geo.T / args.chunk_size;
    geo.BH = geo.B * geo.HV;
    geo.NI = geo.BH * geo.NC;

    const TileSizes tiles{
        .in = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(tensor_args.q.dtype())),
        .gate = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(tensor_args.g.dtype())),
        .f32 = tt::tile_size(tt::DataFormat::Float32)};
    const uint64_t budget = tt::tt_metal::hal::get_max_worker_l1_unreserved_size() - kL1KernelConfigReserve;
    // The stage-S scan is a serial chain over the chunks of one value head, but its V-blocks are independent
    // (every step contracts over K and C, never over V), so the blocks are the unit of scan parallelism.  More
    // blocks shorten the chain each core runs, but every block re-reads the step's K-side operands and stage G
    // runs one pass per block, so splitting only pays while the scan units are few: V is split into as many
    // blocks as keep BH * NVB within kMaxScanUnits (and the grid); past that Vb is only L1-bound.
    const auto grid = tensor_args.q.device()->compute_with_storage_grid_size();
    const uint32_t max_scan_units = std::min(kMaxScanUnits, static_cast<uint32_t>(grid.x * grid.y));
    uint32_t vb_start = geo.Vt;
    for (uint32_t nvb = geo.Vt; nvb > 1U; --nvb) {
        if (geo.Vt % nvb == 0U && geo.BH * nvb <= max_scan_units) {
            vb_start = geo.Vt / nvb;
            break;
        }
    }
    for (uint32_t vb = vb_start; vb > 0U; --vb) {
        if (geo.Vt % vb == 0U && cb_bytes(geo.Ct, geo.Kt, vb, 1U, tiles) <= budget) {
            geo.Vb = vb;
            break;
        }
    }
    TT_FATAL(
        geo.Vb != 0U,
        "chunk_gated_delta_rule_bw: no V block fits L1 (Ct={}, Kt={}, Vt={}, budget={}, min footprint={})",
        geo.Ct,
        geo.Kt,
        geo.Vt,
        budget,
        cb_bytes(geo.Ct, geo.Kt, 1U, 1U, tiles));
    geo.NVB = geo.Vt / geo.Vb;
    // Double-buffering cb_load_vb takes DRAM latency off the scan's serial chain (the next step's block streams in
    // while this one computes), but it is spent only on top of the chosen Vb: on Blackhole at K = V = 128, chunk 64,
    // B * HV = 12, T = 8192, Vb = 2 single-buffered is 17% faster than Vb = 1 double-buffered.
    geo.load_vb_depth = cb_bytes(geo.Ct, geo.Kt, geo.Vb, 2U, tiles) <= budget ? 2U : 1U;

    const uint32_t CtKt = geo.Ct * geo.Kt;
    const uint32_t CtVt = geo.Ct * geo.Vt;
    const uint32_t KtVt = geo.Kt * geo.Vt;
    // Only what the backward itself produces lives in the scratch: Tinv, S_i and v_new are the saved
    // forward's A, h and v_new.
    uint32_t off = 0;
    auto take = [&](uint32_t per_item) {
        const uint32_t base = off;
        off += geo.NI * per_item;
        return base;
    };
    geo.sc_kcdt = take(CtKt);
    geo.sc_p = take(CtKt);
    geo.sc_vec = take(4U * geo.Ct);
    geo.sc_u = take(CtVt);
    geo.sc_c = take(KtVt);
    geo.sc_ds = take(KtVt);
    geo.sc_dvnew = take(CtVt);
    geo.scratch_tiles = std::max(off, 1U);
    return geo;
}

TTML_ASSERT_DESCRIPTOR_OVERRIDE(ChunkGatedDeltaRuleBackwardDeviceOperation, ChunkGatedDeltaRuleBackwardProgramFactory);

tt::tt_metal::ProgramDescriptor ChunkGatedDeltaRuleBackwardProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& outputs) {
    const auto& q = tensor_args.q;
    auto* device = q.device();
    tt::tt_metal::ProgramDescriptor desc;

    const Geometry geo = make_geometry(args, tensor_args);
    const bool has_h0 = tensor_args.initial_state.has_value();
    const bool has_dht = tensor_args.d_final_state.has_value();

    const tt::DataFormat in_format = tt::tt_metal::datatype_to_dataformat_converter(q.dtype());
    const tt::DataFormat gate_format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.g.dtype());
    const uint32_t f32_tile = tt::tile_size(tt::DataFormat::Float32);
    const TileSizes tiles{.in = tt::tile_size(in_format), .gate = tt::tile_size(gate_format), .f32 = f32_tile};

    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    const uint32_t dest_limit = dst_full_sync_en ? (fp32_dest_acc_en ? 8U : 16U) : (fp32_dest_acc_en ? 4U : 8U);

    // ---------------- work distribution -----------------------------------
    // Work item wi = bh * NC + chunk.
    const auto grid = device->compute_with_storage_grid_size();
    std::vector<Assignment> assign;
    for_each_assignment(grid, geo.NI, [&](const Assignment& a) { assign.push_back(a); });
    const auto all_cores =
        tt::tt_metal::num_cores_to_corerangeset(static_cast<uint32_t>(assign.size()), grid, /*row_wise=*/true);
    const uint32_t cursor = assign.back().start + assign.back().count;
    TT_FATAL(cursor == geo.NI, "chunk_gated_delta_rule_bw: work split lost items: {} != {}", cursor, geo.NI);

    // The cores with stage-G work in each group.
    std::vector<std::vector<tt::tt_metal::CoreCoord>> members_of(geo.BH);
    for (const auto& a : assign) {
        for (uint32_t bh = a.start / geo.NC; bh <= (a.start + a.count - 1U) / geo.NC; ++bh) {
            members_of[bh].push_back(a.core);
        }
    }

    // Scan units: unit u = bh * NVB + vb is one value head's V-block, a serial chain over its NC chunks.  The
    // units are dealt round-robin over the cores (a core with several runs them back to back), so the chains of
    // one head, and of different heads, run on different cores.
    const uint32_t num_units = geo.BH * geo.NVB;
    std::vector<std::vector<uint32_t>> units_of(assign.size());  // per assignment: its scan units
    std::vector<std::vector<size_t>> owners_of(geo.BH);          // per group: its distinct owner assignments
    for (uint32_t u = 0; u < num_units; ++u) {
        const size_t owner = u % assign.size();
        units_of[owner].push_back(u);
        auto& owners = owners_of[u / geo.NVB];
        if (std::find(owners.begin(), owners.end(), owner) == owners.end()) {
            owners.push_back(owner);
        }
    }

    // ---------------- circular buffers ------------------------------------
    const auto blk = cb_blocks(geo.Ct, geo.Kt, geo.Vb);
    const auto pages = cb_pages(geo.Ct, geo.Kt, geo.Vb, geo.load_vb_depth);
    for (uint32_t cb = 0; cb < kNumCbs; ++cb) {
        if (cb == kCbStage) {
            desc.cbs.push_back(make_cb_descriptor_bytes(all_cores, cb, tt::DataFormat::Float32, stage_bytes(tiles)));
        } else if (cb == kCbGateIn) {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, gate_format, tiles.gate, pages[cb]));
        } else if (is_input_dtype_cb(cb)) {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, in_format, tiles.in, pages[cb]));
        } else {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, tt::DataFormat::Float32, f32_tile, pages[cb]));
        }
    }

    desc.semaphores.push_back(make_semaphore_descriptor(kSemPrepId, all_cores, 0U));
    desc.semaphores.push_back(make_semaphore_descriptor(kSemScanId, all_cores, 0U));

    // ---------------- compile-time args (chunk_gated_delta_rule_bw_common.hpp) ----
    const std::vector<uint32_t> common_ct = {
        geo.B,
        geo.T,
        geo.HV,
        geo.K,
        geo.V,
        geo.Ct,
        geo.Kt,
        geo.Vt,
        geo.Vb,
        geo.NVB,
        geo.NC,
        geo.BH,
        static_cast<uint32_t>(q.element_size()),
        dest_limit,
        static_cast<uint32_t>(has_h0),
        static_cast<uint32_t>(has_dht),
        geo.Tt,
        geo.sc_kcdt,
        geo.sc_p,
        geo.sc_vec,
        geo.sc_u,
        geo.sc_c,
        geo.sc_ds,
        geo.sc_dvnew,
        kSemPrepId,
        kSemScanId,
        blk.nconst,
        blk.ncol,
        blk.maxv,
        blk.lvb,
        blk.litem,
        blk.maxblk,
        blk.maxblk_g,
        kNumConstMasks,
        kNumVecASlots,
        kNumVecBSlots,
        geo.HK,
        geo.G,
        static_cast<uint32_t>(d_out_is_head_major(tensor_args)),
        static_cast<uint32_t>(tensor_args.g.element_size()),
        has_h0 ? static_cast<uint32_t>(tensor_args.initial_state->element_size()) : 4U,
        static_cast<uint32_t>(geo.dqk_f32()),
    };

    const auto& scratch = outputs[kScratch];
    // An absent optional tensor borrows a present tensor's accessor so the CT-arg layout is the same
    // in every variant; the kernels guard each use behind HAS_H0 / HAS_DHT.
    auto* h0_buffer = has_h0 ? tensor_args.initial_state->buffer() : q.buffer();
    auto* dht_buffer = has_dht ? tensor_args.d_final_state->buffer() : q.buffer();
    auto* dh0_buffer = has_h0 ? outputs[kDh0].buffer() : outputs[kDq].buffer();
    auto* h_buffer = tensor_args.h.buffer();
    auto* v_new_buffer = tensor_args.v_new.buffer();
    auto* a_buffer = tensor_args.a.buffer();

    std::vector<uint32_t> reader_ct = common_ct;
    for (const auto* buffer :
         {q.buffer(),
          tensor_args.k.buffer(),
          tensor_args.v.buffer(),
          tensor_args.g.buffer(),
          tensor_args.beta.buffer(),
          tensor_args.d_out.buffer(),
          h0_buffer,
          dht_buffer,
          scratch.buffer(),
          h_buffer,
          v_new_buffer,
          a_buffer}) {
        tt::tt_metal::TensorAccessorArgs(buffer).append_to(reader_ct);
    }
    std::vector<uint32_t> writer_ct = common_ct;
    for (const auto* buffer :
         {scratch.buffer(),
          outputs[kDq].buffer(),
          outputs[kDk].buffer(),
          outputs[kDv].buffer(),
          outputs[kDg].buffer(),
          outputs[kDbeta].buffer(),
          dh0_buffer}) {
        tt::tt_metal::TensorAccessorArgs(buffer).append_to(writer_ct);
    }

    desc.kernels.push_back(make_reader_kernel_descriptor(all_cores, reader_ct, {}, kReaderKernelPath));
    desc.kernels.push_back(make_writer_kernel_descriptor(all_cores, writer_ct, {}, kWriterKernelPath));
    desc.kernels.push_back(make_compute_kernel_descriptor(
        all_cores,
        common_ct,
        {},
        kComputeKernelPath,
        fp32_dest_acc_en,
        /*unpack_to_dest_mode=*/{},
        math_fidelity,
        math_approx_mode,
        dst_full_sync_en));
    auto& reader_kernel = desc.kernels[kReaderKernelIdx];
    auto& writer_kernel = desc.kernels[kWriterKernelIdx];
    auto& compute_kernel = desc.kernels[kComputeKernelIdx];

    // ---------------- runtime args ----------------------------------------
    // On a cache hit override_runtime_arguments() rewrites the buffer addresses and scale; the item ranges, scan
    // units and core coordinates follow from the hashed shapes.
    using RuntimeArg = std::variant<uint32_t, tt::tt_metal::Buffer*>;
    const uint32_t scale_bits = std::bit_cast<uint32_t>(args.scale);
    for (const auto& a : assign) {
        std::vector<uint32_t> groups;  // the bh groups this core has items in
        for (uint32_t bh = a.start / geo.NC; bh <= (a.start + a.count - 1U) / geo.NC; ++bh) {
            groups.push_back(bh);
        }
        const size_t idx = static_cast<size_t>(&a - assign.data());
        const std::vector<uint32_t>& owned = units_of[idx];  // this core's scan units
        std::vector<uint32_t> owned_groups;                  // the distinct groups of those units
        for (const uint32_t u : owned) {
            if (std::find(owned_groups.begin(), owned_groups.end(), u / geo.NVB) == owned_groups.end()) {
                owned_groups.push_back(u / geo.NVB);
            }
        }

        std::vector<RuntimeArg> reader_rt = {
            q.buffer(),
            tensor_args.k.buffer(),
            tensor_args.v.buffer(),
            tensor_args.g.buffer(),
            tensor_args.beta.buffer(),
            tensor_args.d_out.buffer(),
            has_h0 ? RuntimeArg{tensor_args.initial_state->buffer()} : RuntimeArg{0U},
            has_dht ? RuntimeArg{tensor_args.d_final_state->buffer()} : RuntimeArg{0U},
            scratch.buffer(),
            h_buffer,
            v_new_buffer,
            a_buffer,
            a.start,
            a.count,
            // One release per scan unit of every group this core has stage-G work in.
            static_cast<uint32_t>(groups.size()) * geo.NVB,
            scale_bits,
            static_cast<uint32_t>(owned.size()),
            static_cast<uint32_t>(owned_groups.size())};
        reader_rt.insert(reader_rt.end(), owned.begin(), owned.end());
        reader_kernel.emplace_runtime_args(a.core, reader_rt);

        compute_kernel.emplace_runtime_args(a.core, {a.count, static_cast<uint32_t>(owned.size())});

        std::vector<RuntimeArg> writer_rt = {
            scratch.buffer(),
            outputs[kDq].buffer(),
            outputs[kDk].buffer(),
            outputs[kDv].buffer(),
            outputs[kDg].buffer(),
            outputs[kDbeta].buffer(),
            has_h0 ? RuntimeArg{outputs[kDh0].buffer()} : RuntimeArg{0U},
            a.start,
            a.count,
            static_cast<uint32_t>(groups.size())};
        // For each group this core produces prep for: bh, the number of owners, then each owner's NoC x, y.
        for (const uint32_t bh : groups) {
            writer_rt.push_back(bh);
            writer_rt.push_back(static_cast<uint32_t>(owners_of[bh].size()));
            for (const size_t owner : owners_of[bh]) {
                const auto noc = device->worker_core_from_logical_core(assign[owner].core);
                writer_rt.insert(writer_rt.end(), {static_cast<uint32_t>(noc.x), static_cast<uint32_t>(noc.y)});
            }
        }
        writer_rt.push_back(static_cast<uint32_t>(owned.size()));
        writer_rt.insert(writer_rt.end(), owned.begin(), owned.end());
        // For each owned unit, the stage-G cores of its group to release.
        for (const uint32_t u : owned) {
            const uint32_t bh = u / geo.NVB;
            writer_rt.push_back(static_cast<uint32_t>(members_of[bh].size()));
            for (const auto& member : members_of[bh]) {
                const auto phys = device->worker_core_from_logical_core(member);
                writer_rt.insert(writer_rt.end(), {static_cast<uint32_t>(phys.x), static_cast<uint32_t>(phys.y)});
            }
        }
        writer_kernel.emplace_runtime_args(a.core, writer_rt);
    }

    return desc;
}

void ChunkGatedDeltaRuleBackwardProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const bool has_h0 = tensor_args.initial_state.has_value();
    const bool has_dht = tensor_args.d_final_state.has_value();
    const auto address = [](const ttnn::Tensor& t) { return t.buffer()->address(); };
    const std::array<uint32_t, kReaderNumAddresses> reader_addresses = {
        address(tensor_args.q),
        address(tensor_args.k),
        address(tensor_args.v),
        address(tensor_args.g),
        address(tensor_args.beta),
        address(tensor_args.d_out),
        has_h0 ? address(*tensor_args.initial_state) : 0U,
        has_dht ? address(*tensor_args.d_final_state) : 0U,
        address(outputs[kScratch]),
        address(tensor_args.h),
        address(tensor_args.v_new),
        address(tensor_args.a)};
    const std::array<uint32_t, kWriterNumAddresses> writer_addresses = {
        address(outputs[kScratch]),
        address(outputs[kDq]),
        address(outputs[kDk]),
        address(outputs[kDv]),
        address(outputs[kDg]),
        address(outputs[kDbeta]),
        has_h0 ? address(outputs[kDh0]) : 0U};
    const uint32_t scale_bits = std::bit_cast<uint32_t>(operation_attributes.scale);

    // The (head, chunk) item count, as make_geometry() derives it.
    const auto qs = as_rank4(tensor_args.q.logical_shape());
    const uint32_t num_items =
        qs[0] * as_rank4(tensor_args.g.logical_shape())[3] * (qs[2] / operation_attributes.chunk_size);

    auto& reader_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernelIdx);
    auto& writer_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernelIdx);
    for_each_assignment(tensor_args.q.device()->compute_with_storage_grid_size(), num_items, [&](const Assignment& a) {
        auto& r = reader_args[a.core.x][a.core.y];
        for (uint32_t i = 0; i < kReaderNumAddresses; ++i) {
            r[i] = reader_addresses[i];
        }
        r[kReaderScaleIdx] = scale_bits;
        auto& w = writer_args[a.core.x][a.core.y];
        for (uint32_t i = 0; i < kWriterNumAddresses; ++i) {
            w[i] = writer_addresses[i];
        }
    });
}

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device
