// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_bw_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <variant>

#include "chunk_gated_delta_rule_bw_device_operation.hpp"
#include "kernels/chunk_gated_delta_rule_bw_layout.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/ops/chunk_gated_delta_rule_bw/chunk_gated_delta_rule_bw.hpp"
#include "metal/ops/chunk_gated_delta_rule_common/chunk_gated_delta_rule_shapes.hpp"

namespace {

using namespace chunk_gated_delta_rule_bw_layout;

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/dataflow/"
    "reader_chunk_gated_delta_rule_bw.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/dataflow/"
    "writer_chunk_gated_delta_rule_bw.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/compute/"
    "chunk_gated_delta_rule_bw_kernel.cpp";

constexpr const char* kOp = "chunk_gated_delta_rule_bw";

// The most scan units (value head, V block) the V split aims for.  Measured on Blackhole (110 cores) at K = V = 64
// and 128, BH = 1 .. 32, T = 4096 and 8192, chunk 32 and 64: within 2% of the best split everywhere; capping at 2
// blocks instead is 7-9% slower at BH = 1 and 2, keeping BH * NVB within the grid is 13-18% slower at BH = 12 and 24.
constexpr uint32_t kMaxScanUnits = 24U;

constexpr uint32_t kBlockDepth = 1U;   // a block CB whose every push follows the previous block's pop
constexpr uint32_t kAccumDepth = 2U;   // a block CB updated in place (push the new block, pop the old)
constexpr uint32_t kEgressDepth = 2U;  // blocks in flight to the writer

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

std::array<uint32_t, kNumCbs> cb_pages(uint32_t Ct, uint32_t Kt, uint32_t Vb, uint32_t load_vb_depth) {
    const auto blk = cb_blocks(Ct, Kt, Vb);
    std::array<uint32_t, kNumCbs> pages{};
    pages[cb_const] = blk.nconst;
    pages[cb_colones] = 1U;  // one column-of-ones tile, read for every k of a row sum
    pages[cb_stage] = 1U;
    pages[cb_qin] = kBlockDepth * Ct * Kt;
    pages[cb_kin] = kBlockDepth * Ct * Kt;
    pages[cb_vin] = kBlockDepth * blk.maxv;
    pages[cb_doin] = kBlockDepth * Ct * Vb;
    pages[cb_gatein] = kBlockDepth * 2U * Ct;
    pages[cb_load_item] = blk.litem;
    pages[cb_load_vb] = load_vb_depth * blk.lvb;
    for (const uint32_t cb : {cb_ka, cb_kb, cb_kc, cb_kd, cb_kf, cb_ktr}) {
        pages[cb] = kAccumDepth * Ct * Kt;
    }
    pages[cb_ke] = kBlockDepth * Ct * Kt;
    pages[cb_va] = kBlockDepth * Ct * Vb;
    for (const uint32_t cb : {cb_vb, cb_vc}) {
        pages[cb] = kAccumDepth * Ct * Vb;
    }
    for (const uint32_t cb : {cb_ca, cb_cc, cb_cd, cb_ce}) {
        pages[cb] = kAccumDepth * Ct * Ct;
    }
    pages[cb_cbL] = Ct * Ct;  // L is never updated in place
    pages[cb_sa] = kBlockDepth * Kt * Vb;
    pages[cb_sb] = kAccumDepth * Kt * Vb;
    pages[cb_veca] = kNumVecASlots * Ct;
    pages[cb_vecb] = kNumVecBSlots * Ct;
    pages[cb_vecc] = kAccumDepth * Ct;
    pages[cb_egr] = kEgressDepth * blk.maxblk;
    pages[cb_gegr] = kEgressDepth * blk.maxblk_g;
    return pages;
}

bool is_input_dtype_cb(uint32_t cb) {
    return cb == cb_qin || cb == cb_kin || cb == cb_vin || cb == cb_doin || cb == cb_gegr;
}

// Tile sizes of the three data formats a circular buffer can hold: the q/k/v/d_out dtype, the g/beta
// dtype (BF16 or FP32, independent of q's), and the FP32 intermediates.
struct TileSizes {
    uint32_t in;
    uint32_t gate;
    uint32_t f32;
};

TileSizes tile_sizes(tt::tt_metal::DataType dtype, tt::tt_metal::DataType gate_dtype) {
    using tt::tt_metal::datatype_to_dataformat_converter;
    return {
        .in = tt::tile_size(datatype_to_dataformat_converter(dtype)),
        .gate = tt::tile_size(datatype_to_dataformat_converter(gate_dtype)),
        .f32 = tt::tile_size(tt::DataFormat::Float32)};
}

uint32_t cb_tile_bytes(uint32_t cb, const TileSizes& tiles) {
    if (cb == cb_gatein) {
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
        if (cb == cb_stage) {
            total += stage_bytes(tiles);
        } else {
            total += static_cast<uint64_t>(pages[cb]) * cb_tile_bytes(cb, tiles);
        }
    }
    return total;
}

}  // namespace

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

void check_limits(
    const ttnn::distributed::MeshDevice& device,
    uint32_t HV,
    uint32_t K,
    uint32_t chunk_size,
    tt::tt_metal::DataType dtype,
    tt::tt_metal::DataType gate_dtype) {
    TT_FATAL(
        HV <= kChunkGatedDeltaRuleBwMaxValueHeads,
        "{}: the backward takes at most {} value heads, got HV={}",
        kOp,
        kChunkGatedDeltaRuleBwMaxValueHeads,
        HV);
    const uint32_t Ct = chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t Kt = K / tt::constants::TILE_WIDTH;
    const uint64_t budget = available_l1_bytes(device);
    const uint64_t footprint = cb_bytes(Ct, Kt, /*Vb=*/1U, /*load_vb_depth=*/1U, tile_sizes(dtype, gate_dtype));
    TT_FATAL(
        footprint <= budget,
        "{}: no V block fits L1 at K={} and chunk_size={} ({} bytes of circular buffers at one V tile, {} available)",
        kOp,
        K,
        chunk_size,
        footprint,
        budget);
}

Geometry make_geometry(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto dims = chunk_gated_delta_rule_common::check_input_shapes(
        kOp,
        tensor_args.q.logical_shape(),
        tensor_args.k.logical_shape(),
        tensor_args.v.logical_shape(),
        tensor_args.g.logical_shape(),
        tensor_args.beta.logical_shape(),
        args.key_head_dim,
        args.chunk_size);
    const auto& device = *tensor_args.q.device();
    check_limits(device, dims.HV, dims.K, dims.C, tensor_args.q.dtype(), tensor_args.g.dtype());

    Geometry geo;
    geo.B = dims.B;
    geo.T = dims.T;
    geo.HV = dims.HV;
    geo.HK = dims.HK;
    geo.G = dims.HV / dims.HK;
    geo.K = dims.K;
    geo.V = dims.V;
    geo.Ct = dims.C / tt::constants::TILE_HEIGHT;
    geo.Kt = geo.K / tt::constants::TILE_WIDTH;
    geo.Vt = geo.V / tt::constants::TILE_WIDTH;
    geo.NC = geo.T / dims.C;
    geo.BH = geo.B * geo.HV;
    geo.NI = geo.BH * geo.NC;

    const TileSizes tiles = tile_sizes(tensor_args.q.dtype(), tensor_args.g.dtype());
    const uint64_t budget = available_l1_bytes(device);
    // The stage-S scan is a serial chain over the chunks of one value head, but its V-blocks are independent
    // (every step contracts over K and C, never over V), so the blocks are the unit of scan parallelism.  More
    // blocks shorten the chain each core runs, but every block re-reads the step's K-side operands and stage G
    // runs one pass per block, so splitting only pays while the scan units are few: V is split into as many
    // blocks as keep BH * NVB within kMaxScanUnits (and the grid); past that Vb is only L1-bound.
    const auto grid = device.compute_with_storage_grid_size();
    const uint32_t max_scan_units = std::min(kMaxScanUnits, static_cast<uint32_t>(grid.x * grid.y));
    uint32_t vb_start = geo.Vt;
    for (uint32_t nvb = geo.Vt; nvb > 1U; --nvb) {
        if (geo.Vt % nvb == 0U && geo.BH * nvb <= max_scan_units) {
            vb_start = geo.Vt / nvb;
            break;
        }
    }
    // check_limits has shown that Vb = 1 fits.
    geo.Vb = 1U;
    for (uint32_t vb = vb_start; vb > 1U; --vb) {
        if (geo.Vt % vb == 0U && cb_bytes(geo.Ct, geo.Kt, vb, 1U, tiles) <= budget) {
            geo.Vb = vb;
            break;
        }
    }
    geo.NVB = geo.Vt / geo.Vb;
    // Double-buffering cb_load_vb takes DRAM latency off the scan's serial chain (the next step's block streams in
    // while this one computes), but it is spent only on top of the chosen Vb: on Blackhole at K = V = 128, chunk 64,
    // B * HV = 12, T = 8192, Vb = 2 single-buffered is 17% faster than Vb = 1 double-buffered.
    geo.load_vb_depth = cb_bytes(geo.Ct, geo.Kt, geo.Vb, 2U, tiles) <= budget ? 2U : 1U;
    geo.scratch_tiles = std::max(scratch_layout(geo.NI, geo.Ct, geo.Kt, geo.Vt).tiles, 1U);
    return geo;
}

namespace {

// The (head, chunk) work items over the device's compute grid.  create_descriptor() and override_runtime_arguments()
// walk the same cores from it.  Row-major: at the Qwen3.8 TP4 shape the column-major walk is 4-5% slower on Blackhole.
WorkSplit make_work_split(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& q_shape = tensor_args.q.logical_shape();
    const uint32_t num_items = q_shape[0] * tensor_args.g.logical_shape()[-1] * (q_shape[2] / args.chunk_size);
    return compute_work_split(tensor_args.q.device()->compute_with_storage_grid_size(), num_items, /*row_wise=*/true);
}

}  // namespace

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
    const TileSizes tiles = tile_sizes(q.dtype(), tensor_args.g.dtype());

    // ---------------- work distribution -----------------------------------
    // Work item wi = bh * NC + chunk.
    const WorkSplit split = make_work_split(args, tensor_args);
    std::vector<CoreWork> assign;
    for_each_core_with_work(split, [&](const CoreWork& work) { assign.push_back(work); });
    const auto all_cores = tt::tt_metal::num_cores_to_corerangeset(
        split.num_cores, device->compute_with_storage_grid_size(), split.row_wise);

    // The cores with stage-G work in each group.
    const auto groups_of = [&](const CoreWork& w) {
        return std::pair{w.start / geo.NC, (w.start + w.num_units - 1U) / geo.NC};
    };
    std::vector<std::vector<tt::tt_metal::CoreCoord>> members_of(geo.BH);
    for (const auto& w : assign) {
        const auto [first, last] = groups_of(w);
        for (uint32_t bh = first; bh <= last; ++bh) {
            members_of[bh].push_back(w.core);
        }
    }

    // Scan units: unit u = bh * NVB + vb is one value head's V-block, a serial chain over its NC chunks.  The
    // units are dealt round-robin over the cores (a core with several runs them back to back), so the chains of
    // one head, and of different heads, run on different cores.
    const uint32_t num_units = geo.BH * geo.NVB;
    std::vector<std::vector<uint32_t>> units_of(assign.size());  // per core: its scan units
    std::vector<std::vector<size_t>> owners_of(geo.BH);          // per group: its distinct owner cores
    for (uint32_t u = 0; u < num_units; ++u) {
        const size_t owner = u % assign.size();
        units_of[owner].push_back(u);
        auto& owners = owners_of[u / geo.NVB];
        if (std::find(owners.begin(), owners.end(), owner) == owners.end()) {
            owners.push_back(owner);
        }
    }

    // ---------------- circular buffers ------------------------------------
    const auto pages = cb_pages(geo.Ct, geo.Kt, geo.Vb, geo.load_vb_depth);
    for (uint32_t cb = 0; cb < kNumCbs; ++cb) {
        if (cb == cb_stage) {
            desc.cbs.push_back(make_cb_descriptor_bytes(all_cores, cb, tt::DataFormat::Float32, stage_bytes(tiles)));
        } else if (cb == cb_gatein) {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, gate_format, tiles.gate, pages[cb]));
        } else if (is_input_dtype_cb(cb)) {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, in_format, tiles.in, pages[cb]));
        } else {
            desc.cbs.push_back(make_cb_descriptor(all_cores, cb, tt::DataFormat::Float32, tiles.f32, pages[cb]));
        }
    }

    desc.semaphores.push_back(make_semaphore_descriptor(kSemPrep, all_cores, 0U));
    desc.semaphores.push_back(make_semaphore_descriptor(kSemScan, all_cores, 0U));

    // ---------------- compile-time args, in chunk_gated_delta_rule_bw_common.hpp's order ----
    const std::vector<uint32_t> common_ct = {
        geo.B,
        geo.HV,
        geo.HK,
        geo.Ct,
        geo.Kt,
        geo.Vt,
        geo.Vb,
        geo.NC,
        static_cast<uint32_t>(q.element_size()),
        static_cast<uint32_t>(tensor_args.g.element_size()),
        has_h0 ? static_cast<uint32_t>(tensor_args.initial_state->element_size()) : 4U,
        static_cast<uint32_t>(has_h0),
        static_cast<uint32_t>(has_dht),
        static_cast<uint32_t>(d_out_is_head_major(tensor_args)),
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
    // HiFi4 with fp32 DEST (kDestTiles assumes half-sync): every gradient accumulates in fp32 and is rounded once.
    desc.kernels.push_back(
        make_compute_kernel_descriptor(all_cores, common_ct, {}, kComputeKernelPath, /*fp32_dest_acc_en=*/true));
    auto& reader_kernel = desc.kernels[kReaderKernelIdx];
    auto& writer_kernel = desc.kernels[kWriterKernelIdx];
    auto& compute_kernel = desc.kernels[kComputeKernelIdx];

    // ---------------- runtime args ----------------------------------------
    // On a cache hit override_runtime_arguments() rewrites the buffer addresses and scale; the item ranges, scan
    // units and core coordinates follow from the hashed shapes.
    using RuntimeArg = std::variant<uint32_t, tt::tt_metal::Buffer*>;
    const uint32_t scale_bits = std::bit_cast<uint32_t>(args.scale);
    for (const auto& w : assign) {
        const auto [first_group, last_group] = groups_of(w);  // the bh groups this core has items in
        const uint32_t num_groups = last_group - first_group + 1U;
        const std::vector<uint32_t>& owned = units_of[w.index];  // this core's scan units
        std::vector<uint32_t> owned_groups;                      // the distinct groups of those units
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
            w.start,
            w.num_units,
            // One release per scan unit of every group this core has stage-G work in.
            num_groups * geo.NVB,
            scale_bits,
            static_cast<uint32_t>(owned.size()),
            static_cast<uint32_t>(owned_groups.size())};
        reader_rt.insert(reader_rt.end(), owned.begin(), owned.end());
        reader_kernel.emplace_runtime_args(w.core, reader_rt);

        compute_kernel.emplace_runtime_args(w.core, {w.num_units, static_cast<uint32_t>(owned.size())});

        std::vector<RuntimeArg> writer_rt = {
            scratch.buffer(),
            outputs[kDq].buffer(),
            outputs[kDk].buffer(),
            outputs[kDv].buffer(),
            outputs[kDg].buffer(),
            outputs[kDbeta].buffer(),
            has_h0 ? RuntimeArg{outputs[kDh0].buffer()} : RuntimeArg{0U},
            w.start,
            w.num_units,
            num_groups};
        // For each group this core produces prep for: bh, the number of owners, then each owner's NoC x, y.
        for (uint32_t bh = first_group; bh <= last_group; ++bh) {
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
        writer_kernel.emplace_runtime_args(w.core, writer_rt);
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

    auto& reader_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernelIdx);
    auto& writer_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernelIdx);
    for_each_core_with_work(make_work_split(operation_attributes, tensor_args), [&](const CoreWork& work) {
        auto& r = reader_args[work.core.x][work.core.y];
        for (uint32_t i = 0; i < kReaderNumAddresses; ++i) {
            r[i] = reader_addresses[i];
        }
        r[kReaderScaleIdx] = scale_bits;
        auto& w = writer_args[work.core.x][work.core.y];
        for (uint32_t i = 0; i < kWriterNumAddresses; ++i) {
            w[i] = writer_addresses[i];
        }
    });
}

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device
