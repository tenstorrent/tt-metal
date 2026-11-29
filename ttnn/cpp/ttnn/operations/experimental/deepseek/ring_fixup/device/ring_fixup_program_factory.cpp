// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "ring_fixup_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek::ring_fixup {

namespace {

using namespace tt::tt_metal;

constexpr uint32_t kBatch = 8;
constexpr uint32_t kInfoSlot = 256;
constexpr char kKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/ring_fixup/device/kernels/dataflow/ring_fixup.cpp";

}  // namespace

RingFixupProgramFactory::cached_program_t RingFixupProgramFactory::create(
    const RingFixupParams& attrs, const RingFixupInputs& args, Tensor&) {
    Program program{};
    auto* device = args.rings[0].device();
    const auto grid = device->compute_with_storage_grid_size();

    const uint32_t n_layers = args.rings.size();
    const auto& ss = args.shadows[0].padded_shape();
    const uint32_t dt = ss[3] / tt::constants::TILE_WIDTH;
    const uint32_t tiles_per_layer = (ss[2] / tt::constants::TILE_HEIGHT) * dt;
    const uint32_t total = n_layers * tiles_per_layer;
    const uint32_t tile_bytes = args.rings[0].buffer()->page_size();
    const uint32_t info_words = args.info.logical_shape()[3];

    const uint32_t max_workers = std::min<uint32_t>(attrs.max_workers, 2 * grid.x * grid.y);
    const uint32_t n_workers = std::max<uint32_t>(1, std::min(max_workers, tt::div_up(total, 4)));
    const uint32_t n_cores = tt::div_up(n_workers, 2);
    std::vector<CoreCoord> core_list;
    for (uint32_t c = 0; c < n_cores; ++c) {
        core_list.push_back({c % grid.x, c / grid.x});
    }
    const CoreRangeSet all_cores = CoreRangeSet(std::vector<CoreRange>(core_list.begin(), core_list.end()));
    const uint32_t cb_bytes = kInfoSlot + 2 * kBatch * tile_bytes;
    for (uint32_t cb : {0u, 1u}) {
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(cb_bytes, {{cb, tt::DataFormat::Float16_b}}).set_page_size(cb, cb_bytes));
    }

    auto ct = [&](uint32_t cb) {
        std::vector<uint32_t> v = {cb, tile_bytes, dt, tiles_per_layer, info_words, kInfoSlot, kBatch};
        TensorAccessorArgs(args.rings[0].buffer()).append_to(v);
        TensorAccessorArgs(args.shadows[0].buffer()).append_to(v);
        TensorAccessorArgs(args.info.buffer()).append_to(v);
        return v;
    };
    // Odd workers run on the core's second data-movement RISC.
    std::vector<CoreCoord> second;
    for (uint32_t w = 1; w < n_workers; w += 2) {
        second.push_back(core_list[w / 2]);
    }
    const KernelHandle k0 = CreateKernel(program, kKernelPath, all_cores, ReaderDataMovementConfig(ct(0)));
    KernelHandle k1 = 0;
    if (!second.empty()) {
        k1 = CreateKernel(
            program,
            kKernelPath,
            CoreRangeSet(std::vector<CoreRange>(second.begin(), second.end())),
            WriterDataMovementConfig(ct(1)));
    }

    RingFixupSharedVariables shared;
    const uint32_t per = tt::div_up(total, n_workers);
    for (uint32_t w = 0; w < n_workers; ++w) {
        const uint32_t begin = std::min(total, w * per);
        const uint32_t end = std::min(total, begin + per);
        std::vector<uint32_t> rt = {args.info.buffer()->address(), begin, end, n_layers};
        for (const auto& r : args.rings) {
            rt.push_back(r.buffer()->address());
        }
        for (const auto& s : args.shadows) {
            rt.push_back(s.buffer()->address());
        }
        TT_FATAL(rt.size() <= tt::tt_metal::max_runtime_args, "spec_ring_fixup: too many rings ({})", n_layers);
        const KernelHandle k = (w % 2) ? k1 : k0;
        SetRuntimeArgs(program, k, core_list[w / 2], rt);
        shared.kernels.push_back(k);
        shared.cores.push_back(core_list[w / 2]);
    }
    return cached_program_t{std::move(program), std::move(shared)};
}

void RingFixupProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const RingFixupParams&, const RingFixupInputs& args, Tensor&) {
    auto& program = cached.program;
    const auto& shared = cached.shared_variables;
    const uint32_t n_layers = args.rings.size();
    for (size_t w = 0; w < shared.cores.size(); ++w) {
        auto& rt = GetRuntimeArgs(program, shared.kernels[w], shared.cores[w]);
        rt[0] = args.info.buffer()->address();
        for (uint32_t i = 0; i < n_layers; ++i) {
            rt[4 + i] = args.rings[i].buffer()->address();
            rt[4 + n_layers + i] = args.shadows[i].buffer()->address();
        }
    }
}

}  // namespace ttnn::operations::experimental::deepseek::ring_fixup
