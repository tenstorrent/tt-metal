// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_streaming_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ozaki_common.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

struct StreamingGridPlan {
    bool feasible = false;
    uint32_t m_blocks = 1;
    uint32_t n_blocks = 1;
    uint32_t Mb = 1;
    uint32_t Nb = 1;
    uint32_t Kb = 1;
    bool need_acc = false;
    bool direct_l1_acc = false;
};

StreamingGridPlan plan_streaming_grid(
    uint32_t total_batches,
    uint32_t Mt,
    uint32_t Kt,
    uint32_t Nt,
    uint32_t NA,
    uint32_t NB,
    uint32_t P,
    bool has_bias,
    bool bias_is_1row,
    bool has_gelu,
    bool has_resid,
    uint32_t max_cores,
    uint64_t l1_budget_bytes) {
    const uint32_t fp32_tile = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile = tile_size(tt::DataFormat::Bfp8_b);
    const bool has_epilogue = has_bias || has_gelu || has_resid;

    StreamingGridPlan best{};
    double best_score = std::numeric_limits<double>::infinity();

    // Candidate n_blocks with Nb = ceil(Nt / n_blocks) in [1, 8].
    std::set<uint32_t> n_block_cands;
    for (uint32_t nb_cand = 1; nb_cand <= std::min(Nt, 8u); ++nb_cand) {
        n_block_cands.insert(tt::div_up(Nt, nb_cand));
    }
    const uint32_t n_scan_limit = std::min(Nt, max_cores);
    for (uint32_t ng_n = 1; ng_n <= n_scan_limit; ++ng_n) {
        if (tt::div_up(Nt, ng_n) <= 8u) {
            n_block_cands.insert(ng_n);
        }
    }

    for (uint32_t n_blocks : n_block_cands) {
        const uint32_t Nb = tt::div_up(Nt, n_blocks);
        if (Nb > 8u) {
            continue;
        }

        // Collect candidate m_blocks balancing 1-wave/multi-wave core fill against L1-resident Mb.
        std::set<uint32_t> m_block_cands;
        const uint32_t bn = total_batches * n_blocks;
        const uint32_t max_1wave = std::max(1u, max_cores / bn);
        m_block_cands.insert(std::min(Mt, max_1wave));
        for (uint32_t waves : {2u, 3u, 4u}) {
            m_block_cands.insert(std::min(Mt, std::max(1u, (waves * max_cores) / bn)));
        }
        for (uint32_t mb_target : {32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 2u, 1u}) {
            const uint32_t mb_cnt = std::min(Mt, tt::div_up(Mt, mb_target));
            m_block_cands.insert(mb_cnt);
            if (bn * mb_cnt > max_cores && max_1wave > 1) {
                const uint32_t aligned = std::min(Mt, tt::round_up(mb_cnt, max_1wave));
                m_block_cands.insert(aligned);
            }
        }
        m_block_cands.insert(Mt);

        for (uint32_t m_blocks : m_block_cands) {
            const uint32_t Mb = tt::div_up(Mt, m_blocks);

            // Pick the largest Kb that fits within L1 budget.
            uint32_t best_kb = 0;
            bool best_need_acc = false;
            bool best_direct_l1_acc = false;

            for (uint32_t cand : {16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u}) {
                const uint32_t kb = std::min(cand, Kt);
                const bool need_acc = (Kt > kb);
                // When !need_acc and has_epilogue, epilogue uses DEST 4..7 for bias/resid so Nb must be <= 4.
                if (!need_acc && has_epilogue && Nb > 4u) {
                    continue;
                }
                const bool direct_l1_acc = (need_acc && !has_epilogue);

                uint64_t bytes = 0;
                bytes += 2ULL * kb * fp32_tile;                                // cb_a
                bytes += 2ULL * NB * kb * Nb * bf16_tile;                      // cb_w (double-buffered)
                bytes += uint64_t(NA) * kb * bfp8_tile;                        // cb_s
                bytes += 4ULL * bfp8_tile;                                     // cb_q
                if (direct_l1_acc) {
                    bytes += uint64_t(Mb) * Nb * fp32_tile;                    // cb_o (single-slot L1-acc)
                } else {
                    bytes += 2ULL * Nb * fp32_tile;                            // cb_o (row double-buffered)
                    if (need_acc) {
                        bytes += uint64_t(Mb) * Nb * fp32_tile;                // cb_acc (single-slot L1-acc)
                    }
                }
                if (has_bias) {
                    bytes += uint64_t(Nb) * fp32_tile;                         // cb_b_raw
                    if (bias_is_1row) {
                        bytes += uint64_t(Nb) * fp32_tile;                     // cb_b_bcast
                    }
                }
                if (has_resid) {
                    bytes += 2ULL * Nb * fp32_tile;                            // cb_re
                }

                if (bytes <= l1_budget_bytes) {
                    best_kb = kb;
                    best_need_acc = need_acc;
                    best_direct_l1_acc = direct_l1_acc;
                    break;
                }
            }

            if (best_kb == 0) {
                continue;
            }

            const uint32_t total_blocks = total_batches * m_blocks * n_blocks;
            const uint32_t max_blocks_per_core = tt::div_up(total_blocks, max_cores);

            // Roofline cost model (ns-proportional on Blackhole @ 1.35 GHz, ~380 GB/s sustained DRAM):
            const double mm_cycles = double(max_blocks_per_core) * double(Mb) * double(Kt) * double(P) *
                                     (16.0 * double(Nb) + 14.0);
            const double slice_cycles = double(max_blocks_per_core) * double(Mb) * double(Kt) * double(NA) * 45.0;
            const double k_iter_cycles =
                double(max_blocks_per_core) * double(Mb) * double(tt::div_up(Kt, best_kb)) * 60.0;
            const double compute_ns = (mm_cycles + slice_cycles + k_iter_cycles) / 1.35;

            const double dram_b_ns =
                (double(total_batches) * double(m_blocks) * double(NB) * double(Kt) * double(Nt) * 2048.0) / 380.0;
            const double dram_a_ns =
                (double(total_batches) * double(n_blocks) * double(Mt) * double(Kt) * 4096.0) / 380.0;
            const double dram_ns = (dram_b_ns + dram_a_ns) * 0.65;

            const double score = std::max(compute_ns, dram_ns) + 0.15 * std::min(compute_ns, dram_ns);
            if (!best.feasible || score < best_score - 1e-6) {
                best.feasible = true;
                best.m_blocks = m_blocks;
                best.n_blocks = n_blocks;
                best.Mb = Mb;
                best.Nb = Nb;
                best.Kb = best_kb;
                best.need_acc = best_need_acc;
                best.direct_l1_acc = best_direct_l1_acc;
                best_score = score;
            }
        }
    }

    TT_FATAL(best.feasible, "OzakiMatmulStreamingProgramFactory could not find a feasible L1 tiling plan");
    return best;
}

}  // namespace

OzakiMatmulStreamingProgramFactory::cached_program_t OzakiMatmulStreamingProgramFactory::create(
    const OzakiMatmulParams& operation_attributes,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& a = tensor_args.input_tensor;
    const auto& b = tensor_args.weight_sliced_tensor;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool has_resid = tensor_args.residual_tensor.has_value();
    const bool has_gelu = (operation_attributes.activation == OzakiActivation::GELU);
    const bool has_epilogue = has_bias || has_gelu || has_resid;
    const bool bias_is_1row =
        has_bias &&
        (tensor_args.bias_tensor->logical_shape().rank() == 1 || tensor_args.bias_tensor->logical_shape()[-2] == 1);

    const auto batch_info = compute_broadcast_batch_info(a.logical_shape(), b.logical_shape());
    const auto bias_strides =
        has_bias ? compute_bias_broadcast_strides(tensor_args.bias_tensor->logical_shape(), batch_info)
                 : std::array<uint32_t, kMaxBatchDims>{0, 0, 0, 0};

    const uint32_t Mt = tt::div_up(a.logical_shape()[-2], TILE_HEIGHT);
    const uint32_t Kt = tt::div_up(a.logical_shape()[-1], TILE_WIDTH);
    const uint32_t Nt = tt::div_up(b.logical_shape()[-1], TILE_WIDTH);

    const uint32_t NA = operation_attributes.num_slices_a;
    const uint32_t NB = operation_attributes.num_slices_b;
    const auto pairs = make_ozaki_pairs(NA, NB, operation_attributes.max_bit_sum, kDefaultBitsA, kDefaultBitsB);
    const uint32_t P = static_cast<uint32_t>(pairs.size());

    const auto all_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const uint32_t max_cores = static_cast<uint32_t>(all_cores.size());

    auto* device = a.device();
    const uint64_t avail_l1 =
        device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint64_t l1_budget = std::min<uint64_t>(1'260'000ULL, avail_l1 > 65536ULL ? (avail_l1 - 65536ULL) : avail_l1);

    const auto plan = plan_streaming_grid(
        batch_info.total_batches,
        Mt,
        Kt,
        Nt,
        NA,
        NB,
        P,
        has_bias,
        bias_is_1row,
        has_gelu,
        has_resid,
        max_cores,
        l1_budget);

    const uint32_t Mb = plan.Mb;
    const uint32_t Nb = plan.Nb;
    const uint32_t Kb = plan.Kb;
    const uint32_t m_blocks = plan.m_blocks;
    const uint32_t n_blocks = plan.n_blocks;
    const bool need_acc = plan.need_acc;
    const bool direct_l1_acc = plan.direct_l1_acc;

    const uint32_t total_blocks = batch_info.total_batches * m_blocks * n_blocks;
    const uint32_t num_active = std::min(max_cores, total_blocks);

    const uint32_t fp32_tile = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile = tile_size(tt::DataFormat::Bfp8_b);

    std::vector<CoreCoord> active_cores(all_cores.begin(), all_cores.begin() + num_active);
    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(active_cores.size());
    for (const auto& c : active_cores) {
        active_ranges.emplace_back(c, c);
    }
    CoreRangeSet active_core_set(active_ranges);

    auto make_cb = [&](uint32_t idx, uint32_t num_pages, uint32_t page_bytes, tt::DataFormat df) {
        CircularBufferConfig cfg(num_pages * page_bytes, {{idx, df}});
        cfg.set_page_size(idx, page_bytes);
        CreateCircularBuffer(program, active_core_set, cfg);
    };

    make_cb(0, 2 * Kb, fp32_tile, tt::DataFormat::Float32);               // cb_a
    make_cb(1, 2 * NB * Kb * Nb, bf16_tile, tt::DataFormat::Float16_b);   // cb_w
    make_cb(2, NA * Kb, bfp8_tile, tt::DataFormat::Bfp8_b);               // cb_s
    make_cb(12, 4, bfp8_tile, tt::DataFormat::Bfp8_b);                    // cb_q
    if (direct_l1_acc) {
        make_cb(16, Mb * Nb, fp32_tile, tt::DataFormat::Float32);         // cb_o (single-slot hardware L1-acc)
    } else {
        make_cb(16, 2 * Nb, fp32_tile, tt::DataFormat::Float32);          // cb_o
        if (need_acc) {
            make_cb(14, Mb * Nb, fp32_tile, tt::DataFormat::Float32);     // cb_acc (single-slot hardware L1-acc)
        }
    }
    if (has_bias) {
        make_cb(3, Nb, fp32_tile, tt::DataFormat::Float32);               // cb_b_raw
        if (bias_is_1row) {
            make_cb(4, Nb, fp32_tile, tt::DataFormat::Float32);           // cb_b_bcast
        }
    }
    if (has_resid) {
        make_cb(10, 2 * Nb, fp32_tile, tt::DataFormat::Float32);          // cb_re
    }

    std::map<std::string, std::string> defines = {
        {"HAS_BIAS", has_bias ? "1" : "0"},
        {"BIAS_IS_1ROW", bias_is_1row ? "1" : "0"},
        {"HAS_GELU", has_gelu ? "1" : "0"},
        {"HAS_RESID", has_resid ? "1" : "0"},
        {"HAS_EPILOGUE", has_epilogue ? "1" : "0"},
        {"NEED_ACC", need_acc ? "1" : "0"},
        {"DIRECT_L1_ACC", direct_l1_acc ? "1" : "0"},
    };

    const auto& out_bdims = batch_info.out_dims;

    // Reader kernel (NCRISC / NOC0): streams B weight slices continuously into double-buffered cb_w.
    std::vector<uint32_t> reader_ct = {
        Mt,
        Kt,
        Nt,
        Mb,
        Kb,
        Nb,
        NB,
        m_blocks,
        n_blocks,
        out_bdims[0],
        out_bdims[1],
        out_bdims[2],
        out_bdims[3],
        batch_info.b_strides[0],
        batch_info.b_strides[1],
        batch_info.b_strides[2],
        batch_info.b_strides[3],
    };
    TensorAccessorArgs(*b.buffer()).append_to(reader_ct);
    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_stream_reader.cpp",
        active_core_set,
        ReaderDataMovementConfig(reader_ct, defines));

    // Writer kernel (BRISC / NOC1): streams A (+ optional bias/residual) in parallel with B, and writes O to DRAM.
    std::vector<uint32_t> writer_ct = {
        Mt,
        Kt,
        Nt,
        Mb,
        Kb,
        Nb,
        m_blocks,
        n_blocks,
        out_bdims[0],
        out_bdims[1],
        out_bdims[2],
        out_bdims[3],
        batch_info.a_strides[0],
        batch_info.a_strides[1],
        batch_info.a_strides[2],
        batch_info.a_strides[3],
        bias_strides[0],
        bias_strides[1],
        bias_strides[2],
        bias_strides[3],
    };
    TensorAccessorArgs(*a.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_ct);
    if (has_bias) {
        TensorAccessorArgs(*tensor_args.bias_tensor->buffer()).append_to(writer_ct);
    }
    if (has_resid) {
        TensorAccessorArgs(*tensor_args.residual_tensor->buffer()).append_to(writer_ct);
    }
    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_stream_writer.cpp",
        active_core_set,
        WriterDataMovementConfig(writer_ct, defines));

    // Compute kernel
    std::vector<uint32_t> compute_ct;
    compute_ct.reserve(11 + 64);
    compute_ct.push_back(Mt);
    compute_ct.push_back(Kt);
    compute_ct.push_back(Nt);
    compute_ct.push_back(Mb);
    compute_ct.push_back(Kb);
    compute_ct.push_back(Nb);
    compute_ct.push_back(P);
    compute_ct.push_back(NA);
    compute_ct.push_back(NB);
    compute_ct.push_back(m_blocks);
    compute_ct.push_back(n_blocks);
    for (uint32_t p = 0; p < 32; ++p) {
        compute_ct.push_back(p < P ? pairs[p].a_idx : 0u);
    }
    for (uint32_t p = 0; p < 32; ++p) {
        compute_ct.push_back(p < P ? pairs[p].b_idx : 0u);
    }
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;   // cb_a
    unpack_to_dest_mode[3] = UnpackToDestMode::UnpackToDestFp32;   // cb_b_raw
    unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;   // cb_b_bcast
    unpack_to_dest_mode[10] = UnpackToDestMode::UnpackToDestFp32;  // cb_re
    unpack_to_dest_mode[14] = UnpackToDestMode::UnpackToDestFp32;  // cb_acc

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_mm_stream_compute.cpp",
        active_core_set,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args = compute_ct,
            .defines = defines,
        });

    const uint32_t a_addr = a.buffer()->address();
    const uint32_t b_addr = b.buffer()->address();
    const uint32_t bi_addr = has_bias ? tensor_args.bias_tensor->buffer()->address() : 0u;
    const uint32_t re_addr = has_resid ? tensor_args.residual_tensor->buffer()->address() : 0u;
    const uint32_t o_addr = output_tensor.buffer()->address();

    const uint32_t base_blocks = total_blocks / num_active;
    const uint32_t extra_blocks = total_blocks % num_active;
    uint32_t block_cursor = 0;

    for (uint32_t c = 0; c < num_active; ++c) {
        const uint32_t nblk = base_blocks + (c < extra_blocks ? 1u : 0u);
        const auto& core = active_cores[c];
        SetRuntimeArgs(program, reader_kernel_id, core, {b_addr, block_cursor, nblk});
        SetRuntimeArgs(program, writer_kernel_id, core, {a_addr, o_addr, bi_addr, re_addr, block_cursor, nblk});
        SetRuntimeArgs(program, compute_kernel_id, core, {block_cursor, nblk});
        block_cursor += nblk;
    }

    return cached_program_t{
        std::move(program),
        shared_variables_t{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .active_cores = std::move(active_cores),
        }};
}

void OzakiMatmulStreamingProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiMatmulParams& /*operation_attributes*/,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;

    const uint32_t a_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t b_addr = tensor_args.weight_sliced_tensor.buffer()->address();
    const uint32_t bi_addr = tensor_args.bias_tensor.has_value() ? tensor_args.bias_tensor->buffer()->address() : 0u;
    const uint32_t re_addr =
        tensor_args.residual_tensor.has_value() ? tensor_args.residual_tensor->buffer()->address() : 0u;
    const uint32_t o_addr = output_tensor.buffer()->address();

    auto& reader_args_by_core = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.active_cores) {
        reader_args_by_core[core.x][core.y][0] = b_addr;
        auto& w = writer_args_by_core[core.x][core.y];
        w[0] = a_addr;
        w[1] = o_addr;
        w[2] = bi_addr;
        w[3] = re_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
