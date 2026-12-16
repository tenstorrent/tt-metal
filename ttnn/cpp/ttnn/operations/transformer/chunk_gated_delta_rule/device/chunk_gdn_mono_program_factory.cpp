// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The Mono program factory of the chunk_gated_delta_rule device op (chunk_gdn_device_operation.hpp).
// Parallelism: one Tensix core per (B*HV) head; each core loops over NC chunks
// holding the recurrent state S [K,V] on-core. All math is in the compute kernel,
// derived from flash-linear-attention `naive_chunk_gated_delta_rule`.

#include "chunk_gdn_device_operation.hpp"
#include "chunk_gdn_compute_config.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts ChunkGdnMonoProgramFactory::create_program_artifacts(
    const ChunkGdnParams& attrs, const ChunkGdnInputs& in, std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;

    const uint32_t cc = Ct * Ct;
    const uint32_t ck = Ct * Kt;
    const uint32_t cv = Ct * Vt;
    const uint32_t kv = Kt * Vt;
    const uint32_t kc = Kt * Ct;
    const uint32_t scr = std::max({cc, ck, cv, kv, kc});

    // GPU-style mixed precision: q/k/v and the output o are bf16; the recurrent state, gate/decay,
    // masks, WY-inverse and all scratch stay fp32 (numerically sensitive). Matches FLA's Triton dtypes.
    const tt::DataFormat df_io = tt::DataFormat::Float16_b;  // bf16 for q/k/v/out

    auto* device = in.q.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t grid_y = grid.y;
    TT_FATAL(BH <= grid.x * grid_y, "num_heads {} exceeds compute cores {}", BH, grid.x * grid_y);

    std::vector<CoreCoord> head_cores(BH);
    std::set<CoreRange> core_set;
    for (uint32_t h = 0; h < BH; h++) {
        head_cores[h] = CoreCoord{h / grid_y, h % grid_y};
        core_set.insert(CoreRange{head_cores[h], head_cores[h]});
    }
    const CoreRangeSet cores{core_set};

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName Q{"q"};
    const TensorParamName K{"k"};
    const TensorParamName V{"v"};
    const TensorParamName G{"g"};
    const TensorParamName BETA{"beta"};
    const TensorParamName EYE_C{"eye_c"};
    const TensorParamName TRIL_C{"tril_c"};
    const TensorParamName ONES_C{"ones_c"};
    const TensorParamName S0{"initial_state"};
    const TensorParamName O{"o"};
    const TensorParamName FINAL_STATE{"final_state"};
    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";

    ProgramSpec spec;
    spec.name = "chunk_gdn_mono";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = Q, .spec = in.q.tensor_spec()},
        TensorParameter{.unique_id = K, .spec = in.k.tensor_spec()},
        TensorParameter{.unique_id = V, .spec = in.v.tensor_spec()},
        TensorParameter{.unique_id = G, .spec = in.g.tensor_spec()},
        TensorParameter{.unique_id = BETA, .spec = in.beta.tensor_spec()},
        TensorParameter{.unique_id = EYE_C, .spec = in.eye_c.tensor_spec()},
        TensorParameter{.unique_id = TRIL_C, .spec = in.tril_c.tensor_spec()},
        TensorParameter{.unique_id = ONES_C, .spec = in.ones_c.tensor_spec()},
        TensorParameter{.unique_id = S0, .spec = in.initial_state.tensor_spec()},
        TensorParameter{.unique_id = O, .spec = outputs[0].tensor_spec()},
        TensorParameter{.unique_id = FINAL_STATE, .spec = outputs[1].tensor_spec()},
    };

    KernelSpec reader{
        .unique_id = READER,
        .source = kdir + "dataflow/reader_chunk_gated_delta_rule.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = Q, .accessor_name = "q"},
                TensorBinding{.tensor_parameter_name = K, .accessor_name = "k"},
                TensorBinding{.tensor_parameter_name = V, .accessor_name = "v"},
                TensorBinding{.tensor_parameter_name = G, .accessor_name = "g"},
                TensorBinding{.tensor_parameter_name = BETA, .accessor_name = "beta"},
                TensorBinding{.tensor_parameter_name = EYE_C, .accessor_name = "eye_c"},
                TensorBinding{.tensor_parameter_name = TRIL_C, .accessor_name = "tril_c"},
                TensorBinding{.tensor_parameter_name = ONES_C, .accessor_name = "ones_c"},
                TensorBinding{.tensor_parameter_name = S0, .accessor_name = "initial_state"},
            },
        .compile_time_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}},
        .runtime_arg_schema = {.runtime_arg_names = {"h"}, .common_runtime_arg_names = {"NC", "HV", "T"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source = kdir + "dataflow/writer_chunk_gated_delta_rule.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = O, .accessor_name = "o"},
                TensorBinding{.tensor_parameter_name = FINAL_STATE, .accessor_name = "final_state"},
            },
        .compile_time_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}},
        .runtime_arg_schema = {.runtime_arg_names = {"h"}, .common_runtime_arg_names = {"NC"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    ComputeHardwareConfig compute_hw = gdn_compute_hw_config(attrs.compute_kernel_config);
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kdir + "compute/chunk_gated_delta_rule.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}},
        .runtime_arg_schema = {.common_runtime_arg_names = {"NC"}},
        .hw_config = ComputeHardwareConfig{},
    };

    // The kernels' buffer plan (fp32 unless noted), bound at `producer` and `consumer` (the compute for a
    // compute-internal buffer). Every fp32 buffer the compute reads unpacks through SrcA/B, as before.
    auto add_dfb = [&](const char* name,
                       uint32_t n_tiles,
                       KernelSpec& producer,
                       KernelSpec& consumer,
                       tt::DataFormat fmt = tt::DataFormat::Float32) {
        const DFBSpecName dfb_name{name};
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb_name,
            .entry_size = tt::tile_size(fmt),
            .num_entries = n_tiles,
            .data_format_metadata = fmt,
        });
        producer.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = dfb_name, .accessor_name = name, .endpoint_type = DFBEndpointType::PRODUCER});
        consumer.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = dfb_name, .accessor_name = name, .endpoint_type = DFBEndpointType::CONSUMER});
        if (&consumer == &compute && fmt == tt::DataFormat::Float32) {
            compute_hw.unpack_modes.insert({dfb_name, UnpackMode::UnpackToSrc});
        }
    };
    add_dfb("q", ck, reader, compute, df_io);
    add_dfb("k", ck, reader, compute, df_io);
    add_dfb("v", cv, reader, compute, df_io);
    add_dfb("g", Ct, reader, compute);
    add_dfb("beta", Ct, reader, compute);
    add_dfb("eye", cc, reader, compute);
    add_dfb("tril", cc, reader, compute);
    add_dfb("ones", cc, reader, compute);
    add_dfb("S", kv * 2, reader, compute);
    add_dfb("decay", Ct, compute, compute);
    add_dfb("decay_exp", Ct, compute, compute);
    add_dfb("decayfac", Ct, compute, compute);
    add_dfb("lmask", cc, compute, compute);
    add_dfb("Tinv", cc, compute, compute);
    add_dfb("vbeta", cv, compute, compute);
    add_dfb("kbeta", ck, compute, compute);
    add_dfb("out", cv * 2, compute, writer, df_io);
    add_dfb("u", cv, compute, compute);
    add_dfb("w", ck, compute, compute);
    add_dfb("qdecay", ck, compute, compute);
    add_dfb("intra", cc, compute, compute);
    add_dfb("s2", kv * 2, compute, compute);
    add_dfb("vnew", cv, compute, compute);
    add_dfb("ointer", cv, compute, compute);
    add_dfb("kdec_t", kc, compute, compute);
    add_dfb("supd", kv, compute, compute);
    add_dfb("stmp", kv, compute, compute);
    add_dfb("final_s", kv, compute, writer);
    add_dfb("scr1", scr, compute, compute);
    add_dfb("scr2", scr, compute, compute);
    add_dfb("scr3", scr, compute, compute);
    add_dfb("s3", kv * 2, compute, compute);
    compute.hw_config = std::move(compute_hw);

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));
    spec.work_units.push_back(
        WorkUnitSpec{.name = "chunk_gdn_mono", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = cores});

    // Per core only its head; the gates' source is value heads per batch row and tokens.
    const uint32_t HV = in.g.logical_shape()[2];
    const uint32_t T = in.g.logical_shape()[1];
    KernelRunArgs reader_args{.kernel = READER, .common_runtime_arg_values = {{"NC", NC}, {"HV", HV}, {"T", T}}};
    KernelRunArgs writer_args{.kernel = WRITER, .common_runtime_arg_values = {{"NC", NC}}};
    for (uint32_t h = 0; h < BH; h++) {
        reader_args.runtime_arg_values["h"][head_cores[h]] = h;
        writer_args.runtime_arg_values["h"][head_cores[h]] = h;
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_args),
        std::move(writer_args),
        KernelRunArgs{.kernel = COMPUTE, .common_runtime_arg_values = {{"NC", NC}}},
    };
    run_args.tensor_args = {
        {Q, in.q.mesh_tensor()},
        {K, in.k.mesh_tensor()},
        {V, in.v.mesh_tensor()},
        {G, in.g.mesh_tensor()},
        {BETA, in.beta.mesh_tensor()},
        {EYE_C, in.eye_c.mesh_tensor()},
        {TRIL_C, in.tril_c.mesh_tensor()},
        {ONES_C, in.ones_c.mesh_tensor()},
        {S0, in.initial_state.mesh_tensor()},
        {O, outputs[0].mesh_tensor()},
        {FINAL_STATE, outputs[1].mesh_tensor()},
    };
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
