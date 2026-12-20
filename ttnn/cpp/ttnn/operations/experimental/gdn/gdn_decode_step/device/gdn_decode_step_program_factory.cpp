// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "ttnn/operations/experimental/gdn/gdn_decode_step/device/gdn_decode_step_program_factory.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

#include "ttnn/operations/experimental/kda/factory/kda_factory_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::experimental::prim {

namespace m2 = tt::tt_metal;

namespace {
uint32_t float_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(float));
    return b;
}

struct Dfb {
    std::string name;
    uint32_t tiles;
    tt::DataFormat fmt;
};

constexpr const char* kDir = "ttnn/cpp/ttnn/operations/experimental/gdn/gdn_decode_step/device/kernels/";
}  // namespace

ttnn::device_operation::ProgramArtifacts GdnDecodeStepProgramFactory::create_program_artifacts(
    const GdnDecodeStepParams& a, const GdnDecodeStepInputs& in, Tensor& output_tensor) {
    const auto& qkv = in.qkv.mesh_tensor();
    const auto& beta = in.beta.mesh_tensor();
    const auto& g = in.g.mesh_tensor();
    const auto& state = in.state.mesh_tensor();
    const auto& weight = in.weight.mesh_tensor();
    const auto& hist = in.conv_hist->mesh_tensor();  // validated: present
    const auto& taps = in.conv_taps->mesh_tensor();
    const auto& output = output_tensor.mesh_tensor();
    const auto& device = qkv.device();
    const bool paged = in.state_page_idx.has_value();

    const uint32_t Kt = a.key_dim / TILE_WIDTH;
    const uint32_t Vt = a.value_dim / TILE_WIDTH;
    const uint32_t KV = Kt * Vt;
    const uint32_t R = a.householder_steps;
    const uint32_t Ct = (1 + R) * Kt + R * Vt;
    const uint32_t Nv = a.num_value_heads;
    const uint32_t Nk = a.num_key_heads;

    const auto grid = device.compute_with_storage_grid_size();
    const uint32_t num_cores_avail = grid.x * grid.y;
    // work items: (head, user group) with the smallest even group size (1 for B = 1) that fits the grid -> B=32: 12
    // heads x 8 groups of 4 users on 96 cores.
    const uint32_t B = static_cast<uint32_t>(in.qkv.logical_shape()[-2]);
    uint32_t gs = (B == 1) ? 1u : 2u;
    while (Nv * ((B + gs - 1) / gs) > num_cores_avail) {
        gs += 2;
    }
    const uint32_t ugroups = (B + gs - 1) / gs;
    const uint32_t num_items = Nv * ugroups;
    TT_FATAL(
        num_items <= num_cores_avail, "gdn_decode_step: {} work items exceed {} cores", num_items, num_cores_avail);
    auto dist = kda_factory_detail::distribute_prep(grid, num_items, num_items);  // one item per core
    const auto& cores = dist.core_set;

    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::TensorParamName QKV{"qkv"};
    const m2::TensorParamName BETA{"beta"};
    const m2::TensorParamName G{"g"};
    const m2::TensorParamName STATE{"state"};
    const m2::TensorParamName WEIGHT{"weight"};
    const m2::TensorParamName OUT{"out"};
    const m2::TensorParamName HIST{"hist"};
    const m2::TensorParamName TAPS{"taps"};
    const m2::TensorParamName PIDX{"state_page_idx"};
    const m2::TensorParamName STATE2{"state_pool2"};
    const m2::TensorParamName HIST2{"conv_hist_pool2"};
    const bool state2 = in.state_pool2.has_value();  // validated: only with state_page_idx
    const bool hist2 = in.conv_hist_pool2.has_value();

    const auto fp32 = tt::DataFormat::Float32;
    const auto bf16 = tt::DataFormat::Float16_b;
    const auto in_fmt = datatype_to_dataformat_converter(in.qkv.dtype());
    const auto out_fmt = datatype_to_dataformat_converter(a.output_dtype);
    const uint32_t tmp_tiles = Kt * Vt;

    // ---- dataflow buffers: {name, tiles, format}; producer/consumer roles listed per kernel below
    // produced by reader, consumed by compute
    std::vector<Dfb> reader_out = {
        {"hist", 3, bf16},
        {"taps", 4, bf16},
        {"cur", 1, bf16},
        {"sel", Ct, bf16},
        {"z_in", Vt, in_fmt},
        {"a_s", R, fp32},
        {"b_s", 1, fp32},
        {"dtb_s", 1, fp32},
        {"nea_s", 1, fp32}};
    const std::vector<Dfb> common_in = {
        {"state_in", KV, fp32},
        {"w_in", Vt, bf16},
        {"scaler", 1, fp32},
        {"eps_l2", 1, bf16},
        {"eps_norm", 1, bf16},
        {"mask", 1, bf16}};
    for (const auto& d : common_in) {
        reader_out.push_back(d);
    }
    std::vector<Dfb> compute_local = {
        {"tmp", tmp_tiles, fp32},
        {"stats", 1, fp32},
        {"scratch", 1, fp32},
        {"inv", 1, fp32},
        {"qn", Kt, fp32},
        {"kn", Kt, fp32},
        {"vm", Vt, fp32},
        {"dec", 1, fp32},
        {"hd", KV, fp32},
        {"vread", Vt, fp32},
        {"delta", Vt, fp32},
        {"kt", Kt, fp32},
        {"outer", KV, fp32},
        {"hn", KV, fp32},
        {"o", Vt, fp32},
        {"on", Vt, fp32}};
    for (const auto& d : std::vector<Dfb>{
             {"conv_p", 1, fp32},
             {"out_acc", Vt, fp32},
             {"acc2", Vt, fp32},
             {"qc", Kt, fp32},
             {"kc", R * Kt, fp32},
             {"vc", R * Vt, fp32},
             {"beta_t", 1, fp32},
             {"zs", Vt, fp32}}) {
        compute_local.push_back(d);
    }
    // fp32_state (fast only): exact-fp32 state decay/add on the SFPU (see GdnDecodeStepParams::fp32_state)
    const bool fp32_state = a.fp32_state && a.fast_mode && R == 1;  // R>1 uses the standard recurrent-state path
    if (fp32_state) {
        // exact-fp32 copy of hd for the SFPU state add (KV tiles = 64 KB)
        compute_local.push_back({"hd32", KV, fp32});
    }
    const std::vector<Dfb> compute_out = {{"hnew", KV, fp32}, {"out", Vt, out_fmt}};
    const std::vector<Dfb> writer_local = {{"wshift", 4, bf16}};

    m2::Group<m2::DataflowBufferSpec> dfbs;
    std::vector<Dfb> all;
    const std::vector<const std::vector<Dfb>*> groups = {&reader_out, &compute_local, &compute_out, &writer_local};
    for (const auto* v : groups) {
        for (const auto& d : *v) {
            all.push_back(d);
            dfbs.push_back(m2::DataflowBufferSpec{
                .unique_id = m2::DFBSpecName{d.name},
                .entry_size = tt::tile_size(d.fmt),
                .num_entries = d.tiles,
                .data_format_metadata = d.fmt,
            });
        }
    }
    // paged: each data movement kernel keeps its own copy of its head's two state_page_idx pages (state, conv_hist).
    // The entry is the aligned page size, so the whole DRAM page slot is read in one aligned transfer.
    const uint32_t pidx_entry = paged ? in.state_page_idx->buffer()->aligned_page_size() : 0u;
    if (paged) {
        for (const char* name : {"pidx_r", "pidx_w"}) {
            dfbs.push_back(m2::DataflowBufferSpec{
                .unique_id = m2::DFBSpecName{name},
                .entry_size = pidx_entry,
                .num_entries = 2,
                .data_format_metadata = tt::DataFormat::UInt32,
            });
        }
    }
    // Program compile also fails on an overflow, but without the sizes that cause it.
    uint64_t dfb_bytes = 0;
    for (const auto& d : dfbs) {
        dfb_bytes += static_cast<uint64_t>(d.entry_size) * d.num_entries;
    }
    const uint64_t l1_budget = ttnn::operations::core::available_program_l1_capacity(&device);
    TT_FATAL(
        dfb_bytes <= l1_budget,
        "gdn_decode_step: dataflow buffers need {} B per core but only {} B of L1 are available (key_dim={}, "
        "value_dim={}, fast_mode={}, fp32_state={}, paged={})",
        dfb_bytes,
        l1_budget,
        a.key_dim,
        a.value_dim,
        a.fast_mode,
        fp32_state,
        paged);
    using EP = m2::DFBEndpointType;
    auto bind = [](const std::string& name, EP type) { return m2::DFBBinding{m2::DFBSpecName{name}, name, type}; };

    // ---- reader
    m2::KernelSpec reader{
        .unique_id = READER,
        .source = std::string(kDir) + (a.fast_mode ? "dataflow/reader_gdn_decode_step_conv_fast.cpp"
                                                   : "dataflow/reader_gdn_decode_step_conv.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::Os},  // code size (kernel config buffer)
        .runtime_arg_schema = {.runtime_arg_names = {"head", "u0", "nu"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    for (const auto& d : reader_out) {
        reader.dfb_bindings.push_back(bind(d.name, EP::PRODUCER));
    }
    reader.tensor_bindings = {
        m2::TensorBinding{QKV, "qkv"},
        m2::TensorBinding{BETA, "dtb"},
        m2::TensorBinding{G, "nea"},
        m2::TensorBinding{STATE, "state"},
        m2::TensorBinding{WEIGHT, "weight"},
        m2::TensorBinding{HIST, "hist"},
        m2::TensorBinding{TAPS, "taps"}};
    reader.compile_time_args = {
        {"Kt", Kt},
        {"Vt", Vt},
        {"R", R},
        {"Nk", Nk},
        {"Nv", Nv},
        {"z_tile0", ((1 + R) * Nk * Kt * TILE_WIDTH + R * Nv * Vt * TILE_WIDTH) / TILE_WIDTH},
        {"ab_page", a.qkvz_dim / TILE_WIDTH},
        {"dtb_fp32", in.beta.dtype() == DataType::FLOAT32 ? 1u : 0u},
        {"nea_fp32", in.g.dtype() == DataType::FLOAT32 ? 1u : 0u},
        {"per_head_norm", in.weight.logical_volume() == Nv * a.value_dim ? 1u : 0u},
        {"l2_eps_bits", float_bits(a.l2_epsilon)},
        {"norm_eps_bits", float_bits(a.norm_epsilon)}};

    // ---- writer
    m2::KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kDir) + "dataflow/writer_gdn_decode_step_conv.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::Os},  // code size (kernel config buffer)
        .dfb_bindings = {bind("hnew", EP::CONSUMER), bind("out", EP::CONSUMER)},
        .tensor_bindings =
            {m2::TensorBinding{STATE, "state_out"},
             m2::TensorBinding{OUT, "out"},
             m2::TensorBinding{QKV, "qkv_w"},
             m2::TensorBinding{HIST, "hist_w"}},
        .compile_time_args = {{"Kt", Kt}, {"Vt", Vt}, {"R", R}, {"Nk", Nk}, {"Nv", Nv}},
        .runtime_arg_schema = {.runtime_arg_names = {"head", "u0", "nu"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    for (const auto& d : writer_local) {
        writer.dfb_bindings.push_back(bind(d.name, EP::PRODUCER));
        writer.dfb_bindings.push_back(bind(d.name, EP::CONSUMER));
    }

    if (paged) {
        reader.dfb_bindings.push_back(bind("pidx_r", EP::PRODUCER));
        reader.dfb_bindings.push_back(bind("pidx_r", EP::CONSUMER));
        reader.tensor_bindings.push_back(m2::TensorBinding{PIDX, "pidx"});
        reader.compiler_options.defines.emplace("GDN_STATE_PAGE_IDX", "1");
        writer.dfb_bindings.push_back(bind("pidx_w", EP::PRODUCER));
        writer.dfb_bindings.push_back(bind("pidx_w", EP::CONSUMER));
        writer.tensor_bindings.push_back(m2::TensorBinding{PIDX, "pidx"});
        writer.compiler_options.defines.emplace("GDN_STATE_PAGE_IDX", "1");
        // page counts of the two index spaces (both pools), for the kernels' page_run_in_one_pool checks
        const auto state_pages =
            std::to_string(in.state.buffer()->num_pages() + (state2 ? in.state_pool2->buffer()->num_pages() : 0));
        const auto hist_pages = std::to_string(
            in.conv_hist->buffer()->num_pages() + (hist2 ? in.conv_hist_pool2->buffer()->num_pages() : 0));
        for (auto* kernel : {&reader, &writer}) {
            kernel->compiler_options.defines.emplace("GDN_STATE_PAGES", state_pages);
            kernel->compiler_options.defines.emplace("GDN_HIST_PAGES", hist_pages);
        }
    }
    // second pools: the define carries the first pool's page count, where the second pool's pages start in the index
    if (state2) {
        const auto pages_a = std::to_string(in.state.buffer()->num_pages());
        reader.tensor_bindings.push_back(m2::TensorBinding{STATE2, "state2"});
        reader.compiler_options.defines.emplace("GDN_STATE_POOL2", pages_a);
        writer.tensor_bindings.push_back(m2::TensorBinding{STATE2, "state2_out"});
        writer.compiler_options.defines.emplace("GDN_STATE_POOL2", pages_a);
    }
    if (hist2) {
        const auto pages_a = std::to_string(in.conv_hist->buffer()->num_pages());
        reader.tensor_bindings.push_back(m2::TensorBinding{HIST2, "hist2"});
        reader.compiler_options.defines.emplace("GDN_HIST_POOL2", pages_a);
        writer.tensor_bindings.push_back(m2::TensorBinding{HIST2, "hist2_w"});
        writer.compiler_options.defines.emplace("GDN_HIST_POOL2", pages_a);
    }

    // ---- compute
    auto compute_hw = ttnn::to_compute_hardware_config(a.compute_kernel_config);
    auto& unpack_modes = compute_hw.unpack_modes;
    // fp32_state: keep the recurrent-state update (decay multiply, state add) in full fp32 on the SFPU. These DFBs
    // are only read through copy_tile into DST (UnpackToDest = exact fp32, no SrcA truncation).
    for (const auto& d : all) {
        if (d.fmt == fp32) {
            const bool to_dest =
                fp32_state && (d.name == "state_in" || d.name == "b_s" || d.name == "hd32" || d.name == "outer");
            unpack_modes[m2::DFBSpecName{d.name}] = to_dest ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc;
        }
    }
    m2::KernelSpec compute{
        .unique_id = COMPUTE,
        .source = std::string(kDir) +
                  (a.fast_mode ? "compute/gdn_decode_step_conv_fast.cpp" : "compute/gdn_decode_step_conv.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args =
            {{"Kt", Kt},
             {"Vt", Vt},
             {"R", R},
             {"scale_bits", float_bits(a.scale)},
             {"inv_dv_bits", float_bits(1.0f / static_cast<float>(a.value_dim))}},
        .runtime_arg_schema = {.runtime_arg_names = {"nu"}},
        .hw_config = std::move(compute_hw),
    };
    if (fp32_state) {
        // the hd32 DFB only exists then; the kernel guards its references with #if GDN_FP32_STATE
        compute.compiler_options.defines.emplace("GDN_FP32_STATE", "1");
    }
    for (const auto& d : reader_out) {
        compute.dfb_bindings.push_back(bind(d.name, EP::CONSUMER));
    }
    for (const auto& d : compute_local) {
        compute.dfb_bindings.push_back(bind(d.name, EP::PRODUCER));
        compute.dfb_bindings.push_back(bind(d.name, EP::CONSUMER));
    }
    for (const auto& d : compute_out) {
        compute.dfb_bindings.push_back(bind(d.name, EP::PRODUCER));
    }

    // ---- runtime args
    m2::KernelRunArgs reader_args{.kernel = READER};
    m2::KernelRunArgs writer_args{.kernel = WRITER};
    m2::KernelRunArgs compute_args{.kernel = COMPUTE};
    for (uint32_t i = 0; i < dist.cores.size(); ++i) {
        const auto& core = dist.cores[i];
        const uint32_t item = dist.wi_start[i];  // one item per core
        const uint32_t head = item / ugroups;
        const uint32_t g = item % ugroups;
        const uint32_t u0 = g * gs;
        const uint32_t nu = std::min(gs, B - u0);
        m2::AddRuntimeArgsForNode(reader_args.runtime_arg_values, core, {{"head", head}, {"u0", u0}, {"nu", nu}});
        m2::AddRuntimeArgsForNode(writer_args.runtime_arg_values, core, {{"head", head}, {"u0", u0}, {"nu", nu}});
        m2::AddRuntimeArgsForNode(compute_args.runtime_arg_values, core, {{"nu", nu}});
    }

    // ---- tensor parameters
    m2::Group<m2::TensorParameter> tensor_parameters = {
        m2::TensorParameter{.unique_id = QKV, .spec = qkv.tensor_spec()},
        m2::TensorParameter{.unique_id = BETA, .spec = beta.tensor_spec()},
        m2::TensorParameter{.unique_id = G, .spec = g.tensor_spec()},
        m2::TensorParameter{.unique_id = STATE, .spec = state.tensor_spec()},
        m2::TensorParameter{.unique_id = WEIGHT, .spec = weight.tensor_spec()},
        m2::TensorParameter{.unique_id = OUT, .spec = output.tensor_spec()},
        m2::TensorParameter{.unique_id = HIST, .spec = hist.tensor_spec()},
        m2::TensorParameter{.unique_id = TAPS, .spec = taps.tensor_spec()}};
    m2::ProgramRunArgs run_args;
    run_args.tensor_args = {
        {QKV, qkv}, {BETA, beta}, {G, g}, {STATE, state}, {WEIGHT, weight}, {OUT, output}, {HIST, hist}, {TAPS, taps}};
    if (paged) {
        tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = PIDX, .spec = in.state_page_idx->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(PIDX, in.state_page_idx->mesh_tensor());
    }
    if (state2) {
        tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = STATE2, .spec = in.state_pool2->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(STATE2, in.state_pool2->mesh_tensor());
    }
    if (hist2) {
        tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = HIST2, .spec = in.conv_hist_pool2->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(HIST2, in.conv_hist_pool2->mesh_tensor());
    }

    m2::ProgramSpec spec{
        .name = "gdn_decode_step",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = std::move(dfbs),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {m2::WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = cores}},
    };
    run_args.kernel_run_args.push_back(std::move(reader_args));
    run_args.kernel_run_args.push_back(std::move(writer_args));
    run_args.kernel_run_args.push_back(std::move(compute_args));
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
