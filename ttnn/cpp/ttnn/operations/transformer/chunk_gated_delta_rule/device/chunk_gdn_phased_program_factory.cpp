// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factories for the phase-split chunk_gdn ops.
//   PREP: the state-independent per-chunk math. Every (head, chunk) pair is an independent
//         work-item (no cross-chunk dependency), so we fan the full BH*NC set of work-items
//         out across the ENTIRE compute grid — mirroring FLA's WY-prep Triton kernels, whose
//         launch grid spans (chunk-tile index, batch*head). This is the perf payoff of the
//         phase split: prep runs chunk-parallel across dozens of cores instead of 1 core/head.
//   SCAN: one Tensix core per (head, v-block) walks chunks sequentially carrying its slice of the
//         state S [K,Vtl] (inherently sequential in time — the recurrence forbids chunk-
//         parallelism). Each head's v-block cores form a 1xNV row rectangle; the v-block-0 core
//         multicasts the head's shared V-independent inputs to its siblings (see distribute_scan).

#include "chunk_gdn_phased.hpp"
#include "chunk_gdn_compute_config.hpp"
#include "kernels/dataflow/chunk_gdn_handoff.hpp"

#include <algorithm>
#include <bit>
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

namespace {

// Chunk-parallel work distribution for PREP: split `total` independent (head, chunk) work-items
// as evenly as possible across the compute grid. Work-item wi in [0,total) maps directly to the
// flat DRAM tile index used by every prep tensor ([BH, NC, ...] => wi = h*NC + c), so a core that
// is assigned a contiguous range [wi_start, wi_start+wi_count) reads/writes exactly those tiles —
// the DRAM result is byte-identical no matter how items are partitioned. The first `rem` cores get
// one extra item (ceil), the rest get floor; every used core gets >= 1 (since P <= total).
struct PrepWorkDist {
    std::vector<CoreCoord> cores;  // used cores, in assignment order
    std::vector<uint32_t> wi_start;
    std::vector<uint32_t> wi_count;
    CoreRangeSet core_set;  // all used cores (kernel placement + buffer alloc)
};

// `core_cap` bounds how many cores we may use (defaults to the whole grid). Perf A/B only:
// setting core_cap=BH reproduces the old "1 core/head, NC chunks serial" layout exactly (each
// head's NC work-items are contiguous, wi in [h*NC, h*NC+NC)), using the identical kernels.
PrepWorkDist distribute_prep(CoreCoord grid, uint32_t total, uint32_t core_cap) {
    const uint32_t max_cores = std::min<uint32_t>(grid.x * grid.y, core_cap);
    const uint32_t P = std::min(total, max_cores);
    TT_FATAL(P > 0, "prep work distribution needs >= 1 work-item (total={})", total);
    const uint32_t base = total / P;
    const uint32_t rem = total % P;  // first `rem` cores get base+1

    PrepWorkDist d;
    d.cores.reserve(P);
    d.wi_start.reserve(P);
    d.wi_count.reserve(P);
    std::set<CoreRange> crs;
    uint32_t off = 0;
    for (uint32_t i = 0; i < P; i++) {
        const CoreCoord core{i % grid.x, i / grid.x};  // row-major over the grid
        const uint32_t cnt = base + (i < rem ? 1u : 0u);
        d.cores.push_back(core);
        d.wi_start.push_back(off);
        d.wi_count.push_back(cnt);
        crs.insert(CoreRange{core, core});
        off += cnt;
    }
    d.core_set = CoreRangeSet{crs};
    return d;
}

// Value-parallel work distribution for SCAN. The chunk recurrence is sequential in TIME, but it
// factorizes EXACTLY over the value dimension: each V-block S[:, vb] evolves independently (every
// scan op — nkd@S, T_inv@diff, q_decay@S, intra@v_new, k_dec_t@v_new, S*dl — is column-wise in V,
// needing only the full-K shared per-chunk tensors + that block's own V-slice). This mirrors FLA's
// fwd_h/fwd_o launch grid over (i_v, i_bh) with a sequential loop over time. K is NOT split (v_new
// and o reduce over all K). We pick the finest V-blocking whose ROW-ALIGNED placement fits the
// grid: the largest NV | Vt with NV <= grid.x and BH <= (grid.x/NV)*grid.y — each head's NV cores
// must form a 1xNV row rectangle (the shared-input multicast targets it), so row-alignment can
// pick a smaller NV than the old flat BH*NV <= cores rule for some non-shipping BH values (same
// math, coarser V split). Each core runs one (head, v-block) => BH*NV independent scans.
struct ScanWorkDist {
    std::vector<CoreCoord> cores;
    std::vector<uint32_t> head;  // head index per core
    std::vector<uint32_t> vblk;  // v-block index per core
    uint32_t Vtl = 1;            // per-core v-block width (tiles) = Vt / NV
    uint32_t NV = 1;             // v-blocks per head
    CoreRangeSet core_set;
};

ScanWorkDist distribute_scan(CoreCoord grid, uint32_t BH, uint32_t Vt, bool force_serial) {
    const uint32_t ncores = grid.x * grid.y;
    TT_FATAL(BH <= ncores, "num_heads {} exceeds compute cores {}", BH, ncores);
    // force_serial (ChunkGdnPhasedProgramConfig::scan_serial, hashed into ChunkGdnScanParams) pins
    // NV=1 — full V on 1 core/head, the old layout — for perf A/B only.
    // Row-aligned placement: each head's NV v-block cores must form a 1xNV NoC RECTANGLE (the
    // shared-input multicast targets it), so the effective row width is padded down to a multiple
    // of NV — HPR = grid.x/NV heads per row, grid.x mod NV columns idle per used row. Feasibility
    // is therefore BH <= HPR*grid.y (not BH*NV <= ncores). NV==1 always satisfies (HPR = grid.x,
    // BH <= ncores asserted above). Per-core work is unchanged: one (head, v-block) each.
    uint32_t NV = 1;
    for (uint32_t cand = force_serial ? 1u : Vt; cand >= 1; cand--) {
        if (Vt % cand != 0 || cand > grid.x) {
            continue;  // cand > grid.x would give 0 heads per row
        }
        const uint32_t hpr = grid.x / cand;
        if (BH <= hpr * grid.y) {
            NV = cand;
            break;
        }
    }
    ScanWorkDist d;
    d.NV = NV;
    d.Vtl = Vt / NV;
    const uint32_t HPR = grid.x / NV;  // heads per row
    const uint32_t total = BH * NV;
    d.cores.reserve(total);
    d.head.reserve(total);
    d.vblk.reserve(total);
    std::set<CoreRange> crs;
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t h = i / NV;  // heads' v-blocks grouped contiguously (index i = h*NV + v)
        const uint32_t v = i % NV;
        const CoreCoord core{(h % HPR) * NV + v, h / HPR};  // never crosses a grid row
        d.cores.push_back(core);
        d.head.push_back(h);
        d.vblk.push_back(v);
        crs.insert(CoreRange{core, core});
    }
    d.core_set = CoreRangeSet{crs};
    return d;
}

// One fp32 (or `fmt`) dataflow buffer of n_tiles tiles, bound at `producer` and `consumer` under `name` (the kernels'
// accessor name). Every fp32 buffer a compute kernel reads unpacks through SrcA/B, as the kernels expect.
void add_gdn_dfb(
    ProgramSpec& spec,
    ComputeHardwareConfig& compute_hw,
    const KernelSpec& compute,
    const char* name,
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
}

}  // namespace

// ---------------------------------------------------------------------------
// PREP
// ---------------------------------------------------------------------------
ttnn::device_operation::ProgramArtifacts ChunkGdnPrepProgramFactory::create_program_artifacts(
    const ChunkGdnPrepParams& attrs, const ChunkGdnPrepInputs& in, std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;

    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kc = Kt * Ct;
    // two items of output capacity: the writer's DRAM drain of item i does not gate item i+1
    constexpr uint32_t kPrepOutBuf = 2;
    // Scratch, sized to what prep_chunk holds. The compute kernel pushes blocks of one size per buffer and the packer
    // and unpacker address a block without wrapping inside it, so each capacity is that block size: scr1 carries
    // decay_row (Ct); kdec k_dec (ck); scr2 the WY inverse's tmpT (1); scr3 negN (cc) and the qk-norm's diagonal
    // tile (Ct <= cc). supd/stmp hold the normalized q/k (ck) or, at Ct == 2, one diagonal inverse each;
    // S/final_s/s2/s3 are invert_block's single-tile private scratch A..D; ointer its tmpN and the Ct == 2
    // off-diagonal block; dl carries the one dl*I tile. Prep holds no [K,V] state, so nothing here is kv-sized.
    const uint32_t scr1_tiles = Ct, scr2_tiles = 1, scr3_tiles = cc, kdec_tiles = ck, qk_tiles = ck, one_tile = 1;

    const tt::DataFormat df_io = tt::DataFormat::Float16_b;  // bf16 q/k/v

    auto* device = in.q.device();
    // Fan the BH*NC independent (head, chunk) prep work-items across the whole grid.
    // prep_serial (ChunkGdnPhasedProgramConfig, hashed) caps to BH cores — the old 1-core/head
    // layout — for perf A/B only.
    const uint32_t total_work = BH * NC;
    const uint32_t core_cap = attrs.prep_serial ? BH : ~0u;
    const auto dist = distribute_prep(device->compute_with_storage_grid_size(), total_work, core_cap);
    const uint32_t n_used = static_cast<uint32_t>(dist.cores.size());

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName Q{"q"}, K{"k"}, V{"v"}, G{"g"}, BETA{"beta"};
    // Outputs, in output order: v_beta, nkd, q_decay, intra, k_dec_t, dl, t_inv.
    const char* out_names[7] = {"v_beta", "nkd", "q_decay", "intra", "k_dec_t", "dl", "t_inv"};
    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";

    ProgramSpec spec;
    spec.name = "chunk_gdn_prep";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = Q, .spec = in.q.tensor_spec()},
        TensorParameter{.unique_id = K, .spec = in.k.tensor_spec()},
        TensorParameter{.unique_id = V, .spec = in.v.tensor_spec()},
        TensorParameter{.unique_id = G, .spec = in.g.tensor_spec()},
        TensorParameter{.unique_id = BETA, .spec = in.beta.tensor_spec()},
    };
    for (uint32_t i = 0; i < 7; i++) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = TensorParamName{out_names[i]}, .spec = outputs[i].tensor_spec()});
    }

    const KernelSpec::CompileTimeArgs ct_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}};
    KernelSpec reader{
        .unique_id = READER,
        .source = kdir + "dataflow/reader_chunk_gdn_prep.cpp",
        // The prep program's binaries sit within a few hundred bytes of the kernel-config buffer once the watcher
        // is compiled in; the reader and writer are not on the critical path (prep is compute-bound), so build
        // them for size.
        .compiler_options = {.opt_level = KernelBuildOptLevel::Os},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = Q, .accessor_name = "q"},
                TensorBinding{.tensor_parameter_name = K, .accessor_name = "k"},
                TensorBinding{.tensor_parameter_name = V, .accessor_name = "v"},
                TensorBinding{.tensor_parameter_name = G, .accessor_name = "g"},
                TensorBinding{.tensor_parameter_name = BETA, .accessor_name = "beta"},
            },
        .compile_time_args = ct_args,
        .runtime_arg_schema =
            {.runtime_arg_names = {"wi_start", "wi_count"}, .common_runtime_arg_names = {"NC", "HV", "Hk", "T"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    // OPT-A: 1 => read that tensor flat token-major.
    reader.compile_time_args.emplace("v_flat", attrs.v_flat ? 1u : 0u);
    reader.compile_time_args.emplace("qk_flat", attrs.qk_flat ? 1u : 0u);

    KernelSpec writer{
        .unique_id = WRITER,
        .source = kdir + "dataflow/writer_chunk_gdn_prep.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::Os},
        .compile_time_args = ct_args,
        .runtime_arg_schema = {.runtime_arg_names = {"wi_start", "wi_count"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    for (const char* name : out_names) {
        writer.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = TensorParamName{name}, .accessor_name = name});
    }

    // The in-kernel q/k L2-norm (OPT-B): QK_NORM, and scale/eps as fp32 bit patterns. QK_NORM is only
    // enabled for Ct==1 (attrs.qk_norm gated on chunk_size==32).
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kdir + "compute/chunk_gdn_prep.cpp",
        .compiler_options =
            {.defines = gdn_prep_defines(attrs.tinv, false /*hoist_reconfig*/), .opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = ct_args,
        .runtime_arg_schema = {.runtime_arg_names = {"n_items"}},
        .hw_config = ComputeHardwareConfig{},
    };
    compute.compile_time_args.emplace("QK_NORM", attrs.qk_norm ? 1u : 0u);
    compute.compile_time_args.emplace("SCALE_BITS", std::bit_cast<uint32_t>(attrs.scale));
    compute.compile_time_args.emplace("EPS_BITS", std::bit_cast<uint32_t>(1e-6f));
    ComputeHardwareConfig compute_hw = gdn_compute_hw_config(attrs.compute_kernel_config);

    // The buffers in the kernels' plan order (the mono op's, which the prep and scan kernels share).
    auto add = [&](const char* name,
                   uint32_t n_tiles,
                   KernelSpec& producer,
                   KernelSpec& consumer,
                   tt::DataFormat fmt = tt::DataFormat::Float32) {
        add_gdn_dfb(spec, compute_hw, compute, name, n_tiles, producer, consumer, fmt);
    };
    add("q", ck, reader, compute, df_io);
    add("k", ck, reader, compute, df_io);
    add("v", cv, reader, compute, df_io);
    add("g", Ct, reader, compute);
    add("beta", Ct, reader, compute);
    add("eye", cc, reader, compute);
    add("tril", cc, reader, compute);
    add("ones", cc, reader, compute);
    add("S", one_tile, compute, compute);  // invert_block scratch A
    add("decay", Ct, compute, compute);
    add("decay_exp", Ct, compute, compute);
    add("decayfac", Ct + 1, compute, compute);  // + the dl = exp(g_sum) column tile
    add("lmask", cc, compute, compute);
    add("Tinv", cc * kPrepOutBuf, compute, writer);
    add("vbeta", cv * kPrepOutBuf, compute, writer);
    add("kbeta", ck, compute, compute);
    add("kdec", kdec_tiles, compute, compute);
    add("mask", gdn_handoff::kMaskTiles, reader, compute);  // the three WY quadrant masks
    add("nkd", ck * kPrepOutBuf, compute, writer);
    add("qdecay", ck * kPrepOutBuf, compute, writer);
    add("intra", cc * kPrepOutBuf, compute, writer);
    add("s2", one_tile, compute, compute);  // invert_block scratch C
    add("dl", one_tile * kPrepOutBuf, compute, writer);
    add("ointer", one_tile, compute, compute);  // invert_block's tmpN; Ct == 2: the off-diagonal inverse block
    add("kdec_t", kc * kPrepOutBuf, compute, writer);
    add("supd", qk_tiles, compute, compute);
    add("stmp", qk_tiles, compute, compute);
    add("final_s", one_tile, compute, compute);  // invert_block scratch B
    add("scr1", scr1_tiles, compute, compute);
    add("scr2", scr2_tiles, compute, compute);
    add("scr3", scr3_tiles, compute, compute);
    add("s3", one_tile, compute, compute);  // invert_block scratch D
    compute.hw_config = std::move(compute_hw);

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));
    spec.work_units.push_back(
        WorkUnitSpec{.name = "chunk_gdn_prep", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = dist.core_set});

    // Each used core processes its contiguous slice [wi_start, wi_start+wi_count) of the BH*NC
    // work-items. wi is the flat DRAM tile index (h*NC + c); the reader derives (head, chunk) from it.
    // NC, HV, Hk serve the reader's flat branches and the gate reads, T the gates' source.
    const uint32_t T = in.g.logical_shape()[1];
    KernelRunArgs reader_args{
        .kernel = READER, .common_runtime_arg_values = {{"NC", NC}, {"HV", attrs.HV}, {"Hk", attrs.Hk}, {"T", T}}};
    KernelRunArgs writer_args{.kernel = WRITER};
    KernelRunArgs compute_args{.kernel = COMPUTE};
    for (uint32_t i = 0; i < n_used; i++) {
        const CoreCoord& core = dist.cores[i];
        reader_args.runtime_arg_values["wi_start"][core] = dist.wi_start[i];
        reader_args.runtime_arg_values["wi_count"][core] = dist.wi_count[i];
        writer_args.runtime_arg_values["wi_start"][core] = dist.wi_start[i];
        writer_args.runtime_arg_values["wi_count"][core] = dist.wi_count[i];
        compute_args.runtime_arg_values["n_items"][core] = dist.wi_count[i];
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_args), std::move(writer_args), std::move(compute_args)};
    run_args.tensor_args = {
        {Q, in.q.mesh_tensor()},
        {K, in.k.mesh_tensor()},
        {V, in.v.mesh_tensor()},
        {G, in.g.mesh_tensor()},
        {BETA, in.beta.mesh_tensor()},
    };
    for (uint32_t i = 0; i < 7; i++) {
        run_args.tensor_args.emplace(TensorParamName{out_names[i]}, outputs[i].mesh_tensor());
    }
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

// ---------------------------------------------------------------------------
// SCAN
// ---------------------------------------------------------------------------
ttnn::device_operation::ProgramArtifacts ChunkGdnScanProgramFactory::create_program_artifacts(
    const ChunkGdnScanParams& attrs, const ChunkGdnScanInputs& in, std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt_full = attrs.val_dim / TILE_WIDTH;

    // o output is fp32 (matches the scan op's compute_output_specs; a bf16 o degraded full-model
    // quality and was removed). The out buffer's format must match, else the writer strides wrong.
    const tt::DataFormat df_io = tt::DataFormat::Float32;

    auto* device = in.v_beta.device();
    // Value-parallel fan-out: each core runs one (head, v-block) sequential scan.
    const auto sdist = distribute_scan(device->compute_with_storage_grid_size(), BH, Vt_full, attrs.force_serial);
    const CoreRangeSet& cores = sdist.core_set;
    const uint32_t Vt = sdist.Vtl;  // per-core V-block width; buffers/compute use this
    const uint32_t n_used = static_cast<uint32_t>(sdist.cores.size());

    // V-independent tensors (nkd, q_decay, intra, k_dec_t, T_inv, dl) are read in FULL; only the
    // V-dependent buffers (v_beta/state/out/scratch) shrink to the per-core V-block width Vt(=Vtl).
    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kv = Kt * Vt, kc = Kt * Ct;

    // Per-head multicast of the shared V-independent inputs (nkd, q_decay, intra, k_dec_t, dl,
    // t_inv): the head's v-block-0 core (leftmost of its 1xNV row rectangle) reads them from DRAM
    // once and multicasts into the sibling cores' buffers — the siblings would otherwise re-read
    // identical DRAM pages (NV-fold read amplification). Needs NV >= 2 to have anyone to share
    // with; NV == 1 keeps the plain reader on every core (bit-exact either way). The sender writes
    // each group into the same entries of the siblings' buffers at its own buffer's address: one
    // buffer spec over all the scan cores has one address on all of them.
    const bool do_mcast = attrs.use_mcast && sdist.NV > 1;
    CoreRangeSet sender_set, receiver_set;
    if (do_mcast) {
        std::set<CoreRange> s_crs, r_crs;
        for (uint32_t i = 0; i < n_used; i++) {
            (sdist.vblk[i] == 0 ? s_crs : r_crs).insert(CoreRange{sdist.cores[i], sdist.cores[i]});
        }
        sender_set = CoreRangeSet{s_crs};
        receiver_set = CoreRangeSet{r_crs};
    }

    const KernelSpecName READER{"reader"};
    const KernelSpecName RECEIVER{"receiver"};  // only when do_mcast
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const SemaphoreSpecName READY{"ready"};
    const SemaphoreSpecName VALID_SEM{"valid"};
    // Inputs in input order, then the outputs.
    const char* in_names[8] = {"v_beta", "nkd", "q_decay", "intra", "k_dec_t", "dl", "t_inv", "initial_state"};
    const Tensor* in_tensors[8] = {
        &in.v_beta, &in.nkd, &in.q_decay, &in.intra, &in.k_dec_t, &in.dl, &in.t_inv, &in.initial_state};
    const TensorParamName O{"o"}, FINAL_STATE{"final_state"};
    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";

    ProgramSpec spec;
    spec.name = "chunk_gdn_scan";
    for (uint32_t i = 0; i < 8; i++) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = TensorParamName{in_names[i]}, .spec = in_tensors[i]->tensor_spec()});
    }
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = O, .spec = outputs[0].tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = FINAL_STATE, .spec = outputs[1].tensor_spec()});

    // Vt is the per-core V-block width, Vt_full the full V (the readers'/writer's V-slice row stride).
    const KernelSpec::CompileTimeArgs ct_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}, {"Vt_full", Vt_full}};
    auto bind_tensors = [&](KernelSpec& k, std::initializer_list<uint32_t> which) {
        for (const uint32_t i : which) {
            k.tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = TensorParamName{in_names[i]}, .accessor_name = in_names[i]});
        }
    };

    // Plain reader (no mcast) or mcast sender — the full accessor set either way.
    KernelSpec reader{
        .unique_id = READER,
        .source = kdir + "dataflow/reader_chunk_gdn_scan.cpp",
        .compile_time_args = ct_args,
        .runtime_arg_schema = {.runtime_arg_names = {"h", "vb"}, .common_runtime_arg_names = {"NC"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    bind_tensors(reader, {0, 1, 2, 3, 4, 5, 6, 7});
    // Mcast receivers read only their private V-sliced tensors (v_beta, s0) from DRAM; the shared
    // block arrives over the NoC.
    KernelSpec receiver{
        .unique_id = RECEIVER,
        .source = kdir + "dataflow/reader_chunk_gdn_scan.cpp",
        .compiler_options = {.defines = {{"GDN_MCAST_RECEIVER", "1"}}},
        .compile_time_args = ct_args,
        .runtime_arg_schema =
            {.runtime_arg_names = {"h", "vb", "sender_x", "sender_y"}, .common_runtime_arg_names = {"NC"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    bind_tensors(receiver, {0, 7});
    if (do_mcast) {
        reader.compiler_options.defines.emplace("GDN_MCAST_SENDER", "1");
        reader.runtime_arg_schema.runtime_arg_names = {"h", "vb", "rcv_x0", "rcv_y0", "rcv_x1", "rcv_y1"};
        reader.runtime_arg_schema.common_runtime_arg_names = {"NC", "num_dests"};
        // Handshake semaphores on all scan cores: ready (receivers inc the sender's copy once per chunk after
        // reserving; returns to 0 every chunk) and valid (the sender multicasts VALID from its own copy after the
        // data multicasts). Dispatch zeroes both on every launch.
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = READY, .target_nodes = cores.merge_ranges()});
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = VALID_SEM, .target_nodes = cores.merge_ranges()});
        for (KernelSpec* k : {&reader, &receiver}) {
            k->semaphore_bindings.push_back(SemaphoreBinding{.semaphore_spec_name = READY, .accessor_name = "ready"});
            k->semaphore_bindings.push_back(
                SemaphoreBinding{.semaphore_spec_name = VALID_SEM, .accessor_name = "valid"});
        }
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source = kdir + "dataflow/writer_chunk_gdn_scan.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = O, .accessor_name = "o"},
                TensorBinding{.tensor_parameter_name = FINAL_STATE, .accessor_name = "final_state"},
            },
        .compile_time_args = ct_args,
        .runtime_arg_schema = {.runtime_arg_names = {"h", "vb"}, .common_runtime_arg_names = {"NC", "out_row_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kdir + "compute/chunk_gdn_scan.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}},
        .runtime_arg_schema = {.common_runtime_arg_names = {"NC"}},
        .hw_config = ComputeHardwareConfig{},
    };
    ComputeHardwareConfig compute_hw = gdn_compute_hw_config(attrs.compute_kernel_config);

    // Per-chunk inputs (streamed from DRAM, single-buffered: the phased path is the fixed reference for the fused
    // A/Bs), the state (S is reader-produced for chunk 0; s2/s3 are the compute's ping-pong), the outputs, the
    // scratch and the reader-written identity tile (scan_step's I @ v_beta). The reader and, with mcast, the
    // receiver kernel produce the inputs on their own cores.
    auto add = [&](const char* name,
                   uint32_t n_tiles,
                   bool from_reader,
                   KernelSpec& consumer,
                   tt::DataFormat fmt = tt::DataFormat::Float32) {
        add_gdn_dfb(spec, compute_hw, compute, name, n_tiles, from_reader ? reader : compute, consumer, fmt);
        if (from_reader && do_mcast) {
            receiver.dfb_bindings.push_back(reader.dfb_bindings.back());
        }
    };
    add("vbeta", cv, true, compute);
    add("nkd", ck, true, compute);
    add("qdecay", ck, true, compute);
    add("intra", cc, true, compute);
    add("kdec_t", kc, true, compute);
    add("dl", 1, true, compute);
    add("Tinv", cc, true, compute);
    add("S", kv, true, compute);
    add("s2", kv, false, compute);
    add("s3", kv, false, compute);
    add("out", cv * 2, false, writer, df_io);
    add("final_s", kv, false, writer);
    add("vnew", cv, false, compute);
    add("ointer", cv, false, compute);
    add("eye", 1, true, compute);
    compute.hw_config = std::move(compute_hw);

    spec.kernels.push_back(std::move(reader));
    if (do_mcast) {
        spec.kernels.push_back(std::move(receiver));
        spec.work_units.push_back(WorkUnitSpec{
            .name = "chunk_gdn_scan_senders", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = sender_set});
        spec.work_units.push_back(WorkUnitSpec{
            .name = "chunk_gdn_scan_receivers", .kernels = {RECEIVER, WRITER, COMPUTE}, .target_nodes = receiver_set});
    } else {
        spec.work_units.push_back(
            WorkUnitSpec{.name = "chunk_gdn_scan", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = cores});
    }
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));

    KernelRunArgs reader_args{.kernel = READER, .common_runtime_arg_values = {{"NC", NC}}};
    KernelRunArgs receiver_args{.kernel = RECEIVER, .common_runtime_arg_values = {{"NC", NC}}};
    KernelRunArgs writer_args{.kernel = WRITER, .common_runtime_arg_values = {{"NC", NC}, {"out_row_offset", 0u}}};
    if (do_mcast) {
        reader_args.common_runtime_arg_values.emplace("num_dests", sdist.NV - 1);
    }
    for (uint32_t i = 0; i < n_used; i++) {
        const CoreCoord& core = sdist.cores[i];
        const uint32_t h = sdist.head[i];
        const uint32_t vb = sdist.vblk[i];
        auto& args = (do_mcast && vb != 0) ? receiver_args : reader_args;
        args.runtime_arg_values["h"][core] = h;
        args.runtime_arg_values["vb"][core] = vb;
        if (do_mcast && vb == 0) {
            // Sender. Its receivers are the 1x(NV-1) rectangle immediately to its right (the
            // row-aligned placement guarantees cores[i+1 .. i+NV-1] are this head's remaining
            // v-blocks on the same row). Rectangle in VIRTUAL worker coords; the reader kernel
            // runs on NOC_0, whose mcast orientation is top-left -> bottom-right, so the coords go UNSWAPPED.
            const CoreCoord rcv_start = device->worker_core_from_logical_core(sdist.cores[i + 1]);
            const CoreCoord rcv_end = device->worker_core_from_logical_core(sdist.cores[i + sdist.NV - 1]);
            args.runtime_arg_values["rcv_x0"][core] = static_cast<uint32_t>(rcv_start.x);
            args.runtime_arg_values["rcv_y0"][core] = static_cast<uint32_t>(rcv_start.y);
            args.runtime_arg_values["rcv_x1"][core] = static_cast<uint32_t>(rcv_end.x);
            args.runtime_arg_values["rcv_y1"][core] = static_cast<uint32_t>(rcv_end.y);
        } else if (do_mcast) {
            // Receiver: the sender's coords for the ready inc.
            const CoreCoord snd = device->worker_core_from_logical_core(sdist.cores[i - vb]);
            args.runtime_arg_values["sender_x"][core] = static_cast<uint32_t>(snd.x);
            args.runtime_arg_values["sender_y"][core] = static_cast<uint32_t>(snd.y);
        }
        writer_args.runtime_arg_values["h"][core] = h;
        writer_args.runtime_arg_values["vb"][core] = vb;
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_args),
        std::move(writer_args),
        KernelRunArgs{.kernel = COMPUTE, .common_runtime_arg_values = {{"NC", NC}}},
    };
    if (do_mcast) {
        run_args.kernel_run_args.push_back(std::move(receiver_args));
    }
    for (uint32_t i = 0; i < 8; i++) {
        run_args.tensor_args.emplace(TensorParamName{in_names[i]}, in_tensors[i]->mesh_tensor());
    }
    run_args.tensor_args.emplace(O, outputs[0].mesh_tensor());
    run_args.tensor_args.emplace(FINAL_STATE, outputs[1].mesh_tensor());
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
