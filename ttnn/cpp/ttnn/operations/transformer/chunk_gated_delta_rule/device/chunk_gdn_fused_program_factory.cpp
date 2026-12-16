// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for the fused prep→scan chunk_gdn op: ONE program, two disjoint core sets.
// PRODUCER cores (NP per head, or one pool of P serving every head) run {unchanged prep reader, unchanged
// prep compute, fused writer}; per head h, NV RECEIVER cores run {fused-receiver reader variant, unchanged
// scan compute, unchanged scan writer}. Receiver (h, v) is exactly the phased scan's V-block core — it carries the
// state slice S[:, v*Vtl : (v+1)*Vtl] and produces that V-slice of o — fed over the NoC instead of from DRAM. Each
// producer's writer hands the 7 computed intermediates of chunk c straight into the head's NV receivers' buffers: the
// six V-independent tensors as multicasts to the head's 1xNV row rectangle, v_beta as NV per-receiver slice writes —
// zero DRAM intermediates.
//
// Geometry (computed by fused_placement() in chunk_gdn_device_operation.cpp, which the host-side
// geometry tests check per grid). Placement 0 (row-major):
//   receivers  row-major from row 0: head h at row h / HPR, columns (h % HPR)*NV .. +NV-1, with
//              HPR = grid.x / NV heads per row  =>  feasible iff BH <= HPR * grid.y
//   producers  the remaining cores enumerated row-major from row 0 (the stranded columns of the
//              receiver rows first), the first BH*NP of them; producer p serves head p / NP as its
//              j = p % NP -th producer and owns that head's chunks c = j, j+NP, ...
// Placement 1 (row-local, the default whenever it fits): each head's NV receivers and NP producers
// share one row segment, producers east of receivers, so NOC_1's -x-then-y routes of different heads
// never share a link; heads that do not fit the rows go to the leftover columns as vertical blocks.
// Placement 2 (producer pool, attrs.np = the pool size P): the row-local map of NPH home producers per
// head for the largest NPH with BH*NPH <= P, plus P - BH*NPH EXTRA producers on the remaining cores.
// Which producer computes chunk c of head h, and each producer's item list, is the one formula of
// kernels/dataflow/chunk_gdn_fused_map.hpp, evaluated here and in the three dataflow kernels: the home
// producers take their head's chunks round-robin, the extras take the share num/den of every head's
// chunks chunk-major. Placements 0/1 are its NX = 0 case.
//
// Handshake (specification: chunk_gdn_handoff_protocol.md in this directory): receiver (h, v) reserves its 7 slots for
// chunk c, resets slot (c % nbuf)'s VALID flag, then atomically increments credit[h][c % nbuf] on the producer that
// owns chunk c. That producer sends only at credit[h][c % nbuf] == NV, resets the word, writes, waits for the write
// ACKS (a flush proves departure only), then sets VALID[c % nbuf] on the receivers. A receiver keeps nbuf-1 hand-offs
// in flight; the per-slot flags keep their VALIDs apart. The credit words, the VALID flags and the canaries are plain
// L1 words in the dl hand-off region behind its nbuf entries (gdn_handoff::kSync*), so they too have one address on
// every core; each producer zeroes its credit words at start and bumps the `init` semaphore on the receivers of every
// head it serves, which wait for all their distinct producers before their first credit.
//
// Hand-off addressing: the 7 hand-off regions (fused_handoff_tiles) are laid out in one SRAM arena that chunk_gdn
// reserves per call at one address on every core; a producer's prep output DFB and a receiver's scan input DFB sit at
// the same arena offset, so a producer addresses a receiver's slot from its own DFB's base. The receiver
// reserves/pushes each shared DFB exactly once per GLOBAL chunk c, so its slot for chunk c is
// base + (c % nbuf)*slot_bytes. v_beta's DFB is producer-sized (cv*nbuf tiles) on both sides while a receiver reserves
// only Ct*Vtl per chunk, so its ring has NV*nbuf slots and its slot for chunk c is
// base + ((c*Ct*Vtl) mod (cv*nbuf))*tile_bytes — the writer computes both from the global chunk index
// (writer_chunk_gdn_fused.cpp).
//
// Bit-exactness: the compute kernels and the math header are the phased path's and the seven intermediates are
// packed at the same buffer boundaries in fp32, so fused == phased bit for bit; any difference is plumbing.

#include "chunk_gdn_device_operation.hpp"
#include "chunk_gdn_compute_config.hpp"
#include "kernels/dataflow/chunk_gdn_fused_map.hpp"
#include "kernels/dataflow/chunk_gdn_handoff.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <numeric>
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

// Kickoff staggering (cycles at the 1.35 GHz core clock), keeping chunk 0's reads out of one burst: a producer
// whose first chunk is c waits c * kProducerKickoffStaggerCycles (chunk c is needed c receiver steps after
// chunk 0); receivers issue their first credits, then hold the initial-state read back by
// kReceiverKickoffWaitCycles.
constexpr uint32_t kProducerKickoffStaggerCycles = 4050;  // ~3 us
constexpr uint32_t kReceiverKickoffWaitCycles = 5400;     // ~4 us

// Kernel, tensor and semaphore names (a named namespace: a unity build shares the unnamed one with other factories).
namespace fused_names {
const KernelSpecName PREP_READER{"prep_reader"};
const KernelSpecName PREP_COMPUTE{"prep_compute"};
const KernelSpecName FUSED_WRITER{"fused_writer"};
const KernelSpecName RECEIVER_READER{"receiver_reader"};
const KernelSpecName SCAN_COMPUTE{"scan_compute"};
const KernelSpecName SCAN_WRITER{"scan_writer"};
const SemaphoreSpecName INIT{"init"};
const TensorParamName Q{"q"}, K{"k"}, V{"v"}, G{"g"}, BETA{"beta"};
const TensorParamName S0{"initial_state"}, O{"o"}, FINAL_STATE{"final_state"};
// The hand-off DFBs' accessor names on both sides, in FusedHandoff order, and the arena they are placed in.
constexpr std::array<const char*, kNumHandoffs> kHandoffDfbs = {
    "vbeta", "nkd", "qdecay", "intra", "kdec_t", "dl", "Tinv"};
const tt::tt_metal::experimental::SRAMArenaParamName HANDOFF_ARENA{"handoff"};
}  // namespace fused_names

// Every tensor binding, by name, for the cache miss and every hit: a preallocated output (o_out / final_state_out) is
// shared by the waves of a batch.
decltype(ProgramRunArgs::tensor_args) fused_tensor_args(const ChunkGdnInputs& in, std::vector<Tensor>& outputs) {
    using namespace fused_names;
    decltype(ProgramRunArgs::tensor_args) tensor_args = {
        {Q, in.q.mesh_tensor()},
        {K, in.k.mesh_tensor()},
        {V, in.v.mesh_tensor()},
        {G, in.g.mesh_tensor()},
        {BETA, in.beta.mesh_tensor()},
        {S0, in.initial_state.mesh_tensor()},
        {O, outputs[0].mesh_tensor()},
        {FINAL_STATE, outputs[1].mesh_tensor()},
    };
    return tensor_args;
}

// The run args that carry head_offset (the waves of one plan share the program): the producers' and the receivers'
// DRAM row of head 0, and the receivers' output row offset (head_offset when writing into the caller's full outputs).
std::vector<KernelRunArgs> fused_head_offset_args(const ChunkGdnParams& attrs, const ChunkGdnInputs& in) {
    using namespace fused_names;
    const uint32_t h0 = attrs.head_offset;
    return {
        KernelRunArgs{.kernel = PREP_READER, .common_runtime_arg_values = {{"head_offset", h0}}},
        KernelRunArgs{.kernel = RECEIVER_READER, .common_runtime_arg_values = {{"head_offset", h0}}},
        KernelRunArgs{
            .kernel = SCAN_WRITER, .common_runtime_arg_values = {{"out_row_offset", in.o_out.has_value() ? h0 : 0u}}},
    };
}

}  // namespace

ttnn::device_operation::ProgramArtifacts ChunkGdnFusedProgramFactory::create_program_artifacts(
    const ChunkGdnParams& attrs, const ChunkGdnInputs& in, std::vector<Tensor>& outputs) {
    using namespace fused_names;
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;  // full V (tiles): the producer's v_beta width

    const uint32_t NV = attrs.nv;  // receivers per head (validated: divides Vt, rectangles fit)
    TT_FATAL(NV >= 1 && Vt % NV == 0, "chunk_gdn_fused: nv={} must divide Vt={}", NV, Vt);
    const uint32_t Vtl = Vt / NV;  // per-receiver V-slice width (tiles)

    // Producer-side (full-V) tile counts — the phased prep factory's.
    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kc = Kt * Ct;
    // Prep scratch sizes, as in the phased prep factory (see the comment there). Each scratch buffer receives blocks
    // of one size, equal to its capacity: scr1 decay_row (Ct), kdec k_dec (ck), scr2 / ointer single tiles, scr3 cc.
    const uint32_t scr1_tiles = Ct, scr2_tiles = 1, scr3_tiles = cc, kdec_tiles = ck, qk_tiles = ck, one_tile = 1;
    // Receiver-side (V-sliced) tile counts — the phased scan factory's at Vt = Vtl.
    const uint32_t cvl = Ct * Vtl, kvl = Kt * Vtl;

    const tt::DataFormat df_qkv = tt::DataFormat::Float16_b;  // bf16 q/k/v (prep inputs)

    auto* device = in.q.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    // Placement is a pure function of (grid, BH, NV, np, placement), shared with the
    // nanobind geometry oracle so the host-side tests assert the core map this factory uses.
    const FusedPlacement layout = fused_placement(grid.x, grid.y, BH, NV, attrs.np, attrs.placement);
    const std::vector<CoreCoord>& rcv_cores = layout.receivers;
    const std::vector<CoreCoord>& prod_cores = layout.producers;
    const uint32_t P = static_cast<uint32_t>(prod_cores.size());  // producer cores
    // The producer map (chunk_gdn_fused_map.hpp): home producers per head, extras, the extras' share.
    const GdnFusedMap map{
        BH, NC, layout.home_per_head, P - BH * layout.home_per_head, attrs.pool_extra_num, attrs.pool_extra_den};

    // CoreRangeSet(Span<const CoreCoord>) merges the per-core coordinates into rectangles.
    const CoreRangeSet rcv_set(rcv_cores);
    const CoreRangeSet prod_set(prod_cores);

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";
    const uint32_t nbuf = attrs.nbuf;

    ProgramSpec spec;
    spec.name = "chunk_gdn_fused";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = Q, .spec = in.q.tensor_spec()},
        TensorParameter{.unique_id = K, .spec = in.k.tensor_spec()},
        TensorParameter{.unique_id = V, .spec = in.v.tensor_spec()},
        TensorParameter{.unique_id = G, .spec = in.g.tensor_spec()},
        TensorParameter{.unique_id = BETA, .spec = in.beta.tensor_spec()},
        TensorParameter{.unique_id = S0, .spec = in.initial_state.tensor_spec()},
        TensorParameter{.unique_id = O, .spec = outputs[0].tensor_spec()},
        TensorParameter{.unique_id = FINAL_STATE, .spec = outputs[1].tensor_spec()},
    };

    // ---- Producers: {prep reader, prep compute, fused writer}. The reader and compute are the phased prep's. ----
    const KernelSpec::CompileTimeArgs ct_prep = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vt}};
    KernelSpec prep_reader{
        .unique_id = PREP_READER,
        .source = kdir + "dataflow/reader_chunk_gdn_prep.cpp",
        // The fused producer variant: items from the shared producer map instead of a strided slice. Size-optimised
        // like the phased prep reader.
        .compiler_options = {.defines = {{"GDN_FUSED_PRODUCER", "1"}}, .opt_level = KernelBuildOptLevel::Os},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = Q, .accessor_name = "q"},
                TensorBinding{.tensor_parameter_name = K, .accessor_name = "k"},
                TensorBinding{.tensor_parameter_name = V, .accessor_name = "v"},
                TensorBinding{.tensor_parameter_name = G, .accessor_name = "g"},
                TensorBinding{.tensor_parameter_name = BETA, .accessor_name = "beta"},
            },
        .compile_time_args = ct_prep,
        .runtime_arg_schema =
            {.runtime_arg_names = {"p", "wi_count", "kickoff_wait_cycles"},
             .common_runtime_arg_names = {"NC", "HV", "Hk", "T", "BH", "NPH", "NX", "num", "den", "head_offset"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    prep_reader.compile_time_args.emplace("v_flat", attrs.v_flat ? 1u : 0u);
    prep_reader.compile_time_args.emplace("qk_flat", attrs.qk_flat ? 1u : 0u);

    KernelSpec prep_compute{
        .unique_id = PREP_COMPUTE,
        .source = kdir + "compute/chunk_gdn_prep.cpp",
        // Fused-only perf: hoisted WY-path reconfigs (see chunk_gdn_math.hpp kGdnHoistReconfig).
        .compiler_options =
            {.defines = gdn_prep_defines(attrs.tinv, true /*hoist_reconfig*/), .opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = ct_prep,
        .runtime_arg_schema = {.runtime_arg_names = {"n_items"}},
        .hw_config = ComputeHardwareConfig{},
    };
    prep_compute.compile_time_args.emplace("QK_NORM", attrs.qk_norm ? 1u : 0u);
    prep_compute.compile_time_args.emplace("SCALE_BITS", std::bit_cast<uint32_t>(attrs.scale));
    prep_compute.compile_time_args.emplace("EPS_BITS", std::bit_cast<uint32_t>(1e-6f));

    // The fused writer runs on the writer config's RISC/NoC (BRISC / NOC_1 on Blackhole). Its multicast rectangles
    // must be given in that NoC's own order: NOC_1 multicasts from the bottom-right to the top-left, so the (start,
    // end) pair is swapped there — the same idiom the device layer applies in Device::get_noc_multicast_encoding.
    // Coordinates themselves are virtual and identical on both NoCs.
    const DataMovementHardwareConfig writer_hw = ttnn::create_writer_datamovement_config();
    const bool writer_on_noc1 = writer_hw.config_1xx.has_value() && writer_hw.config_1xx->noc == NOC::NOC_1;
    // The protocol's run-time checks (handoff_checks) are a define on both hand-off kernels.
    KernelSpec::CompilerOptions::Defines handoff_defines;
    if (attrs.handoff_checks) {
        handoff_defines.emplace("GDN_HANDOFF_CHECKS", "1");
        if (attrs.handoff_fault != 0) {  // test-only fault injection, gdn_handoff::HandoffFault
            handoff_defines.emplace("GDN_HANDOFF_FAULT", std::to_string(attrs.handoff_fault));
        }
    }
    // Per head: the multicast rectangle word, then the NV receivers' coords, two per word.
    const uint32_t head_words = 1 + (NV + 1) / 2;
    const uint32_t mask_words = (BH + 31) / 32;
    KernelSpec fused_writer{
        .unique_id = FUSED_WRITER,
        .source = kdir + "dataflow/writer_chunk_gdn_fused.cpp",
        .compiler_options = {.defines = handoff_defines},
        .compile_time_args =
            {{"Ct", Ct},
             {"Kt", Kt},
             {"Vt", Vt},
             {"NBUF", nbuf},
             {"NV", NV},
             {"unicast", attrs.unicast ? 1u : 0u},
             {"posted", attrs.posted ? 1u : 0u}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"p", "n_items"},
             .common_runtime_arg_names = {"BH", "NC", "NPH", "NX", "num", "den"},
             .runtime_array_args = {ArrayArgDecl{.name = "head_mask", .size = mask_words}},
             .common_runtime_array_args = {ArrayArgDecl{.name = "heads", .size = BH * head_words}}},
        .hw_config = writer_hw,
    };

    // ---- Receivers: {fused-receiver reader, scan compute, scan writer}: the phased scan's at Vt = Vtl. ----
    const KernelSpec::CompileTimeArgs ct_scan = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vtl}, {"Vt_full", Vt}};
    KernelSpec::CompilerOptions::Defines receiver_defines = handoff_defines;
    receiver_defines.emplace("GDN_FUSED_RECEIVER", "1");
    KernelSpec receiver_reader{
        .unique_id = RECEIVER_READER,
        .source = kdir + "dataflow/reader_chunk_gdn_scan.cpp",
        .compiler_options = {.defines = std::move(receiver_defines)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = S0, .accessor_name = "initial_state"}},
        .compile_time_args = ct_scan,
        .runtime_arg_schema =
            {.runtime_arg_names = {"h", "vb", "N_INIT"},
             .common_runtime_arg_names = {"NC", "kickoff_wait_cycles", "BH", "NPH", "NX", "num", "den", "head_offset"},
             .common_runtime_array_args = {ArrayArgDecl{.name = "producers", .size = (P + 1) / 2}}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    receiver_reader.compile_time_args.emplace("NBUF", nbuf);
    KernelSpec scan_compute{
        .unique_id = SCAN_COMPUTE,
        .source = kdir + "compute/chunk_gdn_scan.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = {{"Ct", Ct}, {"Kt", Kt}, {"Vt", Vtl}},
        .runtime_arg_schema = {.common_runtime_arg_names = {"NC"}},
        .hw_config = ComputeHardwareConfig{},
    };
    KernelSpec scan_writer{
        .unique_id = SCAN_WRITER,
        .source = kdir + "dataflow/writer_chunk_gdn_scan.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = O, .accessor_name = "o"},
                TensorBinding{.tensor_parameter_name = FINAL_STATE, .accessor_name = "final_state"},
            },
        .compile_time_args = ct_scan,
        .runtime_arg_schema = {.runtime_arg_names = {"h", "vb"}, .common_runtime_arg_names = {"NC", "out_row_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // The init semaphore, producer -> receivers: "my credit words are zeroed"; a receiver waits for N_INIT, the
    // distinct producers serving its head. A semaphore because dispatch zeroes it on every launch, before any producer
    // bumps it.
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = INIT, .target_nodes = rcv_set});
    fused_writer.semaphore_bindings.push_back(SemaphoreBinding{.semaphore_spec_name = INIT, .accessor_name = "init"});
    receiver_reader.semaphore_bindings.push_back(
        SemaphoreBinding{.semaphore_spec_name = INIT, .accessor_name = "init"});

    // ---- Dataflow buffers. fp32 unless noted; every fp32 buffer a compute kernel reads unpacks through SrcA/B. ----
    ComputeHardwareConfig prep_hw = gdn_compute_hw_config(attrs.compute_kernel_config);
    ComputeHardwareConfig scan_hw = gdn_compute_hw_config(attrs.compute_kernel_config);
    auto add_dfb = [&](const std::string& name,
                       const char* accessor,
                       uint32_t n_tiles,
                       KernelSpec& producer,
                       KernelSpec& consumer,
                       tt::DataFormat fmt = tt::DataFormat::Float32,
                       std::optional<uint32_t> arena_offset = std::nullopt) {
        const DFBSpecName dfb_name{name};
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb_name,
            .entry_size = tt::tile_size(fmt),
            .num_entries = n_tiles,
            .data_format_metadata = fmt,
        });
        if (arena_offset.has_value()) {
            spec.dataflow_buffers.back().advanced_options.allocation_override =
                tt::tt_metal::experimental::SRAMArenaAllocation{.arena = HANDOFF_ARENA, .offset = *arena_offset};
        }
        producer.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = dfb_name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::PRODUCER});
        consumer.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = dfb_name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::CONSUMER});
        ComputeHardwareConfig* hw = nullptr;
        if (&consumer == &prep_compute) {
            hw = &prep_hw;
        } else if (&consumer == &scan_compute) {
            hw = &scan_hw;
        }
        if (hw != nullptr && fmt == tt::DataFormat::Float32) {
            hw->unpack_modes.insert({dfb_name, UnpackMode::UnpackToSrc});
        }
    };

    // (1) The 7 hand-off DFBs, fp32 at PRODUCER sizes (nbuf chunks deep): on the producers prep compute -> fused
    // writer, on the receivers the receiver reader -> scan compute, both at the region's offset in the hand-off arena.
    // The writer's explicit destination slots (global c % nbuf, and the v_beta ring) are computed against this depth.
    const std::array<uint32_t, kNumHandoffs> handoff_tiles = {cv, ck, ck, cc, kc, 1, cc};
    const auto region_tiles = fused_handoff_tiles(attrs);
    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    uint32_t arena_offset = 0;
    for (uint32_t t = 0; t < kNumHandoffs; t++) {
        const char* name = kHandoffDfbs[t];
        add_dfb(name, name, handoff_tiles[t] * nbuf, prep_compute, fused_writer, tt::DataFormat::Float32, arena_offset);
        add_dfb(
            std::string(name) + "_rx",
            name,
            handoff_tiles[t] * nbuf,
            receiver_reader,
            scan_compute,
            tt::DataFormat::Float32,
            arena_offset);
        arena_offset += region_tiles[t] * fp32_tile_bytes;
    }
    spec.advanced_options.sram_arena_parameters.push_back(tt::tt_metal::experimental::SRAMArenaParameter{
        .unique_id = HANDOFF_ARENA,
        .properties = tt::tt_metal::experimental::LockstepSRAMArenaProperties{.per_bank_size = arena_offset}});

    // (2) The prep DFBs on the producers — the phased prep factory's sizes. Producer input buffers are
    // double-buffered: the producer has no DRAM writes, so its reader prefetching item i+1's ~32KB while compute
    // works item i directly shortens the per-chunk critical path (the phased prep keeps 1 — there this prefetch
    // measured harmful in the write-bound regime; here the producer is math/latency-bound).
    add_dfb("q", "q", ck * 2, prep_reader, prep_compute, df_qkv);
    add_dfb("k", "k", ck * 2, prep_reader, prep_compute, df_qkv);
    add_dfb("v", "v", cv * 2, prep_reader, prep_compute, df_qkv);
    add_dfb("g", "g", Ct * 2, prep_reader, prep_compute);
    add_dfb("beta", "beta", Ct * 2, prep_reader, prep_compute);
    add_dfb("eye", "eye", cc, prep_reader, prep_compute);
    add_dfb("tril", "tril", cc, prep_reader, prep_compute);
    add_dfb("ones", "ones", cc, prep_reader, prep_compute);
    add_dfb("mask", "mask", gdn_handoff::kMaskTiles, prep_reader, prep_compute);  // the WY quadrant masks
    add_dfb("S", "S", one_tile, prep_compute, prep_compute);                      // invert_block scratch A
    add_dfb("decay", "decay", Ct, prep_compute, prep_compute);
    add_dfb("decay_exp", "decay_exp", Ct, prep_compute, prep_compute);
    add_dfb("decayfac", "decayfac", Ct + 1, prep_compute, prep_compute);  // + the dl = exp(g_sum) column tile
    add_dfb("lmask", "lmask", cc, prep_compute, prep_compute);
    add_dfb("kbeta", "kbeta", ck, prep_compute, prep_compute);
    add_dfb("kdec", "kdec", kdec_tiles, prep_compute, prep_compute);
    add_dfb("s2", "s2", one_tile, prep_compute, prep_compute);          // invert_block scratch C
    add_dfb("ointer", "ointer", one_tile, prep_compute, prep_compute);  // invert_block's tmpN; Ct == 2: off-diagonal
    add_dfb("supd", "supd", qk_tiles, prep_compute, prep_compute);
    add_dfb("stmp", "stmp", qk_tiles, prep_compute, prep_compute);
    add_dfb("final_s", "final_s", one_tile, prep_compute, prep_compute);  // invert_block scratch B
    add_dfb("scr1", "scr1", scr1_tiles, prep_compute, prep_compute);
    add_dfb("scr2", "scr2", scr2_tiles, prep_compute, prep_compute);
    add_dfb("scr3", "scr3", scr3_tiles, prep_compute, prep_compute);
    add_dfb("s3", "s3", one_tile, prep_compute, prep_compute);  // invert_block scratch D

    // (3) The remaining scan DFBs on the receivers, at the per-receiver V-slice width Vtl (exactly the phased scan
    // factory's sizes at Vt = Vtl). o is fp32 (see compute_output_specs).
    add_dfb("S_rx", "S", kvl, receiver_reader, scan_compute);
    add_dfb("vnew_rx", "vnew", cvl, scan_compute, scan_compute);
    add_dfb("out_rx", "out", cvl * 2, scan_compute, scan_writer);
    add_dfb("s2_rx", "s2", kvl, scan_compute, scan_compute);
    add_dfb("ointer_rx", "ointer", cvl, scan_compute, scan_compute);
    add_dfb("final_s_rx", "final_s", kvl, scan_compute, scan_writer);
    add_dfb("eye_rx", "eye", 1, receiver_reader, scan_compute);  // the reader-written identity tile
    add_dfb("s3_rx", "s3", kvl, scan_compute, scan_compute);
    prep_compute.hw_config = std::move(prep_hw);
    scan_compute.hw_config = std::move(scan_hw);

    // Virtual worker coords, packed x | y << 8 (Blackhole's virtual grid is below 256 on both axes).
    auto pack_xy = [&](const CoreCoord& logical) {
        const CoreCoord c = device->worker_core_from_logical_core(logical);
        TT_FATAL(c.x < 256 && c.y < 256, "chunk_gdn_fused: virtual core ({}, {}) does not pack into a byte", c.x, c.y);
        return static_cast<uint32_t>(c.x) | (static_cast<uint32_t>(c.y) << 8);
    };

    // The receiver reader's producer table: the P producers' coords, two per word (producer p in word p/2, high half
    // when p is odd). The fused writer's head table: per head, the multicast rectangle word (start x | start y << 8
    // | end x << 16 | end y << 24, ordered for the writer's NoC) then the NV receivers' coords, two per word.
    std::vector<uint32_t> producer_table((P + 1) / 2, 0);
    std::vector<uint32_t> head_table(BH * head_words, 0);
    for (uint32_t p = 0; p < P; p++) {
        producer_table[p / 2] |= pack_xy(prod_cores[p]) << (16 * (p % 2));
    }

    // Each producer's items from the shared map: count, first chunk (kickoff stagger), the heads it serves
    // (init bumps), and per head the distinct producers serving it (the receivers' N_INIT).
    std::vector<uint32_t> n_items(P), c_first(P, 0), head_mask(P * mask_words, 0), n_init(BH, 0);
    for (uint32_t p = 0; p < P; p++) {
        n_items[p] = gdn_fused_item_count(map, p);
        for (uint32_t n = 0; n < n_items[p]; n++) {
            const GdnFusedItem it = gdn_fused_item(map, p, n);
            TT_FATAL(
                it.h < BH && it.c < NC && gdn_fused_owner(map, it.h, it.c) == p,
                "chunk_gdn_fused: producer map inconsistent at producer {} item {} (head {}, chunk {})",
                p,
                n,
                it.h,
                it.c);
            if (n == 0) {
                c_first[p] = it.c;
            }
            uint32_t& mask = head_mask[p * mask_words + it.h / 32];
            if (((mask >> (it.h % 32)) & 1u) == 0) {
                mask |= 1u << (it.h % 32);
                n_init[it.h]++;
            }
        }
    }
    TT_FATAL(
        std::accumulate(n_items.begin(), n_items.end(), 0u) == BH * NC,
        "chunk_gdn_fused: the producer map does not cover the {} items exactly once",
        BH * NC);

    KernelRunArgs receiver_args{
        .kernel = RECEIVER_READER,
        .common_runtime_arg_values = {
            {"NC", NC},
            {"kickoff_wait_cycles", kReceiverKickoffWaitCycles},
            {"BH", BH},
            {"NPH", map.NPH},
            {"NX", map.NX},
            {"num", map.num},
            {"den", map.den},
            {"head_offset", attrs.head_offset}}};
    KernelRunArgs scan_writer_args{
        .kernel = SCAN_WRITER,
        .common_runtime_arg_values = {{"NC", NC}, {"out_row_offset", in.o_out.has_value() ? attrs.head_offset : 0u}}};
    for (uint32_t h = 0; h < BH; h++) {
        // Multicast rectangle = the receivers' bounding box (a 1xNV row in placement 0, an rw x rh block
        // for the leftover heads of placements 1/2). Density is checked in LOGICAL coords (no
        // other worker of the program inside); the virtual box may additionally span non-worker
        // columns (Blackhole's virtual grid skips the DRAM/ethernet columns: logical 7 -> virtual 10),
        // which the multicast tolerates — the row-major 1xNV row rectangles crossed that gap all along.
        CoreCoord l_tl = rcv_cores[h * NV], l_br = rcv_cores[h * NV];
        for (uint32_t v = 0; v < NV; v++) {
            const CoreCoord& c = rcv_cores[h * NV + v];
            l_tl = CoreCoord{std::min(l_tl.x, c.x), std::min(l_tl.y, c.y)};
            l_br = CoreCoord{std::max(l_br.x, c.x), std::max(l_br.y, c.y)};
        }
        TT_FATAL(
            (l_br.x - l_tl.x + 1) * (l_br.y - l_tl.y + 1) == NV,
            "chunk_gdn_fused: head {} receivers do not form a dense {}-core rectangle in logical coords",
            h,
            NV);
        const CoreCoord& l_start = writer_on_noc1 ? l_br : l_tl;  // NOC_1: bottom-right -> top-left
        const CoreCoord& l_end = writer_on_noc1 ? l_tl : l_br;
        head_table[h * head_words] = pack_xy(l_start) | (pack_xy(l_end) << 16);
        for (uint32_t v = 0; v < NV; v++) {
            head_table[h * head_words + 1 + v / 2] |= pack_xy(rcv_cores[h * NV + v]) << (16 * (v % 2));
        }
        // Receiver (h, v): its V-slice index and N_INIT (the distinct producers serving this head, each bumps
        // `init` once); the map, the kickoff hold and the producers' coords are common.
        for (uint32_t v = 0; v < NV; v++) {
            const CoreCoord& rc = rcv_cores[h * NV + v];
            receiver_args.runtime_arg_values["h"][rc] = h;
            receiver_args.runtime_arg_values["vb"][rc] = v;
            receiver_args.runtime_arg_values["N_INIT"][rc] = n_init[h];
            scan_writer_args.runtime_arg_values["h"][rc] = h;
            scan_writer_args.runtime_arg_values["vb"][rc] = v;
        }
    }
    receiver_args.common_runtime_array_arg_values.emplace("producers", producer_table);

    // Producer p: its map index and item count (the reader and writer walk the same list), its kickoff stagger, and
    // for the writer the heads it serves; the map, the gates' source (tokens) and the receivers' coords are common.
    const uint32_t T = in.g.logical_shape()[1];
    KernelRunArgs prep_reader_args{
        .kernel = PREP_READER,
        .common_runtime_arg_values = {
            {"NC", NC},
            {"HV", attrs.HV},
            {"Hk", attrs.Hk},
            {"T", T},
            {"BH", BH},
            {"NPH", map.NPH},
            {"NX", map.NX},
            {"num", map.num},
            {"den", map.den},
            {"head_offset", attrs.head_offset}}};
    KernelRunArgs prep_compute_args{.kernel = PREP_COMPUTE};
    KernelRunArgs fused_writer_args{
        .kernel = FUSED_WRITER,
        .common_runtime_arg_values = {
            {"BH", BH}, {"NC", NC}, {"NPH", map.NPH}, {"NX", map.NX}, {"num", map.num}, {"den", map.den}}};
    fused_writer_args.common_runtime_array_arg_values.emplace("heads", head_table);
    for (uint32_t p = 0; p < P; p++) {
        const CoreCoord& pc = prod_cores[p];
        prep_reader_args.runtime_arg_values["p"][pc] = p;
        prep_reader_args.runtime_arg_values["wi_count"][pc] = n_items[p];
        prep_reader_args.runtime_arg_values["kickoff_wait_cycles"][pc] = c_first[p] * kProducerKickoffStaggerCycles;
        prep_compute_args.runtime_arg_values["n_items"][pc] = n_items[p];
        fused_writer_args.runtime_arg_values["p"][pc] = p;
        fused_writer_args.runtime_arg_values["n_items"][pc] = n_items[p];
        fused_writer_args.runtime_array_arg_values["head_mask"][pc] =
            std::vector<uint32_t>(head_mask.begin() + p * mask_words, head_mask.begin() + (p + 1) * mask_words);
    }

    spec.kernels.push_back(std::move(prep_reader));
    spec.kernels.push_back(std::move(prep_compute));
    spec.kernels.push_back(std::move(fused_writer));
    spec.kernels.push_back(std::move(receiver_reader));
    spec.kernels.push_back(std::move(scan_compute));
    spec.kernels.push_back(std::move(scan_writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "chunk_gdn_fused_producers",
        .kernels = {PREP_READER, PREP_COMPUTE, FUSED_WRITER},
        .target_nodes = prod_set});
    spec.work_units.push_back(WorkUnitSpec{
        .name = "chunk_gdn_fused_receivers",
        .kernels = {RECEIVER_READER, SCAN_COMPUTE, SCAN_WRITER},
        .target_nodes = rcv_set});

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(prep_reader_args),
        std::move(prep_compute_args),
        std::move(fused_writer_args),
        std::move(receiver_args),
        KernelRunArgs{.kernel = SCAN_COMPUTE, .common_runtime_arg_values = {{"NC", NC}}},
        std::move(scan_writer_args),
    };
    run_args.tensor_args = fused_tensor_args(in, outputs);
    run_args.advanced_options.sram_arena_args.emplace(HANDOFF_ARENA, std::cref(*attrs.handoff_arena));
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs ChunkGdnFusedProgramFactory::override_runtime_arguments(
    const ChunkGdnParams& attrs,
    const ChunkGdnInputs& in,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    ProgramRunArgs run_args;
    run_args.kernel_run_args = fused_head_offset_args(attrs, in);
    run_args.tensor_args = fused_tensor_args(in, outputs);
    run_args.advanced_options.sram_arena_args.emplace(fused_names::HANDOFF_ARENA, std::cref(*attrs.handoff_arena));
    return run_args;
}

}  // namespace ttnn::prim
