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
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

// CB index plan — kept in sync with the prep/scan compute + dataflow kernels.
// Uniquely named (pcb) so it does not ODR-clash with the sibling factory's pcb:: under unity builds.
namespace pcb {
constexpr uint32_t q = tt::CBIndex::c_0;
constexpr uint32_t k = tt::CBIndex::c_1;
constexpr uint32_t v = tt::CBIndex::c_2;
constexpr uint32_t g = tt::CBIndex::c_3;
constexpr uint32_t beta = tt::CBIndex::c_4;
constexpr uint32_t eye = tt::CBIndex::c_5;
constexpr uint32_t tril = tt::CBIndex::c_6;
constexpr uint32_t ones = tt::CBIndex::c_7;
constexpr uint32_t S = tt::CBIndex::c_8;
constexpr uint32_t decay = tt::CBIndex::c_9;
constexpr uint32_t decay_exp = tt::CBIndex::c_10;
constexpr uint32_t decayfac = tt::CBIndex::c_11;  // prep; reused as scan's v_new scratch
constexpr uint32_t lmask = tt::CBIndex::c_12;
constexpr uint32_t Tinv = tt::CBIndex::c_13;
constexpr uint32_t vbeta = tt::CBIndex::c_14;
constexpr uint32_t kbeta = tt::CBIndex::c_15;
constexpr uint32_t out = tt::CBIndex::c_16;
constexpr uint32_t u = tt::CBIndex::c_17;
constexpr uint32_t w = tt::CBIndex::c_18;
constexpr uint32_t qdecay = tt::CBIndex::c_19;
constexpr uint32_t intra = tt::CBIndex::c_20;
constexpr uint32_t s2 = tt::CBIndex::c_21;
constexpr uint32_t vnew = tt::CBIndex::c_22;
constexpr uint32_t ointer = tt::CBIndex::c_23;
constexpr uint32_t kdec_t = tt::CBIndex::c_24;
constexpr uint32_t supd = tt::CBIndex::c_25;
constexpr uint32_t stmp = tt::CBIndex::c_26;
constexpr uint32_t final_s = tt::CBIndex::c_27;
constexpr uint32_t scr1 = tt::CBIndex::c_28;
constexpr uint32_t scr2 = tt::CBIndex::c_29;
constexpr uint32_t scr3 = tt::CBIndex::c_30;
constexpr uint32_t s3 = tt::CBIndex::c_31;
// SCAN aliases. The scan-side indices of the seven per-chunk inputs equal PREP'S OUTPUT indices
// (v_beta=14, nkd=18=w, q_decay=19, intra=20, k_dec_t=24, dl=22=vnew — prep's compute pushes dl
// into its vnew slot — t_inv=13), so the fused program can declare one hand-off CB set on the
// producer/receiver core union. Scan's v_new scratch took the 11 freed by dl. Pure renumber:
// the phased path is numerically identical (CB indices never affect the math).
constexpr uint32_t dl = vnew;             // 22: scan reads dl into prep's dl slot
constexpr uint32_t scan_vnew = decayfac;  // 11: scan's v_new scratch
constexpr uint32_t kdec = out;            // 16: prep's k_dec scratch on the scan's o slot
}  // namespace pcb
// The seven hand-off CBs and the u/mask CB must agree with the fused program and every GDN kernel.
static_assert(
    pcb::Tinv == gdn_handoff::kCbTinv && pcb::vbeta == gdn_handoff::kCbVbeta && pcb::w == gdn_handoff::kCbNkd &&
        pcb::qdecay == gdn_handoff::kCbQdecay && pcb::intra == gdn_handoff::kCbIntra &&
        pcb::kdec_t == gdn_handoff::kCbKdecT && pcb::vnew == gdn_handoff::kCbDl && pcb::u == gdn_handoff::kCbU,
    "phased CB indices drifted from kernels/dataflow/chunk_gdn_handoff.hpp");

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
    CoreRangeSet core_set;  // all used cores (kernel placement + CB alloc)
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

}  // namespace

// ---------------------------------------------------------------------------
// PREP
// ---------------------------------------------------------------------------
tt::tt_metal::ProgramDescriptor ChunkGdnPrepProgramFactory::create_descriptor(
    const ChunkGdnPrepParams& attrs, const ChunkGdnPrepInputs& in, std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;

    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kc = Kt * Ct;
    // Packed WY-inverse quadrant masks the prep reader always loads into the cb_u/cb_mask slot.
    constexpr uint32_t kPrepMaskTiles = gdn_handoff::kMaskTiles;
    constexpr uint32_t kPrepOutBuf =
        2;  // two items of output capacity: the writer's DRAM drain of item i does not gate item i+1
    // Scratch, sized to what prep_chunk holds. The compute kernel pushes blocks of one size per CB and the packer
    // and unpacker address a block without wrapping inside it, so each capacity is that block size: scr1 carries
    // decay_row (Ct); kdec k_dec (ck); scr2 the WY inverse's tmpT (1); scr3 negN (cc) and the qk-norm's diagonal
    // tile (Ct <= cc). supd/stmp hold the normalized q/k (ck) or, at Ct == 2, one diagonal inverse each;
    // S/final_s/s2/s3 are invert_block's single-tile private scratch A..D; ointer its tmpN and the Ct == 2
    // off-diagonal block; the vnew slot carries the one dl*I tile. Prep holds no [K,V] state, so nothing
    // here is kv-sized (the mono op's plan was, and prep inherited it: ~750 KB of idle L1 at K = V = 128).
    const uint32_t scr1_tiles = Ct, scr2_tiles = 1, scr3_tiles = cc, kdec_tiles = ck, qk_tiles = ck, one_tile = 1;

    const tt::DataFormat df_io = tt::DataFormat::Float16_b;  // bf16 q/k/v

    auto* device = in.q.device();
    // Fan the BH*NC independent (head, chunk) prep work-items across the whole grid.
    // prep_serial (ChunkGdnPhasedProgramConfig, hashed) caps to BH cores — the old 1-core/head
    // layout — for perf A/B only.
    const uint32_t total_work = BH * NC;
    const uint32_t core_cap = attrs.prep_serial ? BH : ~0u;
    auto dist = distribute_prep(device->compute_with_storage_grid_size(), total_work, core_cap);
    const CoreRangeSet& cores = dist.core_set;
    const uint32_t n_used = static_cast<uint32_t>(dist.cores.size());

    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t idx, uint32_t n_tiles, uint32_t nbuf = 1, tt::DataFormat fmt = tt::DataFormat::Float32) {
        const uint32_t ts = tt::tile_size(fmt);
        desc.cbs.push_back(CBDescriptor{
            .total_size = n_tiles * nbuf * ts,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(idx), .data_format = fmt, .page_size = ts}}}});
    };

    // The mono op's CB indices (the prep and scan kernels share its math header), in its declaration
    // order; sizes are prep's own (measured layout-neutral: the fused producers already run this plan
    // behind the hand-off ring). The scan's cb_out slot carries prep's k_dec scratch.
    add_cb(pcb::q, ck, 1, df_io);
    add_cb(pcb::k, ck, 1, df_io);
    add_cb(pcb::v, cv, 1, df_io);
    add_cb(pcb::g, Ct);
    add_cb(pcb::beta, Ct);
    add_cb(pcb::eye, cc);
    add_cb(pcb::tril, cc);
    add_cb(pcb::ones, cc);
    add_cb(pcb::S, one_tile);  // invert_block scratch A
    add_cb(pcb::decay, Ct);
    add_cb(pcb::decay_exp, Ct);
    add_cb(pcb::decayfac, Ct + 1);  // + the dl = exp(g_sum) column tile
    add_cb(pcb::lmask, cc);
    add_cb(pcb::Tinv, cc, kPrepOutBuf);
    add_cb(pcb::vbeta, cv, kPrepOutBuf);
    add_cb(pcb::kbeta, ck);
    add_cb(pcb::kdec, kdec_tiles);
    add_cb(pcb::u, kPrepMaskTiles);  // the three WY quadrant masks (cb_mask in the kernel)
    add_cb(pcb::w, ck, kPrepOutBuf);
    add_cb(pcb::qdecay, ck, kPrepOutBuf);
    add_cb(pcb::intra, cc, kPrepOutBuf);
    add_cb(pcb::s2, one_tile);                 // invert_block scratch C
    add_cb(pcb::vnew, one_tile, kPrepOutBuf);  // cb_dl in the prep kernel: the dl*I tile
    add_cb(pcb::ointer, one_tile);             // invert_block's tmpN; Ct == 2: the off-diagonal inverse block
    add_cb(pcb::kdec_t, kc, kPrepOutBuf);
    add_cb(pcb::supd, qk_tiles);
    add_cb(pcb::stmp, qk_tiles);
    add_cb(pcb::final_s, one_tile);  // invert_block scratch B
    add_cb(pcb::scr1, scr1_tiles);
    add_cb(pcb::scr2, scr2_tiles);
    add_cb(pcb::scr3, scr3_tiles);
    add_cb(pcb::s3, one_tile);  // invert_block scratch D

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";
    const std::vector<uint32_t> ct_args = {Ct, Kt, Vt};

    std::vector<uint32_t> reader_ct = ct_args;
    TensorAccessorArgs(*in.q.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.v.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.g.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.beta.buffer()).append_to(reader_ct);
    // OPT-A: trailing compile args after all TensorAccessorArgs — 1 => read that tensor flat token-major.
    reader_ct.push_back(attrs.v_flat ? 1u : 0u);
    reader_ct.push_back(attrs.qk_flat ? 1u : 0u);

    std::vector<uint32_t> writer_ct = ct_args;
    for (auto& t : outputs) {
        TensorAccessorArgs(*t.buffer()).append_to(writer_ct);
    }

    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_chunk_gdn_prep.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = cores;
    reader.compile_time_args = reader_ct;
    // The prep program's five binaries sit within a few hundred bytes of the 69 KB TENSIX
    // kernel-config ring buffer once the watcher's NoC sanitizer and waypoints are compiled in
    // (Program size (71536) too large for kernel config buffer (70656) in the Qwen3.6 unit legs).
    // The reader and writer are not on the critical path (prep is compute-bound), so build them
    // for size like ccl_worker_builder.cpp does for its overflowing dataflow kernels.
    reader.opt_level = KernelBuildOptLevel::Os;
    reader.config = ReaderConfigDescriptor{};
    reader.runtime_args.reserve(n_used);

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_chunk_gdn_prep.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = cores;
    writer.compile_time_args = writer_ct;
    writer.opt_level = KernelBuildOptLevel::Os;
    writer.config = WriterConfigDescriptor{};
    writer.runtime_args.reserve(n_used);

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/chunk_gdn_prep.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = cores;
    // Compute gets extra args for the in-kernel q/k L2-norm (OPT-B): QK_NORM flag, and scale/eps as
    // fp32 bit patterns. QK_NORM is only enabled for Ct==1 (attrs.qk_norm gated on chunk_size==32).
    auto f32_bits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };
    std::vector<uint32_t> compute_ct = ct_args;
    compute_ct.push_back(attrs.qk_norm ? 1u : 0u);
    compute_ct.push_back(f32_bits(attrs.scale));
    compute_ct.push_back(f32_bits(1e-6f));
    compute.compile_time_args = compute_ct;
    compute.defines = gdn_prep_defines(attrs.tinv, false /*hoist_reconfig*/);
    if (attrs.exact_state) {
        compute.defines.emplace_back("GDN_EXACT_DL", "1");  // exact dl column hand-off (exact-state scan)
    }
    compute.config = gdn_compute_config(attrs.compute_kernel_config);
    compute.runtime_args.reserve(n_used);

    auto* q_buf = in.q.buffer();
    auto* k_buf = in.k.buffer();
    auto* v_buf = in.v.buffer();
    auto* g_buf = in.g.buffer();
    auto* beta_buf = in.beta.buffer();
    auto* vb_buf = outputs[0].buffer();    // v_beta
    auto* nkd_buf = outputs[1].buffer();   // nkd = -(k_beta*decay_exp)
    auto* qd_buf = outputs[2].buffer();    // q_decay
    auto* it_buf = outputs[3].buffer();    // intra
    auto* kdec_buf = outputs[4].buffer();  // k_dec_t
    auto* dl_buf = outputs[5].buffer();    // dl
    auto* ti_buf = outputs[6].buffer();    // t_inv

    // Each used core processes its contiguous slice [wi_start, wi_start+wi_count) of the BH*NC
    // work-items. wi is the flat DRAM tile index (h*NC + c); the reader derives (head, chunk) from it.
    const uint32_t T = in.g.logical_shape()[1];
    const uint32_t g_tile_bytes = in.g.buffer()->page_size();
    const uint32_t beta_tile_bytes = in.beta.buffer()->page_size();
    for (uint32_t i = 0; i < n_used; i++) {
        const auto& core = dist.cores[i];
        const uint32_t wi_start = dist.wi_start[i];
        const uint32_t wi_count = dist.wi_count[i];
        // Trailing runtime args NC, HV, Hk serve the reader's flat branches (V_FLAT/QK_FLAT) and the gate reads;
        // then the work-item stride (1: contiguous here), the kickoff wait (0: no staggering on the phased
        // prep), four words the fused producer map occupies, and the gates' source (tokens, tile sizes).
        reader.emplace_runtime_args(
            core,
            {wi_start,
             wi_count,
             q_buf,
             k_buf,
             v_buf,
             g_buf,
             beta_buf,
             NC,
             attrs.HV,
             attrs.Hk,
             1u,
             0u,
             0u,
             0u,
             0u,
             0u,
             T,
             g_tile_bytes,
             beta_tile_bytes});
        writer.emplace_runtime_args(
            core, {wi_start, wi_count, vb_buf, nkd_buf, qd_buf, it_buf, kdec_buf, dl_buf, ti_buf});
        compute.emplace_runtime_args(core, {wi_count});
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ---------------------------------------------------------------------------
// SCAN
// ---------------------------------------------------------------------------
tt::tt_metal::ProgramDescriptor ChunkGdnScanProgramFactory::create_descriptor(
    const ChunkGdnScanParams& attrs, const ChunkGdnScanInputs& in, std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t NC = attrs.num_chunks;
    const uint32_t Ct = attrs.chunk_size / TILE_HEIGHT;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt_full = attrs.val_dim / TILE_WIDTH;

    // o output is fp32 (matches the scan op's compute_output_specs; a bf16 o degraded full-model
    // quality and was removed). cb_out format must match, else the writer strides wrong.
    const tt::DataFormat df_io = tt::DataFormat::Float32;

    auto* device = in.v_beta.device();
    // Value-parallel fan-out: each core runs one (head, v-block) sequential scan.
    auto sdist = distribute_scan(device->compute_with_storage_grid_size(), BH, Vt_full, attrs.force_serial);
    const CoreRangeSet& cores = sdist.core_set;
    const uint32_t Vt = sdist.Vtl;  // per-core V-block width; CBs/compute use this
    const uint32_t n_used = static_cast<uint32_t>(sdist.cores.size());

    // V-independent tensors (nkd, q_decay, intra, k_dec_t, T_inv, dl) are read in FULL; only the
    // V-dependent CBs (v_beta/state/out/scratch) shrink to the per-core V-block width Vt(=Vtl).
    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kv = Kt * Vt, kc = Kt * Ct;

    ProgramDescriptor desc;
    auto add_cb = [&](uint32_t idx, uint32_t n_tiles, uint32_t nbuf = 1, tt::DataFormat fmt = tt::DataFormat::Float32) {
        const uint32_t ts = tt::tile_size(fmt);
        desc.cbs.push_back(CBDescriptor{
            .total_size = n_tiles * nbuf * ts,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(idx), .data_format = fmt, .page_size = ts}}}});
    };

    // Per-chunk inputs (streamed from DRAM). u-slot holds v_beta, w-slot holds nkd. nbuf=1: the
    // deep-fan-out nbuf=2 prefetch of PR #53804 is deliberately NOT carried in this tree, so the
    // phased path's performance stays identical to main and is a fixed reference for the
    // fused-vs-phased A/Bs built on top of it.
    // Per-head multicast of the shared V-independent inputs (nkd, q_decay, intra, k_dec_t, dl,
    // t_inv): the head's v-block-0 core (leftmost of its 1xNV row rectangle) reads them from DRAM
    // once and multicasts into the sibling cores' CBs — the siblings would otherwise re-read
    // identical DRAM pages (NV-fold read amplification). Needs NV >= 2 to have anyone to share
    // with; NV == 1 keeps the plain reader on every core (today's behavior, bit-exact either way).
    const bool do_mcast = attrs.use_mcast && sdist.NV > 1;

    // Handshake semaphore ids. Passed to the reader as its two trailing compile-time args (below),
    // so the kernel-side constants can never drift from the SemaphoreDescriptor ids here.
    constexpr uint32_t sem_ready_id = 0;
    constexpr uint32_t sem_valid_id = 1;

    add_cb(pcb::vbeta, cv, 1);  // v_beta (prep's vbeta slot, 14)
    add_cb(pcb::w, ck, 1);      // nkd (prep's w slot)
    add_cb(pcb::qdecay, ck, 1);
    add_cb(pcb::intra, cc, 1);
    add_cb(pcb::kdec_t, kc, 1);
    add_cb(pcb::dl, 1, 1);
    add_cb(pcb::Tinv, cc, 1);  // t_inv (WY inverse)
    // State: cb_S is reader-produced (chunk 0 only); s2/s3 are compute-only ping-pong.
    add_cb(pcb::S, kv);
    add_cb(pcb::s2, kv);
    add_cb(pcb::s3, kv);
    // Outputs.
    add_cb(pcb::out, cv, 2, df_io);
    add_cb(pcb::final_s, kv);
    // Scratch.
    add_cb(pcb::scan_vnew, cv);
    add_cb(pcb::ointer, cv);
    add_cb(pcb::eye, 1);  // the reader-written identity tile (scan_step's I @ v_beta)
    if (attrs.exact_state) {
        // FPU-read views of the state (exact-state scan: S/s2/s3 are read only by exact DST copies)
        add_cb(tt::CBIndex::c_9, kv);
        add_cb(tt::CBIndex::c_10, kv);
        add_cb(tt::CBIndex::c_12, kv);
    }

    CoreRangeSet sender_set, receiver_set;
    if (do_mcast) {
        std::set<CoreRange> s_crs, r_crs;
        for (uint32_t i = 0; i < n_used; i++) {
            (sdist.vblk[i] == 0 ? s_crs : r_crs).insert(CoreRange{sdist.cores[i], sdist.cores[i]});
        }
        sender_set = CoreRangeSet{s_crs};
        receiver_set = CoreRangeSet{r_crs};
        // Handshake semaphores, declared on ALL scan cores so each id resolves to the same L1
        // address on sender and receivers (the sender multicasts the VALID flag into the
        // receivers' copies). id 0 = ready (receivers inc the sender's copy once per chunk after
        // reserving CB space; returns to 0 every chunk), id 1 = valid (sender mcasts VALID after
        // the data mcasts; each kernel resets its local copy to 0 at teardown — the sender only
        // AFTER its write barrier, since its copy is the async mcast payload source). Replay
        // safety does not hinge on the end state: receivers reset valid before every ready inc,
        // and dispatch re-initializes semaphore values on every enqueue.
        // Ids reach reader_chunk_gdn_scan.cpp as its two trailing compile-time args (appended
        // after the accessor chains below) — no kernel-side mirror constants to keep in sync.
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_ready_id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_valid_id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/";
    // ct arg 2 = per-core Vt(=Vtl); arg 4 = Vt_full (full V in tiles) for the readers'/writer's
    // V-slice row stride. Compute reads only args 0..2 (Ct, Kt, Vt) so the extra arg is harmless.
    const std::vector<uint32_t> ct_args = {Ct, Kt, Vt, Vt_full};

    std::vector<uint32_t> reader_ct = ct_args;
    TensorAccessorArgs(*in.v_beta.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.nkd.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.q_decay.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.intra.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.k_dec_t.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.dl.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.t_inv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.initial_state.buffer()).append_to(reader_ct);
    // Trailing compile-time args AFTER the accessor chain: the handshake semaphore ids. Appended
    // unconditionally — the plain (no-mcast) reader has no semaphores and ignores them — so the
    // trailing-arg offsets stay uniform across all three reader compile variants.
    reader_ct.push_back(sem_ready_id);
    reader_ct.push_back(sem_valid_id);

    // Mcast receivers read only their private V-sliced tensors (v_beta, s0) from DRAM; the shared
    // block arrives over the NoC. Their accessor chain therefore has just those two blocks.
    std::vector<uint32_t> receiver_ct;
    if (do_mcast) {
        receiver_ct = ct_args;
        TensorAccessorArgs(*in.v_beta.buffer()).append_to(receiver_ct);
        TensorAccessorArgs(*in.initial_state.buffer()).append_to(receiver_ct);
        receiver_ct.push_back(sem_ready_id);
        receiver_ct.push_back(sem_valid_id);
    }

    std::vector<uint32_t> writer_ct = ct_args;
    TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct);

    // Plain reader (no mcast) or mcast sender — the full accessor set either way.
    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_chunk_gdn_scan.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = do_mcast ? sender_set : cores;
    reader.compile_time_args = reader_ct;
    if (do_mcast) {
        reader.defines = {{"GDN_MCAST_SENDER", "1"}};
    }
    reader.config = ReaderConfigDescriptor{};
    reader.runtime_args.reserve(do_mcast ? BH : n_used);

    KernelDescriptor receiver;  // used only when do_mcast
    if (do_mcast) {
        receiver.kernel_source = kdir + "dataflow/reader_chunk_gdn_scan.cpp";
        receiver.source_type = KernelDescriptor::SourceType::FILE_PATH;
        receiver.core_ranges = receiver_set;
        receiver.compile_time_args = receiver_ct;
        receiver.defines = {{"GDN_MCAST_RECEIVER", "1"}};
        receiver.config = ReaderConfigDescriptor{};
        receiver.runtime_args.reserve(n_used - BH);
    }

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_chunk_gdn_scan.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = cores;
    writer.compile_time_args = writer_ct;
    writer.config = WriterConfigDescriptor{};
    writer.runtime_args.reserve(n_used);

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/chunk_gdn_scan.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = cores;
    compute.compile_time_args = ct_args;
    compute.config = gdn_compute_config(attrs.compute_kernel_config);
    if (attrs.exact_state) {
        compute.defines.emplace_back("GDN_EXACT_DL", "1");
        compute.config =
            gdn_exact_state_compute_config(attrs.compute_kernel_config, {pcb::S, pcb::s2, pcb::s3, pcb::dl});
    }
    compute.runtime_args.reserve(n_used);

    auto* vb_buf = in.v_beta.buffer();
    auto* nkd_buf = in.nkd.buffer();
    auto* qd_buf = in.q_decay.buffer();
    auto* it_buf = in.intra.buffer();
    auto* kdec_buf = in.k_dec_t.buffer();
    auto* dl_buf = in.dl.buffer();
    auto* ti_buf = in.t_inv.buffer();
    auto* s0_buf = in.initial_state.buffer();
    auto* o_buf = outputs[0].buffer();
    auto* fs_buf = outputs[1].buffer();

    for (uint32_t i = 0; i < n_used; i++) {
        const auto& core = sdist.cores[i];
        const uint32_t h = sdist.head[i];
        const uint32_t vb = sdist.vblk[i];
        if (!do_mcast) {
            reader.emplace_runtime_args(
                core, {h, vb, NC, vb_buf, nkd_buf, qd_buf, it_buf, kdec_buf, dl_buf, ti_buf, s0_buf});
        } else if (vb == 0) {
            // Sender. Its receivers are the 1x(NV-1) rectangle immediately to its right (the
            // row-aligned placement guarantees cores[i+1 .. i+NV-1] are this head's remaining
            // v-blocks on the same row). Rectangle in VIRTUAL worker coords; the reader kernel
            // runs on NOC_0 (ReaderConfigDescriptor -> preferred_noc_for_dram_read), whose mcast
            // orientation is top-left -> bottom-right, so the coords go UNSWAPPED.
            const CoreCoord rcv_start = device->worker_core_from_logical_core(sdist.cores[i + 1]);
            const CoreCoord rcv_end = device->worker_core_from_logical_core(sdist.cores[i + sdist.NV - 1]);
            reader.emplace_runtime_args(
                core,
                {h,
                 vb,
                 NC,
                 vb_buf,
                 nkd_buf,
                 qd_buf,
                 it_buf,
                 kdec_buf,
                 dl_buf,
                 ti_buf,
                 s0_buf,
                 static_cast<uint32_t>(rcv_start.x),
                 static_cast<uint32_t>(rcv_start.y),
                 static_cast<uint32_t>(rcv_end.x),
                 static_cast<uint32_t>(rcv_end.y),
                 sdist.NV - 1});
        } else {
            // Receiver: needs only its private tensors + the sender's coords for the ready inc.
            const CoreCoord snd = device->worker_core_from_logical_core(sdist.cores[i - vb]);
            receiver.emplace_runtime_args(
                core, {h, vb, NC, vb_buf, s0_buf, static_cast<uint32_t>(snd.x), static_cast<uint32_t>(snd.y)});
        }
        writer.emplace_runtime_args(core, {h, vb, NC, o_buf, fs_buf});
        compute.emplace_runtime_args(core, {NC});
    }

    desc.kernels.push_back(std::move(reader));
    if (do_mcast) {
        desc.kernels.push_back(std::move(receiver));
    }
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
