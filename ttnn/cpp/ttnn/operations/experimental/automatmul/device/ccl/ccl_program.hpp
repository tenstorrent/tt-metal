// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The fused collectives' programs (port of _ccl.py's builders, X8 state): the ring workers (Spec, die_programs:
// xag_rd / xag_wr with the die's fabric connections), all-gather + matmul (FusedAG), matmul + reduce-scatter as 4 step
// programs (FusedRS), as one multi-phase program per M chunk (FusedRS1) or decoupled (FusedRSD: xrd_* workers and
// finishers), and the standalone gather (AllGather). Each launch is one program per die (CclLaunch), as
// _dispatch.MeshLauncher receives it; the op converts it to per-die argument tables and launches it.
//
// What only the mesh knows comes in through CclEnv (translated core coordinates, the fabric connection setup, the
// workers' global semaphores, the forwarding link indices), so the parity harness builds the same programs with a
// fake ring (parity/ccl_ref.py, cpp/ccl_replay.cpp).

#pragma once

#include <stdexcept>
#include <string>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "../automatmul_weight_layout.hpp"
#include "../bands/bands_program.hpp"  // IoSlot
#include "ccl_model.hpp"

namespace ttnn::experimental::prim::automatmul::ccl {

using bands::IoSlot;

struct CclEnv {
    RingGeo ring;
    // forwarding link index of link ordinal `link` from die r to die o (ttnn.get_forwarding_link_indices)
    std::function<uint32_t(uint32_t r, uint32_t o, uint32_t link)> link_index;
    // logical -> translated (NoC) coordinates of a worker core (mesh.worker_core_from_logical_core)
    std::function<std::pair<uint32_t, uint32_t>(const Core&)> xy;
    // ttnn.setup_fabric_connection(mesh, node r, node o, link index, pd, core): its runtime args; adds its semaphores
    std::function<std::vector<uint32_t>(
        uint32_t r, uint32_t o, uint32_t link_index, tt::tt_metal::ProgramDescriptor& pd, const Core& core)>
        fabric;
    // (arrival, ready) global semaphore addresses on a worker core set (created once per set: _ccl.sems)
    std::function<std::pair<uint32_t, uint32_t>(const std::vector<Core>&)> sems;
    // GCL: k more global semaphores on a worker core set (the multicast gather's per-source arrival counters)
    std::function<std::vector<uint32_t>(const std::vector<Core>&, uint32_t k)> sems_n;
    // GCL9 (DESIGN.md 2.89, ring.f2d): the 2D fabric node of rank o and the eth direction (0 E, 1 W, 2 N, 3 S) from
    // rank r to it: {chip id, mesh id, direction} (the header bytes: ring.hdr_b)
    std::function<std::array<uint32_t, 3>(uint32_t r, uint32_t o)> node2d;
    std::string kernel_dir;
    std::vector<uint32_t> a_accessor_ct{0, 0}, out_accessor_ct{0, 0}, w_accessor_ct{0, 0};
    std::vector<uint32_t> bias_accessor_ct;  // GCL2: the fused bias's TensorAccessorArgs (empty: no bias)
};

// One _dispatch.MeshLauncher: the per-die descriptors (index = die), the per-core io-address args (the same on every
// die; io 0 activation, 1 weight, 2 output) and the weight's (io, extent) range for the by-value search.
struct CclLaunch {
    std::vector<tt::tt_metal::ProgramDescriptor> dies;
    std::vector<IoSlot> slots;
    std::vector<std::pair<uint32_t, uint32_t>> weights;
};

// The gather / RS workers of one program (_ccl.Spec)
struct Spec {
    uint32_t Mt = 0, Ktl = 0, L = 2, depth = 8, nslot = 12, mode = 1, probe_pkts = 0;
    std::vector<Core> cores;
    std::vector<std::pair<uint32_t, uint32_t>> gate_cores;  // translated
    bool per_worker = false;                                 // gate_sems == "per_worker"
    std::array<uint32_t, 3> gate_sems{0, 0, 0};
    uint32_t sem_base = 0, ring_cb = 31, tb = 2048, ch = 8, kbw = 0, ilv = 0;
    std::vector<uint32_t> chunks;
    uint32_t delay = 0, rd_delay = 0;
    std::array<uint32_t, N> rd_skew{0, 0, 0, 0};
    uint32_t nph_rs = 1, php = 0, nwr = 0, rs_off = 0;
    std::function<std::array<uint32_t, 4>(uint32_t d)> strides;
    uint32_t segk = 0;
    bool swap = false;
    int xnoc = -1;        // GCL13 debug hook CCL_XNOC: the direction whose workers send on NoC0 (-1: swap for all)
    uint32_t fsplit = 0;  // GCL13 debug hook CCL_FSPLIT: the forward chain's far-slice share / 256 (0: half)
    // GCL: the group (ring_of the mesh axis): n dies; gen = the general gather kernels (XAG_GEN), every group but the
    // 4-die ring. set_group sets both and the gather strides (G rows of n slices).
    uint32_t n = N;
    bool gen = false;
    bool mc = false;  // GCL: the multicast gather (XAG_MC: FusedAG on a general group)
    // GCL11 (DESIGN.md 2.100): G in 4-tile super-pages (XAG_PK4); GCL12 (DESIGN.md 2.100): 2 = G in 2-tile pages
    // (XAG_PK2); 0 = G in tile pages
    uint32_t pk = 0;
    // GCL2: G in natural K order (XAG_NAT: a weight read in place in its natural K order), the store-and-forward gather
    bool nat = false;
    // GCL3 (DESIGN.md 2.55): tiles per packet (xag_common.h TPP; 4 = XAG_TPP, else the kernels' default 2)
    uint32_t tpp = 2;
    void set_group(const RingGeo& g);
    // GCL3: set tb and the tiles per packet (tpp_ if given: the plan's; else gather_tpp's choice), re-deriving segk
    void set_tb(uint32_t tb_, std::optional<uint32_t> tpp_ = std::nullopt);

    Spec(uint32_t Mt, uint32_t Ktl, uint32_t L, uint32_t depth = 8, uint32_t nslot = 12, uint32_t mode = 1,
         std::vector<Core> cores = {}, std::vector<std::pair<uint32_t, uint32_t>> gate_cores = {},
         std::optional<std::array<uint32_t, 3>> gate_sems = std::array<uint32_t, 3>{0, 0, 0}, uint32_t sem_base = 0,
         uint32_t kbw = 0, uint32_t ilv = 0, std::vector<uint32_t> chunks = {}, uint32_t ch = 8);
    std::vector<uint32_t> ct_args(uint32_t link, uint32_t d) const;
};
std::vector<Core> default_cores(uint32_t L, uint32_t y = 9, uint32_t x0 = 0);
// GCL9 (DESIGN.md 2.89): the gather ring slot's payload offset (xag_common.h POFF): 1D 64 (1- / 2-tile) / 128 (4-tile);
// under a 2D fabric (hdr2d > 0: the fabric's header bytes) the header and the slot words, 64 B aligned (XAG_POFF)
uint32_t gather_poff(uint32_t tpp, uint32_t hdr2d);
// GCL11 (DESIGN.md 2.90): the multicast line gather's pace (xag_wr.cpp XAG_PACE): the lag, in packets, by which a worker
// may lead its farthest upstream source on its own die; 0 = unpaced. Default: paced under a 2D fabric (GAG_PACE packets),
// unpaced under 1D; debug hook CCL_PACE=0 / <lag> (A / B: off, or on at that lag under either fabric)
inline constexpr uint32_t GAG_PACE = 32;
// GCL11 (DESIGN.md 2.90): the 2D line multicast's packets per arrival increment (1D and rings: 8, Spec's default)
inline constexpr uint32_t GAG_CH_2D = 32;
uint32_t gather_pace(bool mc_line, bool f2d, uint32_t ch);

// ------------------------------------------------------------------------------------------------ plans (constructors)
struct AgPlan {  // FusedAG.__init__
    double t_amm = 0;
    std::vector<cost2d::Chunk> chunks;
    std::vector<uint32_t> row_chunks;
    std::vector<Core> cores;
    int noc = 1;  // X9: the gather workers' sender NoC (choose_workers with the XAG_* loops)
    double t_pkt = 0;
    std::vector<PlaceRow> place_table;
    uint32_t tpp = 2;  // GCL3 (DESIGN.md 2.55): the gather's tiles per packet (gather_tpp)
    bool mc = false;   // GCL7 (DESIGN.md 2.83): the multicast gather (price_ag's choice)
    int segk = -1;     // GCL12 (DESIGN.md 2.100): the forwarding granularity price_ag chose (-1: Spec's rule)
    uint32_t kbw = 0;  // GCL13 (DESIGN.md 2.109): the gather K block width price_ag priced (build_fused_ag's kbw)
    uint32_t fsplit = 0;  // GCL14 (DESIGN.md 2.109): a mixed-NoC placement's far split (Placement::fsplit; 0: even)
};
// priced: the call's own price_ag result (same weight, epilogue, kbw, ilv, S, group, geometry, output) when the caller
// already priced the call (GCL6: the op's path choice; planning it twice doubled the call's planning time)
AgPlan plan_fused_ag(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t kbw, uint32_t S, const RingGeo& ring,
    const cost::Geometry& geo, bool out_l1 = false, uint32_t ilv = 2, const AgPrice* priced = nullptr);

struct RsPlan {  // FusedRS / FusedRS1 / FusedRSD.__init__
    double t_step = 0;
    std::vector<cost2d::Chunk> chunks;
    std::vector<std::vector<Core>> cores;  // per chunk (FusedRS: one set)
    std::vector<int> noc;                  // per chunk (FusedRS1 / FusedRSD)
    std::vector<double> t_pkt;
    std::vector<std::vector<PlaceRow>> place_table;
    std::vector<std::optional<std::vector<Core>>> fins;  // FusedRSD
};
RsPlan plan_fused_rs(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring);
RsPlan plan_fused_rs1(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo);
RsPlan plan_fused_rsd(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo);

// ------------------------------------------------------------------------------------------------ builders
struct AgIo {
    uint32_t x = 0, w = 0, out = 0, g = 0;  // the activation, weight, output and gathered buffer addresses
    uint32_t tb = 2048;  // GCL2: the activation's tile bytes (bf16 2048, bf8 1088, bf4 576): the gathered pages
    bool nat = false;    // GCL2: natural G and a natural-K weight (XAG_NAT, AMM_KMAP)
    uint32_t bias = 0;   // GCL2: the fused bias's address (Epilogue::bias; CclEnv::bias_accessor_ct)
    bool out_l1 = false; // GCL2: an L1 interleaved output
    bool out_sharded = false;  // GCL4 (C3): an L1-sharded output (2D shard spec), written through its accessor
    // GCL5 (C9): the fused addcmul's a / b (Epilogue::tern): addresses (patched per call: io kIoTern / + 1) and accessors
    uint32_t tern_a = 0, tern_b = 0;
    std::vector<uint32_t> tern_a_ct, tern_b_ct;
    // GCL11 (DESIGN.md 2.100): G is automatmul's own buffer (no caller's persistent gather buffer), so its layout is
    // automatmul's: gather_pk may pack it
    bool g_internal = false;
};
// The tiles per G page of the multicast gather on a 2D fabric's line with 4-tile packets, natural G, G automatmul's own
// (0: G in tile pages). A 2D hop's receiver delivers a packet's chunks one NoC write each, ~30 cycles per packet per hop
// for a 4-chunk scatter, none for 2 chunks (test_tt_fabric 297328). GCL11 (DESIGN.md 2.100): 4 (xag_common.h XAG_PK4)
// where a packet's 4 tiles are consecutive pages of one row (row form: K block % 4, Ktl % 4): one write. GCL12
// (DESIGN.md 2.100): else 2 (XAG_PK2) where every packet's tiles are two page-aligned pairs (K block and Ktl even: a
// packet starts at an even column, a pair never straddles a row): a 2-chunk scatter. Debug hook CCL_PK4=0 (A / B: none)
uint32_t gather_pk(const AgPlan& plan, const RingGeo& g, const AgIo& io, uint32_t Ktl, uint32_t kbw);
std::vector<CclLaunch> build_fused_ag(
    const WeightLayout& w, const Epilogue& epi, uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t S,
    const AgPlan& plan, const CclEnv& env, const AgIo& io);

struct RsIo {
    uint32_t x = 0, w = 0, out = 0;
    std::vector<uint32_t> P;  // FusedRS: P0, P1; FusedRS1 / FusedRSD: the stacked partials
    uint32_t R = 0;
};
std::vector<CclLaunch> build_fused_rs(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io);
// stash: per chunk, whether the activation stays in L1 (out)
std::vector<CclLaunch> build_fused_rs1(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io,
    std::vector<bool>* stash = nullptr);
std::vector<CclLaunch> build_fused_rsd(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io,
    std::vector<bool>* stash = nullptr);

// the standalone gather: io [x, g] as (x -> io 0, g -> io 2)
CclLaunch build_all_gather(
    uint32_t S, uint32_t K, uint32_t kbw, uint32_t ilv, uint32_t L, const CclEnv& env, uint32_t x_addr,
    uint32_t g_addr, uint32_t tb = 2048, bool nat = false);

// HANG2 (DESIGN.md 2.108, X9-4 A / B only): debug hook CCL_ACKED=1 builds the collectives' DRAM writes acked, as
// before the KRN fix (DESIGN.md 2.41): the launch check refuses those programs unless DRAMCHK=0
bool ccl_acked();
// The collectives' 2D programs carry no in1 request-VC map (R2D6's AMM_IN1_VCMAP, mm2d Mm2dExtra::collective): its VCs
// are chosen against the matmul's own streams only, never against the gather / RS workers' and the fabric's. Throws on a
// collective program that has one (the launch check, ccl_ops convert; krn audit)
inline void check_no_vc_map(const tt::tt_metal::ProgramDescriptor& pd, const std::string& what = "collective program") {
    for (const auto& k : pd.kernels) {
        for (const auto& d : k.defines) {
            if (d.first == "AMM_IN1_VCMAP") {
                throw std::runtime_error("automatmul " + what + ": " + k.kernel_source +
                                         " has an in1 request-VC map (AMM_IN1_VCMAP), not checked against the collective's "
                                         "other streams");
            }
        }
    }
}

}  // namespace ttnn::experimental::prim::automatmul::ccl
