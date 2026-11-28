// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell compute (always fp32 DEST: the cross-device sums and the LayerNorm stay fp32 whatever the caller asks).
//   kw_partial(k)   band (R x Kt_a) @ wk -> cb_k_partial (R x 4 fp32), packer L1 accumulation over K-blocks
//   kw_send(k)      k START rows -> cb_kw_send (exchange dtype)
//   kw_partial(w)   re-pushed band @ weights_proj -> cb_w_partial (R x Hw fp32)
//   kw_send(w)      w START rows
//   relay(k)        RELAY rows FWD then BWD: partial + arrival -> cb_kw_send (early_k_relay: right after the k
//                   STARTs, before the w partial, so the chain does not wait behind it); the partial is copied into
//                   cb_relay_acc before the arrival lands, the arrival is added in the packer (fp32 L1 accumulation)
//   combine(k)      FIN rows: partial + arrivals -> cb_k_sum (fp32): partial seeded first, each arrival accumulated
//                   in the packer as soon as it lands (fewer hops first), then the key LayerNorm -> cb_k_cache (bf8);
//                   rope_hadamard: LayerNorm -> cb_k_norm (fp32), RoPE at the rows' positions + rotation
//                   (indexer_fused_rope.hpp) -> cb_k_cache
//   combine(w)      RELAY rows FWD then BWD; FIN rows -> cb_weights_out (bf16)
// Every fp32 partial enters DEST through an fp32 unpack-to-dest copy; arrivals are added on the SFPU (w) or by the
// packer's fp32 L1 accumulation (k), so no cross-device sum passes through a SrcA/SrcB register.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "indexer_fused_roles.hpp"
#include "indexer_fused_rope.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;
using namespace indexer_fused;

constexpr uint32_t cb_hidden_band = get_compile_time_arg_val(0);
constexpr uint32_t cb_wk_block = get_compile_time_arg_val(1);
constexpr uint32_t cb_wp_block = get_compile_time_arg_val(2);
constexpr uint32_t cb_meta = get_compile_time_arg_val(3);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(4);
constexpr uint32_t cb_beta = get_compile_time_arg_val(5);
constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(6);
constexpr uint32_t cb_land_k_fwd = get_compile_time_arg_val(7);
constexpr uint32_t cb_land_k_bwd = cb_land_k_fwd + 1;
constexpr uint32_t cb_land_w_fwd = cb_land_k_fwd + 2;
constexpr uint32_t cb_land_w_bwd = cb_land_k_fwd + 3;
constexpr uint32_t cb_k_partial = get_compile_time_arg_val(8);
constexpr uint32_t cb_w_partial = get_compile_time_arg_val(9);
constexpr uint32_t cb_kw_send = get_compile_time_arg_val(10);
constexpr uint32_t cb_k_sum = get_compile_time_arg_val(11);
constexpr uint32_t cb_k_cent = get_compile_time_arg_val(12);
constexpr uint32_t cb_ln_stat = get_compile_time_arg_val(13);
constexpr uint32_t cb_k_cache = get_compile_time_arg_val(14);
constexpr uint32_t cb_weights_out = get_compile_time_arg_val(15);
constexpr uint32_t R = get_compile_time_arg_val(16);
constexpr uint32_t Kt_a = get_compile_time_arg_val(17);
constexpr uint32_t kb_a = get_compile_time_arg_val(18);
constexpr uint32_t Hw = get_compile_time_arg_val(19);
constexpr uint32_t S_t = get_compile_time_arg_val(20);
constexpr uint32_t Rb = get_compile_time_arg_val(21);
constexpr uint32_t G = get_compile_time_arg_val(22);
constexpr uint32_t ring = get_compile_time_arg_val(23);
constexpr uint32_t eps_bits = get_compile_time_arg_val(24);
constexpr bool rope = get_compile_time_arg_val(25) != 0;
constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(26);
constexpr uint32_t cb_rot = get_compile_time_arg_val(27);
constexpr uint32_t cb_trans = get_compile_time_arg_val(28);
constexpr uint32_t cb_rot_ext = get_compile_time_arg_val(29);
constexpr uint32_t cb_rope_in = get_compile_time_arg_val(30);
constexpr uint32_t cb_k_norm = get_compile_time_arg_val(31);
constexpr bool early_k_relay = get_compile_time_arg_val(32) != 0;
constexpr uint32_t cb_relay_acc = get_compile_time_arg_val(33);
constexpr uint32_t num_k_blocks = Kt_a / kb_a;

using ckl::Dst;
using ckl::InputTileMapping;
using ckl::PopPolicy;
using ckl::PushPolicy;
using ckl::ReservePolicy;
using ckl::WaitPolicy;

// Caller-managed (already fronted) tile window at a runtime base: one row's tiles of a resident CB.
template <uint32_t cb>
constexpr auto resident() {
    return ckl::input(
        cb,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Offset);
}

template <uint32_t cb_out>
constexpr auto entry_out() {
    return ckl::output(cb_out, ReservePolicy::Upfront, PushPolicy::AtEnd);
}

// One entry: an fp32 partial row (n tiles at `base`) -> cb_out.
template <uint32_t cb_src, uint32_t cb_out>
ALWI void copy_entry(DataflowBuffer& src, DataflowBuffer& out, uint32_t base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// partial + one arrival -> cb_out.
template <uint32_t cb_src, uint32_t cb_land, uint32_t cb_out>
ALWI void add1_entry(DataflowBuffer& src, DataflowBuffer& land, DataflowBuffer& out, uint32_t base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::CopyTile<resident<cb_land>(), Dst::D1>{land, base},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// partial + both arrivals -> cb_out.
template <uint32_t cb_src, uint32_t cb_land_a, uint32_t cb_land_b, uint32_t cb_out>
ALWI void add2_entry(
    DataflowBuffer& src, DataflowBuffer& la, DataflowBuffer& lb, DataflowBuffer& out, uint32_t base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::CopyTile<resident<cb_land_a>(), Dst::D1>{la, base},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::CopyTile<resident<cb_land_b>(), Dst::D1>{lb, base},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// A FIN row: partial + whichever arrivals its role expects.
template <uint32_t cb_src, uint32_t cb_fwd, uint32_t cb_bwd, uint32_t cb_out>
ALWI void fin_entry(
    const Role& r,
    DataflowBuffer& src,
    DataflowBuffer& lf,
    DataflowBuffer& lb,
    DataflowBuffer& out,
    uint32_t base,
    uint32_t n) {
    if (r.expect_fwd && r.expect_bwd) {
        add2_entry<cb_src, cb_fwd, cb_bwd, cb_out>(src, lf, lb, out, base, n);
    } else if (r.expect_fwd) {
        add1_entry<cb_src, cb_fwd, cb_out>(src, lf, out, base, n);
    } else if (r.expect_bwd) {
        add1_entry<cb_src, cb_bwd, cb_out>(src, lb, out, base, n);
    } else {
        copy_entry<cb_src, cb_out>(src, out, base, n);
    }
}

// partial + three arrivals (each at its own tile offset) -> cb_out.
template <uint32_t cb_src, uint32_t cb_a, uint32_t cb_b, uint32_t cb_c, uint32_t cb_out>
ALWI void add3_entry(
    DataflowBuffer& src,
    DataflowBuffer& a,
    DataflowBuffer& b,
    DataflowBuffer& c,
    DataflowBuffer& out,
    uint32_t base,
    uint32_t oa,
    uint32_t ob,
    uint32_t oc,
    uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::CopyTile<resident<cb_a>(), Dst::D1>{a, oa},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::CopyTile<resident<cb_b>(), Dst::D1>{b, ob},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::CopyTile<resident<cb_c>(), Dst::D1>{c, oc},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// partial + two arrivals at their own offsets -> cb_out.
template <uint32_t cb_src, uint32_t cb_a, uint32_t cb_b, uint32_t cb_out>
ALWI void add2o_entry(
    DataflowBuffer& src,
    DataflowBuffer& a,
    DataflowBuffer& b,
    DataflowBuffer& out,
    uint32_t base,
    uint32_t oa,
    uint32_t ob,
    uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::CopyTile<resident<cb_a>(), Dst::D1>{a, oa},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::CopyTile<resident<cb_b>(), Dst::D1>{b, ob},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// fp32 partial row (n tiles at `base`) -> caller-reserved window of cb_out at `out_base` (fp32, exact copy).
template <uint32_t cb_src, uint32_t cb_out>
ALWI void seed_entry(DataflowBuffer& src, DataflowBuffer& out, uint32_t base, uint32_t out_base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::PackTile<ckl::output(
            cb_out,
            ReservePolicy::None,
            PushPolicy::None,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Offset)>{out, out_base});
}

// cb_out[out_base + j] += arrival[base + j] in the packer (fp32 L1 accumulation), j < n. The arrival enters DEST
// through a plain copy (bf16 -> fp32 is exact): one single-format chain instead of a per-tile two-format add.
template <uint32_t cb_land, uint32_t cb_out>
ALWI void acc_entry(DataflowBuffer& land, DataflowBuffer& out, uint32_t base, uint32_t out_base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<resident<cb_land>(), Dst::D0>{land, base},
        ckl::PackTile<ckl::output(
            cb_out,
            ReservePolicy::None,
            PushPolicy::None,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Strided,
            ckl::DestAccumulation::Disabled,
            ckl::L1Accumulation::AddToExisting)>{out, ckl::StridedTileRange{out_base, n}});
}

// Partial projection of the resident band: R x cols fp32, accumulated in place in L1 across the K-blocks.
template <typename Buf>
ALWI void kw_partial(Buf& band, Buf& w, Buf& out, uint32_t cols, uint32_t out_cb) {
    cb_reserve_back(out_cb, R * cols);
    ckl::matmul_block<
        false,
        true,
        ckl::LastBlockTarget::Interm,
        ckl::OutputCBLayout::TileRowMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::NoPostCompute,
        ckl::NoPreKBlock,
        ckl::NoPostKBlock,
        0,
        ckl::NoKBlockInnerDimFn,
        ckl::NoIn0Source,
        ckl::NoIn1BaseOffset,
        true>(band, w, out, out, ckl::MatmulBlockShape::of(R, 1, 1, cols, kb_a, num_k_blocks));
    // The Interm + packer_l1_acc path leaves the packer accumulating into L1 (matmul_block_helpers.inl:414) and the
    // helper has no reset; every later pack of this kernel must overwrite.
    pack_reconfig_l1_acc(0);
    cb_push_back(out_cb, R * cols);
    cb_wait_front(out_cb, R * cols);
}

void kernel_main() {
    const uint32_t p = get_common_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    if (rows == 0) {
        return;
    }
#ifdef IF_ABL_A
    return;
#endif

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_hidden_band, cb_wk_block, cb_k_partial);

    cb_wait_front(cb_meta, 1);
    const uint32_t o_t = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);
    const Geometry geo{G, p, S_t, Rb, ring != 0, o_t};
    const uint32_t hs = land_slots(geo);

    DataflowBuffer band(cb_hidden_band), wk(cb_wk_block), wp(cb_wp_block);
    DataflowBuffer kpart(cb_k_partial), wpart(cb_w_partial), send(cb_kw_send);
    DataflowBuffer lkf(cb_land_k_fwd), lkb(cb_land_k_bwd), lwf(cb_land_w_fwd), lwb(cb_land_w_bwd);
    DataflowBuffer ksum(cb_k_sum), kcent(cb_k_cent), stat(cb_ln_stat), kcache(cb_k_cache);
    DataflowBuffer gamma(cb_gamma), beta(cb_beta), scaler(cb_reduce_scaler), wout(cb_weights_out);
    DataflowBuffer racc(cb_relay_acc);

    bool landed[2][2] = {{false, false}, {false, false}};
    auto front_landing = [&](uint32_t part, uint32_t dir) {
        if (!landed[part][dir]) {
            cb_wait_front(cb_land_k_fwd + 2 * part + dir, R * hs * (part == PART_K ? 4 : Hw));
            landed[part][dir] = true;
        }
    };
    auto front_fin = [&](uint32_t part, const Role& r) {
        if (r.expect_fwd) {
            front_landing(part, FWD);
        }
        if (r.expect_bwd) {
            front_landing(part, BWD);
        }
    };

    // ---- k partial, k STARTs ----
    {
        MaybeDeviceZoneScope("a_kmm");
        kw_partial(band, wk, kpart, 4, cb_k_partial);
    }
    for (uint32_t i = 0; i < rows; ++i) {
        if (role_of(geo, PART_K, r0 + i).kind == START) {
            copy_entry<cb_k_partial, cb_kw_send>(kpart, send, i * 4, 4);
        }
    }
    auto k_relays = [&]() {
        MaybeDeviceZoneScope("a_krel");
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t i = 0; i < rows; ++i) {
                const Role r = role_of(geo, PART_K, r0 + i);
                if (r.kind != RELAY || r.dir != dir) {
                    continue;
                }
                cb_reserve_back(cb_relay_acc, 4);
                seed_entry<cb_k_partial, cb_relay_acc>(kpart, racc, i * 4, 0, 4);
                front_landing(PART_K, dir);
                if (dir == FWD) {
                    acc_entry<cb_land_k_fwd, cb_relay_acc>(lkf, racc, i * 4, 0, 4);
                } else {
                    acc_entry<cb_land_k_bwd, cb_relay_acc>(lkb, racc, i * 4, 0, 4);
                }
                cb_push_back(cb_relay_acc, 4);
                ckl::eltwise_chain(
                    ckl::IterationShape::tiles(4),
                    ckl::CopyTile<
                        ckl::input(cb_relay_acc, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                        Dst::D0>{racc},
                    ckl::PackTile<entry_out<cb_kw_send>()>{send});
            }
        }
    };
    if constexpr (early_k_relay) {
        k_relays();
    }
    // ---- w partial, w STARTs ----
    {
        MaybeDeviceZoneScope("a_wmm");
        kw_partial(band, wp, wpart, Hw, cb_w_partial);
    }
    for (uint32_t i = 0; i < rows; ++i) {
        if (role_of(geo, PART_W, r0 + i).kind == START) {
            copy_entry<cb_w_partial, cb_kw_send>(wpart, send, i * Hw, Hw);
        }
    }
    MaybeDeviceZoneScope("a_comb");
    if constexpr (!early_k_relay) {
        k_relays();
    }
    // ---- k FIN rows: complete fp32 sum, then the key LayerNorm over the whole fin block ----
    {
        MaybeDeviceZoneScope("a_kfin");
        // The fp32 sum is seeded with the partial (pass 0), then each arrival is packer-accumulated as soon as it
        // lands: the side with fewer hops first (pass 1, it lands first), the other side last (pass 2).
        uint32_t n_fin = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            n_fin += role_of(geo, PART_K, r0 + i).kind == FIN ? 1 : 0;
        }
        if (n_fin > 0) {
            cb_reserve_back(cb_k_sum, n_fin * 4);
        }
        for (uint32_t pass = 0; pass < 3; ++pass) {
            uint32_t j = 0;
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t m = r0 + i;
                const Role r = role_of(geo, PART_K, m);
                if (r.kind != FIN) {
                    continue;
                }
                if (pass == 0) {
                    seed_entry<cb_k_partial, cb_k_sum>(kpart, ksum, i * 4, j * 4, 4);
                } else {
                    const bool fwd_near = r.expect_fwd && (!r.expect_bwd || fin_hops(geo, PART_K, m, FWD) <=
                                                                                fin_hops(geo, PART_K, m, BWD));
                    const bool use_fwd = pass == 1 ? fwd_near : !fwd_near && r.expect_fwd;
                    const bool use_bwd = pass == 1 ? !fwd_near && r.expect_bwd : fwd_near && r.expect_bwd;
                    if (use_fwd) {
                        front_landing(PART_K, FWD);
                        for (uint32_t h = 0; h < fin_hops(geo, PART_K, m, FWD); ++h) {
                            acc_entry<cb_land_k_fwd, cb_k_sum>(lkf, ksum, (i * hs + h) * 4, j * 4, 4);
                        }
                    } else if (use_bwd) {
                        front_landing(PART_K, BWD);
                        for (uint32_t h = 0; h < fin_hops(geo, PART_K, m, BWD); ++h) {
                            acc_entry<cb_land_k_bwd, cb_k_sum>(lkb, ksum, (i * hs + h) * 4, j * 4, 4);
                        }
                    }
                }
                ++j;
            }
        }
        if (n_fin > 0) {
            cb_push_back(cb_k_sum, n_fin * 4);
        }
        if (n_fin > 0) {
            MaybeDeviceZoneScope("a_ln");
            const auto grid = ckl::IterationShape::grid(n_fin, 4);
            // mean
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(n_fin, 4));
            // x - mean
            ckl::sub<
                ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_cent)>(grid, ksum, stat, kcent);
            // (x - mean)^2
            ckl::square<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block),
                ckl::output(cb_k_sum)>(grid, kcent, ksum);
            // rstd = 1 / sqrt(mean((x - mean)^2) + eps), eps + rsqrt applied to the reduce's DEST tile before it is
            // packed, on the column-0 faces only (a row reduce leaves its values there; the chain's AddUnary / Rsqrt
            // take no VectorMode and cost 0.6 us more per row on the full tile)
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(
                ksum,
                scaler,
                stat,
                ckl::ReduceInputBlockShape::of(n_fin, 4),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                [](uint32_t dst) {
                    binop_with_scalar_tile_init();
                    add_unary_tile(dst, eps_bits, VectorMode::C);
                    rsqrt_tile_init();
                    rsqrt_tile(dst, VectorMode::C);
                });
            // (x - mean) * rstd
            ckl::mul<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_sum)>(grid, kcent, stat, ksum);
            // * gamma
            ckl::mul<
                ckl::input(cb_k_sum),
                ckl::input(
                    cb_gamma, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row),
                ckl::output(cb_k_cent)>(grid, ksum, gamma, kcent);
            // + beta -> bf8 cache rows; rope_hadamard: fp32 rows, then RoPE at the rows' positions + rotation
            constexpr auto beta_in = ckl::input(
                cb_beta, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row);
            if constexpr (rope) {
                DataflowBuffer knorm(cb_k_norm), cs(cb_rope_cs), rot(cb_rot), trans(cb_trans), ext(cb_rot_ext);
                DataflowBuffer rin(cb_rope_in);
                ckl::add<ckl::input(cb_k_cent), beta_in, ckl::output(cb_k_norm)>(grid, kcent, beta, knorm);
                build_rot_ext<cb_trans, cb_rot, cb_rot_ext>(trans, rot, ext);
                cb_wait_front(cb_k_norm, n_fin * 4);
                cb_wait_front(cb_rope_cs, n_fin * 4);
                rope_rotate_block<cb_k_norm, cb_rope_cs, cb_rope_in, cb_rot_ext, cb_k_cache>(
                    knorm, cs, rin, ext, kcache, n_fin, 1, 0, 4, 0, 2 * n_fin);
                cb_pop_front(cb_k_norm, n_fin * 4);
                cb_pop_front(cb_rope_cs, n_fin * 4);
                cb_pop_front(cb_rot_ext, 24);
            } else {
                ckl::add<ckl::input(cb_k_cent), beta_in, ckl::output(cb_k_cache)>(grid, kcent, beta, kcache);
            }
            cb_pop_front(cb_gamma, 4);
            cb_pop_front(cb_beta, 4);
            cb_pop_front(cb_reduce_scaler, 1);
        }
    }
    // ---- w relays (FWD, then BWD) ----
    {
        MaybeDeviceZoneScope("a_wrel");
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t i = 0; i < rows; ++i) {
                const Role r = role_of(geo, PART_W, r0 + i);
                if (r.kind != RELAY || r.dir != dir) {
                    continue;
                }
                front_landing(PART_W, dir);
                if (dir == FWD) {
                    add1_entry<cb_w_partial, cb_land_w_fwd, cb_kw_send>(wpart, lwf, send, i * Hw, Hw);
                } else {
                    add1_entry<cb_w_partial, cb_land_w_bwd, cb_kw_send>(wpart, lwb, send, i * Hw, Hw);
                }
            }
        }
    }
    // ---- w FIN rows -> head weights ----
    {
        MaybeDeviceZoneScope("a_wfin");
        for (uint32_t i = 0; i < rows; ++i) {
            const Role r = role_of(geo, PART_W, r0 + i);
            if (r.kind != FIN) {
                continue;
            }
            front_fin(PART_W, r);
            const uint32_t m = r0 + i;
            const uint32_t nf = r.expect_fwd ? fin_hops(geo, PART_W, m, FWD) : 0;
            const uint32_t nb = r.expect_bwd ? fin_hops(geo, PART_W, m, BWD) : 0;
            const uint32_t f0 = (i * hs) * Hw, b0 = (i * hs) * Hw;
            if (nf + nb == 3) {
                if (nf == 3) {
                    add3_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_fwd, cb_land_w_fwd, cb_weights_out>(
                        wpart, lwf, lwf, lwf, wout, i * Hw, f0, f0 + Hw, f0 + 2 * Hw, Hw);
                } else if (nf == 2) {
                    add3_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_fwd, cb_land_w_bwd, cb_weights_out>(
                        wpart, lwf, lwf, lwb, wout, i * Hw, f0, f0 + Hw, b0, Hw);
                } else if (nf == 1) {
                    add3_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_bwd, cb_land_w_bwd, cb_weights_out>(
                        wpart, lwf, lwb, lwb, wout, i * Hw, f0, b0, b0 + Hw, Hw);
                } else {
                    add3_entry<cb_w_partial, cb_land_w_bwd, cb_land_w_bwd, cb_land_w_bwd, cb_weights_out>(
                        wpart, lwb, lwb, lwb, wout, i * Hw, b0, b0 + Hw, b0 + 2 * Hw, Hw);
                }
            } else if (nf + nb == 2) {
                if (nf == 2) {
                    add2o_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_fwd, cb_weights_out>(
                        wpart, lwf, lwf, wout, i * Hw, f0, f0 + Hw, Hw);
                } else if (nf == 1) {
                    add2o_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_bwd, cb_weights_out>(
                        wpart, lwf, lwb, wout, i * Hw, f0, b0, Hw);
                } else {
                    add2o_entry<cb_w_partial, cb_land_w_bwd, cb_land_w_bwd, cb_weights_out>(
                        wpart, lwb, lwb, wout, i * Hw, b0, b0 + Hw, Hw);
                }
            } else {
                fin_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_bwd, cb_weights_out>(
                    r, wpart, lwf, lwb, wout, i * Hw, Hw);
            }
        }
    }
    cb_pop_front(cb_k_partial, R * 4);
    cb_pop_front(cb_w_partial, R * Hw);
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t dir = 0; dir < 2; ++dir) {
            if (landed[part][dir]) {
                cb_pop_front(cb_land_k_fwd + 2 * part + dir, R * hs * (part == PART_K ? 4 : Hw));
            }
        }
    }
}
