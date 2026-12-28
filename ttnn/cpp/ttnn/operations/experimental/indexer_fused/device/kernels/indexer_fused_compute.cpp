// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell compute (always fp32 DEST: the partial sums and the LayerNorm accumulate in fp32 whatever the caller asks;
// the partials cross devices in the exchange dtype, bf16, re-rounded at every relay hop). Per
// row block (the cell's rows in passes of Rp), in this order:
//   kw_partial(k)   band (Rp x Kt_a) @ wk -> cb_k_partial (Rp x 4 fp32), packer L1 accumulation over K-blocks
//   kw_send(k)      k START rows -> cb_kw_send (exchange dtype)
//   kw_partial(w)   re-pushed band @ weights_proj -> cb_w_partial (Rp x Hw fp32)
//   kw_send(w)      w START rows
//   relay(k)        RELAY rows FWD then BWD: partial + arrival -> cb_kw_send, right after the k STARTs and
//                   before the w partial, so the chain does not wait behind it; the partial is copied into
//                   cb_relay_acc before the arrival lands, the arrival is added in the packer (fp32 L1 accumulation)
//   combine(k)      FIN rows, one DEST window per row: the fp32 partial (unpack-to-dest), each arrival added in DEST
//                   as I @ arrival as soon as it lands (fewer hops first), the key LayerNorm in place (SFPU, then
//                   * gamma + beta on the FPU) -> cb_k_cache; rope_hadamard: -> cb_k_norm (fp32), RoPE at the
//                   rows' positions + rotation (indexer_fused_rope.hpp) -> cb_k_cache, with key_limit clamped and
//                   rounded to BFP4 in DEST first
//   combine(w)      RELAY rows FWD then BWD; FIN rows -> cb_weights_out (bf16)
//   then, before the next block, cb_kw_send is padded to its end, so every block's entries start at its base (where
//   the ports read them).
// Every fp32 partial enters DEST through an fp32 unpack-to-dest copy; arrivals are added on the SFPU (w), by the
// packer's fp32 L1 accumulation (k relays) or by an fp32 DEST-accumulating identity matmul (k FIN), so no cross-device
// sum passes through a SrcA/SrcB register.
#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "indexer_fused_matmul_block.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "indexer_fused_args.hpp"
#include "indexer_fused_roles.hpp"
#include "indexer_fused_rope.hpp"
#include "key_ln_sfpu.hpp"
#include "indexer_fused_dest_reuse_bcast.hpp"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

namespace ckl = indexer_fused_ckl;
using namespace indexer_fused;

namespace ct = indexer_fused::a_compute_ct;
// The fp32 k row is held in DEST[0..kTileRowTiles) for the FIN sum and the key LayerNorm (one DEST window).
static_assert(kTileRowTiles == 4, "key_ln_sfpu and the k FIN row's DEST window are laid out for a 4-tile row");
constexpr uint32_t cb_hidden_band = get_compile_time_arg_val(ct::CB_HIDDEN_BAND);
constexpr uint32_t cb_wk_block = get_compile_time_arg_val(ct::CB_WK_BLOCK);
constexpr uint32_t cb_wp_block = get_compile_time_arg_val(ct::CB_WP_BLOCK);
constexpr uint32_t cb_meta = get_compile_time_arg_val(ct::CB_META);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(ct::CB_GAMMA);
constexpr uint32_t cb_beta = get_compile_time_arg_val(ct::CB_BETA);
constexpr uint32_t cb_ident =
    get_compile_time_arg_val(ct::CB_IDENT);  // I @ arrival: the in-DEST k sum (reader fills it)
constexpr uint32_t cb_land_k_fwd = get_compile_time_arg_val(ct::CB_LAND_K_FWD);
constexpr uint32_t cb_land_k_bwd = cb_land_k_fwd + 1;
constexpr uint32_t cb_land_w_fwd = cb_land_k_fwd + 2;
constexpr uint32_t cb_land_w_bwd = cb_land_k_fwd + 3;
constexpr uint32_t cb_k_partial = get_compile_time_arg_val(ct::CB_K_PARTIAL);
constexpr uint32_t cb_w_partial = get_compile_time_arg_val(ct::CB_W_PARTIAL);
constexpr uint32_t cb_kw_send = get_compile_time_arg_val(ct::CB_KW_SEND);
constexpr uint32_t cb_fp32_srca_fmt = get_compile_time_arg_val(ct::CB_FP32_SRCA_FMT);
constexpr uint32_t cb_k_cache = get_compile_time_arg_val(ct::CB_K_CACHE);
constexpr uint32_t cb_weights_out = get_compile_time_arg_val(ct::CB_WEIGHTS_OUT);
constexpr uint32_t R = get_compile_time_arg_val(ct::R);
constexpr uint32_t Kt_a = get_compile_time_arg_val(ct::KT_A);
constexpr uint32_t kb_a = get_compile_time_arg_val(ct::KB_A);
constexpr uint32_t Hw = get_compile_time_arg_val(ct::HW);
constexpr uint32_t S_t = get_compile_time_arg_val(ct::S_T);
constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
constexpr uint32_t G = get_compile_time_arg_val(ct::G);
constexpr uint32_t ring = get_compile_time_arg_val(ct::RING);
constexpr uint32_t eps_bits = get_compile_time_arg_val(ct::EPS_BITS);
constexpr bool key_rotation_only = get_compile_time_arg_val(ct::KEY_ROTATION_ONLY) != 0;
constexpr bool rope = get_compile_time_arg_val(ct::ROPE) != 0;
constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(ct::CB_ROPE_CS);
constexpr uint32_t cb_rot = get_compile_time_arg_val(ct::CB_ROT);
constexpr uint32_t cb_trans = get_compile_time_arg_val(ct::CB_TRANS);
constexpr uint32_t cb_rot_ext = get_compile_time_arg_val(ct::CB_ROT_EXT);
constexpr uint32_t cb_rope_in = get_compile_time_arg_val(ct::CB_ROPE_IN);
constexpr uint32_t cb_k_norm = get_compile_time_arg_val(ct::CB_K_NORM);
constexpr uint32_t cb_relay_acc = get_compile_time_arg_val(ct::CB_RELAY_ACC);
constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
constexpr uint32_t key_limit_bits = get_compile_time_arg_val(ct::KEY_LIMIT_BITS);
constexpr uint32_t num_k_blocks = Kt_a / kb_a;
constexpr uint32_t Rp = rows_per_block(R, row_blocks);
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

// DEST[0..kTileRowTiles) += I @ row i of land: a bf16 arrival added into the fp32 row held in DEST by the FPU (the
// matmul accumulates in fp32; the arrival sits in SrcA, the identity in SrcB, so HiFi2 covers it exactly).
template <uint32_t cb_land>
ALWI void acc_arrival_dest(uint32_t i) {
    reconfig_data_format(cb_land, cb_ident);
    matmul_init(cb_ident, cb_land);
    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
        matmul_tiles(cb_ident, cb_land, 0, i * kTileRowTiles + j, j);
    }
}

// Key LayerNorm of the fp32 row in DEST[0..3], in place: SFPU mean / rstd / normalize (key_ln_sfpu.hpp), then
// * gamma and + beta on the FPU with the DEST tile as SrcA and the row-broadcast affine tile as SrcB.
// One DEST window (key_ln_sfpu.hpp and indexer_fused_dest_reuse_bcast.hpp wrap the LLK calls): the helpers
// (ckl::reduce x2, sub, square, mul x2, add) would take seven CB round trips of R x 4 fp32 tiles, since no helper
// keeps a row in DEST across a row reduce and DestReuseBinary has no broadcast CB operand. FIN + LayerNorm on one core
// is about 1.4x faster this way.
ALWI void key_ln_dest() {
    key_ln_tile_init();
    key_ln_tile<eps_bits>();
    // SrcA takes its format from a plain fp32 CB: the unpack-to-dest partial's format moves DEST to SrcA at bf16
    // precision.
    reconfig_data_format(cb_fp32_srca_fmt, cb_gamma);
    dest_reuse_bcast_row_init<EltwiseBinaryType::ELWMUL>(cb_gamma);
    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
        dest_reuse_bcast_row_tile<EltwiseBinaryType::ELWMUL>(cb_gamma, j, j);
    }
    reconfig_data_format_srcb(cb_gamma, cb_beta);
    dest_reuse_bcast_row_init<EltwiseBinaryType::ELWADD>(cb_beta);
    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
        dest_reuse_bcast_row_tile<EltwiseBinaryType::ELWADD>(cb_beta, j, j);
    }
}

// Partial projection of the resident band: Rp x cols fp32, accumulated in place in L1 across the K-blocks.
template <typename Buf>
ALWI void kw_partial(Buf& band, Buf& w, Buf& out, uint32_t cols, uint32_t out_cb) {
    cb_reserve_back(out_cb, Rp * cols);
    ckl::matmul_block<
        false,
        true,
        ckl::LastBlockTarget::Interm,
        ckl::OutputCBLayout::TileRowMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        true>(band, w, out, out, ckl::MatmulBlockShape::of(Rp, 1, 1, cols, kb_a, num_k_blocks));
    // The Interm + packer_l1_acc path leaves the packer accumulating into L1 (indexer_fused_matmul_block.hpp) and the
    // helper has no reset; every later pack of this kernel must overwrite.
    pack_reconfig_l1_acc(0);
    cb_push_back(out_cb, Rp * cols);
    cb_wait_front(out_cb, Rp * cols);
}

void kernel_main() {
    const uint32_t p = get_common_arg_val<uint32_t>(a_compute_common::P);
    const uint32_t r0 = get_arg_val<uint32_t>(a_core_rt::R0);
    const uint32_t rows = get_arg_val<uint32_t>(a_core_rt::ROWS);
    if (rows == 0) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_hidden_band, cb_wk_block, cb_k_partial);

    cb_wait_front(cb_meta, 1);
    const uint32_t o_t = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);
    const Geometry geo{G, p, S_t, Rb, ring != 0, o_t};

    DataflowBuffer band(cb_hidden_band), wk(cb_wk_block), wp(cb_wp_block);
    DataflowBuffer kpart(cb_k_partial), wpart(cb_w_partial), send(cb_kw_send);
    DataflowBuffer lkf(cb_land_k_fwd), lkb(cb_land_k_bwd), lwf(cb_land_w_fwd), lwb(cb_land_w_bwd);
    DataflowBuffer kcache(cb_k_cache);
    DataflowBuffer wout(cb_weights_out);
    DataflowBuffer racc(cb_relay_acc);

    bool consts_fronted = false;
    for (uint32_t b = 0; b < row_blocks; ++b) {
        const uint32_t rb0 = r0 + b * Rp;
        const uint32_t rows_b = block_rows(rows, Rp, b);
        bool landed[2][2] = {{false, false}, {false, false}};
        auto front_landing = [&](uint32_t part, uint32_t dir) {
            if (!landed[part][dir]) {
                cb_wait_front(cb_land_k_fwd + 2 * part + dir, Rp * (part == PART_K ? kTileRowTiles : Hw));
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
            DeviceZoneScopedN("a_kmm");
            kw_partial(band, wk, kpart, kTileRowTiles, cb_k_partial);
        }
        for (uint32_t i = 0; i < rows_b; ++i) {
            if (role_of(geo, PART_K, rb0 + i).kind == START) {
                copy_entry<cb_k_partial, cb_kw_send>(kpart, send, i * kTileRowTiles, kTileRowTiles);
            }
        }
        {
            DeviceZoneScopedN("a_krel");
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t i = 0; i < rows_b; ++i) {
                    const Role r = role_of(geo, PART_K, rb0 + i);
                    if (r.kind != RELAY || r.dir != dir) {
                        continue;
                    }
                    cb_reserve_back(cb_relay_acc, kTileRowTiles);
                    seed_entry<cb_k_partial, cb_relay_acc>(kpart, racc, i * kTileRowTiles, 0, kTileRowTiles);
                    front_landing(PART_K, dir);
                    if (dir == FWD) {
                        acc_entry<cb_land_k_fwd, cb_relay_acc>(lkf, racc, i * kTileRowTiles, 0, kTileRowTiles);
                    } else {
                        acc_entry<cb_land_k_bwd, cb_relay_acc>(lkb, racc, i * kTileRowTiles, 0, kTileRowTiles);
                    }
                    cb_push_back(cb_relay_acc, kTileRowTiles);
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(kTileRowTiles),
                        ckl::CopyTile<
                            ckl::input(cb_relay_acc, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                            Dst::D0>{racc},
                        ckl::PackTile<entry_out<cb_kw_send>()>{send});
                }
            }
        }
        // ---- w partial, w STARTs ----
        {
            DeviceZoneScopedN("a_wmm");
            kw_partial(band, wp, wpart, Hw, cb_w_partial);
        }
        for (uint32_t i = 0; i < rows_b; ++i) {
            if (role_of(geo, PART_W, rb0 + i).kind == START) {
                copy_entry<cb_w_partial, cb_kw_send>(wpart, send, i * Hw, Hw);
            }
        }
        DeviceZoneScopedN("a_comb");
        // ---- k FIN rows: one DEST window per row: fp32 sum, key LayerNorm, affine -> cache (rope_hadamard:
        // cb_k_norm) ----
        {
            DeviceZoneScopedN("a_kfin");
            uint32_t n_fin = 0;
            for (uint32_t i = 0; i < rows_b; ++i) {
                n_fin += role_of(geo, PART_K, rb0 + i).kind == FIN ? 1 : 0;
            }
            if (n_fin > 0) {
                constexpr uint32_t cb_ln_out = (rope || key_rotation_only) ? cb_k_norm : cb_k_cache;
                if (!consts_fronted) {
                    cb_wait_front(cb_ident, 1);
                    cb_wait_front(cb_gamma, kTileRowTiles);
                    cb_wait_front(cb_beta, kTileRowTiles);
                }
                for (uint32_t i = 0; i < rows_b; ++i) {
                    const uint32_t m = rb0 + i;
                    const Role r = role_of(geo, PART_K, m);
                    if (r.kind != FIN) {
                        continue;
                    }
                    const bool fwd_near = r.expect_fwd && (!r.expect_bwd || fin_hops(geo, PART_K, m, FWD) <=
                                                                                fin_hops(geo, PART_K, m, BWD));
                    tile_regs_acquire();
                    // The fp32 partial (unpack-to-dest, exact), then each arrival added in DEST as it lands, the side
                    // with fewer hops first.
                    reconfig_data_format_srca(cb_k_partial);
                    copy_init(cb_k_partial);
                    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
                        copy_tile(cb_k_partial, i * kTileRowTiles + j, j);
                    }
                    for (uint32_t pass = 0; pass < 2; ++pass) {
                        const bool use_fwd = pass == 0 ? fwd_near : !fwd_near && r.expect_fwd;
                        const bool use_bwd = pass == 0 ? !fwd_near && r.expect_bwd : fwd_near && r.expect_bwd;
                        if (use_fwd) {
                            front_landing(PART_K, FWD);
                            acc_arrival_dest<cb_land_k_fwd>(i);
                        } else if (use_bwd) {
                            front_landing(PART_K, BWD);
                            acc_arrival_dest<cb_land_k_bwd>(i);
                        }
                    }
                    {
                        DeviceZoneScopedN("a_ln");
                        key_ln_dest();
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_ln_out, kTileRowTiles);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_ln_out);
                    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
                        pack_tile(j, cb_ln_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_ln_out, kTileRowTiles);
                    if constexpr (key_rotation_only) {
                        DataflowBuffer knorm(cb_k_norm), rot(cb_rot);
                        ckl::matmul_block<
                            false,
                            false,
                            ckl::LastBlockTarget::Out,
                            ckl::OutputCBLayout::SubblockMajor,
                            ckl::matmul_config::InitMode::Short,
                            ckl::InputPolicy::WaitAndPopPerKBlock,
                            ckl::InputPolicy::WaitAndRetainOnLastBlock>(
                            knorm,
                            rot,
                            kcache,
                            kcache,
                            ckl::MatmulBlockShape::of(1, 1, 1, kTileRowTiles, kTileRowTiles, 1));
                    }
                }
                if constexpr (rope) {
                    DataflowBuffer knorm(cb_k_norm), cs(cb_rope_cs), rot(cb_rot), trans(cb_trans), ext(cb_rot_ext);
                    DataflowBuffer rin(cb_rope_in);
                    if (!consts_fronted) {
                        build_rot_ext<cb_trans, cb_rot, cb_rot_ext>(trans, rot, ext);
                    }
                    cb_wait_front(cb_k_norm, n_fin * kTileRowTiles);
                    cb_wait_front(cb_rope_cs, n_fin * kRopeCsTiles);
                    // cb_rope_cs holds the rows' cos, then their sin.
                    using EncodeKeys = std::
                        conditional_t<key_limit_bits != 0, rope_detail::LimitKeys<key_limit_bits>, ckl::NoPostCompute>;
                    rope_rotate_block<cb_k_norm, cb_rope_cs, cb_rope_in, cb_rot_ext, cb_k_cache, EncodeKeys>(
                        knorm, cs, rin, ext, kcache, n_fin, 1, 0, kTileRowTiles, 0, kRopeRotTiles * n_fin);
                    cb_pop_front(cb_k_norm, n_fin * kTileRowTiles);
                    cb_pop_front(cb_rope_cs, n_fin * kRopeCsTiles);
                    if (b + 1 < row_blocks && n_fin < Rp) {
                        // rope_rotate_block addresses these by index: pad each to its end, so the next block's rows
                        // start at the bases again (the reader pads cb_rope_cs).
                        auto pad_own = [](uint32_t cb, uint32_t tiles) {
                            cb_reserve_back(cb, tiles);
                            cb_push_back(cb, tiles);
                            cb_wait_front(cb, tiles);
                            cb_pop_front(cb, tiles);
                        };
                        pad_own(cb_k_norm, (Rp - n_fin) * kTileRowTiles);
                        pad_own(cb_rope_in, (Rp - n_fin) * kRopeK);
                        cb_wait_front(cb_rope_cs, (Rp - n_fin) * kRopeCsTiles);
                        cb_pop_front(cb_rope_cs, (Rp - n_fin) * kRopeCsTiles);
                    }
                }
                consts_fronted = true;
            }
        }
        // ---- w relays (FWD, then BWD) ----
        {
            DeviceZoneScopedN("a_wrel");
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t i = 0; i < rows_b; ++i) {
                    const Role r = role_of(geo, PART_W, rb0 + i);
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
            DeviceZoneScopedN("a_wfin");
            for (uint32_t i = 0; i < rows_b; ++i) {
                const Role r = role_of(geo, PART_W, rb0 + i);
                if (r.kind != FIN) {
                    continue;
                }
                front_fin(PART_W, r);
                fin_entry<cb_w_partial, cb_land_w_fwd, cb_land_w_bwd, cb_weights_out>(
                    r, wpart, lwf, lwb, wout, i * Hw, Hw);
            }
        }
        cb_pop_front(cb_k_partial, Rp * kTileRowTiles);
        cb_pop_front(cb_w_partial, Rp * Hw);
        for (uint32_t part = 0; part < 2; ++part) {
            for (uint32_t dir = 0; dir < 2; ++dir) {
                if (landed[part][dir]) {
                    cb_pop_front(cb_land_k_fwd + 2 * part + dir, Rp * (part == PART_K ? kTileRowTiles : Hw));
                }
            }
        }
        if (b + 1 < row_blocks) {
            // Pad cb_kw_send to its end: the next block's entries start at its base again.
            const uint32_t used =
                for_each_send(geo, rb0, rows_b, Hw, [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {});
            const uint32_t pad = Rp * (kTileRowTiles + Hw) - used;  // Rp x the planner's E
            if (pad > 0) {
                cb_reserve_back(cb_kw_send, pad);
                cb_push_back(cb_kw_send, pad);
            }
        }
    }
    if (consts_fronted) {
        cb_pop_front(cb_gamma, kTileRowTiles);
        cb_pop_front(cb_beta, kTileRowTiles);
        cb_pop_front(cb_ident, 1);
        if constexpr (rope) {
            cb_pop_front(cb_rot_ext, kRopeExtTiles);
        } else if constexpr (key_rotation_only) {
            cb_pop_front(cb_rot, kRopeTiles);
        }
    }
}
