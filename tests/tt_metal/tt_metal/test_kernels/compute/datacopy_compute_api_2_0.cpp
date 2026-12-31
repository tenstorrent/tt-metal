// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 datacopy (Quasar and Blackhole): in DFB -> copy (FPU datacopy or unpack-to-dest) -> Dest -> pack -> out DFB,
// using only the id-free 2.0 compute API. Every op init runs before its op, every Dest use is a legacy
// tile_regs_acquire / commit / wait / release section, and the copy/pack TDMA sits between each wait/reserve and its
// pop/push.
//
// The copy path: copy_direct_to_dest_* (unpack-to-dest, under one experimental::tile_regs_borrow per block) for a
// Float32 input at 32-bit Dest, copy_src_to_dest_* (FPU datacopy) otherwise. Compile-time args: num_tiles (per compute
// thread), tiles_per_section (the tiles of one Dest section; each run uses the <tiles_per_section, 1> block forms and
// is a whole number of sections, so the block divides the full dim), mode: 0 = one run, 6 = three runs of 3, 5, 3
// sections, re-init between, 7 = two DFB pairs (in0 -> out0 then in1 -> out1, num_tiles / 2 each), 12 = early return by
// runtime arg skip: 1 = before compute_kernel_hw_startup, 2 = right after it, 3 = after one copied + packed section,
// inside a second section after its copy; 0 = one run. 20 = two runs of num_tiles / 2, the first packed with ReLU
// (pack_init<Relu::Zero>; 22: Relu::MaxThreshold, 23: Relu::MinThreshold, both at 0.5), the second after a plain
// pack_init, 21 = one
// run with each section packed twice to the same output tiles, the second time with L1 accumulation on (out = 2 x in).
// 40 = one run through the tile forms (copy_src_to_dest_tile / copy_direct_to_dest_tile and pack_tile per tile).
// 42 = one run that transposes each tile (tiles_per_section 1): for a Float32 input at a 32-bit Dest the copy to Dest
// followed by transpose_dest_init / transpose_dest_tile; else (Blackhole only) transpose_init / transpose_tile.
// 44 = 42 with transpose_of_faces false: every 16x16 face transposed in place.
// 45 / 46 = 42 / 44 with the Dest-only transpose for every input: the copy to Dest, then transpose_dest_init /
// transpose_dest_tile at the kernel's Dest width.
// Blackhole only: 41 = one run with reconfig_data_format_srca(in0) before every section's copy; 43 = one run with the
// packer first set up for a 16-row output tile; pack_reconfig_data_format<DST_ACCUM_MODE, true>(out0) brings
// it back to out0's shape.
// LTA (host define): in0 / out0 are resident L1 tensors read through LocalTensorAccessor, with no DFBs and no DM
// kernels; one run of num_tiles / tiles_per_section full sections (mode is ignored).
// 30 (host define MID) = compute -> compute: per section, in0 -> copy -> pack -> the self-loop DFB mid, then
// mid -> copy -> pack -> out0, re-initing copy and pack for each DFB.
// SCRATCH (host define): the source is a compute Scratchpad that the unpack thread fills with pad_value(i) (no in0,
// no reader); one run of num_tiles / tiles_per_section sections to out0 (mode is ignored).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/compute/experimental/2_0/transpose.h"
#ifndef ARCH_QUASAR
#include "api/compute/experimental/2_0/reconfig_data_format.h"
#endif
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_api_2_0_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

constexpr std::uint32_t TPS = get_arg(args::tiles_per_section);
constexpr std::uint32_t MODE = get_arg(args::mode);
#ifdef ARCH_QUASAR
static_assert(MODE != 41 && MODE != 43, "modes 41 and 43 are Blackhole-only: their bodies are empty on Quasar");
#endif

// N tiles of `in` into Dest[0 .. N): the block copy, or what MODE 40 - 42 put in its place.
template <std::uint32_t N, typename In>
void copy_to_dest(In in) {
    if constexpr (MODE == 40) {
        if constexpr (DIRECT<In>) {
            ex::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        }
        for (std::uint32_t i = 0; i < N; ++i) {
            if constexpr (DIRECT<In>) {
                ex::copy_direct_to_dest_tile(in, i, i);
            } else {
                ex::copy_src_to_dest_tile(in, i, i);
            }
        }
        if constexpr (DIRECT<In>) {
            ex::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        }
        return;
    }
    if constexpr (MODE >= 42 && MODE <= 46 && MODE != 43) {
        static_assert(N == 1);
        constexpr bool faces = MODE == 42 || MODE == 45;  // transpose_of_faces
        if constexpr (DIRECT<In> || MODE >= 45) {
            // A 32-bit register format does not fit SrcA: unpack to Dest, then transpose there. transpose_dest_init
            // reprograms math, so the copy is re-inited per tile.
            copy_init(in);
            copy_block<1>(in, 0);
            ex::transpose_dest_init<faces>();
            ex::transpose_dest_tile<faces>(0);
        } else {
#ifndef ARCH_QUASAR
            ex::transpose_tile(in, 0, 0);
#else
            static_assert(DIRECT<In>, "Quasar runs modes 42 and 44 only on a direct-path input (transpose in Dest)");
#endif
        }
        return;
    }
#ifndef ARCH_QUASAR
    if constexpr (MODE == 41) {
        ex::reconfig_data_format_srca(in);
    }
#endif
    copy_block<N>(in, 0);
}

// One Dest section of N tiles: in DFB -> copy -> Dest -> pack -> out DFB. L1_ACC: pack it again, accumulating.
template <std::uint32_t N, typename In, typename Out, bool L1_ACC = false, typename DfbIn, typename DfbOut>
void copy_section(DfbIn& in, DfbOut& out) {
    in.wait_front(N);
    out.reserve_back(N);
    ckernel::tile_regs_acquire();
    copy_to_dest<N>(in.template front<In>());
    ckernel::tile_regs_commit();
    ckernel::tile_regs_wait();
    if constexpr (MODE == 40) {
        for (std::uint32_t i = 0; i < N; ++i) {
            ex::pack_tile(out.template back<Out>(), i, i);
        }
    } else {
        ex::pack_block<N, 1>(out.template back<Out>(), 0);
    }
#ifdef ARCH_QUASAR  // L1 accumulation is Quasar-only in 2.0 (Blackhole skips mode 21)
    if constexpr (L1_ACC) {
        ex::pack_reconfig_l1_acc(true);
        ex::pack_block<N, 1>(out.template back<Out>(), 0);
        ex::pack_reconfig_l1_acc(false);
    }
#endif
    ckernel::tile_regs_release();
    out.push_back(N);
    in.pop_front(N);
}

template <
    std::uint32_t NumTiles,
    typename In,
    typename Out,
    ex::Relu RELU = ex::Relu::None,
    bool L1_ACC = false,
    typename DfbIn,
    typename DfbOut>
void copy_sections(DfbIn& in, DfbOut& out) {
    static_assert(NumTiles % TPS == 0, "no tails: the section divides the run");
    if constexpr ((MODE == 42 || MODE == 44) && !DIRECT<In>) {
#ifndef ARCH_QUASAR
        ex::transpose_init<MODE == 42 /*transpose_of_faces*/>(in.template front<In>());
#endif
    } else {
        copy_init(in.template front<In>());
    }
    // The threshold modes clamp at 0.5 (Float16_b 0x3f00).
    ex::pack_init<RELU, (RELU == ex::Relu::MinThreshold || RELU == ex::Relu::MaxThreshold) ? 0x3f00 : 0>(
        out.template back<Out>());
    for (std::uint32_t i = 0; i < NumTiles / TPS; ++i) {
        copy_section<TPS, In, Out, L1_ACC>(in, out);
    }
}

#if defined(SCRATCH)
// Element i of the scratchpad (bf16 bits): a normal value in +-[1, 2), so the FPU copy is exact. Host: datacopy gtest.
constexpr std::uint16_t pad_value(std::uint32_t i) { return ((i >> 7) & 1) << 15 | 0x3F80 | (i & 0x7F); }

void kernel_main() {
    using Pad = LLKOperandFrom<scratch::pad>;
    using Out0 = LLKOperandFrom<dfb::out0>;
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);
    static_assert(num_tiles % TPS == 0);
    Scratchpad<std::uint16_t> pad(scratch::pad);
    DataflowBuffer out0(dfb::out0);
#ifdef UCK_CHLKC_UNPACK
    for (std::uint32_t i = 0; i < num_tiles * 1024; ++i) {
        pad[i] = pad_value(i);
    }
    asm volatile("fence" ::: "memory");  // the stores land before the unpacker reads them
#endif
    const Pad in = pad.operand<Pad>();
    ckernel::compute_kernel_hw_startup(in, out0.template back<Out0>());
    copy_init(in);
    ex::pack_init(out0.template back<Out0>());
    for (std::uint32_t i = 0; i < num_tiles; i += TPS) {
        out0.reserve_back(TPS);
        ckernel::tile_regs_acquire();
        copy_block<TPS>(in, i);
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        ex::pack_block<TPS, 1>(out0.template back<Out0>(), 0);
        ckernel::tile_regs_release();
        out0.push_back(TPS);
    }
}
#elif defined(LTA)
void kernel_main() {
    using In0 = LLKOperandFrom<tensor::in0>;
    using Out0 = LLKOperandFrom<tensor::out0>;
    const In0 in = LocalTensorAccessor<std::uint16_t>(tensor::in0).operand<In0>();
    const Out0 out = LocalTensorAccessor<std::uint16_t>(tensor::out0).operand<Out0>();

    static_assert(get_arg(args::num_tiles) % TPS == 0);
    ckernel::compute_kernel_hw_startup(in, out);
    copy_init(in);
    ex::pack_init(out);
    for (std::uint32_t i = 0; i < get_arg(args::num_tiles); i += TPS) {
        ckernel::tile_regs_acquire();
        copy_block<TPS>(in, i);
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        ex::pack_block<TPS, 1>(out, 0, i);
        ckernel::tile_regs_release();
    }
}
#else
void kernel_main() {
    using In0 = LLKOperandFrom<dfb::in0>;
    using Out0 = LLKOperandFrom<dfb::out0>;
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer out0(dfb::out0);
    [[maybe_unused]] const std::uint32_t skip = get_arg(args::skip);
    if constexpr (MODE == 12) {
        if (skip == 1) {
            return;
        }
    }
    ckernel::compute_kernel_hw_startup(in0.template front<In0>(), out0.template back<Out0>());

    if constexpr (MODE == 12) {
        if (skip == 3) {
            copy_sections<TPS, In0, Out0>(in0, out0);
            copy_init(in0.template front<In0>());
            in0.wait_front(TPS);
            ckernel::tile_regs_acquire();
            copy_block<TPS>(in0.template front<In0>(), 0);
            in0.pop_front(TPS);
        }
        if (skip == 0) {
            copy_sections<num_tiles, In0, Out0>(in0, out0);
        }
    } else if constexpr (MODE == 6) {
        copy_sections<3 * TPS, In0, Out0>(in0, out0);
        copy_sections<5 * TPS, In0, Out0>(in0, out0);
        copy_sections<3 * TPS, In0, Out0>(in0, out0);
    } else if constexpr (MODE == 7) {
#if NUM_IN > 1 && NUM_OUT > 1
        using In1 = LLKOperandFrom<dfb::in1>;
        using Out1 = LLKOperandFrom<dfb::out1>;
        DataflowBuffer in1(dfb::in1);
        DataflowBuffer out1(dfb::out1);
        copy_sections<num_tiles / 2, In0, Out0>(in0, out0);
        copy_sections<num_tiles / 2, In1, Out1>(in1, out1);
#endif
    } else if constexpr (MODE == 30) {
#ifdef MID
        using MidOut = LLKOperandFrom<dfb::mid_out>;
        using MidIn = LLKOperandFrom<dfb::mid_in>;
        DataflowBuffer mid_out(dfb::mid_out);
        DataflowBuffer mid_in(dfb::mid_in);
        static_assert(num_tiles % TPS == 0);
        for (std::uint32_t i = 0; i < num_tiles / TPS; ++i) {
            copy_init(in0.template front<In0>());
            ex::pack_init(mid_out.template back<MidOut>());
            copy_section<TPS, In0, MidOut>(in0, mid_out);
            copy_init(mid_in.template front<MidIn>());
            ex::pack_init(out0.template back<Out0>());
            copy_section<TPS, MidIn, Out0>(mid_in, out0);
        }
#endif
    } else if constexpr (MODE == 20 || MODE == 22 || MODE == 23) {
        constexpr ex::Relu RELU =
            MODE == 20 ? ex::Relu::Zero : (MODE == 22 ? ex::Relu::MaxThreshold : ex::Relu::MinThreshold);
        copy_sections<num_tiles / 2, In0, Out0, RELU>(in0, out0);
        copy_sections<num_tiles / 2, In0, Out0>(in0, out0);  // its pack_init turns the ReLU off again
    } else if constexpr (MODE == 21) {
        copy_sections<num_tiles, In0, Out0, ex::Relu::None, /*L1_ACC=*/true>(in0, out0);
    } else if constexpr (MODE == 43) {
#ifndef ARCH_QUASAR
        // Without the tile-dimension part the pack MOP stays at two faces and half of every output tile is not packed.
        using Half = ex::LLKOperand<Out0::descriptor.format, ckernel::TensorShape{16, 16, 1, 2}>;
        copy_init(in0.template front<In0>());
        ex::pack_init(Half{out0.template back<Out0>().l1_address});
        ex::pack_reconfig_data_format<DST_ACCUM_MODE, true /*is_tile_dim_reconfig_en*/>(out0.template back<Out0>());
        for (std::uint32_t i = 0; i < num_tiles / TPS; ++i) {
            copy_section<TPS, In0, Out0>(in0, out0);
        }
#endif
    } else {
        copy_sections<num_tiles, In0, Out0>(in0, out0);
    }
}
#endif
