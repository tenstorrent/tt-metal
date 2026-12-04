// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// latency_chain bake-off — the op's compute kernel (aten_typecast_compute.cpp) with the compute levers of the per-block
// latency chain as compile-time switches. All switches off = the op's kernel (same recipes, same chain, same zones).
//
//   LC_C_NORECONF  DataFormatReconfig::Disabled on the input / output specs. compute_kernel_hw_startup(cb_in, cb_out)
//                  already programs srcA / srcB for cb_in and the packer for cb_out, and the chain touches no other CB,
//                  so the chain's boot reconfig (srca reprogram on UNPACK + MATH, pack reprogram on PACK, both
//                  unconditional because the chain has no known previous CB) is redundant.
//   LC_C_NOWAIT    no hoisted first wait: the chain's boot init (unpack A init, ...) runs while the first read is in
//                  flight, then the chain's own per-block wait blocks. Drops the compute_wait_first zone.
//   LC_C_EARLY     the graduation form of both: the caller emits the chain's whole one-time setup (copy_init + the
//                  SFPU element's init) in zone compute_init BEFORE the hoisted wait (zone compute_wait_first), then
//                  runs eltwise_chain<InitReconfigOwner::Caller> (zone compute_convert) with reconfig disabled. A chain
//                  whose setup is not boot-hoistable (trunc + wrap: two SFPU element types re-init per DEST group)
//                  keeps the chain-owned setup with reconfig disabled (=1/3/4: the op's hoisted wait and zones; =2: no
//                  hoisted wait, so its setup also precedes the wait).
//                  LC_C_EARLY=1 (RECOMMENDED): zones compute_init -> compute_wait_first -> compute_convert, i.e. the
//                  op's two profiler markers between the read landing and the unpack; =2: the same code with no init /
//                  wait zones and no hoisted wait (the marker-free floor); =3: compute_wait_first nested inside
//                  compute_convert (one marker after the wait); =4: =1's zones, the caller waits every block itself and
//                  the chain runs once per block with WaitPolicy::None (no redundant block-0 wait).
//                  Measured (BH p150b, (3,50,200), per-core p50 chain end): =1 -73 ns int32->bf16, -45..-112 ns
//                  bf16->f8 vs the op; =4 within noise of =1; profiler markers cost ~15-18 ns each (LC_MK_* probes).
//
// Helper usage: still compute_kernel_lib::eltwise_chain (no raw LLK beyond the op's own SFPLOADMACRO elements);
// InitReconfigOwner::Caller is the chain's documented hook for a caller that owns the one-time setup.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "../../../kernels/aten_typecast_elements.hpp"
#include "../../../kernels/aten_typecast_lm_elements.hpp"

// Profiler-marker cost probe (diagnostic only): LC_MK = number of empty zones (2 markers each) inserted on this RISC's
// critical path. Never part of a graduated variant.
#ifndef LC_MK_U
#define LC_MK_U 0
#endif
#define LC_MK_ONE(i)                       \
    if constexpr (LC_MK_U > i) {           \
        MaybeDeviceZoneScope("lc_mk_" #i); \
    }
#define LC_MK_ALL() LC_MK_ONE(0) LC_MK_ONE(1) LC_MK_ONE(2) LC_MK_ONE(3)

#ifndef LC_C_NORECONF
#define LC_C_NORECONF 0
#endif
#ifndef LC_C_NOWAIT
#define LC_C_NOWAIT 0
#endif
#ifndef LC_C_EARLY
#define LC_C_EARLY 0
#endif

namespace recipe {
constexpr uint32_t COPY = get_named_compile_time_arg_val("recipe_copy");
constexpr uint32_t RNE_BF16 = get_named_compile_time_arg_val("recipe_rne_bf16");
constexpr uint32_t TRUNC = get_named_compile_time_arg_val("recipe_trunc");
constexpr uint32_t I2F = get_named_compile_time_arg_val("recipe_i2f");
constexpr uint32_t I2F_RNE_BF16 = get_named_compile_time_arg_val("recipe_i2f_rne_bf16");
constexpr uint32_t WRAP16 = get_named_compile_time_arg_val("recipe_wrap16");
constexpr uint32_t WRAP8 = get_named_compile_time_arg_val("recipe_wrap8");
constexpr uint32_t WRAPU8 = get_named_compile_time_arg_val("recipe_wrapu8");
constexpr uint32_t TRUNC_WRAP16 = get_named_compile_time_arg_val("recipe_trunc_wrap16");
constexpr uint32_t TRUNC_WRAP8 = get_named_compile_time_arg_val("recipe_trunc_wrap8");
constexpr uint32_t TRUNC_WRAPU8 = get_named_compile_time_arg_val("recipe_trunc_wrapu8");
constexpr uint32_t NONZERO_F = get_named_compile_time_arg_val("recipe_nonzero_f");
constexpr uint32_t NONZERO_I = get_named_compile_time_arg_val("recipe_nonzero_i");
constexpr uint32_t E4M3 = get_named_compile_time_arg_val("recipe_e4m3");
constexpr uint32_t I2F_E4M3 = get_named_compile_time_arg_val("recipe_i2f_e4m3");
}  // namespace recipe

template <uint32_t recipe_id>
struct WrapOf {
    static constexpr bool truncates_first =
        recipe_id == recipe::TRUNC_WRAP16 || recipe_id == recipe::TRUNC_WRAP8 || recipe_id == recipe::TRUNC_WRAPU8;
    static constexpr bool is_wrap =
        truncates_first || recipe_id == recipe::WRAP16 || recipe_id == recipe::WRAP8 || recipe_id == recipe::WRAPU8;
    static constexpr uint32_t bits = (recipe_id == recipe::WRAP16 || recipe_id == recipe::TRUNC_WRAP16) ? 16u : 8u;
    static constexpr bool is_signed = !(recipe_id == recipe::WRAPU8 || recipe_id == recipe::TRUNC_WRAPU8);
    using Element = aten_typecast::WrapInt<bits, is_signed>;
};

using namespace compute_kernel_lib;

// The recipe's DEST-only elements, in chain order (empty for copy).
template <class... Es>
struct Sfpu {};

template <uint32_t recipe_id, uint32_t in_df, uint32_t out_df>
struct RecipeOf {
    using Wrap = WrapOf<recipe_id>;
    static constexpr auto pick() {
        if constexpr (recipe_id == recipe::COPY) {
            return Sfpu<>{};
        } else if constexpr (recipe_id == recipe::RNE_BF16) {
            return Sfpu<aten_typecast::RneBf16<>>{};
        } else if constexpr (recipe_id == recipe::TRUNC) {
            return Sfpu<aten_typecast::TruncInt32<>>{};
        } else if constexpr (recipe_id == recipe::I2F) {
            return Sfpu<Typecast<in_df, out_df>>{};
        } else if constexpr (recipe_id == recipe::I2F_RNE_BF16) {
            return Sfpu<aten_typecast::I2fRneBf16<>>{};
        } else if constexpr (Wrap::is_wrap && !Wrap::truncates_first) {
            return Sfpu<typename Wrap::Element>{};
        } else if constexpr (Wrap::is_wrap && Wrap::truncates_first) {
            return Sfpu<aten_typecast::TruncInt32<>, typename Wrap::Element>{};
        } else if constexpr (recipe_id == recipe::NONZERO_F) {
            return Sfpu<aten_typecast::NonzeroFloat<>>{};
        } else if constexpr (recipe_id == recipe::NONZERO_I) {
            return Sfpu<aten_typecast::NonzeroInt<>>{};
        } else if constexpr (recipe_id == recipe::E4M3) {
            return Sfpu<aten_typecast::E4m3<>>{};
        } else if constexpr (recipe_id == recipe::I2F_E4M3) {
            return Sfpu<aten_typecast::I2fE4m3<>>{};
        } else {
            static_assert(recipe_id == recipe::COPY, "latency_chain: unknown recipe id");
            return Sfpu<>{};
        }
    }
    using type = decltype(pick());
};

template <uint32_t cb_in, uint32_t cb_out, class Bin, class Bout, class... Es>
ALWI void convert(Sfpu<Es...>, Bin& input_tiles, Bout& output_tiles, uint32_t num_blocks, uint32_t block_tiles) {
    constexpr DataFormatReconfig reconf =
        (LC_C_NORECONF || LC_C_EARLY) ? DataFormatReconfig::Disabled : DataFormatReconfig::Enabled;
    constexpr InputSpec in_block =
        input(cb_in, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block, reconf);
    constexpr OutputSpec out_block = output(cb_out, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize, reconf);
    const IterationShape core_shape =
        IterationShape::tiles(num_blocks * block_tiles).block_size(block_tiles, BlockTailSync::FullBlock);
#if LC_C_EARLY
    // One SFPU element type (or none): a uniform cohort, so the whole one-time setup is boot-hoistable.
    constexpr bool hoistable = sizeof...(Es) <= 1;
    if constexpr (hoistable) {
#if LC_C_EARLY == 2
        // Timing floor of the same code: no compute_init / compute_wait_first zones and no hoisted wait (the chain's
        // own block-0 wait blocks), so no profiler marker sits between the read landing and the unpack.
        copy_init(cb_in);
        (Es{}.init(), ...);
        MaybeDeviceZoneScope("compute_convert");
#else
        {
            // The chain's one-time setup, overlapping the first read: unpack A init (UNPACK), datacopy init (MATH),
            // the SFPU element's init (MATH). Pack needs none (hw_startup did llk_pack_init for cb_out).
            MaybeDeviceZoneScope("compute_init");
            copy_init(cb_in);
            (Es{}.init(), ...);
        }
#if LC_C_EARLY == 4
        // Same zones as =1, minus the redundant block-0 wait: the caller owns every block's wait (block 0's is the
        // zoned compute_wait_first above), and the chain runs once per block with a caller-managed input wait
        // (WaitPolicy::None) and a pop at the end of the block. Init stays caller-owned, so a per-block call emits
        // no setup.
        {
            MaybeDeviceZoneScope("compute_wait_first");
            input_tiles.wait_front(block_tiles);
        }
        MaybeDeviceZoneScope("compute_convert");
        constexpr InputSpec in_caller_wait =
            input(cb_in, WaitPolicy::None, PopPolicy::AtEnd, InputTileMapping::Block, DataFormatReconfig::Disabled);
        const IterationShape block_shape =
            IterationShape::tiles(block_tiles).block_size(block_tiles, BlockTailSync::FullBlock);
        for (uint32_t block = 0; block < num_blocks; ++block) {
            if (block != 0) {
                input_tiles.wait_front(block_tiles);
            }
            eltwise_chain<InitReconfigOwner::Caller>(
                block_shape, CopyTile<in_caller_wait>{input_tiles}, Es{}..., PackTile<out_block>{output_tiles});
        }
        return;
#elif LC_C_EARLY == 3
        // Nested zones: compute_convert opens before the first wait, compute_wait_first nests inside it, so only ONE
        // profiler marker (the wait's end) sits between the read landing and the unpack.
        MaybeDeviceZoneScope("compute_convert");
        {
            MaybeDeviceZoneScope("compute_wait_first");
            input_tiles.wait_front(block_tiles);
        }
#else
        {
            MaybeDeviceZoneScope("compute_wait_first");
            input_tiles.wait_front(block_tiles);
        }
        MaybeDeviceZoneScope("compute_convert");
#endif
#endif
        eltwise_chain<InitReconfigOwner::Caller>(
            core_shape, CopyTile<in_block>{input_tiles}, Es{}..., PackTile<out_block>{output_tiles});
    } else {
        // Not boot-hoistable (trunc + wrap): the chain keeps its setup (now reconfig-free). =2 drops the hoisted wait
        // so that setup precedes the wait; =1/3/4 keep the op's zones (hoisted wait, setup after it).
#if LC_C_EARLY != 2
        {
            MaybeDeviceZoneScope("compute_wait_first");
            input_tiles.wait_front(block_tiles);
        }
#endif
        MaybeDeviceZoneScope("compute_convert");
        eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, Es{}..., PackTile<out_block>{output_tiles});
    }
#else
#if !LC_C_NOWAIT
    {
        MaybeDeviceZoneScope("compute_wait_first");
        input_tiles.wait_front(block_tiles);
    }
#endif
    LC_MK_ALL()
    MaybeDeviceZoneScope("compute_convert");
    eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, Es{}..., PackTile<out_block>{output_tiles});
#endif
}

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);

    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

    constexpr uint32_t in_df = dfb_l1_format<cb_input_tiles>();
    constexpr uint32_t out_df = dfb_l1_format<cb_output_tiles>();
    using Recipe = typename RecipeOf<recipe_id, in_df, out_df>::type;
    convert<cb_input_tiles, cb_output_tiles>(Recipe{}, input_tiles, output_tiles, num_blocks, block_tiles);
}
