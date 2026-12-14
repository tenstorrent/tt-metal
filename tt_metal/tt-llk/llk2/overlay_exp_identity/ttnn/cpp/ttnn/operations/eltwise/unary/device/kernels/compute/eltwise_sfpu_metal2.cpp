// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// EXPERIMENT (u01-log perf calibration, to be deleted): the overlay without its SFPU op; outputs are wrong by design.
// ttnn's unary eltwise_sfpu_metal2 compute kernel (eltwise/unary/device/kernels/compute/) on LLK 2.0, as an overlay
// drop-in (llk-regen unit u01-log): the same DFB bindings (dfb::in, dfb::out), named runtime arg (num_tiles), defines
// and CB traffic as the original.
//
// Ported: ttnn.log, i.e. SFPU_OP_CHAIN_0 exactly "log_tile_init<A>(); log_tile<A>(0);" (A = 0: accurate,
// 1: fast_and_approximate_mode), without PACK_RELU_CONFIG, on Float32 / Float16_b / Bfp8_b DFBs. Every other op and
// variant this kernel serves runs the original LLK 1.0 kernel, included below under another name.
//
// Per tile, as the original (dram_read::for_each_chunk, then per tile):
//   x   = wait_front_deferred(in)            1 page; waited for after copy's unpack configure (R-07)
//   acc = reserve_back<AccRing>()            one tile of Dest
//   y   = vec_log<form>(copy(x, acc))        llk_lib/vec/log.h; form Fast for log_tile<1u>
//   pack(y, reserve_back(out))               1 page
//   release: pop 1 in, push 1 out, free the Dest section
// No init / reconfig calls (R-05). CB traffic: one page waited for and popped, one reserved and pushed, per tile, as
// the original (R-12); the work-queue chunk counts (WORK_QUEUE) are read by the same helper.
// Not bit-identical to LLK 1.0 by design: llk2's log is its own algorithm (llk_lib/vec/log.h), held to LLK 1.0's ULP
// budget and to ttnn's own goldens.

#include <cstdint>
#include <string_view>

// The original kernel, for the variants not ported: its kernel_main under another name.
#define kernel_main eltwise_sfpu_metal2_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu_metal2.cpp"
#undef kernel_main

#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

namespace eltwise_sfpu_metal2_llk2 {

using namespace llk;

#define LLK2_U01_STR_(...) #__VA_ARGS__
#define LLK2_U01_STR(...) LLK2_U01_STR_(__VA_ARGS__)

/// The SFPU chain, as the preprocessor expands it (empty without SFPU_OP_CHAIN_0).
#ifdef SFPU_OP_CHAIN_0
inline constexpr std::string_view chain = LLK2_U01_STR(SFPU_OP_CHAIN_0);
#else
inline constexpr std::string_view chain = "";
#endif

/// chain without its spaces equals s.
constexpr bool chain_is(std::string_view s) {
    std::size_t i = 0;
    for (const char ch : chain) {
        if (ch == ' ') {
            continue;
        }
        if (i >= s.size() || s[i] != ch) {
            return false;
        }
        i++;
    }
    return i == s.size();
}

inline constexpr bool log_accurate = chain_is("log_tile_init<0u>();log_tile<0u>(0);");
inline constexpr bool log_fast = chain_is("log_tile_init<1u>();log_tile<1u>(0);");

inline constexpr DataFormat in_format = static_cast<DataFormat>(LLK2_CB_ID_FORMAT(dfb::in).format);
inline constexpr DataFormat out_format = static_cast<DataFormat>(LLK2_CB_ID_FORMAT(dfb::out).format);

constexpr bool ported_format(DataFormat f) {
    return f == DataFormat::Float32 || f == DataFormat::Float16_b || f == DataFormat::Bfp8_b;
}

#ifdef PACK_RELU_CONFIG
inline constexpr bool pack_relu = true;
#else
inline constexpr bool pack_relu = false;
#endif

inline constexpr bool ported =
    (log_accurate || log_fast) && !pack_relu && ported_format(in_format) && ported_format(out_format);

/// The ported body. A template so that it is compiled only for the variants that run it.
template <bool Fast>
inline __attribute__((always_inline)) void run() {
    constexpr const auto& in_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::in)>;
    constexpr const auto& out_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::out)>;
    using AccRing = DestRing<dst_spec<default_tile_dim, default_tile_dim, kernel_dest_format>>;
    constexpr vec_modifiers mods{.form = Fast ? VecForm::Fast : VecForm::Exact};

    const std::uint32_t num_tiles = get_arg(args::num_tiles);
    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    dram_read::for_each_chunk(num_tiles, [&](std::uint32_t count) {
        for (std::uint32_t i = 0; i < count; ++i) {
            auto x = wait_front_deferred<in_spec>(in);
            const auto y = copy(x, reserve_back<AccRing>()); (void)mods;  // EXPERIMENT: no SFPU (perf baseline only)
            release(x);
            release(pack(y, reserve_back<out_spec>(out)));
            release(y);  // the Dest section back to the ring
        }
    });
}

template <bool Ported>
inline __attribute__((always_inline)) void dispatch() {
    if constexpr (Ported) {
        run<log_fast>();
    } else {
        eltwise_sfpu_metal2_llk1_kernel_main();
    }
}

}  // namespace eltwise_sfpu_metal2_llk2

void kernel_main() { eltwise_sfpu_metal2_llk2::dispatch<eltwise_sfpu_metal2_llk2::ported>(); }
