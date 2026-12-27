// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gumbel noise of the full-vocab sampler (models/common/sampling/tt_gumbel.py), one noise core. For every logits
// tile: DST0 = logits (FP32 DEST), DST3 = M (per-row reference: the row's maximum logit over the whole vocabulary),
// DST2 = w (per-row noise weight: the row's temperature, 0 for a greedy row), DST0 = logits - M, DST1 = V uniform,
// DST1 = E = -log1p(-V) ~ Exp(1), DST1 = log E = -G (G = -log E is Gumbel), DST1 = -G * w,
// DST0 = DST0 - DST1 = (logits - M) + w * G; packed as FP32 (no bf16 rounding of the noised values before the
// argmax, which would favour the top token). argmax(logits + T * G) is an exact draw from softmax(logits / T), and
// subtracting the same M from a whole row does not change it. It keeps the scores that can win near 0, where FP32
// resolves the noise, whatever constant the logits carry (logits - M is exact for every logit within a factor 2
// of M). Without it, logits near 2^30 (FP32 spacing 128) would round the noise away.
//
// Why -log1p(-V) and not -log(U): the winner of a large group of tokens (say 200k tail tokens) is the one with the
// smallest E, around 1 / 200k. As -log U that needs U within ~5e-6 of 1, where FP32 U is on a 2^-24 grid and the
// group is measurably under-sampled. V near 0 keeps rand_tile's 2^-31 grid, and log1p reduces a small argument
// without forming 1 - V.
//
// Seeding: the PRNG is re-seeded at every launch from this core's state page (core seed, launch counter); the
// writer stores counter + 1 when the launch is done. The seed therefore lives in device memory, so a captured
// trace draws fresh noise on every replay without any host write, and the noise does not depend on whatever else
// used this core's PRNG before.
//
// compile-time args: [cb_in, cb_w, cb_seed, cb_out, cb_ref]; runtime args: [n_tiles]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rand.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
// lowbias32 finalizer; models/common/sampling/full_vocab.py::_mix32 is the host mirror
inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_seed = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ref = get_compile_time_arg_val(4);
    const uint32_t n_tiles = get_arg_val<uint32_t>(0);
    if (n_tiles == 0) {
        return;
    }

    // V = from + x * scale with x in [0, 1] (2^-31 grid rounded to FP32): from = 2^-32 and scale = 1 - 2^-23 keep
    // V in [2^-32, 1 - 2^-23], so E = -log1p(-V) is finite and > 0 (V = 0 would give G = +inf, V = 1 G = -inf)
    constexpr uint32_t v_from = 0x2F800000u;   // 2^-32
    constexpr uint32_t v_scale = 0x3F7FFFFEu;  // 1 - 2^-23
    constexpr uint32_t dst_logits = 0;
    constexpr uint32_t dst_noise = 1;
    constexpr uint32_t dst_w = 2;
    constexpr uint32_t dst_ref = 3;

    CircularBuffer in(cb_in);
    CircularBuffer w(cb_w);
    CircularBuffer seed(cb_seed);
    CircularBuffer out(cb_out);
    CircularBuffer ref(cb_ref);

    compute_kernel_hw_startup(cb_in, cb_out);

    seed.wait_front(1);
    const uint32_t core_seed = seed.read_tile_value(/*tile_index=*/0, /*element_offset=*/0);
    const uint32_t counter = seed.read_tile_value(/*tile_index=*/0, /*element_offset=*/1);
    seed.pop_front(1);
    rand_tile_init(mix32(core_seed ^ mix32(counter)));

    w.wait_front(1);
    ref.wait_front(1);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        in.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_w);
        copy_init(cb_w);
        copy_tile(cb_w, 0, dst_w);
        copy_init(cb_ref);
        copy_tile(cb_ref, 0, dst_ref);
        reconfig_data_format_srca(cb_in);
        copy_init(cb_in);
        copy_tile(cb_in, 0, dst_logits);
        sub_binary_tile_init();
        sub_binary_tile(dst_logits, dst_ref, dst_logits);  // logits - M (M = 0 on greedy rows, see the reader)
        rand_tile(dst_noise, v_from, v_scale);
        negative_tile_init();
        negative_tile(dst_noise);  // -V
        log1p_tile_init();
        log1p_tile(dst_noise);  // log(1 - V) < 0
        negative_tile_init();
        negative_tile(dst_noise);  // E = -log(1 - V) > 0
        log_tile_init();
        log_tile(dst_noise);  // log E = -G
        mul_binary_tile_init();
        mul_binary_tile(dst_noise, dst_w, dst_noise);  // -w * G
        sub_binary_tile_init();
        sub_binary_tile(dst_logits, dst_noise, dst_logits);  // (logits - M) + w * G
        tile_regs_commit();
        in.pop_front(1);

        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(dst_logits, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    ref.pop_front(1);
    w.pop_front(1);
}
