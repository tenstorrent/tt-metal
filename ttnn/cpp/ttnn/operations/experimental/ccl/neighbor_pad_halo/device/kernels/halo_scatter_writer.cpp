// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// Repack into a persistent padded buffer [outer, Hp, Wp, C]: fill the INTERIOR from the unpadded activation `x`
void kernel_main() {
    const uint32_t stick_start = get_arg(args::stick_start);
    const uint32_t stick_count = get_arg(args::stick_count);

    constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);  // bytes copied per stick
    constexpr uint32_t entry_size = get_arg(args::entry_size);    // staging entry stride
    constexpr uint32_t outer = get_arg(args::outer);  // B*T frames
    constexpr uint32_t Hp = get_arg(args::Hp);        // padded H = Hd + 2*pH
    constexpr uint32_t Wp = get_arg(args::Wp);        // padded W = Wd + 2*pW
    constexpr uint32_t Hd = get_arg(args::Hd);
    constexpr uint32_t Wd = get_arg(args::Wd);
    constexpr uint32_t pH = get_arg(args::pH);
    constexpr uint32_t pW = get_arg(args::pW);
    constexpr uint32_t batch = get_arg(args::batch);  // sticks per barrier batch (= staging entries)

    const auto x_src = TensorAccessor(tensor::x);
    const auto compact = TensorAccessor(tensor::compact);
    const auto dst = TensorAccessor(tensor::dst);

    constexpr uint32_t frame_stride = Hp * Wp;
    constexpr uint32_t n_int = outer * Hd * Wd;  // interior sticks
    constexpr uint32_t h_sec = outer * pH * Wd;  // H-top == H-bot (compact)
    constexpr uint32_t w_sec = outer * Hp * pW;  // W-left == W-right (compact)
    constexpr uint32_t bb1 = n_int + h_sec;      // end of H-top (global index)
    constexpr uint32_t bb2 = bb1 + h_sec;        // end of H-bot
    constexpr uint32_t bb3 = bb2 + w_sec;        // end of W-left
    // W-section divisors: those sections are empty when pW == 0, but a constant zero divisor fails the build.
    constexpr uint32_t w_frame_sticks = (pW > 0) ? Hp * pW : 1;
    constexpr uint32_t w_row_sticks = (pW > 0) ? pW : 1;

    Noc noc;
    Scratchpad<uint8_t> staging(scratch::staging);
    const uint32_t end = stick_start + stick_count;

    // Map a global stick index to its padded-buffer page. Border sticks sit in the compact buffer in global order,
    // so a border stick's compact page is gi - n_int.
    auto dst_page = [&](uint32_t gi) -> uint32_t {
        if (gi < n_int) {
            const uint32_t t = gi / (Hd * Wd);
            const uint32_t rem = gi - t * (Hd * Wd);
            const uint32_t h = rem / Wd;
            const uint32_t w = rem - h * Wd;
            return t * frame_stride + (h + pH) * Wp + (pW + w);
        } else if (gi < bb1) {
            const uint32_t j = gi - n_int;
            const uint32_t t = j / (pH * Wd);
            const uint32_t rem = j - t * (pH * Wd);
            const uint32_t pr = rem / Wd;
            const uint32_t w = rem - pr * Wd;
            return t * frame_stride + pr * Wp + (pW + w);
        } else if (gi < bb2) {
            const uint32_t j = gi - bb1;
            const uint32_t t = j / (pH * Wd);
            const uint32_t rem = j - t * (pH * Wd);
            const uint32_t pr = rem / Wd;
            const uint32_t w = rem - pr * Wd;
            return t * frame_stride + (pH + Hd + pr) * Wp + (pW + w);
        } else if (gi < bb3) {
            const uint32_t j = gi - bb2;
            const uint32_t t = j / w_frame_sticks;
            const uint32_t rem = j - t * w_frame_sticks;
            const uint32_t hp = rem / w_row_sticks;
            const uint32_t wc = rem - hp * w_row_sticks;
            return t * frame_stride + hp * Wp + wc;
        } else {
            const uint32_t j = gi - bb3;
            const uint32_t t = j / w_frame_sticks;
            const uint32_t rem = j - t * w_frame_sticks;
            const uint32_t hp = rem / w_row_sticks;
            const uint32_t wc = rem - hp * w_row_sticks;
            return t * frame_stride + hp * Wp + (pW + Wd + wc);
        }
    };

    for (uint32_t gi = stick_start; gi < end; gi += batch) {
        const uint32_t n = (end - gi < batch) ? (end - gi) : batch;
        // Batch of reads: src -> staging entries, one barrier.
        for (uint32_t k = 0; k < n; k++) {
            if (gi + k < n_int) {
                noc.async_read(x_src, staging, stick_bytes, {.page_id = gi + k}, {.offset_bytes = k * entry_size});
            } else {
                noc.async_read(
                    compact, staging, stick_bytes, {.page_id = gi + k - n_int}, {.offset_bytes = k * entry_size});
            }
        }
        noc.async_read_barrier();
        // Batch of writes: staging entries -> padded pages, one barrier.
        for (uint32_t k = 0; k < n; k++) {
            noc.async_write(staging, dst, stick_bytes, {.offset_bytes = k * entry_size}, {.page_id = dst_page(gi + k)});
        }
        noc.async_write_barrier();
    }
}
