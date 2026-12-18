// SPDX-License-Identifier: Apache-2.0
#pragma once

// The gate reads 96 BF16 tiles, then the 96 low-order correction tiles.
// Use the same logical K partition for every decode batch and prefetch split.
// Only a corrected gate worker defines NEMO_GATE_ACCUMULATORS.
#ifdef NEMO_GATE_ACCUMULATORS
static_assert(role == gate);
static_assert(NEMO_GATE_ACCUMULATORS == 2 || NEMO_GATE_ACCUMULATORS == 4);
#ifndef NEMO_GATE_CORRECTION
#error Separate gate accumulators require low-order correction tiles
#endif
#endif

constexpr uint32_t gate_dst([[maybe_unused]] uint32_t k) {
#if NEMO_GATE_ACCUMULATORS == 4
    return k < 96 ? k / 32 : 3;
#elif NEMO_GATE_ACCUMULATORS == 2
    return k < 96 ? 0 : 1;
#else
    return 0;
#endif
}

inline void gate_sigmoid() {
#ifdef NEMO_GATE_ACCUMULATORS
    // Keep the small correction independent of the running high sum
    // until the last FP32 add. Half-sync has four FP32 destination tiles.
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
#if NEMO_GATE_ACCUMULATORS == 4
    add_binary_tile(0, 2, 0);
    add_binary_tile(0, 3, 0);
#endif
#endif
#ifdef NEMO_GATE_CAPTURE
    // x+x is exact for these normal FP32 logits. Only slot 0 enters
    // the real sigmoid and the router. Host diagnostics halve slot 1.
    add_binary_tile_init();
    add_binary_tile(0, 0, 1);
#endif
    sigmoid_tile_init();
    sigmoid_tile(0);
}
