// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef NEMO_SPLIT_SHARED
#define NEMO_SPLIT_SHARED 0
#endif
#ifdef NEMO_PAIRED_SHARED
constexpr uint32_t shared_pairs = 2;
#else
constexpr uint32_t shared_pairs = 1;
#endif
constexpr uint32_t shared_workers = 32 / shared_pairs;
#ifdef NEMO_SHARED_PREFIX
constexpr uint32_t shared_prefix = NEMO_SHARED_PREFIX;
static_assert(shared_prefix > 0 && shared_prefix <= 2048 && shared_prefix % 512 == 0 && shared_workers == 16);
#else
constexpr uint32_t shared_prefix = 0;
#endif

#ifdef NEMO_HIDDEN_L1
namespace hidden_l1 {
constexpr uint32_t panel = 128, inputs = 2, outputs = inputs + 1;
constexpr uint32_t stripes = panel / 32;
static_assert(NEMO_SPLIT_SHARED && shared_workers == 16 && !shared_prefix);
static_assert(inputs * stripes * 6 == 48 && outputs * stripes * 2 == 24);
}  // namespace hidden_l1
#endif

// The first shared matrix and latent expansion stay on the original
// workers. After their shortcut, partners apply the middle projection.
constexpr bool owns_projection(uint32_t pass) {
#if NEMO_SPLIT_SHARED == 2
    return pass == 1;
#elif NEMO_SPLIT_SHARED == 1
    return pass != 1;
#else
    return true;
#endif
}
