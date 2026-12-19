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

// W1 owns the first matrix. After their shortcut, partners apply
// the middle projection and can join W1 on the latent expansion.
constexpr bool owns_projection(uint32_t pass) {
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
    return pass == 1 || pass == 2;
#elif NEMO_SPLIT_SHARED == 2
    return pass == 1;
#elif NEMO_SPLIT_SHARED == 1
    return pass != 1;
#else
    return true;
#endif
}

#ifdef NEMO_SPLIT_EXPAND
namespace expansion {
// One 64-row delivery becomes a pair of independent 32-row dots.
// Until the split, W1 owns both blocks and W2 can finish its input.
constexpr uint32_t split = NEMO_SPLIT_EXPAND;
static_assert(shared_workers == 16 && (split == 0 || split == 256));
constexpr bool owns_block(uint32_t start) {
    if (start < split) {
        return NEMO_SPLIT_SHARED == 1;
    }
    return start % 64 == (NEMO_SPLIT_SHARED == 1 ? 0 : 32);
}
constexpr uint32_t producers(uint32_t base) {
    const uint32_t panels = base / 128 + 1;
    return shared_workers * (panels + (base < split ? 0 : panels - split / 128));
}
}  // namespace expansion
#endif

// On W2 the 48-page CB31 aliases the retired W1 tiler. The packed
// 768-element input needs just 24 pages. CB27 still advances by 32.
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
constexpr uint32_t expansion_input = 31, expansion_pages = 24;
#else
constexpr uint32_t expansion_input = 25, expansion_pages = 32;
#endif
