// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn::key_route {
#ifdef INK_FUSED_KEY_HELPER
// On helpers, semaphores 0 and 1 accept independent owner credits. On
// owners 0..63 semaphore 0 receives completion. Attention barrier arrivals
// go only to 71 and head arrivals only to 64..69. Each owner clears 0
// before publishing its final K, well before the later MLP rendezvous.
constexpr unsigned signal = 0;

// The resident controller alias has three 16-tile slots. Epochs are
// one-based per owner. High/low slots cycle (0,1), (2,0), (1,2).
constexpr unsigned offset(unsigned epoch, unsigned term) { return ((epoch - 1) * 2 + term) % 3 * 32768; }
#else
constexpr unsigned signal = 2;
#endif
}  // namespace ink::attn::key_route
