// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace ink {
inline void tp_clock([[maybe_unused]] unsigned phase, [[maybe_unused]] unsigned event) {
#if defined(INK_PROFILE) && defined(INK_TP_CLOCK)
    // Stripe PACK marks end at 739. The MoE timeline begins at 768.
    auto* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_read_ptr());
    t[740 + phase * 14 + event] = get_timestamp_32b();
#endif
}
}  // namespace ink
