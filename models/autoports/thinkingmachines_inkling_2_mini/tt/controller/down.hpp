// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace ink::control {
// Wide workers always have sixteen active rows. Split the four
// independent accumulation lanes into pairs and leave their final
// sum to the same eight fragment owners as the surrounding reduction.
#if defined(INK_CTRL_SPLIT_DOWN) && defined(INK_WIDE_PIPE) && defined(INK_LOCAL_CTRL)
#if !defined(INK_CORRECT_CTRL) || !defined(INK_TILED_PAIR) || !defined(INK_CTRL_FACES) || !defined(INK_CTRL_BANDS) || \
    defined(INK_TINY_DOWN)
#error "Split down requires paired full tiles with eight fragment owners"
#endif
constexpr unsigned down_workers = 16;
#else
constexpr unsigned down_workers = 8;
#endif
}  // namespace ink::control
