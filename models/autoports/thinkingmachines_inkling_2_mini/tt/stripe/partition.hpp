// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(INK_STRIPE) || !defined(INK_DIRECT) || defined(INK_FACECAST)
#error "Decoder row groups require direct unicast tile placement"
#endif

namespace ink::decoder {
// B8 uses 3/3/2 rows and B16 uses 6/5/5. Keep row indices in the source
// and output CBs so each MLP branch can reuse exactly its own QKV input.
struct Partition {
    unsigned group;
    bool split;
    unsigned first;
    unsigned count;

    explicit Partition(const Plan& p, bool mlp) :
        group(p.worker / 24),
        split(p.rows >= 8 && (mlp || p.groups() == 1)),
        first(split ? begin(p.rows, group) : 0),
        count(split ? begin(p.rows, group + 1) - first : p.rows) {}

    static unsigned begin(unsigned rows, unsigned i) { return (rows * i + 2) / 3; }
};
}  // namespace ink::decoder
