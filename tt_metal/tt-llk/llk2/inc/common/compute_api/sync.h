// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Hand-offs the kernel asks for itself. Read-after-write is implicit (every op acquires its operands);
// write-after-read is not: complete<T>(t) waits on thread T until t's owner is done with it.

#include "llk_lib/sync.h"
#include "tensor/tensor.h"

namespace llk
{

template <Thread T, const auto& S, class R>
inline void complete(const Tensor<S, R>&)
{
    llk_lib::complete<T, S>();
}

} // namespace llk
