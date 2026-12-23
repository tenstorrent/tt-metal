// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace special_value_flags {

// Word offsets in the L1 buffer shared by the host and the compute kernel.
enum Header : uint32_t { InitialClear, FirstRead, SecondRead, FinalClear, HeaderWords };
enum Field : uint32_t { Raw, Fpu, Sfpu, Packer, SnapshotWords };

constexpr uint32_t snapshot_offset(uint32_t index) { return HeaderWords + SnapshotWords * index; }

enum Arithmetic : uint32_t { FiniteControl, InfinityProduct, FiniteProduct, AfterClear, ArithmeticWords };

}  // namespace special_value_flags
