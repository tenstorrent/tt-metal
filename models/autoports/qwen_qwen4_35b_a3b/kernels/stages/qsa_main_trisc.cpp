// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA stage standalone program: compute entry (command-driven, no args).
#include "qsa_compute.hpp"

// size-optimized: the stage's five kernels share the 70 KB kernel config buffer
__attribute__((optimize("Os"))) void kernel_main() { qsa::qsa_trisc(); }
