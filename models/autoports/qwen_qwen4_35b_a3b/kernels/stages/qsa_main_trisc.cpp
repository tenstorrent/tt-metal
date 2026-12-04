// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA stage standalone program: compute entry (command-driven, no args).
#include "qsa_compute.hpp"

void kernel_main() { qsa::qsa_trisc(); }
