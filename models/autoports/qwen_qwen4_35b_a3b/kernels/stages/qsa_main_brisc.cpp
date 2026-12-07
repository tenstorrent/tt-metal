// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA stage standalone program: brisc entry (runtime args: qsa_dm.hpp read_args).
#include "qsa_dm.hpp"

void kernel_main() { qsa::qsa_brisc(qsa::read_args(0)); }
