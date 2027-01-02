// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: any [[deprecated]] init-style declaration is reported by the
// generic deprecation check, without a hardcoded API name.
#include "api/compute/common.h"

[[deprecated("use new_api_init instead")]] inline void legacy_removed_init() {}

void kernel_main() {
    legacy_removed_init();
}
