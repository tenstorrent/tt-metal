// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: the non-templated copy_dest_values overload is deprecated in
// favour of copy_dest_values<DataFormat> (api/compute/copy_dest_values.h).
#include "api/compute/common.h"
#include "api/compute/copy_dest_values.h"

void kernel_main() {
    copy_dest_values(0, 1);
}
