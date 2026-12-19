// SPDX-License-Identifier: Apache-2.0
// Extra row selectors use the otherwise idle 16 TP helper readers.
#define NEMO_ROUTE_HELPER 1
#include "route_rows.hpp"

void kernel_main() { route_rows<0>(); }
