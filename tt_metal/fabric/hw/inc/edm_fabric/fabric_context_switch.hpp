// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "internal/ethernet/tunneling.h"

// The base firmware's routing (a context switch: NoC sync, the switch, NoC re-init), one copy per kernel. Inlined, as
// run_routing() is, it took ~350 B at each of a router's waits. Never on a hot path: it hands the core to the base
// firmware.
__attribute__((noinline)) inline void fabric_run_routing() { run_routing(); }
