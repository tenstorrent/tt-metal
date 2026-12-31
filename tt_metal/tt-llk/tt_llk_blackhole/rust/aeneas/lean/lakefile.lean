-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

import Lake
open Lake DSL

/- Aeneas's Lean library, where tests/install_aeneas.sh puts it. Mathlib and the rest of what that library is
   written on are taken from its own packages directory, compiled once there, in place of a copy per project. -/
require aeneas from "../../../../tests/aeneas-toolchain/aeneas/backends/lean"

package probe where
  packagesDir := "../../../../tests/aeneas-toolchain/aeneas/backends/lean/.lake/packages"

@[default_target] lean_lib Probe
