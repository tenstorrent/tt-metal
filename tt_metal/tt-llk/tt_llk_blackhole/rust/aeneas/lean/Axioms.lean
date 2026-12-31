-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

/- What the kernels' theorems rest on. Not part of the library: run.sh has Lean print it. Lean's own three axioms
   (propext, Classical.choice, Quot.sound) are all that should show: no `sorry`, and nothing taken from the compiler. -/
import Probe
open probe

#print axioms sfpu.abs.calculate.spec
#print axioms sfpu.fmod.calculate.spec
#print axioms sfpu.fmod.calculate.lane_stack
