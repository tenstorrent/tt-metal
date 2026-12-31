-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

/- Prints the words the translated fmod kernel issues for one vector, for ../make_fmod_proof.py to state. Not part
   of the library: run.sh has Lean evaluate it. What it prints is only where the statements' numbers come from; the
   statements are then proved about the translation, not about this run. -/
import Aeneas
import Probe.Code.Funs
open Aeneas Aeneas.Std Result
open probe

#eval (do
  let thread ← sfpu.fmod.calculate { tensix := { issued := [] }, srcb_format := 0#u32 } 1#u32
  ok thread.tensix.issued : Result (List U32))
