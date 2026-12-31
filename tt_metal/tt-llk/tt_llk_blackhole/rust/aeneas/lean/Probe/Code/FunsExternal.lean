-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

-- The meaning of the function hw.rs keeps opaque (`hw::raw::Tensix::insn`), written by hand.
module
public import Aeneas
public import Probe.Code.Types
@[expose] public section
open Aeneas Aeneas.Std Result ControlFlow Error
set_option linter.dupNamespace false
namespace probe

/-- Issuing a word never fails, and adds the word at the end of what was issued. -/
def hw.raw.Tensix.insn (tensix : hw.raw.Tensix) (word : Std.U32) : Result hw.raw.Tensix :=
  ok { issued := tensix.issued ++ [word] }

end probe
