-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
--
-- SPDX-License-Identifier: Apache-2.0

-- The meaning of the type hw.rs keeps opaque (`hw::raw::Tensix`), written by hand: with FunsExternal.lean, what a
-- statement about a kernel takes on trust about the hardware layer.
module
public import Aeneas
@[expose] public section
open Aeneas Aeneas.Std Result ControlFlow Error
set_option linter.dupNamespace false
namespace probe

/-- A Tensix thread, as far as these statements go: the instruction words it was issued, oldest first. -/
structure hw.raw.Tensix where
  issued : List Std.U32

end probe
