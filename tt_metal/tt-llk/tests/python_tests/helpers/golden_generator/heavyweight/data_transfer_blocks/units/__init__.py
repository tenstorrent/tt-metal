# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""One module per hardware unit the data path runs through.

A unit owns its transfers and the format tables that go with them, so an
architecture is assembled from units rather than subclassed (:mod:`..arch`).
:mod:`.fidelity` and :mod:`.pack_effects` are not units. Each one describes the
behaviour of a single unit and nothing else uses it, so it sits next to that
unit. Modules that more than one unit needs live at the package root.

Only Quasar has an :class:`.Sfpu`, and it models the instructions the ported
SFPU ops use, not the whole instruction set.
"""

from .fpu import Fpu
from .pack import Pack
from .sfpu import Sfpu
from .unpack import Unpack

__all__ = ["Fpu", "Pack", "Sfpu", "Unpack"]
