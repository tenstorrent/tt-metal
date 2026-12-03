# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Operations, each declaring a chain of data-transfer blocks.

The operations live in :mod:`.pipelines`. Everything here is the machinery
that builds and runs them.

Ask the factory for the golden you want, naming the operation and the
architecture::

    get_golden(Op.Matmul, QUASAR, MathFidelity.HiFi4)

One function, not one per operation and not one per operation and architecture
pair, so a test that resolves either at run time hands it straight over. The
pipeline classes are exported too, for a caller that wants to subclass one or
to pass ``blocks=`` directly.
"""

from .arch import (
    BLACKHOLE,
    OPERATION_ARGUMENTS,
    QUASAR,
    WORMHOLE,
    Arch,
    ArchProfile,
    Op,
    get_golden,
    profile_for,
)
from .chain import Chain, In, Reg, Registers, Slot, StageRecord, Step
from .golden import Golden, OpConfig
from .pipelines.datacopy import DataCopyGolden
from .pipelines.eltwise import EltwiseBinaryGolden
from .pipelines.matmul import MatmulGolden
from .pipelines.reuse_dest import EltwiseBinaryReuseDestGolden

__all__ = [
    "BLACKHOLE",
    "QUASAR",
    "WORMHOLE",
    "OPERATION_ARGUMENTS",
    "Arch",
    "ArchProfile",
    "profile_for",
    "Chain",
    "DataCopyGolden",
    "EltwiseBinaryGolden",
    "EltwiseBinaryReuseDestGolden",
    "Golden",
    "In",
    "MatmulGolden",
    "OpConfig",
    "Reg",
    "Registers",
    "Slot",
    "Op",
    "StageRecord",
    "Step",
    "get_golden",
]
