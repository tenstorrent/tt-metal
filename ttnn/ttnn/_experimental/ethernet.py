# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Ethernet cores for ``ttnn.generic_op``. Experimental; may change.

``get_cores`` lists a chip's Ethernet cores (logical and virtual coordinates, active or idle, channel);
``get_l1_range`` and ``get_risc_info`` give what a kernel on them may use. A kernel is placed on Ethernet cores
with an ``EthernetConfigDescriptor`` as its ``KernelDescriptor`` config; kernels on Ethernet cores need slow dispatch
(fast dispatch refuses active Ethernet cores and does not launch on idle ones). Raw L1 of an Ethernet core is read and written with ``ttnn.experimental.reload.read_core_l1`` /
``write_core_l1`` and ``core_type=ttnn.CoreType.ETH``.
"""

from ttnn._ttnn.device import (
    ExperimentalGetEthernetCores as get_cores,
    ExperimentalGetEthernetL1Range as get_l1_range,
    ExperimentalGetEthernetRiscInfo as get_risc_info,
)
from ttnn._ttnn.program_descriptor import EthernetConfigDescriptor, EthernetKernelMode

__all__ = ["EthernetConfigDescriptor", "EthernetKernelMode", "get_cores", "get_l1_range", "get_risc_info"]
