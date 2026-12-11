# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Ethernet cores and their free L1, for NOC tests that write to them. Experimental; may change.

``get_cores`` lists a chip's Ethernet cores (logical and virtual coordinates, active or idle, channel);
``get_l1_range`` gives ``(start, end)`` of the unreserved L1 common to active and idle Ethernet cores.
"""

from ttnn._ttnn.device import (
    ExperimentalGetEthernetCores as get_cores,
    ExperimentalGetEthernetL1Range as get_l1_range,
)

__all__ = ["get_cores", "get_l1_range"]
