# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The token-level rule the policy loss weighs each trained token by, and the constants that fix it.

``importance_weight`` is written in operations a device backend and numpy both provide, so the rule the device
runs is the rule the host tests check: ``ops`` is ``ttnn`` on device, and a numpy namespace on the host.
"""

import math

EPS = 0.3  # IPO: drop a token whose probability moved more than this
MAX_RATIO = 1e4
SCALE = 2048  # any constant: an update rescales its summed gradient to a mean over its trained tokens


def importance_weight(log_prob, behavior, ops):
    """exp(log_prob - behavior), capped at MAX_RATIO, and zero where the token's probability moved beyond EPS."""
    keep = ops.le(ops.abs(ops.subtract(ops.exp(log_prob), ops.exp(behavior))), EPS)
    delta = ops.minimum(ops.subtract(log_prob, behavior), math.log(MAX_RATIO))
    return ops.multiply(keep, ops.exp(delta))
