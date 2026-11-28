# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: switches that turn off the effect of single commits, to measure each one.

`KLEIN_OFF` is a comma-separated list of switch names. Every switch is off unless named, so with
`KLEIN_OFF` unset the code is the branch's. Read at call time, so a test can flip it between calls.
"""

import os


def off(name: str) -> bool:
    return name in os.environ.get("KLEIN_OFF", "").split(",")
