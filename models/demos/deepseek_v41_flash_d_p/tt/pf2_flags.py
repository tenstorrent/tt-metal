# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""lane pf2 switches (default off): ``on("DSV41_PF2_X")`` reads the environment, or, when ``DSV41_PF2_LIVE_DIR`` is set, the file
``<dir>/DSV41_PF2_X`` (its first character; present = it wins over the environment), per call, so one server can A/B a switch."""

import os

_PREFIX = "DSV41_PF2_"


def on(name: str) -> bool:
    d = os.environ.get("DSV41_PF2_LIVE_DIR")
    if d:
        try:
            with open(os.path.join(d, name)) as f:
                return f.read(1) == "1"
        except OSError:
            pass
    return os.environ.get(name, "0") == "1"
