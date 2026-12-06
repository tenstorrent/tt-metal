# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Window diagnostics: ``phase(name, **kw)`` prints one JSON line (``ev=phase``, seconds since import) when ``QWEN4_PHASE_LOG=1`` (default off: no output, no cost), so a stall in a
long step shows WHICH phase it sits in (build, PLE warm, GdnCommit construction, first round, first commit, ...)."""

import json
import os
import time

_T0 = time.perf_counter()


def phase(name: str, **kw) -> None:
    if os.environ.get("QWEN4_PHASE_LOG") == "1":
        print(json.dumps(dict(ev="phase", name=name, t=round(time.perf_counter() - _T0, 2), **kw)), flush=True)
