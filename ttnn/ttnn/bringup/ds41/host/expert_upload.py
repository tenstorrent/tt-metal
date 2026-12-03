# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' pinned upload window (DS.4: copied from `ttnn/ttnn/bringup/flat_routed_expert_ttnn/bank_major.py`
``pinned_upload``, the part deepseek_v41_flash_d_p uses: DS41 uploads its routed weights without bank_major's
PinnedStager, so the window only raises tt-metal's pinned host memory limit and restores it). The limit's C++ side is
ttnn.bringup.ds41.moe_block's ``pinned_memory_limit`` / ``set_pinned_memory_limit`` (moe_block/common/pinned_limit.cpp).
"""

from __future__ import annotations

import os
from contextlib import contextmanager

PINNED_LIMIT_ENV = "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"

_WINDOWS: dict = {}  # id(mesh) -> {"mesh", "depth", "prev" (limit before the raise, None: not raised), "raised"}


def _ops():
    import ttnn

    return ttnn.bringup.ds41.moe_block


def pinned_limit(mesh) -> int:
    """tt-metal's pinned host memory cache limit of ``mesh``'s environment (bytes; read at every pin request)."""
    return int(_ops().pinned_memory_limit(mesh))


@contextmanager
def pinned_upload(mesh, limit_bytes: int | None = None):
    """The routed experts' upload window (owner 2026-11-06: tt-metal's pinned host memory limit is raised only around
    it, not for the whole process). Nests per mesh; the outermost window owns the state:

      - ``limit_bytes``: the first window given one raises tt-metal's limit to it (set_pinned_memory_limit: read at
        every pin request), unless TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES is set (an explicit value is the owner's)
        or the limit is already at least that. None: only hold the window (a model's layer loop).
      - on the outermost exit (also on an exception): the previous limit is restored. One FLAT_CACHE line each for
        the raise and the restore."""
    from loguru import logger

    key = id(mesh)
    w = _WINDOWS.get(key)
    if w is None or w["mesh"] is not mesh:
        w = _WINDOWS[key] = {"mesh": mesh, "depth": 0, "prev": None, "raised": 0}
    w["depth"] += 1
    try:
        # plumbing, not a switch: tt-metal's own pinned-memory limit (a runtime variable tt-metal reads at every pin
        # request); an explicit value is the owner's, so the window leaves it alone (verbatim from bank_major.py, F334)
        if limit_bytes is not None and w["prev"] is None and not os.environ.get(PINNED_LIMIT_ENV):
            cur = pinned_limit(mesh)
            if cur < int(limit_bytes):
                w["prev"] = int(_ops().set_pinned_memory_limit(mesh, int(limit_bytes)))
                w["raised"] = int(limit_bytes)
                logger.info(
                    f"FLAT_CACHE pinned limit raised {w['prev'] / 2**30:.1f} GiB -> {w['raised'] / 2**30:.1f} GiB "
                    f"for the routed-expert upload"
                )
        yield
    finally:
        w["depth"] -= 1
        if w["depth"] == 0:
            _WINDOWS.pop(key, None)
            now = pinned_limit(mesh)
            if w["prev"] is not None:
                _ops().set_pinned_memory_limit(mesh, w["prev"])
                now = w["prev"]
            logger.info(
                "FLAT_CACHE pinned upload window closed; pinned limit "
                + (
                    f"restored {w['raised'] / 2**30:.1f} -> {now / 2**30:.1f} GiB"
                    if w["prev"] is not None
                    else f"unchanged {now / 2**30:.1f} GiB"
                )
            )
