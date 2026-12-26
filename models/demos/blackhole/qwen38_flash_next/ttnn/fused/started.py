# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host side of the "started" handshake (``kernels/started.h``): one pair of global semaphores per (mesh, key).

Fused programs whose cores write into other cores' L1 must wait until each receiver has started the program. Receivers
raise a started count on their writers; writers wait for ``call x raisers``, where ``call`` is their own call count.
Both counts are global semaphores (persistent, never re-initialised by a launch, monotonic): a raise on a program
semaphore can land before the writer's launch writes the semaphore's initial value and be lost.

Create the pair before any trace capture (its addresses go into captured arguments). Every program that uses a key
must have the same raisers per waiting core on every call; give a different core set or raiser pattern its own key.
"""

from __future__ import annotations

import ttnn

HEADER = "models/demos/blackhole/qwen38_flash_next/ttnn/fused/kernels/started.h"
_GLOBALS: dict[tuple, tuple] = {}


def started_globals(mesh, key: tuple, cores: ttnn.CoreRangeSet) -> tuple[int, int]:
    """(started count, call count) global semaphore addresses over ``cores`` for ``key`` on ``mesh``; created on first
    use, then reused (the objects are kept alive here for the mesh's lifetime)."""

    k = (id(mesh), *key)
    if k not in _GLOBALS:
        _GLOBALS[k] = (ttnn.create_global_semaphore(mesh, cores, 0), ttnn.create_global_semaphore(mesh, cores, 0))
    return tuple(int(ttnn.get_global_semaphore_address(sem)) for sem in _GLOBALS[k])


def release(mesh) -> None:
    """Drop the pairs of ``mesh`` (call before closing it)."""

    for k in [k for k in _GLOBALS if k[0] == id(mesh)]:
        del _GLOBALS[k]


def call_targets(calls: int, raisers: int) -> list[int]:
    """The started count each call waits for: the model the kernels implement (``Started::wait``)."""

    return [n * raisers for n in range(1, calls + 1)]
