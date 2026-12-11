# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill zone profiling (overheads, PERF_GAPS P14): the shared Tracy zones plus host section timing.

Two independent, opt-in instruments share one set of call sites (`with zone("gather_latent"): ...`):

* Tracy zones (models/demos/common/prefill/profiling): ``M4_PROFILE_ZONES=1`` (+ ``M4_PROFILE_LEVEL=1|2|3``) emits
  the START/END signposts the shared parser rolls into per-zone DEVICE KERNEL DURATION. Run under
  ``python -m tracy -r -p`` with ``TT_METAL_DEVICE_PROFILER=1``.
* Host section timing: ``M4_SECTION_SYNC=1`` synchronizes the mesh before and after every zone and accumulates the
  wall time per zone path into ``SECTION_TIMES``. A zone's synced wall = its host work (dispatch, torch, uploads,
  D2H) + its device time with nothing overlapping, so wall minus the Tracy device time of the same zone is the host
  cost of that zone. The syncs serialize the chunk: use it for the split, not for the chunk's wall clock.

Both read their env vars lazily (first zone call), so a harness may set them after importing the model. Both are
off by default: zone() then returns a shared nullcontext.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections import defaultdict

from models.demos.common.prefill.profiling.spec import LayerClass, ZoneSpec
from models.demos.common.prefill.profiling.zones import COARSE, FINE, MEDIUM, ZoneProfiler

# 68 layers: 4 dense (L0-L3) + 64 MoE. The layer zone is tagged layerNN_{dense|moe} (runtime.prefill_chunk).
SPEC = ZoneSpec(
    model_name="MiniMax-M4",
    signpost_prefix="M4_ZONE",
    env_prefix="M4_PROFILE",
    host_zone_scope="minimax_m4",
    layer_classes=(LayerClass("dense", "Dense layer", 4), LayerClass("moe", "MoE layer", 64)),
    comm_keys=("gather_keys", "gather_latent", "ffn_moe"),
    mem_keys=("kv_write",),
)

_NULL = contextlib.nullcontext()
_state = {"init": False, "prof": None, "sync": False}
SYNC_MESH = None  # set by the harness for M4_SECTION_SYNC
SECTION_TIMES: dict = defaultdict(float)  # zone path -> seconds (accumulated)
SECTION_COUNTS: dict = defaultdict(int)
_stack: list = []


def _init():
    if _state["init"]:
        return
    _state["init"] = True
    if os.getenv(SPEC.zones_env, "0") == "1":
        _state["prof"] = ZoneProfiler(SPEC)
    _state["sync"] = os.getenv("M4_SECTION_SYNC", "0") == "1"


def enabled() -> bool:
    _init()
    return _state["prof"] is not None or _state["sync"]


def reset_sections():
    SECTION_TIMES.clear()
    SECTION_COUNTS.clear()


@contextlib.contextmanager
def _timed(name: str, inner):
    import ttnn

    _stack.append(name)
    path = "/".join(_stack)
    if SYNC_MESH is not None:
        ttnn.synchronize_device(SYNC_MESH)
    t0 = time.perf_counter()
    try:
        with inner:
            yield
            if SYNC_MESH is not None:
                ttnn.synchronize_device(SYNC_MESH)
    finally:
        SECTION_TIMES[path] += time.perf_counter() - t0
        SECTION_COUNTS[path] += 1
        _stack.pop()


def zone(name: str, level: int = MEDIUM):
    _init()
    prof = _state["prof"]
    inner = prof.zone(name, level) if prof is not None else _NULL
    if _state["sync"]:
        return _timed(name, inner)
    return inner


def read_profiler(mesh_device) -> None:
    _init()
    if _state["prof"] is not None:
        _state["prof"].read_profiler(mesh_device)


__all__ = [
    "COARSE",
    "MEDIUM",
    "FINE",
    "SPEC",
    "SECTION_TIMES",
    "SECTION_COUNTS",
    "zone",
    "read_profiler",
    "reset_sections",
    "enabled",
]
