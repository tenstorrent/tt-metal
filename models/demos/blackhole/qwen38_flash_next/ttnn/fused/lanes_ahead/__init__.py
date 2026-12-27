# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""What two users' attention half reads from DRAM, brought to L1 by the boundary program in front of it (``gr_span`` with
the input projection), whose last third leaves the DRAM banks idle: the solve's states and the rest of its items' inputs
(``gdn_rows_solve.HeldItems``) and the router for ``expert_rows.Prediction``. Each on cores of its own that the boundary
program leaves idle, in one L1 tensor that lives until the attention half has run."""

from __future__ import annotations

import dataclasses
from typing import Any

import ttnn

from .. import expert_rows, gdn_rows_solve, halfprog
from .. import program as fp

ROUTER_AFTER_US, ITEMS_AFTER_US = 22, 19  # behind the projection's weight stream


class Ahead:
    """``prediction``: with the router held, or None; ``items``: the solve's inputs, or None."""

    def __init__(self, free: list, res, prediction, solve: tuple | None) -> None:
        """``free``: the boundary program's idle cores; ``res``: the ``gdn_rows_solve.LaneResources`` of the attention half;
        ``solve``: (``gdn_rows_solve.LaneBuffers``, state, window)."""

        self._router_cores = list(res.idle) if prediction is not None else []
        if not set(self._router_cores) <= set(free):
            raise ValueError(f"the router's cores {self._router_cores} are not idle in the boundary program")
        left = [c for c in free if c not in set(self._router_cores)]
        item_cores, size = [], 0
        if prediction is not None:
            columns = -(-(expert_rows.EXPERTS // 32) // len(self._router_cores))
            size = columns * expert_rows.HIDDEN // fp.TILE * fp.TILE_BYTES[prediction.w_router.dtype]
        if solve is not None:
            users = res.lanes // gdn_rows_solve.core_lanes(res.lanes)
            for _ in range(gdn_rows_solve.HELD_COLUMNS * users):  # on as many grid columns as there are
                used = [c[0] for c in item_cores]
                item_cores.append(
                    min((c for c in left if c not in item_cores), key=lambda c: (used.count(c[0]), c[0]))
                )  # noqa: B023
            each = res.lanes * gdn_rows_solve.ITEMS // len(item_cores)
            size = max(size, each * gdn_rows_solve.HELD_BYTES)
        cores = self._router_cores + item_cores
        shard = ttnn.ShardSpec(halfprog.core_set(cores), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.region: Any = fp.allocate(
            (1, 1, len(cores), size // 4), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, res.mesh, config
        )
        self.prediction = None if prediction is None else dataclasses.replace(prediction, held=self.region)
        self.items = None if solve is None else gdn_rows_solve.HeldItems(*solve, self.region, item_cores)

    def parts(self, router_after_us: int = 0, items_after_us: int = 0) -> tuple[list, list]:
        """The kernels that fill the region, each part that long after the program's start, and their tensors."""

        kernels, io = [], [self.region]
        if self.prediction is not None:
            kernels += self.prediction.hold_kernels(self._router_cores, router_after_us)
            io.append(self.prediction.w_router)
        if self.items is not None:
            kernels += self.items.kernels(items_after_us)
            io += self.items.io
        return kernels, io

    def extend(self, consumer):
        """The boundary program's ``gr_span.Consumer`` with these reads beside it."""

        kernels, io = self.parts(ROUTER_AFTER_US, ITEMS_AFTER_US)

        def build(*args):
            own, cbs = consumer.build(*args)
            return own + kernels, cbs

        return dataclasses.replace(consumer, build=build, io=(*consumer.io, *io))

    def deallocate(self) -> None:
        if self.region.is_allocated():
            ttnn.deallocate(self.region)
