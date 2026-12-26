# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""L1 buffers of the lanes pass that carry nothing from one pass to the next (landing slots, the rows' stage), so that they
share their addresses with the circular buffers of the prefill, which never runs inside a pass.

The allocator does not know that. The buffers therefore exist while the lanes' programs compile, are released before the
prefill's traces are captured, and come back at the same addresses before the lanes' own traces are. Only the counters of
the exchanges must keep their values between passes: they are global semaphores, outside this group.

Programs create such small persistent buffers when they are first built, also in the middle of the prefill's first pass,
where they would settle under its live tensors and split the L1 for good. So the first layout puts a permanent FLOOR above
the group and leaves a pocket of SPARE bytes over it, where the allocator puts them. A buffer's content is undefined at the
start of a pass."""

from __future__ import annotations

from typing import Any, Callable

from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn

SPARE, FLOOR = 8192, 1024


class TransientL1:
    """The buffers of one mesh, allocated and released together (always in the order of :meth:`add`)."""

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self._specs: list[tuple[Callable[[], Any], Callable[[Any], None]]] = []
        self._tensors: list[Any] = []
        self._addresses: list[int] | None = None
        self._floor: Any = None

    def add(self, make: Callable[[], Any], land: Callable[[Any], None]) -> None:
        """A buffer: ``make()`` allocates its tensor, ``land(tensor)`` hands it to its owner (None: released). Before the
        first :meth:`allocate`."""

        if self._addresses is not None:
            raise RuntimeError("the transient L1 group is already laid out")
        self._specs.append((make, land))

    @property
    def laid_out(self) -> bool:
        """The addresses are fixed: FLOOR and the pocket over it exist, and nothing may be allocated for good below them."""

        return self._addresses is not None

    @property
    def allocated(self) -> bool:
        return bool(self._tensors)

    def allocate(self) -> None:
        """Every buffer, at the addresses of the first call (the programs and traces hold them)."""

        if self._tensors:
            return
        with corruptible_allocation_scope(self.mesh):
            spare = None
            if self._specs and self._addresses is None:
                spare = self._block(SPARE)
                self._floor = self._block_below(FLOOR, int(spare.buffer_address()))
            for make, land in self._specs:
                tensor = make()
                self._tensors.append(tensor)
                land(tensor)
            if spare is not None:
                ttnn.deallocate(spare)
        addresses = [int(tensor.buffer_address()) for tensor in self._tensors]
        if self._addresses is None:
            self._addresses = addresses
        elif addresses != self._addresses:
            raise RuntimeError(
                f"transient L1 buffers moved from {self._addresses} to {addresses}: L1 was allocated between"
            )

    def _block_below(self, size: int, address: int):
        """A block under ``address``: the holes above it are filled first, and freed again."""

        above = []
        while int((block := self._block(size)).buffer_address()) > address:
            above.append(block)
        for other in above:
            ttnn.deallocate(other)
        return block

    def _block(self, size: int):
        grid = self.mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        shard = ttnn.ShardSpec(cores, [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        shape = ttnn.Shape([1, 1, int(grid.x) * int(grid.y), size // 4])
        return ttnn.allocate_tensor_on_device(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, config)

    def release(self) -> None:
        """The buffers back to the allocator (their owners hold None until the next :meth:`allocate`)."""

        tensors, self._tensors = self._tensors, []
        for (_, land), tensor in zip(self._specs, tensors):
            land(None)
            ttnn.deallocate(tensor)


_GROUPS: dict[int, TransientL1] = {}


def group(mesh) -> TransientL1:
    if id(mesh) not in _GROUPS:
        _GROUPS[id(mesh)] = TransientL1(mesh)
    return _GROUPS[id(mesh)]


def live(mesh) -> TransientL1 | None:
    """The mesh's group when something was added to it."""

    return _GROUPS.get(id(mesh))
