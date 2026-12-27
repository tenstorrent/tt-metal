# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``host_rows``: a pass's host rows (its n-gram rows) into their device tensor by the pass itself. The host puts every
device's rows in pinned memory (an H2D socket a device) and the trace's first program pulls them, in place of four
command-queue writes and their event, during which the devices would wait."""

from __future__ import annotations

from typing import Sequence

import ttnn

from .. import gr_fold
from .. import program as fp

NAME = "host_rows"
CB = 0
CORE = (2, 0)
MESSAGES = 2  # of the socket's memory
ALIGNMENT = 64


class HostRows:
    """The rows of ``tensor``, a ROW_MAJOR interleaved ``[1, 1, rows, width]`` per device: every :meth:`send` is taken by
    exactly one :meth:`pull` (a program), which waits for it."""

    def __init__(self, tensor, sockets: list) -> None:
        self.tensor, self.sockets = tensor, sockets

    @classmethod
    def open(cls, tensor) -> "HostRows | None":
        """None when the system cannot map the sockets' memory."""

        mesh, page = tensor.device(), int(tensor.buffer_aligned_page_size())
        message = int(tensor.shape[2]) * page
        if message % ALIGNMENT or page != int(tensor.shape[3]) * tensor.element_size():
            return None
        sockets = []
        try:
            for coordinate, _ in gr_fold.line(mesh).ranks():
                socket = ttnn.H2DSocket(
                    mesh,
                    ttnn.MeshCoreCoord(coordinate, ttnn.CoreCoord(*CORE)),
                    ttnn.BufferType.L1,
                    MESSAGES * message,
                    ttnn.H2DMode.DEVICE_PULL,
                )
                socket.set_page_size(message)
                sockets.append(socket)
        except RuntimeError as error:
            print(f"{NAME}: no sockets, the command queue writes the rows: {str(error).strip()[:300]}")
            return None
        return cls(tensor, sockets)

    def send(self, shards: Sequence) -> None:
        """The devices' rows, CPU torch tensors of a message each, in the order of the line."""

        for socket, shard in zip(self.sockets, shards, strict=True):
            socket.write_tensor(shard)

    def pull(self) -> None:
        """The next message into the tensor (part of the pass's trace)."""

        mesh, tensor = self.tensor.device(), self.tensor
        rows, page = int(tensor.shape[2]), int(tensor.buffer_aligned_page_size())
        core = ttnn.CoreCoord(*CORE)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        program = ttnn.MeshProgramDescriptor()
        for (coordinate, _), socket in zip(gr_fold.line(mesh).ranks(), self.sockets):
            args = [CB, socket.get_config_buffer_address(), rows, page, *fp.accessor_args(tensor)]
            kernel = fp.reader_kernel(
                fp.kernel_source(NAME, "pull.cpp"), cores, args, [(core, [tensor.buffer_address()])]
            )
            program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(
                [kernel], cbs=[fp.cb_descriptor(CB, ttnn.uint32, rows * page, 1, cores)]
            )
        fp.run_program([tensor, tensor], program)
