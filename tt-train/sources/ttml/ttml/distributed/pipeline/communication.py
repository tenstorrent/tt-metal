# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import ttml
import ttnn


@dataclass
class _Boundary:
    sender: ttnn.D2DStreamServiceSender
    receiver: ttnn.D2DStreamServiceReceiver

    def send(self, value: ttnn.Tensor) -> None:
        # Copy the payload into the sender's backing buffer and signal data_ready.
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(self.sender, value)
        self.sender.release_fabric_links()
        # Wait on the device queue so the next send cannot overwrite the buffer mid-transfer.
        self.sender.wait_for_fabric_links()

    def recv(self) -> ttnn.Tensor:
        self.receiver.release_fabric_links()
        # Drain into a fresh tensor. Backward can still need this activation
        # after the persistent receiver's backing buffer has been overwritten.
        (value,) = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(self.receiver)
        self.receiver.wait_for_fabric_links()
        return value


@dataclass
class PipelineLinks:
    """One local endpoint per neighbour. Upstream sends gradients, downstream sends activations."""

    upstream: _Boundary | None = None
    downstream: _Boundary | None = None


def _activation_mapper_config(layout: ttml.Mesh | None, batch_size: int) -> ttnn.MeshMapperConfig:
    if layout is None or not layout.has_axis("fsdp") or layout.axis_size("fsdp") == 1:
        return ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
    if batch_size % layout.axis_size("fsdp"):
        raise ValueError("micro_batch_size must be divisible by the FSDP mesh size")
    return layout.axis_mapper_config("fsdp", tdim=0)


def _connect(mesh, spec, rank: int, left: int, grid: ttnn.CoreCoord, *, instage_mux: bool = True) -> _Boundary:
    workers = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    mapper_config = _activation_mapper_config(ttml.maybe_mesh(), spec.shape[0])

    def stream(src, dst, name):
        # Each factory consumes its mapper. Both peers rendezvous in the same order.
        config = dict(
            global_spec=spec,
            mapper=ttnn.create_mesh_mapper(mesh, mapper_config),
            sender_rank=src,
            receiver_rank=dst,
            fifo_size_bytes=4096,
            sender_worker_cores=workers,
            receiver_worker_cores=workers,
            share_fabric_links=True,
            fabric_link_group=f"pp-{name}-{left}" if instage_mux else "pp-sequential",
            relay=True,
            cable_mux=True,
            instage_mux=instage_mux,
            max_cable_lanes=2,
            max_sender_lanes=2,
        )
        if rank == src:
            return ttnn.D2DStreamService.create_sender(mesh, **config)
        return ttnn.D2DStreamService.create_receiver(mesh, reserve_links_for_later_service=False, **config)

    activation = stream(left, left + 1, "act")
    gradient = stream(left + 1, left, "grad")
    return _Boundary(activation, gradient) if rank == left else _Boundary(gradient, activation)


@contextmanager
def open_pipeline(stage, *, micro_batch_size: int, seq_len: int) -> Iterator[PipelineLinks]:
    """Open a linear pipeline on the current world, one equally shaped device mesh per rank.

    Open once around training, inside the device lifetime. Each rank supplies its
    local stage and runs the same number of equally sized micro-batches. The stage's
    activation_spec describes the whole micro-batch. Activations and gradients split
    along the batch dimension over FSDP and replicate over TP.
    Reopen the pipeline if the dimensions change. Requires TTNN's bidirectional relay mux.
    """
    spec = stage.activation_spec(micro_batch_size=micro_batch_size, seq_len=seq_len)
    ctx = ttml.autograd.AutoContext.get_instance()
    mesh = ctx.get_device()
    # The standalone copy kernels run between compute ops, so they can use the full grid.
    grid = mesh.compute_with_storage_grid_size()
    world = ctx.get_distributed_context()
    rank = world.rank()
    # Middle stages need service cores for both neighbours. Skip their in-stage
    # muxes and share the routers in one lease group. Each send/recv waits for
    # its transfer to finish before the sequential schedule grants another.
    instage_mux = world.size() == 2
    links = PipelineLinks()
    try:
        # Connect lower-numbered cut first so adjacent ranks rendezvous in the same order without deadlock.
        if rank > 0:
            links.upstream = _connect(mesh, spec, rank, rank - 1, grid, instage_mux=instage_mux)
        if rank + 1 < world.size():
            links.downstream = _connect(mesh, spec, rank, rank, grid, instage_mux=instage_mux)
        yield links
        ttnn.synchronize_device(mesh)
        world.barrier()
    finally:
        links.upstream = links.downstream = None
