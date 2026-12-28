# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""One full-vocabulary draw per active KV slot per decode iteration, on the two vocabulary shards of a 1x2 mesh.

``blocks_one.cpp`` turns each shard's logits into one summary per 256-token block, with the block's mass and its
candidate. The shards exchange summaries, and ``finish_rng.cpp`` picks the block and reports the drawn token with
its log probability. That kernel also owns the random stream: one MT19937 per shard, advanced on device, so a
draw costs no host transfer.
"""

from pathlib import Path

import torch
import ttnn

from ..trajectory import VOCAB
from .tables import FRACTION, HELDOUT, TRAIN, exp_table

BLOCKS = 251  # 64256 logits per shard, in blocks of 256
ROWS = 32  # KV slots per decode iteration
STREAM = 640  # words of MT19937 state per shard


def kernel(mesh, source, tensors, scratch_bytes, extra=(), cores=64, split=None):
    """A program running *source* on *cores*, each core taking the tensor addresses, its index and *extra*.

    With *split*, the program runs on both data movement processors, ``split(processor)`` giving each its share.
    """
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x * grid.y >= cores >= 64
    workers = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(cores)]
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    ct, rt, rt1 = [], ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for t in tensors:
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    addresses = [t.buffer_address() for t in tensors]
    for k, worker in enumerate(workers):
        rt[worker.x][worker.y] = addresses + [k, *(split(0) if split else extra)]
        if split:
            rt1[worker.x][worker.y] = addresses + [k, *split(1)]
    dm = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name(source)),
        core_ranges=ranges,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    cb = ttnn.CBDescriptor(
        total_size=scratch_bytes,
        core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch_bytes)],
    )
    if split is None:
        return ttnn.ProgramDescriptor(kernels=[dm], semaphores=[], cbs=[cb])
    dm1 = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name(source)),
        core_ranges=ranges,
        compile_time_args=ct,
        runtime_args=rt1,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )
    cb1 = ttnn.CBDescriptor(
        total_size=scratch_bytes,
        core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=scratch_bytes)],
    )
    return ttnn.ProgramDescriptor(kernels=[dm, dm1], semaphores=[], cbs=[cb, cb1])


class TokenSampler:
    """Draws one token per row from the full vocabulary, at the temperature in use."""

    def __init__(self, mesh, temperature=TRAIN):
        if tuple(mesh.shape) != (1, 2):
            raise ValueError("Expected a 1 by 2 mesh")
        self.mesh = mesh
        self.repeat = ttnn.replicate_tensor_to_mesh_mapper(mesh)
        self.shard = ttnn.shard_tensor_to_mesh_mapper(mesh, 0)
        self.tables = {t: self.upload(exp_table(t)) for t in (TRAIN, HELDOUT)}
        self.use(temperature)
        self.draws = self.upload(torch.zeros(24, ROWS, dtype=torch.uint32), split=True)
        self.local = self.upload(torch.zeros(BLOCKS, 128, dtype=torch.uint32))
        self.result = self.upload(torch.zeros(1, 64, dtype=torch.uint32))
        self.result0 = ttnn.get_device_tensors(self.result)[0]
        state = torch.zeros(2, STREAM, dtype=torch.int64)
        state[:, 625] = torch.arange(2)
        self.state = self.upload(state.to(torch.uint32), split=True)
        self.next_draws = self.upload(torch.zeros(24, ROWS, dtype=torch.uint32), split=True)
        self.seeded = False

    def host(self, t, split):
        return ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.shard if split else self.repeat
        )

    def upload(self, t, split=False):
        return ttnn.to_device(self.host(t, split), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def use(self, temperature):
        self.temperature, self.table = temperature, self.tables[temperature]

    def manual_seed(self, seed):
        """Start both shards' random streams. Sampling before this raises."""
        if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("Expected an unsigned 32-bit rollout seed")
        self.finish(self.local, 0, seed)
        self.seeded = True
        return self

    def finish(self, summaries, rows, seed=0):
        """Pick each row's block and token, and generate the next iteration's random words."""
        tensors = [summaries, self.draws, self.result, self.state, self.next_draws]
        ttnn.generic_op(tensors, kernel(self.mesh, "finish_rng.cpp", tensors, 32 * 1024, (rows, seed)))
        self.draws, self.next_draws = self.next_draws, self.draws

    def __call__(self, logits, rows):
        if not 0 < rows <= ROWS or tuple(logits.shape) != (ROWS, BLOCKS * 256):
            raise ValueError("Expected 1-32 rows with 64256 logits per chip")
        if logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT or logits.is_sharded():
            raise ValueError("Expected interleaved tiled BF16 logits")
        if not self.seeded:
            raise ValueError("Seed the device stream before sampling")
        tensors = [logits, self.table, self.draws, self.local]
        grid = self.mesh.compute_with_storage_grid_size()
        cores = grid.x * grid.y

        def split(processor):
            """Each processor takes every other run of eight rows; buffer *processor* is its scratch space."""
            return rows, cores, 8 * processor, 16, processor

        ttnn.generic_op(tensors, kernel(self.mesh, "blocks_one.cpp", tensors, 68 * 1024, cores=cores, split=split))
        summaries = ttnn.all_gather(self.local, dim=0, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert tuple(summaries.shape) == (2 * BLOCKS, 128)
        self.finish(summaries, rows)
        pairs = ttnn.to_torch(self.result0).reshape(ROWS, 1, 2)[:rows]
        actions = pairs[..., 0].long()
        if (actions >= VOCAB).any():
            raise FloatingPointError("Invalid sampled token")
        return actions, pairs[..., 1].float() * (-1 / (1 << FRACTION))
