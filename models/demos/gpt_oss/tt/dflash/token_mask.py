# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device token mask (structured output / grammar constraints) for the batched DFlash verify logits.

apply_token_mask(logits, mask) sets every disallowed token of the verify LM head output to -inf, in place:
  * logits: each device's [1, 1, R, W] TILE BFLOAT16 (DRAM interleaved) vocabulary shard of a 1 x D TP mesh (device d
    holds global token ids d W .. (d + 1) W - 1; gpt-oss-20b: W 50272, D 4). BFLOAT8_B input is typecast to a new
    BFLOAT16 tensor (or `output`), which is then masked and returned.
  * mask: the persistent device tensor of a TokenMask ([1, 1, R, W / 32] INT32 ROW_MAJOR per device, DRAM
    interleaved): xgrammar's packing, bit v % 32 of word v / 32 allows global token v. The host builds the global
    [R, ceil(V / 32)] int32 bitmask (one row per output row) and TokenMask.upload() splits it by device (device d gets
    words d W / 32 .. (d + 1) W / 32 - 1: tile column ct's 32 columns are word ct) in one copy_host_to_device_tensor.
    Columns at or past the vocabulary V (when D W > V) are forced allowed (left as they are).
The op is one generic_op (fused_decode/kernels/token_mask.cpp, a dataflow kernel on both RISCs of every core) with no
host-side branching: trace-capturable; a new mask is just another upload into the same tensor. Rows whose words are
all -1 are skipped per half tile by the kernel (their logits are neither read nor written), fully disallowed half
tiles are written from a constant -inf buffer without reading them, and only mixed half tiles are read-modify-written.
"""

import torch

import ttnn

from ..fused_decode.boundary import KERNEL_DIR

TILE = 32
NB = 8  # tiles per kernel batch (two L1 slots of NB tiles)
FILL_BITS = {"-inf": 0xFF80, "min": 0xFF7F}  # BF16 -inf, the most negative finite BF16


def _plan(RT, NT, ncore):
    """Units (rt, c0, c1) for 2 RISCs x ncore cores: each row tile's NT tile columns split evenly."""
    workers = 2 * ncore
    assert RT <= workers, (RT, workers)
    k = max(1, min(NT, workers // RT))
    return [(rt, NT * p // k, NT * (p + 1) // k) for rt in range(RT) for p in range(k)]


class TokenMask:
    """A persistent per-row token mask for logits [1, 1, R, W] (per device) on `mesh` (1 x D)."""

    def __init__(self, mesh, rows, width, vocab=201088, fill="-inf"):
        assert rows % TILE == 0 and width % TILE == 0, (rows, width)
        self.mesh, self.R, self.W, self.V = mesh, rows, width, vocab
        self.D = mesh.get_num_devices()
        self.words = -(-vocab // 32)  # host mask row width (xgrammar)
        self.dev_words = width // 32
        assert self.D * width >= vocab, (self.D, width, vocab)
        self.fill2 = FILL_BITS[fill] * 0x10001
        self.tensor = ttnn.from_torch(
            torch.full((1, 1, rows, self.D * self.dev_words), -1, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
        )
        self._progs = {}  # logits buffer address -> ProgramDescriptor

    def host_tensor(self, mask):
        """[R, ceil(V / 32)] int32 (xgrammar bitmask; fewer rows: the rest unconstrained) -> the host tensor for
        upload (split by device on the mesh mapper)."""
        assert mask.dtype == torch.int32 and mask.dim() == 2 and mask.shape[1] == self.words, (mask.dtype, mask.shape)
        n = self.D * self.dev_words
        if mask.shape[0] != self.R or n != self.words or self.V % 32:
            full = torch.full((self.R, n), -1, dtype=torch.int32)
            full[: mask.shape[0], : self.words] = mask
            if self.V % 32:  # (the columns past V in the last word: allowed)
                hi = (0xFFFFFFFF & ~((1 << (self.V % 32)) - 1)) - (1 << 32)  # (as a signed int32)
                full[:, self.words - 1] |= hi
            mask = full
        return ttnn.from_torch(
            mask.reshape(1, 1, self.R, n),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=3),
        )

    def upload(self, mask, cq_id=0):
        """Write the host mask ([R, ceil(V / 32)] int32 torch, or a host_tensor() result) into the device tensor."""
        h = mask if isinstance(mask, ttnn.Tensor) else self.host_tensor(mask)
        ttnn.copy_host_to_device_tensor(h, self.tensor, cq_id=cq_id)

    def _program(self, logits):
        R, W = logits.shape[-2], logits.shape[-1]
        assert (R, W) == (self.R, self.W), ((R, W), (self.R, self.W))
        grid = self.mesh.compute_with_storage_grid_size()
        allc = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        RT, NT = R // TILE, W // TILE
        units = _plan(RT, NT, len(allc))
        spanb = max(((c1 + 15) // 16 * 16 - c0 // 16 * 16) * 4 for _, c0, c1 in units)
        size = 64 + 32 * spanb + 2048 + 2 * NB * 2048
        ct = [0, NT, self.dev_words * 4, spanb, NB, self.fill2]
        acc = ttnn.TensorAccessorArgs(self.tensor).get_compile_time_args()
        acc += ttnn.TensorAccessorArgs(logits).get_compile_time_args()
        dm = ttnn.DataMovementConfigDescriptor
        kernels, cbs = [], []
        for k, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                         (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):  # fmt: skip
            mine = units[k::2]
            if not mine:
                continue
            core_list = allc[: len(mine)]
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
            ra = ttnn.RuntimeArgs()
            for c, un in zip(core_list, mine):
                ra[c.x][c.y] = list(un)
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "token_mask.cpp"),
                    core_ranges=cores,
                    compile_time_args=[k] + ct[1:] + acc,
                    runtime_args=ra,
                    common_runtime_args=[self.tensor.buffer_address(), logits.buffer_address()],
                    config=dm(processor=proc, noc=noc),
                )
            )
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=size,
                    core_ranges=cores,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.float32, page_size=size)
                    ],
                )
            )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def apply(self, logits, output=None):
        """Mask `logits` in place (BFLOAT16) or into a BFLOAT16 copy (BFLOAT8_B input: `output` if given); returns
        the masked tensor."""
        if logits.dtype == ttnn.bfloat8_b:
            if output is None:
                logits = ttnn.typecast(logits, ttnn.bfloat16)
            else:
                logits = ttnn.typecast(logits, ttnn.bfloat16, output_tensor=output)
        assert logits.dtype == ttnn.bfloat16 and logits.layout == ttnn.TILE_LAYOUT, (logits.dtype, logits.layout)
        assert logits.memory_config().buffer_type == ttnn.BufferType.DRAM and not logits.is_sharded()
        key = logits.buffer_address()
        if key not in self._progs:
            self._progs[key] = self._program(logits)
        ttnn.generic_op([self.tensor, logits], self._progs[key])
        return logits  # (masked in place; the op returns a handle without a device)


def apply_token_mask(logits, mask, output=None):
    """Mask the verify logits with `mask` (a TokenMask whose mask is already uploaded); see the module doc."""
    return mask.apply(logits, output=output)
