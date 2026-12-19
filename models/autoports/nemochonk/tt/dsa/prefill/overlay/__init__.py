# SPDX-License-Identifier: Apache-2.0
"""Probe projection contention on the six idle workers of a long attention window."""

from pathlib import Path

import torch

import ttnn

from ....gdp.mixer import Sync, assembled, row_offset_bytes
from ....gdp.prefill_op import cb, core_set
from ..stage import allocate


class Overlay:
    """Independent W1 for the next window and W2 for the previous window."""

    def __init__(self, pair, tensors, *, gate=False, tail=0, rolling=None):
        assert not tail or (gate and 0 < tail <= 96)
        self.tail = tail
        self.gate = gate
        self.pair = pair
        self.tensors = tensors
        assert pair.dsa and not pair.decode.bfp8 and pair.decode.readers == 3
        assert pair.decode.cols == 3 and pair.stage.out_k == 32
        assert pair.stage.in_width == 2304 and pair.stage.normalized_cols == (1536, 2112)
        assert [t.shape[-1] for t in tensors] == [3072, 3072, 2304, 1024, 3072]
        self.up = self.down = True
        self.offset = 0
        if rolling is None:
            assert all(t.shape[-2] == 512 for t in tensors)
        else:
            i, count = rolling
            assert gate and tail and 0 <= i < count and count in (2, 4, 8)
            self.up, self.down = i + 1 < count, i > 0
            # Only X is addressed in the full residual window. LongExchange
            # may reserve a full W2 target but always uses row zero for it.
            self.offset = (i + 1) * 512 if self.up else 0
            assert tensors[0].shape[-2] >= count * 512 and tensors[4].shape[-2] >= 512
            assert all(t.shape[-2] == 512 for t in tensors[1:4])
        assert all(t.dtype == ttnn.bfloat16 for t in tensors)
        assert len({t.buffer_address() for t in tensors}) == len(tensors)

    def fragment(self, busy, *, standalone=False):
        size = self.pair.mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(size.y) for x in range(size.x)]
        spare = [c for c in cores if not busy.contains(c)]
        assert len(spare) == 6 and (size.x, size.y) == (11, 10)
        self.spare = spare
        grid = core_set(spare)
        vc = {(b, r): v for _, b, r, v in self.pair.layout.assignments}
        weights = self.pair.decode.weights
        addresses = [t.buffer_address() for t in self.tensors]
        addresses[0] += row_offset_bytes(self.offset)
        args = [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in self.tensors]
        # Group only identical 3072-element row layouts. Projected and
        # mixed rows have distinct page sizes and accessor metadata.
        assert args[0] == args[1] == args[4]
        assert all(t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in self.tensors)
        assert all(t.layout == ttnn.ROW_MAJOR_LAYOUT for t in self.tensors)
        io_args = args[0] + args[2] + args[3]
        read, write = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        self.wide_args = args[0]
        self.mixed_args = args[3]
        self.loader_args = []
        stripes = []
        for i, c in enumerate(spare):
            schedule = [(j % 8, j // 8) for j in range(i, 24, 6)]
            assigned = [self.pair.decode.logical_stripe(3 * b + r) for b, r in schedule]
            stripes.extend(assigned)
            r_args = [i, weights.buffer_address(), *(vc[slot] for slot in schedule)]
            w_args = [*addresses, *assigned]
            read[c.x][c.y] = r_args
            write[c.x][c.y] = w_args
            self.loader_args.append(r_args + w_args)
        assert sorted(stripes) == list(range(24))

        def kernel(name, cfg, rt, ct=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).parent / (name + ".cpp")),
                core_ranges=grid,
                compile_time_args=list(ct),
                runtime_args=rt,
                config=cfg,
                defines=([("DSA_GATE_SIX", "12")] if self.gate and not standalone and name != "compute" else [])
                + ([("DSA_LOADER_DOWN", "1")] if self.tail and not standalone else [])
                + ([("DSA_GATE_ONLY", "1")] if not self.up else []),
            )

        if not self.up:
            # The final transfer has a receiver on each spare but no
            # successor W1. No traffic or projection buffers are needed.
            assert self.down and self.tail and not standalone
            return [kernel("read", ttnn.ReaderConfigDescriptor(), read)], [], [weights, *self.tensors[3:]]

        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        kernels = [
            kernel("read", ttnn.ReaderConfigDescriptor(), read),
            kernel("io", ttnn.WriterConfigDescriptor(), write, io_args),
            kernel("compute", config, ttnn.RuntimeArgs()),
        ]
        sizes = ((0, 96), (1, 48), (2, 192), (16, 24))
        cbs = [cb(grid, [i], n, ttnn.bfloat16) for i, n in sizes]
        return kernels, cbs, [weights, *self.tensors]


class Probe(Overlay):
    def __init__(self, pair, rt, *, gate=False, tail=0):
        self.rt = rt
        mesh = pair.mesh
        x, nx, up, mixed, down = buffers = [allocate(mesh, 512, n) for n in (3072, 3072, 2304, 1024, 3072)]
        super().__init__(pair, buffers, gate=gate, tail=tail)
        for t in (x, nx, mixed):
            rt.put(t, torch.randn(512, t.shape[-1], dtype=torch.bfloat16))
        self.reference = [allocate(mesh, 512, n) for n in (2304, 3072)]
        self.output = [up, down]
        pair.stage.normalized_x = nx
        src = [x, self.reference[0], mixed, self.reference[1]]
        sync = Sync(mesh)
        for first in range(2):
            part = pair.fragment(*src, 512, first, first + 1, sync)
            assembled([part], sync, src)()
        rt.sync()

    def fragment(self, busy):
        kernels, cbs, tensors = super().fragment(busy, standalone=True)
        program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
        self.alone = lambda: ttnn.generic_op(tensors, program)
        if self.gate:
            return super().fragment(busy)
        return kernels, cbs, tensors

    def poison(self):
        for tensor in self.output:
            self.rt.put(tensor, torch.full((512, tensor.shape[-1]), torch.nan, dtype=torch.bfloat16))

    def verify(self):
        for expected, actual in zip(self.reference, self.output, strict=True):
            a = ttnn.get_device_tensors(expected)
            b = ttnn.get_device_tensors(actual)
            assert len(a) == len(b) == 4
            for src, dst in zip(a, b, strict=True):
                gold = ttnn.to_torch(src)
                assert torch.isfinite(gold).all()
                assert torch.equal(gold.view(torch.uint8), ttnn.to_torch(dst).view(torch.uint8))
