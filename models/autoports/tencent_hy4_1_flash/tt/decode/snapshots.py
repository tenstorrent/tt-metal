"""Snapshots of the sliding-window rings: what a slot needs besides its paged blocks to continue at a position.

A ring holds the last 1024 positions of all 30 layers (39 MB per chip). An entry is a copy of a slot's rings in device DRAM,
made bank by bank on eight cores of the decode program's grid, in L1 that no launch leaves anything in."""
import torch, ttnn
from models.autoports.tencent_hy4_1_flash.tt.decode.program import KD, M, crs

LAYER = 4 * 40960  # bytes of one layer's ring in every bank


class Snapshots:
    def __init__(self, d, entries):
        self.d, self.n, self.layers = d, entries, len(d.swa)
        self.buf = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(ttnn.Shape([1, 1, entries * self.layers * 32, 10240]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, buffer_type=ttnn.BufferType.DRAM), d.m)

    def _copy(self, src, src_step, dst, dst_step, tensors):
        d, K = self.d, ttnn.KernelDescriptor
        cores = d.r.own[:8]
        l1 = d.l1.buffer_address() + M.PM_TOP
        c = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        ra = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            ra[x][y] = [i, l1]
        k = K(kernel_source=KD + "ring_copy.cpp", source_type=K.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=[], defines=[], runtime_args=ra, common_runtime_args=[src, src_step, dst, dst_step, self.layers, LAYER], config=c)
        ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))

    def _at(self, slot, entry):
        return self.d.ring.buffer_address() + slot * LAYER, self.d.rings * LAYER, self.buf.buffer_address() + entry * self.layers * LAYER, LAYER

    def save(self, slot, entry):
        a, s, b, t = self._at(slot, entry)
        self._copy(a, s, b, t, [self.d.ring, self.buf])

    def load(self, entry, slot):
        a, s, b, t = self._at(slot, entry)
        self._copy(b, t, a, s, [self.buf, self.d.ring])
