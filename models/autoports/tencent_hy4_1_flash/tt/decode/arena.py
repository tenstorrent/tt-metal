"""One L1 allocation on all 110 cores, shared by the resident programs (decode for one user, for 16, prefill). Each keeps the L1
contents it starts from (tables, constants, zeroed counters) as an image in DRAM; load() puts it back when another program has
been running. What a program leaves in L1 is lost, so everything that outlives a switch belongs in DRAM."""
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.tt.decode.program import GRID, KD

PAGE = 16384


class Arena:
    def __init__(self, m, size):
        self.m, self.size, self.images, self.now = m, (size + PAGE - 1) // PAGE * PAGE, {}, None
        self.settle = None  # waits until the host has written the last engram rows into L1 (OneUser.settle)
        self.full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(self.full, [1, self.size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        self.l1 = ttnn.from_torch(torch.zeros((110, self.size // 4), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))

    def put(self, name, mem, used, zero=()):
        """mem uint32 [4 chips, 110 cores (row by row), words]: the first `used` bytes are the image. zero: offsets of single words behind it to clear"""
        pages = (used + PAGE - 1) // PAGE
        x = np.ascontiguousarray(mem[:, :, : pages * PAGE // 4]).reshape(4, 1, 110 * pages, PAGE // 4)
        t = ttnn.from_torch(torch.from_numpy(x.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))
        self.images[name] = (t, pages, list(zero))
        self.now = None

    def load(self, name):
        """puts the program's image into L1 unless that is what L1 holds already; behind it L1 is the image, and nothing of the program
        before can arrive any more. Steps that follow one of the same program pay nothing"""
        if self.now == name:
            return False
        ttnn.synchronize_device(self.m)  # the program before has ended on all chips, so its last token is out
        if self.settle:
            self.settle()  # and answered: no program waits for those engram rows, and the host writes them into L1
        self._copy(name)
        ttnn.synchronize_device(self.m)  # all chips have loaded: none sends to one that has not
        return True

    def _copy(self, name):
        t, pages, zero = self.images[name]
        ra, K = ttnn.RuntimeArgs(), ttnn.KernelDescriptor
        for i, (x, y) in enumerate(GRID):
            ra[x][y] = [i]
        c = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        k = K(kernel_source=KD + "l1_load.cpp", source_type=K.SourceType.FILE_PATH, core_ranges=self.full, compile_time_args=[], defines=[], runtime_args=ra, common_runtime_args=[self.l1.buffer_address(), t.buffer_address(), pages, len(zero), *zero], config=c)
        ttnn.generic_op([t, self.l1], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))
        self.now = name
