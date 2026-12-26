"""Device side of prefill's stages: the L1 block (the arena's, or one of its own in tests), DRAM tables, programs per chip."""
import numpy as np, torch, ttnn

from ...tools.probes.common import crs, noc
from ..decode.program import KD
from . import shuffle as S

GRID = [(x, y) for y in range(10) for x in range(11)]
FULL = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
P, NOC, K = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor


class Stage:
    def __init__(self, m, size, l1=None):
        self.m, self.size = m, size
        self.mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(FULL, [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        self.l1 = l1

    def write(self, mem):
        """uint32 [4, 110, words]"""
        self.free()
        self.l1 = ttnn.from_torch(torch.from_numpy(mem.view(np.int32).copy())[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=self.mc, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))

    def read(self):
        return np.stack([ttnn.to_torch(t).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for t in ttnn.get_device_tensors(self.l1)])

    def free(self):
        if self.l1 is not None:
            ttnn.deallocate(self.l1)
        self.l1 = None


def dram(m, a, page):
    """[4 chips, ...] of whole pages -> interleaved DRAM"""
    x = np.ascontiguousarray(a).view(np.uint32).view(np.int32).reshape(4, 1, -1, page // 4)
    return ttnn.from_torch(torch.from_numpy(x), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))


def dm(risc, no):
    return ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[NOC.NOC_0, NOC.NOC_1][no])


def kernel(src, cores, config, rt, common, defs=()):
    ra = ttnn.RuntimeArgs()
    for (x, y), v in rt.items():
        ra[x][y] = [int(a) for a in v]
    return K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=cores, compile_time_args=[], defines=[(k, str(v)) for k, v in defs], runtime_args=ra, common_runtime_args=[int(c) for c in common], config=config)


def per_chip(build):
    """build(chip) -> ProgramDescriptor"""
    d = ttnn.MeshProgramDescriptor()
    for c in range(4):
        k = ttnn.MeshCoordinate(0, c)
        d[ttnn.MeshCoordinateRange(k, k)] = build(c)
    return d


def connect(m, prog, core, c, link, ki):
    """connections of chip c's `core` to the right and to the left on `link`, appended to kernel ki's arguments"""
    nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
    for d in (1, 3):
        prog.kernels[ki].runtime_args[core[0]][core[1]].extend(ttnn.setup_fabric_connection(m, nid(c), nid(c + d), link, prog, ttnn.CoreCoord(*core)))


def shuffle_program(st, table, pages, ctl, scratch):
    common = [st.l1.buffer_address(), ctl, scratch, table.buffer_address(), pages]
    lanes, rest = list(S.LANES), [c for c in GRID if c not in S.LANES]

    def build(c):
        ks = [kernel("p_s_tx.cpp", crs(lanes), dm(0, 1), {x: [i] for i, x in enumerate(lanes)}, common),
              kernel("p_s_rd.cpp", crs(lanes), dm(1, 0), {x: [GRID.index(x)] for x in lanes}, common, [("LANE", 1)]),
              kernel("p_s_rd.cpp", crs(rest), dm(1, 0), {x: [GRID.index(x)] for x in rest}, common)]  # fmt: skip
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])
        for i, x in enumerate(lanes):
            connect(st.m, p, x, c, i, 0)
        return p

    return per_chip(build)
