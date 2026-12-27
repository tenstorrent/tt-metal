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

    def fill(self, mem):
        """new contents for the block that is there (a trip over DRAM is not needed: host to L1)"""
        h = ttnn.from_torch(torch.from_numpy(mem.view(np.int32).copy())[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=self.mc, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))
        ttnn.copy_host_to_device_tensor(h, self.l1)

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


def connect(m, prog, core, c, link, ki, ways=(1, 3)):
    """connections of chip c's `core` on `link` to the right (1) and to the left (3), appended to kernel ki's arguments"""
    nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
    for d in ways:
        prog.kernels[ki].runtime_args[core[0]][core[1]].extend(ttnn.setup_fabric_connection(m, nid(c), nid(c + d), link, prog, ttnn.CoreCoord(*core)))


def shuffle_program(st, table, pages, ctl, scratch, images=(), where=None, side=None, most=S.PKT):
    """pages: the most a core has of the table (its place in L1); where: of shuffle.packed, None if every core has `pages` pages of it.
    images: (DRAM tensor, pages per core or what p_load.hpp says, L1 offset) of the stages that follow. side: (defines, three common
    arguments, {core index: word}) of p_side.hpp: DRAM work on the cores' idle data movement core. most: bytes in a packet, as in tables()"""
    where = where or {i: (i * pages, 0, pages * S.PAGE) for i in range(110)}
    common = [st.l1.buffer_address(), ctl, scratch, table.buffer_address(), pages, len(images)] + [v for t, n, o in images for v in (t.buffer_address(), n, o)]
    defs, args, words = side or ((), (), {})
    defs = [*defs, ("SIDE_ARGS", len(common))] if side else []
    common += args
    lanes, rest = list(S.LANES), [c for c in GRID if c not in S.LANES]

    def build(c):
        pkt = [("S_PACKET", most)]
        ks = [kernel("p_s_tx.cpp", crs(lanes), dm(0, 1), {x: [words.get(GRID.index(x), 255)] for x in lanes}, common, pkt + defs),
              kernel("p_s_rd.cpp", crs(lanes), dm(1, 0), {x: [GRID.index(x), *where[GRID.index(x)]] for x in lanes}, common, [("LANE", 1), *pkt]),
              kernel("p_s_rd.cpp", crs(rest), dm(1, 0), {x: [GRID.index(x), *where[GRID.index(x)]] for x in rest}, common, pkt)]  # fmt: skip
        own = {GRID[i]: [w] for i, w in words.items() if GRID[i] not in lanes}
        if own:
            ks.append(kernel("p_s_side.cpp", crs(list(own)), dm(0, 1), own, common, defs))
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])
        for i, x in enumerate(lanes):
            connect(st.m, p, x, c, i % 2, 0, (1 + i // 2 * 2,))
        return p

    return per_chip(build)


HS = (8, 9, 10, 11, 12, 13)  # handshakes: one small page each


def bcbs(cores, part8=False, more=()):
    """boundary: format-only buffers and handshakes, outside the shared block (13 KB per core); more: handshakes besides HS"""
    f = lambda i, d: ttnn.CBDescriptor(total_size=ttnn.Tile((32, 32)).get_tile_size(d), core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=ttnn.Tile((32, 32)).get_tile_size(d), tile=ttnn.TileDescriptor(ttnn.Tile((32, 32))))])
    h = lambda i: ttnn.CBDescriptor(total_size=32, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])
    return [f(0, ttnn.float32), f(1, ttnn.bfloat16), f(2, ttnn.bfloat16), f(3, ttnn.float32), f(4, ttnn.bfloat16)] + [f(5, ttnn.bfloat8_b)] * part8 + [h(i) for i in (*HS, *more)]


def boundary_map(R, res, scratch):
    """offsets of the boundary's regions: the residual at `res`, everything else from `scratch` on; -> (defines, end)"""
    g, n = S.groups(R)
    d, at = dict(BN=n, BM=len(g[0]), B_RES=res), scratch
    for name, size in (("B_PP", 2 * 4096), ("B_S", 5 * 4096 + (len(g[0]) + 3) // 4 * 4 * 2048), ("B_PART", 4 * n * 2048), ("B_WN", n * 4096), ("B_F", 4 * n * 2048), ("B_V", 4 * n * 2048), ("B_OS", n * 4096), ("B_X", n * 4096), ("B_K", 4096), ("B_OUT", n * 2048)):
        d[name], at = at, at + size
    return d, at


def compute(fid, full=False, dst32=()):
    c = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=full)
    if dst32:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in dst32:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
    return c


def edge_program(st, R, defs, ctl, scratch, table, pages, where, images, side, most):
    """a block's output to the tokens' owners, the boundary, the next input to every chip, in one program: table, pages, where: of
    shuffle.both; images: as for shuffle_program; side: the defines and three common arguments of p_side.hpp and its words;
    most: bytes in the larger exchange's packets, a slot of the lanes' rings"""
    lanes, (g, n), xy = list(S.FREE_LANES), S.groups(R), {c: noc(st.m, c) for c in GRID}
    sdefs, args, words = side
    common = [st.l1.buffer_address(), ctl, scratch, table.buffer_address(), pages, len(images)] + [v for t, k, o in images for v in (t.buffer_address(), k, o)]
    pkt, d = [("S_PACKET", most), *[("S_RING", S.RING)] * bool(S.RING)], [("FUSED", 1), *defs.items(), ("B_CTL", ctl), *sdefs, ("SIDE_ARGS", len(common))]
    common += args
    pkt += [("S_TWO", 1), ("LANES_AT", len(common))]
    common += [xy[c][0] | xy[c][1] << 8 for c in lanes]
    members = {GRID[i]: (j, q) for q in g for j, i in enumerate(q)}
    rest = [c for c in GRID if c not in lanes]
    assert not set(members) & set(lanes) and {k for k, _ in sdefs}.isdisjoint(defs)
    msg = {c: [words[GRID.index(c)], j] + [xy[GRID[i]][0] | xy[GRID[i]][1] << 8 for i in q] for c, (j, q) in members.items()}

    def build(c):
        ks = [kernel("p_s_tx.cpp", crs(lanes), dm(0, 1), {x: [255] for x in lanes}, common, pkt),
              kernel("p_be_rd.cpp", crs(lanes), dm(1, 0), {x: [GRID.index(x), *where[GRID.index(x)]] for x in lanes}, common, [("LANE", 1), *pkt]),
              kernel("p_be_rd.cpp", crs(rest), dm(1, 0), {x: [GRID.index(x), *where[GRID.index(x)], x in members] for x in rest}, common, pkt)]  # fmt: skip
        for cores, extra in (([x for x in members if members[x][0] == 0], [("ROOT", 1)]), ([x for x in members if members[x][0]], [])):
            ks += [kernel("p_b_dm.cpp", crs(cores), dm(0, 1), {x: msg[x] for x in cores}, common, d + extra),
                   kernel("p_b_c.cpp", crs(cores), compute("HiFi4", True, (0,)), {}, common, d + extra)]  # fmt: skip
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=bcbs(crs(list(members)), "B_PART8" in defs, (14, 15)))
        for i, x in enumerate(lanes):
            connect(st.m, p, x, c, i % 2, 0, (1 + i // 2 * 2,))
        return p

    return per_chip(build)


def boundary_program(st, R, defs, ctl, consts, index, loaded=False):
    """consts: DRAM pages of boundary_constants, index: which boundary; loaded: they are in L1 already"""
    g, n = S.groups(R)
    xy = {i: noc(st.m, GRID[i]) for q in g for i in q}
    members = {GRID[i]: (j, q) for q in g for j, i in enumerate(q)}
    roots = [GRID[q[0]] for q in g]
    rest = [c for c in members if c not in roots]
    d = [*defs.items(), ("B_CTL", ctl)]
    msg = {c: [j] + [xy[i][0] | xy[i][1] << 8 for i in q] for c, (j, q) in members.items()}
    common, ks = [st.l1.buffer_address(), consts.buffer_address(), index], []
    for cores, extra in ((roots, [("ROOT", 1)]), (rest, [])):
        c = crs(cores)
        ks += [kernel("p_b_dm.cpp", c, dm(0, 1), {x: msg[x] for x in cores}, common, d + extra),
               kernel("p_b_rd.cpp", c, dm(1, 0), {x: [members[x][0] * n] for x in cores}, common, d + extra + [("LOADED", 1)] * loaded),
               kernel("p_b_c.cpp", c, compute("HiFi4", True, (0,)), {}, common, d + extra)]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=bcbs(crs(list(members)), "B_PART8" in defs))
