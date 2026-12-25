# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode program (DESIGN.md "Decode program"): one persistent program per chip. So far the FFN half layer."""

from __future__ import annotations

import os

import torch

import ttnn

from . import layout as L
from .placement import banks_of, place

KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/"
CC = ttnn.CoreCoord
HUBS = [(5, 0), (6, 0)]
RING_UNIT = 9792  # a multiple of 64 B, a bfp8 and a bfp4 tile
FMT = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
FP32_CBS = (1, 5, 6, 7, 8, 9, 10, 15, 17)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cores])


def l1_sharded(mesh, cores, data, dtype, tile=None, into=None):
    """data [4 or 1, len(cores), h, w] -> one L1 shard per core of `cores` (chips differ in dim 0). `into`: write an
    existing tensor from the host (ttnn.copy loses half of a 16-row fp32 tile and writes outside its buffer)"""
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    data = data[:, [cores.index(c) for c in order]].expand(L.CHIPS, -1, -1, -1)
    h, w = data.shape[-2:]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs(cores), [h, w], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    kw = dict(layout=ttnn.TILE_LAYOUT, tile=tile) if tile else dict(layout=ttnn.ROW_MAJOR_LAYOUT)
    if into is not None:
        host = ttnn.from_torch(data.reshape(L.CHIPS, 1, -1, w), dtype=dtype,
                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)  # fmt: skip
        return ttnn.copy_host_to_device_tensor(host, into)
    return ttnn.from_torch(data.reshape(L.CHIPS, 1, -1, w), dtype=dtype, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)  # fmt: skip


def read_sharded(t, cores):
    """[4, len(cores), h, w] in the order of `cores`"""
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    x = torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)])
    x = x.reshape(L.CHIPS, len(cores), -1, x.shape[-1])
    return x[:, [order.index(c) for c in cores]]


class Decode:
    def __init__(self, mesh, weights: list, post_w: torch.Tensor, *, rows=16, valid=16, fidelity="HiFi4",
                 dtypes=("bfp8", "bfp8"), ring_kb=760, window=4, dump=False):  # fmt: skip
        """weights: per layer {"M": tensor}; post_w [layers, 6656]: the post FFN norms' w"""
        self.mesh, self.weights, self.rows, self.valid = mesh, weights, rows, valid
        self.fidelity, self.dtypes, self.window = fidelity, dtypes, window
        self.ring = ring_kb * 1024 // RING_UNIT * RING_UNIT
        self.layers = len(weights)
        p = place()
        self.st = [p["streams"][s] for s in range(L.STREAMS)]
        self.strips = p["strips"]
        self.strip_cores = [(x, y) for (x0, y0), (x1, y1) in self.strips for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        assert not set(HUBS) & set(self.strip_cores)
        self.cores = sorted(set(self.strip_cores) | set(HUBS))
        self.tile = ttnn.Tile((rows, 32))
        self.sync = l1_sharded(mesh, self.cores, torch.zeros(1, len(self.cores), 1, 512, dtype=torch.int32), ttnn.uint32)
        self.x = l1_sharded(mesh, self.st, torch.zeros(1, 26, rows, 256), ttnn.float32, self.tile)
        s = torch.zeros(2 * rows, 32, dtype=torch.int32)
        for t in range(2):
            s[t * rows : t * rows + valid, :26] = -1
        # row-major words in tile order: faces of 16 columns
        f = s.reshape(2, rows, 2, 16).permute(0, 2, 1, 3).reshape(1, 1, 1, -1)
        self.sums = l1_sharded(mesh, [HUBS[0]], f, ttnn.uint32)
        w = torch.zeros(self.layers * 208, 1, rows, 32)
        w[:, 0, 0] = (1 + post_w).reshape(-1, 32)
        self.w = ttnn.from_torch(w.reshape(1, 1, -1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, tile=self.tile,
                                 device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        self.dump = None
        if dump:  # LAND (32 bf16 tiles), INV 2, Y 8, G 12, W 8 fp32 tiles per stream core
            self.dump = l1_sharded(mesh, self.st, torch.zeros(1, 26, 1, (32 * rows * 64 + 30 * rows * 128) // 4, dtype=torch.int32), ttnn.uint32)
        self.launches = 0

    # ---------------------------------------------------------------- descriptors
    def _cbs(self):
        R, t16, t32 = self.rows, self.rows * 64, self.rows * 128
        td = ttnn.TileDescriptor(self.tile)
        a, m = (L.TILE_BYTES[d] for d in self.dtypes)
        fd = lambda i, f, page, tile=None: ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page, **({"tile": tile} if tile else {}))  # noqa: E731,E501
        act = lambda i, n, cores: ttnn.CBDescriptor(total_size=n * t16, core_ranges=crs(cores), format_descriptors=[fd(i, ttnn.bfloat16, t16, td)])  # noqa: E731,E501
        f32 = lambda i, n, cores: ttnn.CBDescriptor(total_size=n * t32, core_ranges=crs(cores), format_descriptors=[fd(i, ttnn.float32, t32, td)])  # noqa: E731,E501
        tok = lambda i, cores: ttnn.CBDescriptor(total_size=32, core_ranges=crs(cores), format_descriptors=[fd(i, ttnn.uint8, 16)])  # noqa: E731,E501
        st, h0 = self.st, [HUBS[0]]
        x = ttnn.cb_descriptor_from_sharded_tensor(5, self.x)
        s = ttnn.cb_descriptor_from_sharded_tensor(15, self.sums)
        s.format_descriptors = [fd(15, ttnn.float32, t32, td)]
        return [act(0, 64, self.cores), f32(1, 2, self.cores),  # the same address on every core
                act(4, 208, HUBS), act(21, 208, HUBS), act(2, 208, self.strip_cores), act(3, 156, self.strip_cores),
                x, f32(6, 8, st), f32(7, 12, st), f32(8, 8, st), f32(9, 2, st), f32(10, 1, st),
                *[tok(i, st) for i in (11, 12, 13, 14)], s, tok(16, h0), f32(17, 1, h0),
                ttnn.CBDescriptor(total_size=self.ring, core_ranges=crs(st), format_descriptors=[
                    fd(18, ttnn.uint8, 64), fd(19, FMT[self.dtypes[0]], a), fd(20, FMT[self.dtypes[1]], m)])]  # fmt: skip

    def _program(self, chip: int):
        mesh, st = self.mesh, self.st
        v = lambda c: mesh.worker_core_from_logical_core(CC(*c))  # noqa: E731
        sync = self.sync.buffer_address()
        tb = L.TILE_BYTES[self.dtypes[1]]
        lens = [L.stream_len("M", s) for s in range(L.STREAMS)]
        rect = []
        for (x0, y0), (x1, y1) in self.strips:  # NoC1 runs up and left: the far corner first
            a, b = v((x1, y1)), v((x0, y0))
            rect += [a.x, a.y, b.x, b.y]
        root, col = v(HUBS[0]), v(HUBS[1])
        defs = [("ROWS", str(self.rows)), ("NV", str(self.valid)), ("LAYERS", str(self.layers)), ("CHIP", str(chip)),
                ("UM", str(24 * tb // 64)), ("GRP", str(2 if self.rows > 4 else 13))]  # fmt: skip
        if self.dump is not None:
            defs.append(("DUMP", "1"))
        rb, rn, rc, hb, hn, hc, cn = (ttnn.RuntimeArgs() for _ in range(7))
        for s, c in enumerate(st):
            bk = [b for b, _ in banks_of(s)]
            _, row = L.place(lens, s, torch.tensor([0]))
            ent = []
            for w in self.weights:
                ent += [w["M"].buffer_address() + int(row[0]) * tb, lens[s] // 24, 24 * tb]
            rb[c[0]][c[1]] = [sync, s & 3, self.window, len(bk)] + (bk + [0] * 4)[:4] + [len(ent) // 3] + ent
            h = v(HUBS[s // 13])
            rn[c[0]][c[1]] = [
                sync, s, col.x, col.y, h.x, h.y, s % 13, root.x, root.y, self.sums.buffer_address(), self.w.buffer_address()]  # fmt: skip
            if self.dump is not None:
                rn[c[0]][c[1]].append(self.dump.buffer_address())
            rc[c[0]][c[1]] = [sync, s, self.launches * self.layers & 1]
        for h, c in enumerate(HUBS):
            me = v(c)
            xy = [q for s in range(13 * h, 13 * h + 13) for q in (v(st[s]).x, v(st[s]).y)]
            hb[c[0]][c[1]] = [sync, *((2, 1) if h == 0 else (1, 2)), me.x, me.y, self.layers] + xy
        c = HUBS[0]
        hn[c[0]][c[1]] = [sync, 2 * self.layers, self.sums.buffer_address()] + rect
        hc[c[0]][c[1]] = [2 * self.layers, 0]
        cn[HUBS[1][0]][HUBS[1][1]] = [sync] + rect
        dm = lambda n: ttnn.DataMovementConfigDescriptor(  # noqa: E731
            processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[n],
            noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[n])  # fmt: skip
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in FP32_CBS:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        def comp():
            cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
                                               fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False)  # fmt: skip
            cfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return cfg
        kern = lambda f, cores, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=KD + f, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs(cores),
            compile_time_args=[], runtime_args=rt, config=cfg, defines=defs)  # fmt: skip
        ks = [kern("hub_b.cpp", HUBS, hb, dm(0)), kern("stream_b.cpp", st, rb, dm(0)), kern("stream_n.cpp", st, rn, dm(1)),
              kern("stream_c.cpp", st, rc, comp()), kern("root_n.cpp", [HUBS[0]], hn, dm(1)),
              kern("root_c.cpp", [HUBS[0]], hc, comp()), kern("collector_n.cpp", [HUBS[1]], cn, dm(1))]  # fmt: skip
        prog = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=self._cbs())
        node = lambda i: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))  # noqa: E731
        for h, c in enumerate(HUBS):
            for peer in (chip + 1, chip + 3):
                fab = ttnn.setup_fabric_connection(mesh, node(chip), node(peer), h, prog, CC(*c))
                prog.kernels[0].runtime_args[c[0]][c[1]].extend(fab)
        return prog

    def run(self):
        mpd = ttnn.MeshProgramDescriptor()
        for chip in range(L.CHIPS):
            m = ttnn.MeshCoordinate(0, chip)
            mpd[ttnn.MeshCoordinateRange(m, m)] = self._program(chip)
        ttnn.generic_op([self.x, self.w, self.sums, *([self.dump] if self.dump is not None else []), self.sync], mpd)
        self.launches += 1

    # ---------------------------------------------------------------- test access
    def set_x(self, x: torch.Tensor):
        """x [rows, 6656]"""
        l1_sharded(self.mesh, self.st, x.reshape(self.rows, 26, 256).permute(1, 0, 2)[None], ttnn.float32, self.tile, self.x)

    def get_x(self) -> torch.Tensor:
        """[4, rows, 6656]"""
        return read_sharded(self.x, self.st).permute(0, 2, 1, 3).reshape(L.CHIPS, self.rows, L.H)

    def marks(self) -> torch.Tensor:
        """[4, 26, 3 RISCs, 64] raw cycle counts of the stream cores"""
        s = read_sharded(self.sync, self.cores).to(torch.int64) & 0xFFFFFFFF
        return s[:, [self.cores.index(c) for c in self.st], 0, 256 : 256 + 192].reshape(L.CHIPS, 26, 3, 64)

    def dumped(self) -> dict:
        """each stream core's buffers after a one-layer launch: {"land": [4, 26, 4 chips, rows, 256], "inv": [4, 26, 2, rows],
        "y", "w": [4, 26, rows, 256], "gate", "up": [4, 26, rows, 192]}"""
        R = self.rows
        raw = read_sharded(self.dump, self.st).to(torch.int64).to(torch.int32).contiguous().reshape(L.CHIPS, 26, -1)
        n16 = 32 * R * 16
        untile = lambda t: t.reshape(*t.shape[:-3], 2, R, 16).transpose(-3, -2).reshape(*t.shape[:-3], R, 32)  # noqa: E731
        land = raw[:, :, :n16].contiguous().view(torch.bfloat16).float().reshape(L.CHIPS, 26, 32, 2, R, 16)
        f = raw[:, :, n16:].contiguous().view(torch.float32).reshape(L.CHIPS, 26, 30, 2, R, 16)
        cat = lambda t: untile(t).transpose(-3, -2).reshape(*t.shape[:-4], R, -1)  # noqa: E731
        return {"land": cat(land.reshape(L.CHIPS, 26, 4, 8, 2, R, 16)), "inv": untile(f[:, :, :2])[..., 0],
                "y": cat(f[:, :, 2:10]), "gate": cat(f[:, :, 10:16]), "up": cat(f[:, :, 16:22]), "w": cat(f[:, :, 22:30])}

    def words(self) -> torch.Tensor:
        """[4, cores, 64] the sync words of every program core"""
        return (read_sharded(self.sync, self.cores).to(torch.int64) & 0xFFFFFFFF)[:, :, 0, :256:4]
