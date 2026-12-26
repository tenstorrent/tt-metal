"""The resident decode program: core roles, L1 image (constants, tables) and program descriptors. See tt/kernels/dec.hpp."""
import os
import re

import numpy as np
import torch

import ttnn
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels/")
GRID = [(x, y) for y in range(10) for x in range(11)]
SWA, DSA, MOE, DENSE = range(4)
BURST, APRON = 16384, 8192


def _offsets():
    """the uint32 constants of dec.hpp, so there is one map"""
    src, env = open(KD + "dec.hpp").read(), {}
    for body in re.findall(r"constexpr uint32_t ([^;(]*);", src):
        for part in body.split(","):
            k, v = part.split("=")
            env[k.strip()] = eval(v, {}, env)
    return type("M", (), env)


M = _offsets()


def tile(rows):
    """up to [32, 32] fp32 -> 1024 values in face order"""
    t = np.zeros((32, 32), np.float32)
    t[: len(rows)] = rows
    return np.ascontiguousarray(t.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3)).reshape(-1)


def word_of(p):
    return p // 32 * 1024 + p % 32 // 8 * 256 + p % 8 // 2 * 64 + p % 2


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def bf16(x):
    """fp32 -> bfloat16 bits, to nearest even"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)


class Roles:
    def __init__(self):
        self.noc = {c: n for bank in w_cores() for c, n in bank}
        self.W = list(self.noc)  # bank * 4 + reader
        self.lanes = [(4, 0), (5, 0)]
        free = [c for c in GRID if c not in self.noc and c not in self.lanes]
        near = sorted(free, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))
        self.root, self.topk = near[0], near[1]
        free = [c for c in free if c not in (self.root, self.topk)]
        self.own = free[:48]
        self.k = free[48:72]


class Hc:
    """what a boundary needs of the half-layer that follows it, and of the output norm of the one before"""

    def __init__(self, ck):
        self.w = lambda n: ck.raw(n).float().numpy()

    def after(self, l, attn):
        p = f"model.layers.{l}."
        if attn:
            return self.w(p + "self_attn.post_proj_norm.weight"), *self.start(l, False)
        out = self.w(p + ("mlp.post_fc2_norm.weight" if l == 0 else "mlp.combine_output_norm.weight"))
        return out, *self.start(l + 1, True)

    def start(self, l, attn):
        """fn [32, 3072], base [8], scale [2], input norm of a half-layer"""
        p = f"model.layers.{l}."
        hc, n = (p + "hc_attn_layer.hc_pre.hc_", p + "input_layernorm.weight") if attn else (p + "hc_mlp_layer.hc_pre.hc_", p + "post_attention_layernorm.weight")
        return self.w(hc + "fn").reshape(32, 3072), self.w(hc + "base"), self.w(hc + "scale"), self.w(n)


class Decode:
    """items: [(kind, layer)], the table of half-layers this program runs through"""

    def __init__(self, m, ck, items, slots=(48, 16), fly=3, bail=0):
        self.m, self.items, self.r, self.slots, self.fly = m, items, Roles(), slots, fly
        self.defs = [("DEC_BAIL", str(bail))] if bail else []
        self.size = M.RINGS + slots[0] * BURST + APRON + slots[1] * BURST
        self.mem = np.zeros((4, 110, self.size // 4), np.uint32)
        self.ix = {c: i for i, c in enumerate(GRID)}
        self.weights, self.off = {}, {}
        for l in sorted({l for _, l in items}):
            img, self.off[l] = I.load(l)
            a = torch.from_numpy(np.array(img).reshape(4, 1, -1, BURST).view(np.int32))
            self.weights[l] = ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        self._constants(ck)

    def at(self, chip, core, off, dtype=np.float32):
        return self.mem[chip, self.ix[core]].view(dtype)[off // np.dtype(dtype).itemsize :]

    def put(self, cores, off, a, chip=slice(None)):
        a = np.ascontiguousarray(a)
        a = a.reshape(-1).view(np.uint32)
        for c in cores:
            self.mem[chip, self.ix[c], off // 4 : off // 4 + a.size] = a

    def _constants(self, ck):
        r, hc = self.r, Hc(ck)
        moe = att = 0
        for i, (kind, l) in enumerate(self.items):
            attn = kind in (SWA, DSA)
            out_norm, fn, base, scale, n2 = hc.after(l, attn)
            # the matmul unpacker truncates to 10 mantissa bits: half a unit added here makes it round
            fn = (np.ascontiguousarray(fn).view(np.uint32) + np.uint32(0x1000)).view(np.float32)
            for k, core in enumerate(r.own):
                for j in range(2):
                    h = slice(64 * k + 32 * j, 64 * k + 32 * j + 32)
                    c = M.CONSTS + i * M.CONST_BYTES + j * 4096
                    self.put([core], c + M.C_F, tile(fn[:, h]))
                    self.put([core], c + M.C_NW, tile(np.concatenate([np.repeat(out_norm[None, h], 4, 0), np.repeat(n2[None, h], 4, 0)])))
            self.put([r.root], M.HCB + i * 64, np.concatenate([base, scale]))
            bias = 0
            if attn:
                bias, att = att, att + 1
                self.put([r.root], M.QWS + bias * 4096, hc.w(f"model.layers.{l}.self_attn.q_a_layernorm.weight"))
            elif kind == MOE:
                bias, moe = moe, moe + 1
                b = hc.w(f"model.layers.{l}.mlp.gate.e_score_correction_bias").reshape(-1)
                self.put([r.topk], M.TBIAS + bias * 2048, b)
                for c in range(4):
                    for o in (6, 7):
                        self.put([r.own[o]], M.BIAS + bias * 256, b[128 * c + 64 * (o - 6) :][:64], c)
            segs = [L.attention(l, 0, 0, 0), L.mlp(l, 0, 0, 0)]
            skip, n = (0 if attn else sum(s.bytes for s in segs[0])), sum(s.bytes for s in segs[0 if attn else 1])
            base_addr = self.weights[l].buffer_address()
            for core in GRID:
                rd = r.W.index(core) % 4 if core in r.noc else 0
                row = [kind, i, bias, base_addr + self.off[l]["streams"][rd][0] + skip, -(-n // BURST), base_addr + self.off[l]["expert_base"], 1, 0]
                self.put([core], M.TABLE + i * 32, np.array(row, np.uint32))

    def upload(self):
        if getattr(self, "l1", None) is not None:
            ttnn.deallocate(self.l1)
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(full, [1, self.size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        self.full = full
        self.l1 = ttnn.from_torch(torch.from_numpy(self.mem.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))

    def read(self):
        return np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(self.l1)])

    def stuck(self, mem):
        """waits that gave up: (chip, core, role, RISC, counter, wanted, had)"""
        names = {v: k for k, v in vars(M).items() if k.startswith("S_")}
        role = {c: "W" for c in self.r.W} | {c: "own" for c in self.r.own} | {c: "lane" for c in self.r.lanes} | {self.r.root: "root", self.r.topk: "topk"}
        out = []
        for ch in range(4):
            for c in role:
                for who in range(3):
                    a, want, had = mem[ch, self.ix[c], (M.STUCK + 16 * who) // 4 :][:3]
                    if a:
                        off = int(a) - self.l1.buffer_address()
                        out.append((ch, c, f"{role[c]}{(self.r.W if c in self.r.W else self.r.own if c in self.r.own else self.r.lanes if c in self.r.lanes else [c]).index(c)}", ["DM0", "DM1", "TR"][who], names.get(off, hex(off)), int(want), int(had)))
        return out

    def xy(self, c):
        v = self.m.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return int(v.x) | int(v.y) << 8

    def _cbs(self):
        b8, b4, b16, f32 = ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.bfloat16, ttnn.float32
        W, V = crs(self.r.W), crs(self.r.own + [self.r.root, self.r.topk])

        def cb(cores, i, dt, shape, pages=1):
            s = ttnn.Tile(shape).get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(ttnn.Tile(shape)))])

        def sync(cores, i, pages):
            return ttnn.CBDescriptor(total_size=16 * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])

        c = [cb(W, *a) for a in ((0, b8, (32, 32)), (1, b8, (32, 16)), (2, b4, (32, 32)), (3, b16, (32, 32)), (9, b4, (32, 16)), (4, b16, (1, 32)), (6, f32, (1, 32)), (10, f32, (32, 32)),
                                 (13, f32, (32, 32)), (14, f32, (16, 16)), (15, b16, (16, 16)))]  # fmt: skip
        c += [sync(W, 8, self.slots[0]), sync(W, 12, self.slots[1]), sync(W, 16, 8), sync(W, 17, 2)]
        c += [cb(V, *a) for a in ((0, f32, (32, 32)), (1, f32, (32, 32)), (2, f32, (16, 32)), (3, f32, (16, 32)), (4, f32, (32, 32)), (5, b16, (1, 32)), (6, b16, (16, 16)),
                                  (12, f32, (16, 16)), (13, b16, (32, 32)))]  # fmt: skip
        return c + [sync(V, i, 2) for i in (8, 9, 10, 11)]

    def program(self, chip, item0, n):
        r, m, P, N = self.r, self.m, ttnn.DataMovementProcessor, ttnn.NOC
        B = self.l1.buffer_address()
        common = [B, item0, n, len(self.items), chip, self.xy(r.root), self.xy(r.topk)]
        ks, K = [], ttnn.KernelDescriptor

        def add(src, cores, args, config, ct=(), defs=()):
            ra = ttnn.RuntimeArgs()
            for x, y in cores:
                ra[x][y] = args((x, y))
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=list(ct), defines=list(defs) + self.defs, runtime_args=ra, common_runtime_args=common, config=config))

        def dm(noc, risc):
            return ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][noc])

        def cc(to_dest):
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in to_dest:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c

        own = [self.xy(c) for c in r.own]
        # lanes first: the fabric connections are appended to kernel 0's arguments
        add("dec_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)], dm(1, 0), defs=[("SEND", "1")])
        add("dec_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)] + own[r.lanes.index(c) :: 2], dm(0, 1), defs=[("SEND", "0")])
        for n in (0, 1):
            cs = [c for c in r.W if r.noc[c] == n]
            add("dec_read.cpp", cs, lambda c: [r.W.index(c) // 4, r.W.index(c) % 4], dm(n, 1 - n), ct=[self.fly, *self.slots, APRON])
            add("dec_w_io.cpp", cs, lambda c: [r.W.index(c)] + own + [self.xy(p) for p in r.W[r.W.index(c) // 4 * 4 :][:4]], dm(1 - n, n))
        add("dec_w_c.cpp", r.W, lambda c: [r.W.index(c)], cc([13, 14]), ct=[*self.slots, APRON])
        add("dec_own_dm.cpp", r.own, lambda c: [r.own.index(c), self.xy(r.lanes[r.own.index(c) & 1])], dm(1, 0))
        add("dec_own_c.cpp", r.own, lambda c: [r.own.index(c)], cc([0, 12]))
        a, b = self.xy((0, 0)), self.xy((10, 9))
        add("dec_root_dm.cpp", [r.root], lambda c: [a & 0xFF, a >> 8, b & 0xFF, b >> 8, 110], dm(1, 0))
        add("dec_root_c.cpp", [r.root], lambda c: [], cc([0]))
        add("dec_topk_dm.cpp", [r.topk], lambda c: [], dm(1, 0))
        add("dec_topk_c.cpp", [r.topk], lambda c: [], cc([0]))
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=self._cbs())
        nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        for h, c in enumerate(r.lanes):
            for d in (1, 3):  # to the right, to the left
                p.kernels[0].runtime_args[c[0]][c[1]].extend(ttnn.setup_fabric_connection(m, nid(chip), nid(chip + d), h, p, ttnn.CoreCoord(*c)))
        return p

    def run(self, item0, n):
        d = ttnn.MeshProgramDescriptor()
        for c in range(4):
            k = ttnn.MeshCoordinate(0, c)
            d[ttnn.MeshCoordinateRange(k, k)] = self.program(c, item0, n)
        ttnn.generic_op([self.l1, *self.weights.values(), self.l1], d)
