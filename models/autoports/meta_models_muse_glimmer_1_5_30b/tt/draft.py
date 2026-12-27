# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash-2 drafter as one fused program per chip and cycle (DRAFT.md): context K, V of the rows the target has just verified (stage A),
then the drafts of the next cycle (stage B). Kernels: tt/kernels/draft; semantics: reference/DRAFTER.md."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch
from safetensors import safe_open

import ttnn

from . import decode as D
from . import layout as L
from .placement import banks_of, place

KD = str(Path(__file__).resolve().parent / "kernels/draft") + "/"  # absolute: a relative path is looked up in the working folder, then in the installed checkout
LAYERS, KV, HD, TAPS, TOPK = 5, 8, 128, 5, 16
NS = 24  # SDPA cores per KV head
PREP = [(3, h) for h in range(8)]  # one per q head
ROPE, WALK = (4, 0), (5, 9)
F32_CBS = (1, 13, 15, 17)  # unpacked straight to fp32 DEST
UNITS = dict(stream=576, hub=608, prep=400, sdpa=492, rope=80)  # arena sizes, units of a bf16 tile of R rows (common.hpp)
UNITS32 = dict(stream=412, hub=484, prep=240, sdpa=352, rope=56)  # the same with 32 rows


def checkpoint() -> dict:
    root = os.path.join(os.environ["HF_HOME"], "hub/models--meta-models--Muse-Glimmer-1.5-30B-assistant/snapshots/*/model.safetensors")
    f = safe_open(sorted(glob.glob(root))[0], "pt")
    return {n.removesuffix(".weight"): f.get_tensor(n).float() for n in f.keys()}


# ---------------------------------------------------------------- weight streams: [(tiles [K, N, 32, 32], columns per stream, streams)]
def _conv_kernels(w):
    """[K, 1664] outputs [side][tap][group] -> two columns per stream: tap 0, tap 1, each 16 groups of side 0 then of side 1"""
    w = w.T.reshape(L.H, 2, 2, L.STREAMS, 16)
    return L.tiles_of(w.permute(0, 3, 2, 1, 4).reshape(L.H, -1))


def phases(w: dict, name: str, c: int) -> list:
    """name: C (fc, context k and v), A<l>, M<l>, T (selector projection)"""
    kv = [slice((2 * c + x) * HD, (2 * c + x + 1) * HD) for x in range(2)]
    if name == "C":
        fc = L.tiles_of(w["fc"].T)
        k = [t * L.HT + 8 * s + 2 * c + i for s in range(L.STREAMS) for t in range(TAPS) for i in range(2)]
        ctx = [w[f"layers.{l}.self_attn.{p}_proj"].T[:, h] for l in range(LAYERS) for p in "kv" for h in kv]
        return [(fc[k], 8, 26), (L.tiles_of(torch.cat(ctx, 1)), 4, 20)]
    if name == "T":  # the head tensor's activations are divided by the target's norm weight
        return [(L.tiles_of(w["candidate_selector.hidden_projection"].T * w["target_norm"][:, None]), 1, 8)]
    a, m = f"layers.{name[1:]}.self_attn.", f"layers.{name[1:]}.mlp."
    if name[0] == "A":
        q = slice(c * 1024, (c + 1) * 1024)
        qkv = torch.cat([w[a + "q_proj"].T[:, q]] + [w[a + p].T[:, h] for p in ("k_proj", "v_proj") for h in kv], 1)
        # of the normed input, so with the norm's gain folded in: the program multiplies the raw residual, and 1 / rms afterwards
        conv = [_conv_kernels(w[f"layers.{name[1:]}.{n}_conv.kernel_projection"] * w[f"layers.{name[1:]}.{g}_layernorm"])
                for n, g in (("attention", "input"), ("mlp", "post_attention"))]  # fmt: skip
        return [(conv[0], 2, 26), (L.tiles_of(qkv), 2, 24), (L.tiles_of(w[a + "o_proj"].T[q]), 8, 26), (conv[1], 2, 26)]
    f = slice(c * L.FFN // 4, (c + 1) * L.FFN // 4)
    return [(L.tiles_of(w[m + "gate_proj"].T[:, f]), 6, 26), (L.tiles_of(w[m + "up_proj"].T[:, f]), 6, 26), (L.tiles_of(w[m + "down_proj"].T[f]), 8, 26)]


SHAPES = {"C": ((260, 8, 26), (208, 4, 20)), "A": ((208, 2, 26), (208, 2, 24), (32, 8, 26), (208, 2, 26)), "M": ((208, 6, 26), (208, 6, 26), (156, 8, 26)),
          "T": ((208, 1, 8),)}  # fmt: skip
LENS = {t: [sum(L.pad_group(k * c) for k, c, n in p if s < n) for s in range(L.STREAMS)] for t, p in SHAPES.items()}
LENS["H"] = [L.head_len(s) for s in range(L.STREAMS)]


def load_weights(mesh, target_norm, cache=None, dtypes=("bfp8", "bfp8")) -> dict:
    """dtypes: of everything but the feed-forward weights, of those. target_norm: the target's final norm weight, folded into its head"""
    w = {}

    def make(name):
        if not w:
            w.update(checkpoint(), target_norm=target_norm)
        print(f"drafter weights: {name}", flush=True)  # once, then from the cache
        return torch.stack([L.pack_streams(phases(w, name, c), LENS[name[0]]) for c in range(L.CHIPS)])[:, None]

    names = ["C"] + [t + str(l) for l in range(LAYERS) for t in "AM"] + ["T"]
    out = {n: L.upload(mesh, lambda: make(n), dtypes[n[0] == "M"], f"{cache}/draft.{n}" if cache else None) for n in names}
    if not w:
        w.update(checkpoint(), target_norm=target_norm)
    # constants per channel: rows of a tile (common.hpp, B)
    b = torch.zeros(LAYERS, 32, L.H)
    for l in range(LAYERS):
        p = f"layers.{l}."
        b[l, :8] = torch.stack([w[p + "attention_conv.base_kernel"], w[p + "mlp_conv.base_kernel"]]).reshape(8, L.H)
        b[l, 8], b[l, 9] = w[p + "input_layernorm"], w[p + "post_attention_layernorm"]
        b[l, 10], b[l, 11] = w["hidden_norm"], w["norm"] / target_norm
    rep = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    tile = lambda x, dt, **k: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, **k, **rep)  # noqa: E731
    out["B"] = tile(b.reshape(LAYERS, 32, L.HT, 32).permute(0, 2, 1, 3).reshape(1, 1, -1, 32), ttnn.bfloat16)
    e = torch.zeros(16, 32, 32)
    for s in range(2):
        for i in range(8):
            for f in range(2):
                e[8 * s + i, 16 * s + 2 * i + f, 16 * f : 16 * f + 16] = 1
    out["E"] = tile(e.reshape(1, 1, -1, 32), ttnn.bfloat4_b)
    out["gains"] = torch.stack([torch.cat([w[f"layers.{l}.self_attn.q_norm"] / HD**0.5, w[f"layers.{l}.self_attn.k_norm"]]) for l in range(LAYERS)])
    for n in ("predecessor", "successor"):
        t = w[f"candidate_selector.{n}_codebook"][None, None].to(torch.bfloat16)
        out[n] = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, **rep)
    return out


class Shared:
    """what every drafter program on a mesh can have in common, so that any may follow any other: the counters (common.hpp), the root's sums,
    `starts`. Persistent L1 per core: 4736 + 4096 + 128 B; marks: 768 more for the kernels' time stamps (tests)"""

    def __init__(self, mesh, marks=False):
        self.mesh, self.marks, self.gains = mesh, marks, {}
        self.cores = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]
        i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)  # noqa: E731
        self.sync = D.l1_sharded(mesh, self.cores, i32(1, len(self.cores), 1, 1184 + 192 * marks), ttnn.uint32)
        self.starts = D.l1_sharded(mesh, [D.HUBS[1]], i32(1, 1, 1, 32), ttnn.uint32)
        self.sums = D.l1_sharded(mesh, [D.HUBS[0]], i32(1, 1, 1, 1024) - 1, ttnn.uint32)  # two fp32 tiles of up to 16 rows, "empty"; 32 rows use the decode program's
        self.rep = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.rope = [ttnn.from_torch(t[None, None], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, **self.rep) for t in D.rope_tables()]

    def gains_of(self, w: dict, rows: int):
        """the norms' gains of q and k in tiles of `rows` rows"""
        if rows not in self.gains:
            g = w["gains"].reshape(-1, 1, 32).expand(-1, rows, -1).reshape(1, 1, -1, 32)
            self.gains[rows] = ttnn.from_torch(g, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((rows, 32)), **self.rep)
        return self.gains[rows]

    def set_starts(self, starts: list):
        """per row (the group leaders' count) the first position with context K, V in the cache; stays until the next call"""
        p = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        p[..., : len(starts)] = torch.tensor(starts, dtype=torch.int32)
        D.l1_sharded(self.mesh, [D.HUBS[1]], p, ttnn.uint32, into=self.starts)


class Draft:
    def __init__(self, mesh, w: dict, *, taps, pos, state, table, table_width: int, kv: list, record, tokens, embed_rows, head=None, rows=16, stages="AB", shared=None, sums=None,
                 layers=LAYERS, halves=3, fidelity="HiFi2", dtypes=("bfp8", "bfp8", "bfp8"), window=4, ring_kb=None):  # fmt: skip
        """taps, pos, state, table: Decode's; table_width: its pt_w; kv: per layer the tensors of this chip's KV heads 2 c and 2 c + 1 in the target's
        block format; record: tt/spec.py's, on WALK; tokens: the sampler's, on WALK; embed_rows: the target's raw table; head: its head
        tensor or None (then the residual is the result); sums: Decode's, needed for 32 rows"""
        self.tall = rows > 16  # then the attention's cores work in pieces of 16 rows (common.hpp)
        self.places, self.piece, self.x_at = 32 if self.tall else 16, min(rows, 16), 344 if self.tall else 464  # x_at: arena unit of the residual
        self.mesh, self.w, self.rows, self.stages, self.layers, self.halves = mesh, w, rows, stages, layers, halves
        self.taps, self.pos, self.state, self.table, self.table_width, self.kv = taps, pos, state, table, table_width, kv
        self.record, self.tokens, self.embed_rows, self.head = record, tokens, embed_rows, head if "B" in stages else None
        self.fidelity, self.dtypes, self.window, self.ring_kb = fidelity, dtypes, window, ring_kb
        p = place()
        self.st, self.strips = [p["streams"][s] for s in range(L.STREAMS)], p["strips"]
        taken = {*D.HUBS, *PREP, ROPE, WALK}
        free = [c for c in p["free"] if c not in taken]  # strip cores last
        self.owners, self.sd = free[:16], free[16 : 16 + 2 * NS]
        self.tile = ttnn.Tile((rows, 32))
        self.shared = sh = shared or Shared(mesh)
        assert sh.mesh is mesh and rows in (8, 16, 32)
        self.cores, self.sync, self.starts, self.sums, self.rope = sh.cores, sh.sync, sh.starts, sums if self.tall else sh.sums, sh.rope
        self.gains, self.gains_p = sh.gains_of(w, rows), sh.gains_of(w, self.piece)
        self.set_starts = sh.set_starts
        self.room = self.mpd = None

    def _cbs(self) -> list:
        R, t16, t32 = self.rows, self.rows * 64, self.rows * 128
        if self.room is None:
            self.room = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank // 64 * 64
        td, t32r, to, tp = (ttnn.TileDescriptor(t) for t in (self.tile, ttnn.Tile((32, 32)), ttnn.Tile((16, 32)), ttnn.Tile((self.piece, 32))))
        fd = lambda i, f, page, tile=None: ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page, **({"tile": tile} if tile else {}))  # noqa: E731,E501
        out, end = [], {}

        def cb(size, cores, *fmts):
            at = max(end.get(c, 0) for c in cores)
            end.update({c: at + -(-size // 64) * 64 for c in cores})
            out.append(ttnn.CBDescriptor(total_size=-(-size // 64) * 64, core_ranges=D.crs(cores), format_descriptors=list(fmts)))

        arena = (fd(0, ttnn.bfloat16, t16, td), fd(1, ttnn.float32, t32, td), fd(2, ttnn.bfloat16, 2048, t32r))
        pieces = (fd(0, ttnn.bfloat16, self.piece * 64, tp), fd(1, ttnn.float32, self.piece * 128, tp), arena[2])
        roles = dict(stream=self.st, hub=D.HUBS, prep=PREP, sdpa=self.sd, rope=[ROPE])
        for r, cores in roles.items():
            cb((UNITS32 if self.tall else UNITS)[r] * t16 + (32768 if r == "stream" else 0), cores, *(arena if r in ("stream", "hub") else pieces))
        cb(98304 * (1 + self.tall), self.owners, fd(2, ttnn.bfloat16, 2048, t32r), fd(7, ttnn.bfloat16, 1024, to), fd(13, ttnn.float32, 2048, to), fd(0, ttnn.bfloat16, 1024, to))
        cb(4096, [WALK], arena[0])
        tok = lambda cores: [cb(64, cores, fd(i, ttnn.uint8, 16)) for i in (8, 9, 10, 11, 12)]  # noqa: E731
        for cores in (*roles.values(), self.owners):
            tok(cores)
        cb(64, self.sd, fd(14, ttnn.uint8, 16)), cb((12 if self.tall else 20) * D.KVB, self.sd, fd(4, ttnn.bfloat8_b, 1088, t32r))
        cb(t32, [D.HUBS[0]], fd(17, ttnn.float32, t32, td))
        cb(4 * 1088, self.st, fd(5, ttnn.bfloat8_b, 1088, t32r)) if self.tall else cb(4 * 544, self.st, fd(5, ttnn.bfloat8_b, 544, to))
        cb(16 * 576, self.st, fd(6, ttnn.bfloat4_b, 576, t32r))
        a, m, h = (L.TILE_BYTES[t] for t in self.dtypes)
        left = min(self.room - end[self.st[0]], (self.ring_kb or 1 << 20) * 1024)
        self.ring = left // D.RING_UNIT * D.RING_UNIT
        cb(self.ring, self.st, fd(18, ttnn.uint8, 64), *(fd(i, D.FMT[t], b, t32r) for i, t, b in zip((19, 20, 25), self.dtypes, (a, m, h))))
        assert max(end.values()) <= self.room, (max(end.values()), self.room)
        s = ttnn.cb_descriptor_from_sharded_tensor(15, self.sums)
        s.format_descriptors = [fd(15, ttnn.float32, t32, td)]
        return out + [s]

    def _segments(self, s: int) -> list:
        names = ["C"] * ("A" in self.stages)
        if "B" in self.stages:
            names += [t + str(l) for l in range(self.layers) for t in "AM" if t == "A" or self.halves == 3 or l + 1 < self.layers]
            names += ["T", "H"] * (self.head is not None)
        out = []
        for n in names:
            lens, t = LENS[n[0]], self.head if n == "H" else self.w[n]
            tb = L.TILE_BYTES[self.dtypes["AMH".index({"M": "M", "H": "H"}.get(n[0], "A"))]]
            if lens[s]:
                out += [t.buffer_address() + int(L.place(lens, s, torch.tensor([0]))[1][0]) * tb, lens[s] // L.GROUP, L.GROUP * tb]
        return [len(out) // 3] + out

    def _program(self, chip: int):
        mesh, R, A, B = self.mesh, self.rows, "A" in self.stages, "B" in self.stages
        v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))  # noqa: E731
        xy = lambda cores: [q for c in cores for q in (v(c).x, v(c).y)]  # noqa: E731
        box = lambda lo, hi: xy([hi, lo])  # noqa: E731  NoC1 runs up and left: the far corner first
        strips, full = [q for lo, hi in self.strips for q in box(lo, hi)], box((0, 0), (D.GRID[0] - 1, D.GRID[1] - 1))
        cbs, addr = self._cbs(), lambda t: t.buffer_address()  # noqa: E731
        ub = {t: str(L.GROUP * L.TILE_BYTES[d] // 64) for t, d in zip("AMH", self.dtypes)}
        head = self.head is not None
        defs = dict(ROWS=R, LAYERS=self.layers, HALVES=self.halves, STAGE_A=int(A), STAGE_B=int(B), HEAD=int(head), CHIP=chip, MARKED=int(self.shared.marks), SYNC=addr(self.sync),
                    POSV=addr(self.pos), PT_W=self.table_width, UA=ub["A"], UM=ub["M"], UH=ub["H"])  # fmt: skip
        defs = [(k, str(x)) for k, x in defs.items()]
        field = lambda i: addr(self.record) + 4 * i * self.places  # noqa: E731  tt/spec.py
        nsum = A + B * (2 * self.layers - (self.halves == 1) + head)
        valid = [max(0, min(L.head_cols(s), (L.VOCAB - chip * L.VOCAB_CHIP) // 32 - L.head_first_col(s))) for s in range(L.STREAMS)]
        owner = lambda r: self.owners[r // 2 if self.tall else r]  # noqa: E731  of row r (common.hpp)
        rt = {}

        def args(f, core, a):
            rt.setdefault(f, ttnn.RuntimeArgs())[core[0]][core[1]] = [int(x) for x in a]

        for s, c in enumerate(self.st):
            bk = [b for b, _ in banks_of(s)]
            args("stream_b", c, [s & 3, self.window, len(bk)] + (bk + [0] * 4)[:4] + self._segments(s))
            h = D.HUBS[s // 13]
            args("stream_n", c, [s, *xy([D.HUBS[1]]), *xy([h]), s % 13, *xy([D.HUBS[0]]), addr(self.sums), addr(self.w["B"]), addr(self.w["E"]),
                                 addr(self.gains), addr(self.taps), addr(self.embed_rows), valid[s], *xy(PREP), *xy(self.sd), *xy([owner(r) for r in range(R)])])  # fmt: skip
            args("stream_c", c, [s])
        for h, c in enumerate(D.HUBS):
            args("hub_b", c, [*((2, 1) if h == 0 else (1, 2)), *xy([c]), h == 0, *xy(self.st[13 * h : 13 * h + 13]), *xy([owner(r) for r in range(R)])])
        for o, c in enumerate(self.owners):  # rows beyond R only count the launches
            r = o * (1 + self.tall)
            st = [q for s, k in enumerate(self.st) for q in (*xy([k]), valid[s])]
            args("owner_n", c, [r, *xy([D.HUBS[0]]), *xy([WALK]), *xy([self.owners[(o + 1) % 16]]), addr(self.w["predecessor"]), addr(self.w["successor"])] + st)
            args("owner_c", c, [r])
        args("walk_n", WALK, [field(3), addr(self.tokens)])
        args("root_n", D.HUBS[0], [nsum, addr(self.sums)] + strips)
        args("root_c", D.HUBS[0], [nsum])
        args("collector_n", D.HUBS[1], strips + full + xy([WALK]) + [field(2), field(3), addr(self.starts), addr(self.state) + 4 * self.places])
        args("rope_n", ROPE, [*(addr(t) for t in self.rope), *strips, 30, *box(PREP[0], PREP[-1]), *[0] * 4, 8])
        args("rope_c", ROPE, [0])
        for h, c in enumerate(PREP):
            args("prep_n", c, [h, *xy([D.HUBS[1]]), addr(self.gains_p)])
            args("prep_c", c, [h])
        for i, c in enumerate(self.sd):
            x, kv = i // NS, [addr(t[i // NS]) for t in self.kv]
            args("sdpa_b", c, [x, i % NS, addr(self.table), self.table.shape[-1] * 4] + kv)
            args("sdpa_n", c, [x, i % NS] + kv + xy(PREP[4 * x : 4 * x + 4]))
            args("sdpa_c", c, [x, i % NS])
        where = dict(stream_b=self.st, stream_n=self.st, stream_c=self.st, hub_b=D.HUBS, root_n=[D.HUBS[0]], root_c=[D.HUBS[0]], collector_n=[D.HUBS[1]],
                     rope_n=[ROPE], rope_c=[ROPE], sdpa_b=self.sd, sdpa_n=self.sd, prep_n=PREP, prep_c=PREP, sdpa_c=self.sd,
                     owner_n=self.owners, owner_c=self.owners, walk_n=[WALK])  # fmt: skip
        names = [n for n in where if (B or n not in ("prep_n", "prep_c", "sdpa_c")) and (head or n not in ("owner_n", "owner_c", "walk_n"))]
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in F32_CBS:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32

        def config(n):
            if n.endswith("_c"):
                cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, self.fidelity if n == "stream_c" else "HiFi2"), fp32_dest_acc_en=True, dst_full_sync_en=True,
                                                   math_approx_mode=False)  # fmt: skip
                cfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
                return cfg
            k = int(n.endswith("_n"))
            return ttnn.DataMovementConfigDescriptor(processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[k],
                                                     noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[k])  # fmt: skip

        names.sort(key=lambda n: n != "hub_b")
        prog = ttnn.ProgramDescriptor(semaphores=[], cbs=cbs, kernels=[
            ttnn.KernelDescriptor(kernel_source=KD + n + ".cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=D.crs(where[n]),
                                  compile_time_args=[], runtime_args=rt[n], config=config(n), defines=defs) for n in names])  # fmt: skip
        node = lambda i: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))  # noqa: E731
        for h, c in enumerate(D.HUBS):
            for peer in (chip + 1, chip + 3):
                fab = ttnn.setup_fabric_connection(mesh, node(chip), node(peer), h, prog, ttnn.CoreCoord(*c))
                prog.kernels[0].runtime_args[c[0]][c[1]].extend(fab)
        return prog

    def run(self):
        """queue one launch (traceable)"""
        if self.mpd is None:
            self.mpd = ttnn.MeshProgramDescriptor()
            for chip in range(L.CHIPS):
                m = ttnn.MeshCoordinate(0, chip)
                self.mpd[ttnn.MeshCoordinateRange(m, m)] = self._program(chip)
        io = [self.taps, self.pos, self.state, self.table, self.embed_rows, self.record, self.sync, self.starts, self.sums, *self.rope, self.gains, self.gains_p]
        ttnn.generic_op(io + [t for p in self.kv for t in p] + [t for t in self.w.values() if isinstance(t, ttnn.Tensor)] + [self.tokens], self.mpd)

    # ---------------------------------------------------------------- tests
    def words(self) -> torch.Tensor:
        """[4, cores, words] the sync words of every core"""
        return (D.read_sharded(self.sync, self.cores).to(torch.int64) & 0xFFFFFFFF)[:, :, 0]

    def peek(self, cores: list, unit: int, nbytes: int) -> torch.Tensor:
        """[4, len(cores), nbytes / 4] words of the arena from `unit` on, as the last launch left them"""
        base = self.words()[:, self.cores.index(self.st[0]), 4 * 129].unique().tolist()
        assert len(base) == 1 and base[0]
        out = ttnn.from_torch(torch.zeros(1, 1, len(cores), nbytes // 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c[0]][c[1]] = [base[0] + int(unit * self.rows * 64), out.buffer_address(), i, nbytes]
        k = ttnn.KernelDescriptor(kernel_source=KD + "peek.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=D.crs(cores),
                                  compile_time_args=[], runtime_args=rt, config=ttnn.WriterConfigDescriptor())  # fmt: skip
        ttnn.generic_op([self.sync, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))
        return torch.stack([ttnn.to_torch(t)[0, 0] for t in ttnn.get_device_tensors(out)])

    def tiles(self, cores, unit, n, fp32=True) -> torch.Tensor:
        """[4, cores, rows, 32 n] values of n tiles from arena unit `unit` on (cores with tiles of `rows` rows)"""
        R, face = self.rows, self.piece
        w = self.peek(cores, unit, n * R * (128 if fp32 else 64)).to(torch.int64).to(torch.int32).contiguous()
        x = w.view(torch.float32 if fp32 else torch.bfloat16).float()
        return x.reshape(4, len(cores), n, R // face, 2, face, 16).permute(0, 1, 3, 5, 2, 4, 6).reshape(4, len(cores), R, 32 * n)


class Drafter:
    """what tt/generator.py's SpecLane drives: stages A + B after a verify, stage B alone before the first one. Drafters of several lanes
    (rows=8 beside rows=16) take the same `shared` and weights: their four programs may then follow each other in any order, because all
    that a launch leaves for the next one is the cache kv, the record, and the counters in `shared`. `starts` is one tensor for all of
    them, by row: set it again at a change of lanes that moves a group's first row. Build every lane before the first launch (a program
    takes the L1 that is free then)."""

    def __init__(self, mesh, w: dict, shared=None, rows=16, **kw):
        self.shared = shared or Shared(mesh)
        self.full, self.block = (Draft(mesh, w, stages=s, shared=self.shared, rows=rows, **kw) for s in ("AB", "B"))

    def run(self):
        self.full.run()

    def run_block(self):
        self.block.run()

    def set_starts(self, starts):
        self.shared.set_starts([int(x) for x in starts])
