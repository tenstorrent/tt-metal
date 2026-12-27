# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill of Muse-Glimmer-1.5-30B: one program per chip runs all layers over a chunk of 4 R tile rows (PREFILL.md)."""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch

import ttnn
from loguru import logger
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from ttnn._experimental.fabric_mux import KernelBuildOptLevel as OptLevel

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "prefill")
CC = ttnn.CoreCoord
T16, T32 = 2048, 4096
KV_BYTES = 34816
NOC1 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_1_default)
NOC0 = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_0_default)

# ---- cores (logical): 4 teams of 26 (stream s of team t), chains of 4 for a weight stream, 6 helpers. Team t: column t,
# column 7 + t, two rows of the middle columns. Weight group g (one stream): 0..9 on the left, (t, g + t); 10..19 on the right,
# (7 + t, g - 10 + t); 20..25 in columns 4..6, every second row. A chain so stays on its side of the grid and never crosses the
# exit of the other DRAM column; the rows turn by one per team so that the teams' ring hops between columns use different rows.
FABRIC = [(4, 8), (5, 8), (6, 8), (4, 9)]  # (link 0, +), (link 0, -), (link 1, +), (link 1, -)
KVCAST = (5, 9)
ALL = [(x, y) for x in range(11) for y in range(10)]
# Streams by DRAM bank, so that no NoC0 link carries much more than the 3.25 streams of one bank (tests/test_prefill_stream.py).
# NoC0 runs +x, then +y; a bank's traffic enters at row 9, 0, 7, 3 (banks 0-3, column 0) and 9, 1, 6, 4 (banks 4-7, column 7).
# The side columns take a bank's streams from its row downwards; one stream of banks 1, 2, 5, 7 is read in the middle columns,
# in the bank's own row; 24 and 25 (four banks each) sit there too.
LEFT = [8, 16, 1, 9, 3, 11, 19, 2, 10, 0]  # rows 0..9 at column 0
RIGHT = [12, 20, 5, 13, 7, 15, 6, 14, 22, 4]  # rows 0..9 at column 7
MID = [17, 23, 24, 18, 21, 25]
MID_ROW = [0, 4, 2, 7, 1, 3]  # row of the reader


def chain(g: int) -> list:
    """the 4 cores of weight group g, reader first"""
    if g < 20:
        return [(g // 10 * 7 + t, (g + t) % 10) for t in range(4)]
    return [(4 + (g - 20) % 3, (MID_ROW[g - 20] + 2 * i) % 8) for i in range(4)]


STREAM_OF_GROUP = LEFT + RIGHT + MID
GROUP_OF_STREAM = {s: g for g, s in enumerate(STREAM_OF_GROUP)}


def team_of(c) -> int:
    x, y = c
    return y // 2 if 4 <= x <= 6 else x % 7


def core(s: int, t: int) -> tuple:
    return next(c for c in chain(GROUP_OF_STREAM[s]) if team_of(c) == t)


CORES = {(s, t): core(s, t) for s in range(26) for t in range(4)}
assert len(set(CORES.values())) == 104 and not set(CORES.values()) & set(FABRIC + [KVCAST])


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cores])


# ---- the activation ring of a team: streams in the order the blocks travel (NoC1 runs towards -x, -y). The order is the
# same in all teams because the four cores of a weight chain consume one stream. NoC1 routes y, then x: a hop's x links are
# in the row of its destination. Middle columns, left column (entered at row 9 + t), right column (row 5 + t), back. No link
# is shared by more than two flows; within a column the ring closes over rows 0 -> 9.
_from = lambda g: [(g - i) % 10 for i in range(10)]  # noqa: E731
RING = MID[5:2:-1] + MID[2::-1] + [LEFT[y] for y in _from(9)] + [RIGHT[y] for y in _from(5)]
RPOS = {s: i for i, s in enumerate(RING)}


def _roles():
    """stream -> attention role 3 * head + share (24, 25: K and V). The heads' home cores (share 0) are spread over the
    ring, heads ascending upstream, so that every core meets o_proj's K-tiles in ascending order."""
    free = [s for s in RING if s < 24]
    home = {h: free[(7 - h) * 3 + 1] for h in range(8)}
    rest = [s for s in free if s not in home.values()]
    roles = {24: 24, 25: 25} | {s: 3 * h for h, s in home.items()}
    for h in range(8):  # the other shares: the cores next to home on the ring
        for q in (1, 2):
            s = min(rest, key=lambda s: min((RPOS[s] - RPOS[home[h]]) % 26, (RPOS[home[h]] - RPOS[s]) % 26))
            rest.remove(s)
            roles[s] = 3 * h + q
    return roles


ROLE = _roles()
STREAM_OF_ROLE = {r: s for s, r in ROLE.items()}


def seen(s: int) -> list:
    """streams whose activation block core s meets at steps 0..25"""
    return [RING[(RPOS[s] - j) % 26] for j in range(26)]


def first_head(s: int) -> int:
    return next(ROLE[u] // 3 for u in seen(s) if u < 24 and ROLE[u] % 3 == 0)


# ---- L1 plan of a bucket
@dataclass
class Plan:
    R: int  # tile rows per core of a half-chunk of 128 R tokens
    NH: int = 1  # half-chunks in flight: the all-reduce of one runs under the matmuls of the other
    w_slots: int = 0
    in_slots: int = int(os.environ.get("PF_IN", 3))
    kv_half: int = 3  # half the KV ring, in blocks: three cores work on a head's blocks at a time, so 4 blocks in the ring stall them
    limit: int = int(os.environ.get("PF_LIMIT", 1_250_000))  # CB bytes, at most: Prefill passes less where the decode lanes' buffers leave less (tests without the lanes: PF_LIMIT)
    regions: dict = field(default_factory=dict)

    def __post_init__(self):
        R, N = self.R, self.NH
        sizes = [("X", N * 8 * R * T32), ("P", 12 * R * T32), ("ARO", N * 8 * R * T16), ("AGR", N * 8 * R * T16), ("RSI", N * 8 * R * T16),
                 ("XN", 8 * R * T16), ("CST", 12 * T16), ("NW", 8 * T32), ("SQ", R * T32), ("BC", R * T32), ("CS", N * 4 * R * T16),
                 ("U", T32), ("WT", T32), ("RED", max(26, 5 * R) * T32), ("CTRL", N * self.ctrl_bytes)]  # fmt: skip
        o, off = 0, {}
        for n, b in sizes:
            off[n] = o
            o += -(-b // T32) * T32
        off |= {"Q": off["ARO"], "G": off["AGR"], "MRG": off["P"], "NUM": off["RED"], "Q2": off["XN"],
                "P4": off["XN"] + 4 * R * T16}  # fmt: skip
        self.regions, self.arena = off, o
        rest = lambda: self.limit - (o + self.in_slots * 8 * R * T16 + 2 * self.kv_half * KV_BYTES + 4 * R * 1088 + 4096)  # noqa: E731
        self.w_slots = self.w_slots or min(40, rest() // (24 * 1088))
        assert self.w_slots >= 4, (R, N, rest())

    @property
    def ctrl_bytes(self):
        return (512 + 128 * self.R) * 4

    @property
    def tokens(self):
        return 128 * self.R * self.NH


class CtxPlan(Plan):
    """L1 of the drafter's context program behind a bucket of the layers' plan `of`: its half-chunks in one go"""

    def __init__(self, of: Plan):
        self.of, self.R, self.NH, self.in_slots, self.kv_half, self.limit = of, of.R * of.NH, 1, 3, 0, of.limit
        R, o, off = self.R, 0, {}
        for n, b in [("X", 8 * R * T32), ("P", 4 * R * T32), ("AGR", 8 * R * T16), ("XN", 8 * R * T16), ("CST", 12 * T16), ("SQ", R * T32),
                     ("BC", R * T32), ("CS", 4 * R * T16), ("U", T32), ("WT", T32), ("RED", 26 * T32), ("CTRL", 4096), ("GN", 4 * T32),
                     ("NUM", 4 * R * T32)]:  # fmt: skip
            off[n] = o
            o += -(-b // T32) * T32
        off |= {"Q": off["P"], "ARO": off["AGR"], "RSI": off["AGR"]}
        self.regions, self.arena = off, o
        self.w_slots = min(40, (self.limit - (o + 3 * 8 * R * T16 + 4 * R * 1088 + 4096)) // (24 * 1088))
        assert self.w_slots >= 4


CB = {n: i for i, n in enumerate(["W", "IN", "KV", "TD", "TC", "TP", "A32", "D32", "A16", "KO"])}
SEM = {n: i for i, n in enumerate(["WARR", "WCRD", "RARR", "RCRD", "RED", "NF", "Q", "MRDY", "MRG", "KVN"])}
SEM |= {"KACK0": 0, "KACK1": 1, "KVW": 2}  # on the broadcaster core only
N_SEM = 10

# ---- the drafter's context (kernels/prefill/ctx_*.cpp): DFlash reads k and v of c = hidden_norm(fc(taps)) at every position
TAP_LAYERS = (1, 13, 25, 37, 49)
FC_LENS, CTX_KV_LENS = [5 * 624] * 26, [1248] * 20 + [0] * 6  # tiles per stream


def draft_matrices(path=None) -> dict:
    """host tensors of the context weights: fc, kv [4 chips, 1, rows * 32, 256] in the streams' order, gain [20, 1, 32, 32]"""
    if path is None:
        root = os.path.join(os.environ["HF_HOME"], "hub/models--meta-models--Muse-Glimmer-1.5-30B-assistant/snapshots/*")
        path = sorted(glob.glob(root))[0]
    f = L.safe_open(os.path.join(path, "model.safetensors"), framework="pt")
    w = lambda n: f.get_tensor(n + ".weight").float()  # noqa: E731
    attn = lambda i, n: w(f"layers.{i}.self_attn.{n}")  # noqa: E731
    fc, g, kv = L.tiles_of(w("fc").T), w("hidden_norm")[:, None], []
    for i in range(5):  # stream 4 i + 2 h + (0: k, 1: v) of KV head 2 chip + h
        kv.append([L.tiles_of(attn(i, p).T * g).reshape(L.HT, 8, 4, 32, 32) for p in ("k_proj", "v_proj")])
    out = {"fc": [], "kv": []}
    for c in range(L.CHIPS):
        ph = []
        for t in range(5):  # columns 8 s + 2 c, + 1 of stream s, and a zero column: 8 K-tiles to a group of 24
            x = torch.zeros(L.HT, 26, 3, 32, 32)
            x[:, :, :2] = fc[t * L.HT : (t + 1) * L.HT].reshape(L.HT, 26, 4, 2, 32, 32)[:, :, c]
            ph.append((x.reshape(L.HT, 78, 32, 32), 3, 26))
        out["fc"].append(L.pack_streams(ph, FC_LENS))
        x = torch.zeros(L.HT, 20, 6, 32, 32)  # 4 columns and 2 zero ones: 4 K-tiles to a group
        for s in range(20):
            x[:, s, :4] = kv[s // 4][s % 2][:, 2 * c + s // 2 % 2]
        out["kv"].append(L.pack_streams([(x.reshape(L.HT, 120, 32, 32), 6, 20)], CTX_KV_LENS))
    gain = torch.stack([attn(i, "k_norm") for i in range(5)]).reshape(20, 1, 1, 32).expand(20, 1, 32, 32).contiguous()
    return {"fc": torch.stack(out["fc"])[:, None], "kv": torch.stack(out["kv"])[:, None], "gain": gain}


def draft_weights(mesh, cache=None, path=None) -> dict:
    """the context weights on the device; cache: file name prefix of the packed copies"""
    host = {}
    make = lambda n: lambda: (host or host.update(draft_matrices(path)) or host)[n]  # noqa: E731
    up = lambda n: L.upload(mesh, make(n), "bfp8", f"{cache}.{n}" if cache else None)  # noqa: E731
    out = {n: up(n) for n in ("fc", "kv")}
    f = f"{cache}.gain.pt" if cache else None
    if f and os.path.exists(f):
        gain = torch.load(f)
    else:
        gain = make("gain")()
        if f:
            torch.save(gain, f)
    out["gain"] = ttnn.from_torch(gain, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    return out


class Prefill:
    """Weights and KV are DESIGN.md's tensors; this class owns the small ones (constants, norm weights, rope, embedding)."""

    BUCKETS = ((1, 1), (2, 1), (2, 2))  # (tile rows per core, half-chunks): 128, 256, 512 tokens

    def __init__(self, mesh, ck: L.Checkpoint, weights, kv, *, embed=None, last=None, max_pos=8192, layers=None, dtypes=None, fid=None, draft=None):
        """weights: list or dict by layer of {"A": tensor, "M": tensor}; kv: list or dict by layer; embed: the raw bf16
        embedding rows (or decode's (rows, scales)); last: interleaved row-major fp32 DRAM tensor [1, 1, 1, 6656], where
        submit() leaves the hidden state of the row asked for; max_pos: positions served (multiple of 128).
        draft: also fill the drafter's context: draft_weights(...) | {"cache": [5 layers][2] KV tensors (kv.py), tensor h of
        a layer holding KV head 2 c + h of 8 on chip c}, addressed by the same physical blocks.
        With `last` every bucket is built here; otherwise the tests call build()."""
        by_layer = lambda x: x if isinstance(x, dict) else dict(enumerate(x))  # noqa: E731
        weights, kv = by_layer(weights), by_layer(kv)
        self.mesh, self.ck, self.weights, self.kv = mesh, ck, weights, kv
        self.max_pos, self.last = max_pos, last
        self.layers = sorted(weights) if layers is None else layers
        self.dtypes = dtypes or {l: {"A": "bfp8", "M": "bfp8"} for l in weights}
        self.fid = {"QKVG": "HIFI3", "O": "HIFI3", "GU": "HIFI2", "D": "HIFI2", "ATT": "HIFI3", "EXP": int(os.environ.get("PF_EXP", 2)), "SCT": int(os.environ.get("PF_SCT", 2)), "CHAIN": int(os.environ.get("PF_CHAIN", 3)), "DBG": int(os.environ.get("PF_DBG", 0))}
        self.fid |= dict(p.split("=") for p in os.environ.get("PF_FID", "").split(",") if p) | (fid or {})  # PF_FID: ATT=HIFI4,O=HIFI4
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.rep = rep
        ones = torch.ones(32, 32)
        cst = [torch.zeros(32, 32).index_fill(0, torch.tensor([i]), 1.0) for i in range(8)]
        cst += [ones, ones.tril(), ones.triu(1), torch.zeros(32, 32)]
        self.cst = ttnn.from_torch(torch.stack(cst)[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
        nw = torch.ones(L.LAYERS, 2, L.H)
        for l in weights:
            nw[l, 0] += ck.layer(l, "post_attention_layernorm")
            nw[l, 1] += ck.layer(l, "post_feedforward_layernorm")
        self.nw = self.rm(nw.reshape(1, 1, -1, 256), ttnn.float32)
        f = 1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128)
        rope = torch.empty(1, 1, -(-max_pos // 128) * 128, 128, dtype=torch.bfloat16)
        for a in range(0, rope.shape[2], 65536):  # angles in fp64: fp32 is off by up to 0.06 rad at 1M
            t = torch.arange(a, min(a + 65536, rope.shape[2]), dtype=torch.float64)[:, None] * f
            rope[0, 0, a : a + 65536] = torch.cat([t.cos(), t.sin()], -1).to(torch.bfloat16)
        self.rope = ttnn.from_torch(rope, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
        self.embed = embed[0] if isinstance(embed, (tuple, list)) else embed
        spec = ttnn.ShardSpec(crs(ALL), [1, 512], ttnn.ShardOrientation.ROW_MAJOR)
        self.sync = ttnn.from_torch(torch.zeros(1, 1, 110, 512, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    device=mesh, mesh_mapper=rep,
                                    memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec))  # fmt: skip
        self.draft = draft
        if draft is not None:
            assert not {l for l in TAP_LAYERS if l in self.layers and l + 1 not in self.layers}, "a tap needs the layer behind it"
            t = 5 * max(4 * r * n for r, n in self.BUCKETS)
            self.taps = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t * 32, L.H]), ttnn.float32, ttnn.TILE_LAYOUT, mesh,
                                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        self.xy = {c: self._v(c) for c in ALL}
        self.buckets = [128 * r * n for r, n in self.BUCKETS]
        self.max_tokens = self.buckets[-1]
        self.traces, self.compiled = {}, set()
        free = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank // 64 * 64  # every lane exists by now
        plans = {b: Plan(*b, limit=min(Plan.limit, free)) for b in self.BUCKETS} if last is not None else {}
        logger.info("Muse prefill: {} KB of L1 free; slots of the weight ring {}", free >> 10, {128 * r * n: p.w_slots for (r, n), p in plans.items()})
        self.progs = {b: self.build(p) for b, p in plans.items()}

    def rm(self, x, dt):
        return ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=self.rep)  # fmt: skip

    def _v(self, c):
        v = self.mesh.worker_core_from_logical_core(CC(*c))
        return v.x | v.y << 8

    # ---- control words (compute.cpp, dm.cpp, kv_read.cpp)
    def control(self, plan: Plan, rows, want=None):
        """rows: [(tokens of [start, end), start, page_table_row)], start a multiple of 128; want: {row: the page of `last` its last hidden
        state goes to}, or the row for page 0 -> (control page, block list, token index of every row's last token in the chunk)"""
        want = {} if want is None else want if isinstance(want, dict) else {want: 0}
        assert all(0 <= g < len(rows) and 0 <= p < self.last.shape[-2] for g, p in want.items()) and len(set(want.values())) == len(want), want
        none, R, N = 0xFFFFFFFF, plan.R, plan.NH
        ctrl = np.zeros((N, plan.ctrl_bytes // 4), np.uint32)
        ctrl[:, 64:128].reshape(N, 16, 4)[..., 1:3] = none
        old, new, last, b = [([], []) for _ in range(N)], [[] for _ in range(N)], [], 0
        for g, (toks, start, table) in enumerate(rows):
            toks, table, start = np.asarray(toks), np.asarray(table), int(start)
            assert start % 128 == 0 and len(toks) and start + len(toks) <= self.max_pos, (start, len(toks), self.max_pos)
            assert b + -(-len(toks) // 128) <= R * N, "rows do not fit the bucket"
            for h in range(b // R, N):  # the row's part in each half-chunk
                n = min((h + 1) * R - b, -(-len(toks) // 128))
                part, toks, c, p0, o = toks[: n * 128], toks[n * 128 :], ctrl[h], start // 128, b - h * R
                k = int(c[0])  # segment of the half
                c[64 + 4 * o : 64 + 4 * (o + n)] = np.stack([np.arange(p0, p0 + n), table[p0 : p0 + n], [k] * n, [0] * n], 1).reshape(-1)
                c[512 + o * 128 : 512 + o * 128 + len(part)] = part
                end = o * 128 + len(part) - 1
                c[16 + 4 * k : 20 + 4 * k] = p0, p0 + n, end if g in want and not len(toks) else none, want.get(g, 0)
                c[0] += 1
                old[h][0].append(table[max(0, p0 - 16) : p0])
                old[h][1].append(table[:p0])
                new[h].append(table[p0 : p0 + n])
                b, start = b + n, start + n * 128
                if not len(toks):
                    break
            last.append(h * R * 128 + end)
        # block lists: [0..4] of a half: blocks (sliding, global), new ones among them, first entries; [15] words used
        lst, at = np.zeros(self.list_words(plan), np.uint32), 16
        for h in range(N):
            for kind in range(2):
                ids = np.concatenate([*old[h][kind], *new[h], np.zeros(0, np.int64)])
                ctrl[h, 2 + kind] = lst[5 * h + kind] = len(ids)
                lst[5 * h + 3 + kind] = at
                lst[at : at + len(ids)] = ids
                at += len(ids)
            lst[5 * h + 2] = sum(map(len, new[h]))
        lst[15] = at
        page = lambda x: torch.from_numpy(x.view(np.int32))[None, None]  # noqa: E731
        return page(ctrl), page(lst[None]), last

    def list_words(self, plan):  # every row of a bucket can start near max_pos
        return -(-(16 + plan.R * plan.NH * (-(-self.max_pos // 128) + 18)) // 16) * 16

    # ---- the program
    def build(self, plan: Plan, *, x_in=None, x_out=None, prof=False, opt="O2"):
        """opt: compute kernel build level (at O3 the kernels overflow the 69 KB kernel-config ring)"""
        R, mesh = plan.R, self.mesh
        nl, l0 = len(self.layers), self.layers[0]
        assert self.layers == list(range(l0, l0 + nl))
        ctrl = self.rm(torch.zeros(1, 1, plan.NH, plan.ctrl_bytes // 4, dtype=torch.int32), ttnn.uint32)
        lst = self.rm(torch.zeros(1, 1, 1, self.list_words(plan), dtype=torch.int32), ttnn.uint32)
        d = {"PF_R": R, "NH": plan.NH, "NL": nl, "PF_L0": l0, "W_SLOTS": plan.w_slots, "IN_SLOTS": plan.in_slots, "KV_HALF": plan.kv_half, "KV_CHAIN": self.fid["CHAIN"],
             "KV_SLOTS": 2 * plan.kv_half, "CTRL_BYTES": plan.ctrl_bytes, "LIST_BYTES": self.list_words(plan) * 4, "PROF": int(prof),
             "PF_CTX": 0, "TAPS": int(self.draft is not None), "AR_PKTS": -(-2 * R * T16 // 8192), "IN_TENSOR": int(x_in is not None), "OUT_TENSOR": int(x_out is not None)}  # fmt: skip
        d |= {f"CB_{k}": v for k, v in CB.items()} | {f"SEM_{k}": v for k, v in SEM.items()}
        d |= {f"O_{k}": v for k, v in plan.regions.items()}
        if self.draft is not None:
            d["TAP_MASK"] = f"{sum(1 << l for l in TAP_LAYERS)}ull"
        d |= {"EXP_SHORT": self.fid["EXP"], "EXP_MACRO": int(self.fid["EXP"] == 2), "SCT": self.fid["SCT"], "DBG": self.fid["DBG"], "W_TRIDS": int(os.environ.get("PF_TRIDS", 4)), "W_VC": int(os.environ.get("PF_VC", 0)),
              "W_FWD": int(os.environ.get("PF_FWD", 1))} | {f"{k}_FID": v for k, v in self.fid.items() if k not in ("EXP", "SCT", "CHAIN", "DBG")}
        defs = [(k, str(v)) for k, v in d.items()]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(10, 9))])
        fmt = lambda n, dt, pg: ttnn.CBFormatDescriptor(CB[n], dt, pg)  # noqa: E731
        cbs = [ttnn.CBDescriptor(plan.arena, grid, [fmt("A32", ttnn.float32, T32), fmt("D32", ttnn.float32, T32), fmt("A16", ttnn.bfloat16, T16)]),
               ttnn.CBDescriptor(plan.in_slots * 8 * R * T16, grid, [fmt("IN", ttnn.bfloat16, T16)]),
               ttnn.CBDescriptor(2 * plan.kv_half * KV_BYTES, grid, [fmt("KV", ttnn.bfloat8_b, 1088)]),
               ttnn.CBDescriptor(4 * R * 1088, grid, [fmt("KO", ttnn.bfloat8_b, 1088)]),
               *[ttnn.CBDescriptor(16 * 64, grid, [fmt(n, ttnn.uint32, 64)]) for n in ("TD", "TC", "TP")],
               ttnn.CBDescriptor(plan.w_slots * 24 * 1088, grid, [fmt("W", ttnn.bfloat8_b, 1088)])]  # fmt: skip
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(N_SEM)]
        cores = list(CORES.values())
        cc = self.compute_config()
        rects = self.rects()
        kvb = [self.kv[l].buffer_address() for l in self.layers]
        tb = [L.TILE_BYTES[self.dtypes[l][t]] for l in self.layers for t in "AM"]
        wb = [self.weights[l][t].buffer_address() for l in self.layers for t in "AM"]
        dm_common = kvb + [self.nw.buffer_address(), ctrl.buffer_address(), self.cst.buffer_address(), self.rope.buffer_address(),
                           (x_in if x_in is not None else self.embed).buffer_address(), x_out.buffer_address() if x_out is not None else 0,
                           self.last.buffer_address() if self.last is not None else 0]  # fmt: skip
        if self.draft is not None:
            dm_common.append(self.taps.buffer_address())
        mpd = ttnn.MeshProgramDescriptor()
        for chip in range(4):
            rw, rd, rc, rf, rk, rs = (ttnn.RuntimeArgs() for _ in range(6))
            for (s, t), c in CORES.items():
                ch = chain(GROUP_OF_STREAM[s])
                i = ch.index(c)
                rw[c[0]][c[1]] = [s, int(i == 0), int(i < 3), self.xy[ch[i - 1]] if i else 0, self.xy[ch[i + 1]] if i < 3 else 0,
                                  first_head(s), *seen(s)]  # fmt: skip
                up, dn = RING[RPOS[s] - 1], RING[(RPOS[s] + 1) % 26]
                h = (t * 26 + s) % 2
                r = [w for q in rects[t] for w in (*q[0], q[1] | (0x100 if c in q[2] else 0))]
                rd[c[0]][c[1]] = [s, t, self.sync.buffer_address(), self.xy[FABRIC[2 * h]], self.xy[FABRIC[2 * h + 1]], self.xy[KVCAST], *r,
                                  *[self.xy[CORES[q, t]] for q in range(26)], ROLE[s], self.xy[CORES[up, t]], self.xy[CORES[dn, t]],
                                  int(ROLE[dn] < 24 and ROLE[dn] % 3 == 0), *[STREAM_OF_ROLE[r] for r in range(24)]]  # fmt: skip
                rc[c[0]][c[1]] = [s, t, chip, ROLE[s], first_head(s)]
            self.fabric_args(rf, chip)
            rk[KVCAST[0]][KVCAST[1]] = []
            a, b = self.xy[(0, 0)], self.xy[(10, 9)]
            rs[KVCAST[0]][KVCAST[1]] = [a & 0xFF, a >> 8, b & 0xFF, b >> 8]
            mk = lambda f, cs, rt, cfg, common=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=self.source(f), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs(cs),
                opt_level=getattr(OptLevel, opt) if cfg is cc else None, compile_time_args=[], defines=defs, runtime_args=rt, common_runtime_args=list(common), config=cfg)  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=[
                mk("fabric.cpp", FABRIC, rf, NOC1), mk("weights.cpp", cores, rw, NOC0, wb + tb), mk("dm.cpp", cores, rd, NOC1, dm_common),
                mk("compute.cpp", cores, rc, cc), mk("kv_read.cpp", [KVCAST], rk, NOC0, kvb + [lst.buffer_address()]),
                mk("kv_send.cpp", [KVCAST], rs, NOC1, [lst.buffer_address()])], semaphores=sems, cbs=cbs)  # fmt: skip
            self.fabric_connect(prog, chip)
            m = ttnn.MeshCoordinate(0, chip)
            mpd[ttnn.MeshCoordinateRange(m, m)] = prog
        io = [t for l in self.layers for t in (self.weights[l]["A"], self.weights[l]["M"], self.kv[l])]
        io += [self.sync, self.nw, self.cst, self.rope, ctrl, lst] + [t for t in (self.embed, x_in, self.last) if t is not None]
        io.append(x_out if x_out is not None else self.sync)
        prog = {"ops": [(io, mpd)], "ctrl": ctrl, "lst": lst, "plan": plan}
        if self.draft is not None:
            io.insert(0, self.taps)
            prog["ops"].append(self.build_ctx(plan, ctrl, prof=prof))
        return prog

    def build_ctx(self, of: Plan, ctrl, *, prof=False):
        """the drafter's context program behind the layers' program of plan `of` -> (tensors, program)"""
        plan, mesh, w = CtxPlan(of), self.mesh, self.draft
        R = plan.R
        d = {"PF_CTX": 1, "PF_R": R, "TR": of.R, "TNH": of.NH, "NH": 1, "NL": 1, "PF_L0": 0, "W_SLOTS": plan.w_slots, "IN_SLOTS": plan.in_slots,
             "CTRL_BYTES": of.ctrl_bytes, "PROF": int(prof), "AR_PKTS": -(-2 * R * T16 // 8192), "DBG": 0, "W_TRIDS": 4, "W_VC": 0, "W_FWD": 1,
             "CTX_FID": self.fid.get("CTX", "HIFI3")}  # fmt: skip
        d |= {f"CB_{k}": v for k, v in CB.items()} | {f"SEM_{k}": v for k, v in SEM.items()} | {f"O_{k}": v for k, v in plan.regions.items()}
        defs = [(k, str(v)) for k, v in d.items()]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(10, 9))])
        fmt = lambda n, dt, pg: ttnn.CBFormatDescriptor(CB[n], dt, pg)  # noqa: E731
        cbs = [ttnn.CBDescriptor(plan.arena, grid, [fmt("A32", ttnn.float32, T32), fmt("D32", ttnn.float32, T32), fmt("A16", ttnn.bfloat16, T16)]),
               ttnn.CBDescriptor(plan.in_slots * 8 * R * T16, grid, [fmt("IN", ttnn.bfloat16, T16)]),
               ttnn.CBDescriptor(4 * R * 1088, grid, [fmt("KO", ttnn.bfloat8_b, 1088)]),
               *[ttnn.CBDescriptor(16 * 64, grid, [fmt(n, ttnn.uint32, 64)]) for n in ("TD", "TC", "TP")],
               ttnn.CBDescriptor(plan.w_slots * 24 * 1088, grid, [fmt("W", ttnn.bfloat8_b, 1088)])]  # fmt: skip
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(N_SEM)]
        cc, rects, cores = self.compute_config(), self.rects(), list(CORES.values())
        cache = [t for pair in w["cache"] for t in pair]
        assert len(cache) == 10
        common = [t.buffer_address() for t in (ctrl, self.cst, self.rope, self.taps, w["gain"], *cache)]
        mpd = ttnn.MeshProgramDescriptor()
        for chip in range(4):
            rw, rd, rc, rf = (ttnn.RuntimeArgs() for _ in range(4))
            for (s, t), c in CORES.items():
                ch = chain(GROUP_OF_STREAM[s])
                i, h = ch.index(c), (t * 26 + s) % 2
                rw[c[0]][c[1]] = [s, int(i == 0), int(i < 3), self.xy[ch[i - 1]] if i else 0, self.xy[ch[i + 1]] if i < 3 else 0, 0, *seen(s)]
                r = [x for q in rects[t] for x in (*q[0], q[1] | (0x100 if c in q[2] else 0))]
                up, dn = RING[RPOS[s] - 1], RING[(RPOS[s] + 1) % 26]
                rd[c[0]][c[1]] = [s, t, self.sync.buffer_address(), self.xy[FABRIC[2 * h]], self.xy[FABRIC[2 * h + 1]],
                                  self.xy[CORES[up, t]], self.xy[CORES[dn, t]], *r, *[self.xy[CORES[q, t]] for q in range(26)]]  # fmt: skip
                rc[c[0]][c[1]] = [s, t, chip]
            self.fabric_args(rf, chip)
            mk = lambda f, cs, rt, cfg, common=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=self.source(f), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs(cs),
                opt_level=OptLevel.O2 if cfg is cc else None, compile_time_args=[], defines=defs, runtime_args=rt, common_runtime_args=list(common), config=cfg)  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=[
                mk("fabric.cpp", FABRIC, rf, NOC1), mk("weights.cpp", cores, rw, NOC0, [w["fc"].buffer_address(), w["kv"].buffer_address(), 1088, 1088]),
                mk("ctx_dm.cpp", cores, rd, NOC1, common), mk("ctx_compute.cpp", cores, rc, cc)], semaphores=sems, cbs=cbs)  # fmt: skip
            self.fabric_connect(prog, chip)
            m = ttnn.MeshCoordinate(0, chip)
            mpd[ttnn.MeshCoordinateRange(m, m)] = prog
        return [ctrl, self.cst, self.rope, self.taps, w["gain"], w["fc"], w["kv"], self.sync, *cache], mpd

    @staticmethod
    def compute_config():
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
                                          bfp8_pack_precise=True)  # fmt: skip
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB["D32"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        return cc

    def fabric_args(self, rf, chip):
        for f, c in enumerate(FABRIC):
            h, dr = divmod(f, 2)
            clients = [self.xy[CORES[i % 26, i // 26]] for i in range(104) if i % 2 == h]
            rf[c[0]][c[1]] = [self.sync.buffer_address(), chip, dr, self.xy[FABRIC[f ^ 1]], *clients]

    def fabric_connect(self, prog, chip):  # kernel 0 is fabric.cpp
        node = lambda i: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))  # noqa: E731
        for f, c in enumerate(FABRIC):
            h, dr = divmod(f, 2)
            prog.kernels[0].runtime_args[c[0]][c[1]].extend(
                ttnn.setup_fabric_connection(self.mesh, node(chip), node(chip + (1 if dr == 0 else 3)), h, prog, CC(*c)))  # fmt: skip

    def rects(self):
        """per team: three multicast rectangles ((x1, y1, x0, y0) in NoC1 order, cores, the logical cores)"""
        out = []
        for t in range(4):
            r = []
            for x0, x1, y0, y1 in ((t, t, 0, 9), (7 + t, 7 + t, 0, 9), (4, 6, 2 * t, 2 * t + 1)):
                a, b = self.xy[(x0, y0)], self.xy[(x1, y1)]
                cs = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
                r.append(((b & 0xFF, b >> 8, a & 0xFF, a >> 8), len(cs), cs))
            out.append(r)
        return out

    @staticmethod
    def source(name):
        rd = lambda n: open(os.path.join(KDIR, n)).read().replace("#pragma once", "")  # noqa: E731
        return re.sub(r'#include "((?:dm|team|compute|score_exp)\.hpp)"', lambda m: rd(m[1]), rd(name))

    def write(self, prog, rows, want=None):
        ctrl, lst, last = self.control(prog["plan"], rows, want)
        for x, t in ((ctrl, prog["ctrl"]), (lst, prog["lst"])):
            h = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(h, t)
        return last

    def run(self, prog, rows, want=None):
        last = self.write(prog, rows, want)
        self.launch(prog)
        return last

    @staticmethod
    def launch(prog):
        for io, mpd in prog["ops"]:
            ttnn.generic_op(io, mpd)

    # ---- serving
    def warmup(self, trace: bool):
        """runs (False) or captures (True) every bucket with an empty call: no KV block and not `last` is written"""
        for r, prog in self.progs.items():
            if r not in self.compiled:
                self.run(prog, [])
                self.compiled.add(r)
        ttnn.synchronize_device(self.mesh)
        if trace:
            for r, prog in self.progs.items():
                if r not in self.traces:
                    t = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                    self.launch(prog)
                    ttnn.end_trace_capture(self.mesh, t, cq_id=0)
                    self.traces[r] = t

    def submit(self, rows, want=None):
        """Queue one chunk without waiting. rows: [(tokens of [start, end), start, physical blocks by position / 128)],
        start a multiple of 128, together at most max_tokens after rounding every row up to 128. The hidden state of
        its last token (fp32, before the final norm) of every row in `want` ({row: page}, or one row for page 0) goes to that page of `last`."""
        need = sum(-(-len(t) // 128) for t, _, _ in rows)
        r = next((b for b in self.BUCKETS if b[0] * b[1] >= need), None)
        assert rows and r is not None, f"{need * 128} tokens after rounding, the largest bucket has {self.max_tokens}"
        if r in self.traces:
            self.write(self.progs[r], rows, want)
            ttnn.execute_trace(self.mesh, self.traces[r], cq_id=0, blocking=False)
        else:
            self.run(self.progs[r], rows, want)


def print_profile(pf, chips=(0,)):
    """stage boundaries stamped by dm.cpp (PROF): us from the program's first stamp, median and latest over the 104 cores"""
    for chip in chips:
        d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[chip]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
        d = d[d[:, 16] > 0]  # the matmul cores (word 16: number of stamps), whatever the shard order
        n = int(d[0, 16])
        assert len(d) == 104 and (d[:, 16] == n).all(), (len(d), n)
        t = d[:, 256 : 256 + 2 * n].reshape(104, n, 2)
        t0 = t[:, 0, 1].min()
        if os.environ.get("PF_HOPS"):  # with PF_DBG=16: every hop of the first ring
            torch.save(t, os.environ["PF_HOPS"])
        prev = 0.0
        for i in range(n):
            u = (t[:, i, 1] - t0).float() / 1350
            print(f"  ts {int(t[0, i, 0]):2d}: median {u.median():8.2f} max {u.max():8.2f}  step {u.median() - prev:7.2f}")
            prev = u.median()
