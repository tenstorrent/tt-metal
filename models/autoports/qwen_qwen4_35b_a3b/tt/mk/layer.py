# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Whole decode layers as ONE fused program per chip (MkBuilder over the 1x4 mesh), assembled from the stage modules:

  GDN layer:  attn GR read -> in_proj -> GDN -> out_proj (FarMatvec) -> all-reduce -> attn GR write
              -> mlp GR read -> MoE (router -> top-k -> experts + shared -> all-reduce) -> mlp GR write

    lw = GdnLayerWeights.load(ck, L)                     # host tensors (per-chip slices)
    st = GdnLayerState.from_cache(mesh, gdn, cache, B)    # device-resident conv / recurrent state
    h = build_gdn_layer(mesh, lw, B, stream, st)          # -> h.prog (MkProgram), handles of the stages

The residual stream (GrStream) is persistent L1 on the glue cores and shared by every layer program of a step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

from . import gdn_ref as R
from .builder import TILE, Call, MkBuilder, Stage
from .far_stage import DEFAULT_LANES, ArOut, FabricAllReduceStage, FarMatvec
from .gdn_layout import in_proj_perm
from .gdn_stage import GdnMk, GdnStage, gdn_input
from .gr_stage import GrStream, GrWeights, add_gr_read, add_gr_write
from .matvec import Matvec, OutL1, XFeed
from .moe_stage import MoeWeights, add_moe

PRODUCER = (4, 4)  # the GDN in/out buffers and the o feed
PROJ_FID = "hifi4"


def free_cores(b: MkBuilder, exclude=()):
    """worker cores not in the reader rectangles, any role, or exclude (column-major: x then y)"""
    used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs} | {tuple(c) for c in exclude}
    gx, gy = b.grid
    return [(x, y) for x in range(gx) for y in range(gy) if (x, y) not in used]


def gdn_chip_channels(c: int) -> torch.Tensor:
    """conv channels (q | k | v) of chip c in the 8192-channel conv state"""
    return torch.cat([torch.arange(512 * c, 512 * c + 512), torch.arange(2048 + 512 * c, 2048 + 512 * c + 512),
                      torch.arange(4096 + 1024 * c, 4096 + 1024 * c + 1024)])  # fmt: skip


@dataclass
class GdnLayerWeights:
    L: int
    w_in: list  # per chip [2048, 3088]
    w_out: list  # per chip [1024, 2048]
    params: list  # per chip gdn_ref.chip_slice
    gr_attn: GrWeights
    gr_mlp: GrWeights
    moe: MoeWeights

    @staticmethod
    def load(ck, L: int) -> "GdnLayerWeights":
        p = f"layers.{L}.linear_attn."
        qkv, z = ck.text(p + "in_proj_qkv.weight"), ck.text(p + "in_proj_z.weight")
        a, bb, o = ck.text(p + "in_proj_a.weight"), ck.text(p + "in_proj_b.weight"), ck.text(p + "out_proj.weight")
        w_in, w_out = [], []
        for c in range(4):
            rows = torch.cat([qkv[512 * c : 512 * c + 512], qkv[2048 + 512 * c : 2048 + 512 * c + 512],
                              qkv[4096 + 1024 * c : 4096 + 1024 * c + 1024], z[1024 * c : 1024 * c + 1024],
                              a[8 * c : 8 * c + 8], bb[8 * c : 8 * c + 8]])  # fmt: skip
            # columns permuted (gdn_layout.in_proj_perm): the GDN reader DMAs the fp32 in_proj rows straight into
            # its VEC tile (GdnMk in_perm, no scatter)
            w_in.append(rows.T[:, in_proj_perm()].contiguous())
            w_out.append(o[:, 1024 * c : 1024 * c + 1024].T.contiguous())
        layer = {n: ck.text(p + n) for n in ("conv1d.weight", "A_log", "dt_bias", "norm.weight")}
        return GdnLayerWeights(L, w_in, w_out, [R.chip_slice(layer, c) for c in range(4)],
                               GrWeights.from_checkpoint(ck, f"layers.{L}.attn_hyper_connection."),
                               GrWeights.from_checkpoint(ck, f"layers.{L}.mlp_hyper_connection."),
                               MoeWeights.from_checkpoint(ck, L))  # fmt: skip


@dataclass
class GdnLayerState:
    gdn: GdnStage
    rec_t: object
    s_t: object

    @staticmethod
    def from_cache(mesh, params, cache: dict, B: int) -> "GdnLayerState":
        """cache: cache_after_prefill layer dict (gdn.conv_state [8192, 4], gdn.rec_state [32, 128, 128]) of one user,
        replicated to B users"""
        gdn = GdnStage(mesh, params)
        conv = torch.stack([cache["gdn.conv_state"][gdn_chip_channels(c), 1:4] for c in range(4)])
        S = torch.stack([cache["gdn.rec_state"][8 * c : 8 * c + 8] for c in range(4)])
        rec_t, s_t = gdn.make_state(conv[:, None].expand(-1, B, -1, -1).contiguous(),
                                    S[:, None].expand(-1, B, -1, -1, -1).contiguous())  # fmt: skip
        return GdnLayerState(gdn, rec_t, s_t)


class ArenaView:
    """a pooled L1 scratch tensor carved out of an L1Arena at a byte offset: the stages see a sharded L1 tensor
    (buffer_address, dtype, shape, memory_config; a CB bound to it is placed with cb_descriptor_from_sharded_tensor's
    address_offset into the arena), the program's io holds the arena tensor itself (MkBuilder.build wrapped in
    use_l1_pool)"""

    def __init__(self, arena, off: int, cores, shard_shape, dtype: str, tile_rows, layout):
        from .builder import DTYPES

        self.arena, self.off, self.cores = arena, off, [tuple(c) for c in cores]
        self.shard_shape, self.qdtype, self.tile_rows = [int(v) for v in shard_shape], dtype, tile_rows
        self.layout = layout or (ttnn.ROW_MAJOR_LAYOUT if dtype == "u32" else ttnn.TILE_LAYOUT)
        self.dtype = DTYPES[dtype]
        self.shape = self.padded_shape = ttnn.Shape([len(self.cores) * self.shard_shape[0], self.shard_shape[1]])

    def buffer_address(self) -> int:
        return self.arena.address() + self.off

    def memory_config(self):
        # one range per core in the given order, as MkBuilder.l1_sharded (shard i on cores[i]; merged rectangles
        # would reorder the shards: the readback put another core's shard first)
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in self.cores])
        spec = ttnn.ShardSpec(grid, list(self.shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)

    def is_sharded(self) -> bool:
        return True

    def page_bytes(self) -> int:
        from .builder import tile_bytes

        if self.layout == ttnn.TILE_LAYOUT:
            return tile_bytes(self.qdtype, self.tile_rows or TILE)
        return -(-self.shard_shape[1] * {"bf16": 2}.get(self.qdtype, 4) // 16) * 16  # rows (16 B aligned)

    def shard_bytes(self) -> int:
        if self.layout == ttnn.TILE_LAYOUT:  # whole tiles (a shard of fewer rows than the tile is padded to one)
            tr = self.tile_rows or TILE
            return self.page_bytes() * -(-self.shard_shape[0] // tr) * -(-self.shard_shape[1] // TILE)
        return self.page_bytes() * self.shard_shape[0]

    def materialize(self):
        """a real sharded L1 tensor of this view's spec holding a copy of its bytes (debug / test readback:
        ttnn.get_device_tensors / ttnn.to_torch of an ArenaView go through it)"""
        from .builder import DTYPES

        mesh = self.arena.mesh
        kw = {}
        if self.layout == ttnn.TILE_LAYOUT and self.tile_rows is not None:
            kw["tile"] = ttnn.Tile([self.tile_rows, TILE])
        host = torch.zeros([len(self.cores) * self.shard_shape[0], self.shard_shape[1]],
                           dtype=torch.int32 if self.qdtype == "u32" else torch.float32)  # fmt: skip
        h = ttnn.from_torch(host, dtype=DTYPES[self.qdtype], layout=self.layout,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)  # fmt: skip
        real = ttnn.to_device(h, mesh, memory_config=self.memory_config())
        xp = ttnn._ttnn.multi_device.experimental
        src, dst, n = self.buffer_address(), int(real.buffer_address()), self.shard_bytes()
        rows, cols = int(mesh.shape[0]), int(mesh.shape[1])
        for r in range(rows):
            for c in range(cols):
                coord = ttnn.MeshCoordinate(r, c)
                for x, y in self.cores:
                    words = xp.read_core_l1(mesh, ttnn.CoreCoord(x, y), src, n, coord)
                    xp.write_core_l1(mesh, ttnn.CoreCoord(x, y), dst, list(words), coord)
        return real

    def __getattr__(self, name):
        raise AttributeError(f"ArenaView (an L1 arena slice, QMK_ARENA) has no {name!r}: not a full ttnn tensor")


class L1Arena:
    """one lockstep L1 tensor (u32, one [1, W] shard on every worker core) that every program's large per-step scratch
    shares by byte offset: program p's n-th scratch tensor > 4 KB per shard sits at the sum of its earlier ones' sizes,
    so the arena is max over programs of their scratch bytes (the signature-keyed shared pool keeps one tensor per
    distinct shape / core set: the sum over shapes). Programs of a stack run one after another, and per-step scratch
    holds nothing across programs. Pass 1 of build_programs measures (views address a placeholder, never run);
    allocate() (between the passes) makes the real tensor; pass 2 places the same offsets in it."""

    ALIGN = 64

    def __init__(self, mesh):
        self.mesh, self.size, self.t, self._ph = mesh, 0, None, None
        self.progs: dict = {}  # id(builder) -> [(offset, bytes, ncores, shard, dtype)] (QMK_ARENA_MAP)
        # only tensors this large (bytes per shard) go in: the big activation buffers; the smaller pooled ones (top-k
        # lists, flags, inboxes) stay signature-keyed, as some stages may count on what the same stage left there
        self.min_bytes = int(os.environ.get("QMK_ARENA_MIN", 16384))
        # QMK_ARENA_INCLUDE="u32:1x1280,fp32:32x288": these shard shapes go in regardless of size (bisecting which
        # pooled scratch must not share bytes with other programs); QMK_ARENA_MAP lists the candidates
        inc = os.environ.get("QMK_ARENA_INCLUDE", "")
        self.include = {tuple(x.split(":")) for x in inc.split(",") if x}
        self.small: dict = {}  # (dtype, "RxC") -> ncores of pooled tensors > 4 KB kept out (QMK_ARENA_MAP)

    def takes(self, shard_shape, dtype, nbytes: int, ncores: int) -> bool:
        key = (dtype, "x".join(str(int(v)) for v in shard_shape))
        if key in self.include or nbytes >= self.min_bytes:
            return True
        if nbytes > 4096:
            self.small.setdefault(key, set()).add(ncores)
        return False

    def _grid(self):
        g = self.mesh.compute_with_storage_grid_size()
        return [(x, y) for y in range(g.y) for x in range(g.x)]

    def _tensor(self, words: int):
        from .builder import crs

        cores = self._grid()
        spec = ttnn.ShardSpec(crs(cores), [1, words], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        h = ttnn.from_torch(torch.zeros([len(cores), words], dtype=torch.int32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        return ttnn.to_device(h, self.mesh, memory_config=mc)

    def base(self):
        """the tensor programs hold (pass 1: a placeholder)"""
        if self.t is not None:
            return self.t
        if self._ph is None:
            self._ph = self._tensor(16)
        return self._ph

    def address(self) -> int:
        return int(self.base().buffer_address())

    def view(self, cursor: int, cores, shard_shape, dtype, tile_rows, layout):
        v = ArenaView(self, cursor, cores, shard_shape, dtype, tile_rows, layout)
        end = cursor + -(-v.shard_bytes() // self.ALIGN) * self.ALIGN  # the real tensor's bytes per core (padded)
        if self.t is not None and end > self.size:
            raise ValueError(f"L1 arena: a pass-2 program needs {end} B, the arena is {self.size} B (pass 1 differs)")
        self.size = max(self.size, end)
        return v, end

    def allocate(self):
        """between the passes: the real arena (lowest lockstep L1 tensor: allocated after pass 1's pools)"""
        if self._ph is not None:
            ttnn.deallocate(self._ph)
            self._ph = None
        if self.size and self.t is None:
            self.t = self._tensor(self.size // 4)


_ORIG_CBD = ttnn.cb_descriptor_from_sharded_tensor


def _cb_descriptor_from_sharded_tensor(cb_index, tensor, *args, **kw):
    """ttnn.cb_descriptor_from_sharded_tensor, also for an ArenaView (its slice of the arena: offset, size, cores,
    format)"""
    if not isinstance(tensor, ArenaView):
        return _ORIG_CBD(cb_index, tensor, *args, **kw)
    from .builder import crs

    a = tensor.arena
    nbytes = tensor.shard_bytes()
    if a.t is not None:  # pass 2: the slice
        d = _ORIG_CBD(cb_index, a.t, address_offset=tensor.off, total_size=nbytes, core_ranges=crs(tensor.cores))
    else:  # pass 1 (never run): the placeholder, whole
        d = _ORIG_CBD(cb_index, a.base(), core_ranges=crs(tensor.cores))
    fmt = ttnn.CBFormatDescriptor(buffer_index=cb_index, data_format=tensor.dtype, page_size=tensor.page_bytes())
    if tensor.layout == ttnn.TILE_LAYOUT and (tensor.tile_rows or TILE) != TILE:
        fmt.tile = ttnn.TileDescriptor(ttnn.Tile([tensor.tile_rows, TILE]))
    d.format_descriptors = [fmt]
    return d


ttnn.cb_descriptor_from_sharded_tensor = _cb_descriptor_from_sharded_tensor
_ORIG_GDT, _ORIG_TO_TORCH = ttnn.get_device_tensors, ttnn.to_torch


def _get_device_tensors(t, *a, **kw):
    return _ORIG_GDT(t.materialize() if isinstance(t, ArenaView) else t, *a, **kw)


def _to_torch(t, *a, **kw):
    return _ORIG_TO_TORCH(t.materialize() if isinstance(t, ArenaView) else t, *a, **kw)


ttnn.get_device_tensors, ttnn.to_torch = _get_device_tensors, _to_torch  # readback of an ArenaView (debug / tests)


class arena_exempt:
    """with arena_exempt(b[, on]): b.l1_sharded(...) -- that tensor stays out of the L1 arena (signature-keyed pool
    instead), e.g. one the host reads every step (ArenaView readback is a slow per-core copy). Costs its bytes on
    every core on top of the arena (lockstep)."""

    def __init__(self, b: MkBuilder, on: bool = True):
        self.b, self.on = b, on

    def __enter__(self):
        if self.on:
            self.b.state["arena_off"] = self.b.state.get("arena_off", 0) + 1
        return self

    def __exit__(self, *exc):
        if self.on:
            self.b.state["arena_off"] -= 1
        return False


def use_l1_pool(b: MkBuilder, pool: dict | None, extra=None):
    """layer programs run back to back, so their L1 scratch tensors (lockstep allocations: each would take its bytes on
    every core) can be shared: the n-th b.l1_sharded of this builder reuses pool[(n, signature)] when a program of the
    same shape allocated it before. Call right after MkBuilder(); pool: one dict per layer kind (None: no sharing).
    extra: callable -> L1 tensors of OTHER live programs; they join b.extra_tensors before the build, so the static CB
    region (weight rings) is fitted below them too (see build_programs)."""
    if extra is not None:

        def add_extra(bb):
            have = {id(t) for t in bb.extra_tensors}
            bb.extra_tensors += [t for t in extra() if id(t) not in have]

        b.state.setdefault("pre_build", []).append(add_extra)
    if pool is None:
        return
    orig = b.l1_sharded
    n = [0]
    # pool["__shared__"] (optional): one dict for every program kind; tensors > 4 KB per shard (per-step scratch, never
    # state that persists across steps) go there, keyed by signature + occurrence in this program, so programs of
    # different kinds share them too (they run one after another)
    shared = pool.get("__shared__")
    # pool["__arena__"] (optional, L1Arena): those tensors > 4 KB are slices of one arena instead, at byte offsets
    arena = pool.get("__arena__")
    occ: dict = {}
    cursor = [0]
    if arena is not None:
        orig_build = b.build

        def build():
            prog = orig_build()
            io, seen = [], set()
            for t in prog.io:
                t = t.arena.base() if isinstance(t, ArenaView) else t
                if id(t) not in seen:
                    seen.add(id(t))
                    io.append(t)
            prog.io = io
            return prog

        b.build = build

    def l1_sharded(cores, shard_shape, dtype, tile_rows=None, layout=None):
        sig = (tuple(tuple(int(v) for v in c) for c in cores), tuple(shard_shape), dtype, tile_rows, str(layout))
        nbytes = {"bf16": 2, "bf8": 1}.get(dtype, 4)
        for v in shard_shape:
            nbytes *= int(v)
        if arena is not None and not b.state.get("arena_off") and arena.takes(shard_shape, dtype, nbytes, len(cores)):
            t, end = arena.view(cursor[0], cores, shard_shape, dtype, tile_rows, layout)
            arena.progs.setdefault(id(b), []).append((cursor[0], end - cursor[0], len(cores), list(shard_shape), dtype))
            cursor[0] = end
            n[0] += 1
            b.extra_tensors.append(t)
            return t
        if shared is not None and nbytes > 4096:
            occ[sig] = occ.get(sig, -1) + 1
            dpool, key = shared, (occ[sig],) + sig
        else:
            dpool, key = pool, (n[0],) + sig
        n[0] += 1
        t = dpool.get(key)
        if t is None:
            t = dpool[key] = orig(cores, shard_shape, dtype, tile_rows=tile_rows, layout=layout)
        else:
            b.extra_tensors.append(t)
        return t

    b.l1_sharded = l1_sharded


def l1_tensors(h: LayerHandle) -> list:
    """the L1 tensors a built program uses"""
    out = []
    for t in h.prog.io:
        try:
            if t.memory_config().buffer_type == ttnn.BufferType.L1:
                out.append(t)
        except Exception:  # noqa: BLE001  (not a device tensor)
            pass
    return out


def build_programs(fns: list, between=None) -> list:
    """Build programs that will all stay alive (a decode stack, or layer 1's PLE + layer programs). The builder fits
    each program's static CBs below ITS OWN lowest L1 tensor, but L1 tensors allocated later (by later programs) sit
    lower (lockstep allocator, top down) and would clash. So: pass 1 builds every program once and drops it (this
    fills the L1 pools: fns must use l1_pool), pass 2 builds them again; each sees the L1 tensors of the programs
    built before it (l1_extra), and allocates nothing new (pooled). fns: callables f(l1_extra) -> LayerHandle."""
    import gc

    for f in fns:
        f(lambda: [])
    gc.collect()
    if between is not None:  # e.g. L1Arena.allocate
        between()
    seen, out = [], []
    for f in fns:
        h = f(lambda: list(seen))
        seen += l1_tensors(h)
        out.append(h)
    # (a clash left anyway is caught by tt-metal at the first launch: static CBs vs L1 buffers)
    return out


def dense_marks(b: MkBuilder) -> dict:
    """probe mark slots (32 per RISC, qmk::mark(i & 31)) by stage, densely over the stages that have calls (a layer
    program has > 32 stages, the stage index would wrap): wraps each stage's calls() to set MARK. Returns
    {stage index: slot}, filled at build."""
    slots: dict = {}

    def wrap(s, orig):
        def calls(bb):
            cl = orig(bb)
            if cl:
                if len(slots) >= 32:
                    raise ValueError("more than 32 stages with calls: probe marks would collide")
                slots[s.index] = len(slots)
                for c in cl:
                    c.consts = dict(c.consts, MARK=slots[s.index])
            return cl

        return calls

    for s in b.stages:
        s.calls = wrap(s, s.calls)
    return slots


class LayerHandle:
    """the built program and its stages / buffers"""

    ple = None  # layer 1: the add_ple handle
    pre = None  # layer 1: the PLE program (runs before prog)


def gr_cores(b: MkBuilder, B: int):
    lanes = [tuple(l) for l in DEFAULT_LANES]
    return free_cores(b, [PRODUCER] + lanes)


def _add_ple(b: MkBuilder, stream: GrStream, ple: dict):
    from .ple_stage import add_ple

    lanes = [tuple(l) for l in DEFAULT_LANES]
    nw, nc = ple.get("nw", 32), ple.get("ncores", 4)
    wk = free_cores(b, [PRODUCER] + lanes)
    if len(wk) < nw + nc and b.readers.rpb >= 4 and "nw" not in ple:
        nw = 16  # rpb 4 leaves 27 free cores; the default sfpu glue does not use the workers (only NW in 16/32/64)
    if len(wk) < nw + nc:
        raise ValueError(f"PLE: {len(wk)} free cores, needs {nw} workers + {nc} cores")
    assert wk[: len(stream.cores)] == [tuple(c) for c in stream.cores], "the stream cores lead the PLE workers"
    return add_ple(b, ple["table"], ple["state"], PRODUCER, wk[nw : nw + nc], wk[:nw], stream, ple["w"],
                   wdtype=ple.get("wdtype", "bf8"), ring_tiles=ple.get("ring_tiles"),
                   chain=ple.get("chain", 0))  # fmt: skip


def build_ple_program(mesh, B: int, stream: GrStream, ple: dict, *, probe=True, tiny: bool = False,
                      l1_pool: dict | None = None, l1_extra=None) -> LayerHandle:  # fmt: skip
    """layer 1's PLE (r += PLE out) as its own program, run right before the layer-1 GDN program: in one program
    with the layer the reader cores' kernel text (every matvec instance of the layer + the 3 PLE matvecs) exceeds
    the kernel config buffer (+7.5 KB). ple: as build_gdn_layer. h.ple = the add_ple handle."""
    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    use_l1_pool(b, l1_pool, l1_extra)
    h.ple = _add_ple(b, stream, ple)
    h.b = b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()
    return h


def build_head_program(mesh, B: int, stream: GrStream, state, lw, *, probe=True, tiny: bool = False,
                       l1_pool: dict | None = None, l1_extra=None, wdtype: str = "bf8"):  # fmt: skip
    """the head (head_stage.add_head: final mixer -> LM head -> top-k -> sample -> next embedding into the stream) as the
    step's last program. lw: weight_cache.load_layer(mesh, dir, "head", batch=B) (call inside lw.inject()); state:
    head_stage.DecodeState. hd cores: the free cores after the stream's glue cores. h.hd = the Head handle."""
    from .head_stage import add_head

    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    use_l1_pool(b, l1_pool, l1_extra)
    lanes = [tuple(l) for l in DEFAULT_LANES]
    glue = {tuple(c) for c in stream.cores}
    cores = [c for c in free_cores(b, [PRODUCER] + lanes) if c not in glue]
    h.hd = add_head(b, stream, lw.weights.gr("mix"), lw.weights.lm_head, PRODUCER, cores, state, lw["emb"],
                    wdtype=wdtype)  # fmt: skip
    h.b = b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()
    return h


class PosSync(Stage):
    """the step's QSA positions from the head's decode state rows (kernels/stages/pos_sync.hpp): one BRISC on `core`
    copies word S_POS of every slot's DecodeState row into the QSA "pos" tensor (one device position source: the head
    advances S_POS, every QSA layer reads "pos"; the host writes nothing per step)"""

    headers = ("stages/pos_sync.hpp",)

    def __init__(self, core, decode_t, pos_t):
        self.name, self.core, self.dec, self.pos = "pos_sync", tuple(core), decode_t, pos_t

    def setup(self, b):
        b.role("pos", [self.core])
        self.scr = b.cb("pos_scr", [self.core], "u32", 1, page_bytes=32 * 64 + 128 + 64)

    def tensors(self):
        return [self.dec, self.pos]

    def calls(self, b):
        from .head_stage import STATE_WORDS

        args = [self.dec.buffer_address(), self.pos.buffer_address()]
        ct = list(ttnn.TensorAccessorArgs(self.dec).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(self.pos).get_compile_time_args())
        c = dict(B=b.batch, ROW_B=4 * STATE_WORDS, S_POS=1, SCR=self.scr)
        return [Call("pos", "br", "pos_sync", c, rt=lambda chip, core: list(args), ct=ct)]


def build_pos_program(mesh, B: int, decode_t, pos_t, *, probe=False, tiny: bool = False, l1_pool=None, l1_extra=None):
    """the step's first program: PosSync on one free core (layer.PosSync)"""
    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    use_l1_pool(b, l1_pool, l1_extra)
    lanes = [tuple(l) for l in DEFAULT_LANES]
    core = free_cores(b, [PRODUCER] + lanes)[-1]
    b.add(PosSync(core, decode_t, pos_t))
    h.b = b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()
    return h


def build_gdn_layer(mesh, lw: GdnLayerWeights, B: int, stream: GrStream, st: GdnLayerState, *, wdtype="bf8",
                    xp_wdtype="bf8", moe_ids=None, probe=True, gdn_cores: int | None = None,
                    n_router: int = 8, tiny: bool = False, l1_pool: dict | None = None,
                    ple: dict | None = None, l1_extra=None, pos_t=None, chain: int = 1,
                    sel_t=None) -> LayerHandle:  # fmt: skip
    """one program: the whole GDN decode layer (module docstring). stream: the persistent GrStream (its cores must be
    the first glue cores of gr_cores()). moe_ids: stored routed experts (default all 256). ple (layer 1): dict(table=
    PleTable, state=DecodeState, w=PleWeights[, nw=32, ncores=4]): the PLE stage first (r += PLE out), the attention
    GR read waits for it; h.ple = the add_ple handle (DeviceState.apply_ple(h.ple) loads its conv ring). NOTE: does not
    fit the kernel config buffer today (reader text); use build_ple_program + build_gdn_layer(ple=None)."""
    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    use_l1_pool(b, l1_pool, l1_extra)
    tr = b.tr
    lanes = [tuple(l) for l in DEFAULT_LANES]
    wait = None
    h.ple = None
    if ple is not None:
        h.ple = _add_ple(b, stream, ple)
        wait = (h.ple.done_key, h.ple.done_target)
    # ---- attention half
    rd_a = add_gr_read(b, "attn", stream, lw.gr_attn, fidelity=PROJ_FID, wait=wait)
    in_dt = "fp32"  # in_perm: fp32 rows, columns permuted (GdnLayerWeights.load), DMA'd straight into the VEC tile
    out_buf = b.l1_sharded([PRODUCER], [tr, 1024], "bf16", tile_rows=tr)
    # GDN also takes the reader rectangles' idle cores (no role yet: B 8 GDN 53.7 -> 37.0 us, one item per core).
    # pos_t (int32 [1, 32], DeviceState.shared_pos): slots at -1 keep their GDN state (idle slots)
    # the MoE router's cores reserved first (as guest roles on GDN cores the router's output is wrong: moe y inf,
    # 30ba63c6a5b; reported to the builder)
    guest = bool(os.environ.get("QMK_GUEST_ROUTER"))  # debug: the router as guest roles on GDN cores
    rcores = [] if guest else free_cores(b, [PRODUCER] + lanes)[:n_router]
    avail = free_cores(b, [PRODUCER] + lanes + rcores) + b.rect_idle_cores([PRODUCER] + lanes + rcores)
    if gdn_cores is not None:
        avail = avail[:gdn_cores]
    # the in_proj output split over the first H GDN cores (GdnMk IN_MODE 2, c28db01adf2): no single-holder read hotspot
    # (B 1: GDN end 17.5 -> 10.8 us after in_proj), 13-tile shards instead of 97 tiles on PRODUCER (L1 at B 8: 99 KB
    # lockstep -> 13 KB). QMK_GDN_HOLDERS = 0: the PRODUCER in_buf
    nh = int(os.environ.get("QMK_GDN_HOLDERS", 8))
    if nh > 0:
        in_buf, o_in = gdn_input(b, avail[:nh], in_dt)
        hold = list(o_in.cores)
        in_core = hold
    else:
        in_buf = b.l1_sharded([PRODUCER], [tr, 97 * TILE], in_dt, tile_rows=tr)
        o_in = OutL1([PRODUCER], in_buf, "gdn_in")
        in_core = PRODUCER
    h.mv_in = b.add(Matvec("in_proj", lw.w_in, rd_a.xfeed, wdtype=wdtype, out_dtype=in_dt, out=o_in,
                           fidelity=PROJ_FID))  # fmt: skip
    in_target = o_in.targets[hold[0] if nh > 0 else PRODUCER]  # set by the matvec's setup
    h.gdn = b.add(GdnMk(st.gdn, avail, rec_t=st.rec_t, s_t=st.s_t, in_buf=in_buf, in_core=in_core, in_key="gdn_in",
                        in_target=in_target, out_buf=out_buf, out_core=PRODUCER, out_key="gdn_out",
                        in_perm=True, pos_t=pos_t, chain=chain, sel_t=sel_t))  # fmt: skip
    if nh > 0:
        assert set(hold) <= {tuple(int(v) for v in c) for c in h.gdn.cores}, "the GDN input holders must be GDN cores"
    if guest:
        rcores = [c for c in h.gdn.cores if c != PRODUCER][:n_router]
        for c in rcores:
            b.guest_of[f"prod_{c[0]}_{c[1]}"] = h.gdn.role_name

    xo = b.add(XFeed("o", PRODUCER, 1024, buf=out_buf, in_key="gdn_out", in_target=h.gdn.out_target))
    h.in_buf, h.out_buf = in_buf, out_buf
    _finish_layer(b, h, lw, stream, rd_a, xo, wdtype=wdtype, xp_wdtype=xp_wdtype, moe_ids=moe_ids, n_router=n_router,
                  router_cores=rcores)  # fmt: skip
    return h


def _finish_layer(b: MkBuilder, h: LayerHandle, lw, stream: GrStream, rd_a, xo, *, wdtype, xp_wdtype, moe_ids,
                  n_router, router_cores=None):  # fmt: skip
    """shared tail of a layer program: o feed xo -> out_proj (FarMatvec, w = lw.w_out) -> all-reduce -> attn GR write
    -> mlp GR read -> MoE -> mlp GR write; then builds h.prog"""
    lanes = [tuple(l) for l in DEFAULT_LANES]
    brows = b.batch if b.batch <= 16 else 32
    vbytes = 64 * brows if brows < 32 else 2048
    h.ybuf_a = b.l1_sharded(stream.cores, [1, 64 * vbytes // 4], "u32")
    # each glue core reads only its own T column tiles of the result (gr_write_br), so the lanes send it only those
    # (B 32 layer 505 -> 426 us, B 8 211 -> 205 us; tie gate B 8 / 16 identical). QMK_AR_SLICE=0: all 64 tiles to every
    # glue core (B 32: 32 x 128 KB of lane writes per AR)
    sl = stream.lay.T if not stream.sharded and os.environ.get("QMK_AR_SLICE", "1") == "1" else 0
    h.ar_a = FabricAllReduceStage("ar_attn", ArOut(list(stream.cores), h.ybuf_a, sem_key="gr_y", slice_t=sl))
    h.mv_out = b.add(FarMatvec("out_proj", lw.w_out, xo, h.ar_a, wdtype=wdtype, fidelity=PROJ_FID))
    b.add(h.ar_a)
    h.wr_a = add_gr_write(b, rd_a, ar_out=h.ar_a.out)
    # ---- MoE half
    rd_m = add_gr_read(b, "mlp", stream, lw.gr_mlp, fidelity=PROJ_FID)
    rcores = router_cores if router_cores is not None else free_cores(b, [PRODUCER] + lanes)[:n_router]
    # core counts taken from what is left over must reach their minimum (a short list would silently change the layout)
    if len(rcores) != n_router:
        raise ValueError(f"B={b.batch}: the MoE router got {len(rcores)} cores, needs {n_router}")
    # the MoE all-reduce result lands in the attention one's buffer (QMK_SPLIT_YBUF=1: its own): the lanes write the
    # REDUCED result, which needs this chip's own MoE partial, so it cannot land before this chip's attention GR write
    # has read ybuf_a (the same reuse as layer L+1's attention result over layer L's, via the L1 pool); B 32: -128 KB
    if os.environ.get("QMK_SPLIT_YBUF"):
        h.ybuf_m = b.l1_sharded(stream.cores, [1, 64 * vbytes // 4], "u32")
    else:
        h.ybuf_m = h.ybuf_a
    # both all-reduces count on one glue-core semaphore (cumulative targets: the attention write waits for L, the MLP
    # write for 2 L): the glue cores are short of semaphore ids (layer 1: + the PLE glue)
    h.moe = add_moe(b, lw.moe, rd_m.xfeed, ArOut(list(stream.cores), h.ybuf_m, sem_key="gr_y", slice_t=sl),
                    router_cores=rcores, xp_wdtype=xp_wdtype, ids_stored=moe_ids)  # fmt: skip
    h.wr_m = add_gr_write(b, rd_m, ar_out=h.moe.ar.out)
    h.rd_a, h.rd_m, h.b = rd_a, rd_m, b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()


# ---------------------------------------------------------------------------------------------------------------------
# QSA layer
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class QsaLayerWeights:
    L: int
    w_in: list  # per chip [2048, 3200]: q|gate of q heads 4c..4c+3, k, v of KV head c // 2, indexer q (4 x 128) | k
    w_out: list  # per chip [1024, 2048] (o_proj input columns of the chip's heads)
    norms: object  # qsa_ref.Weights (per chip identical except nothing: q/k norms are shared by every head)
    gr_attn: GrWeights
    gr_mlp: GrWeights
    moe: MoeWeights

    @staticmethod
    def load(ck, L: int) -> "QsaLayerWeights":
        from . import qsa_ref as Q

        p = f"layers.{L}.self_attn."
        q, k, v = ck.text(p + "q_proj.weight"), ck.text(p + "k_proj.weight"), ck.text(p + "v_proj.weight")
        iqk, o = ck.text(p + "indexer.index_qk_proj.weight"), ck.text(p + "o_proj.weight")
        w_in, w_out = [], []
        for c in range(4):
            kv = 256 * (c // 2)
            rows = torch.cat([q[2048 * c : 2048 * c + 2048], k[kv : kv + 256], v[kv : kv + 256], iqk])
            assert rows.shape[0] == Q.XW
            w_in.append(rows.T.contiguous())
            w_out.append(o[:, 1024 * c : 1024 * c + 1024].T.contiguous())
        norms = Q.Weights(*(ck.text(p + n) for n in ("q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight",
                                                    "indexer.k_layernorm.weight")))  # fmt: skip
        return QsaLayerWeights(L, w_in, w_out, norms,
                               GrWeights.from_checkpoint(ck, f"layers.{L}.attn_hyper_connection."),
                               GrWeights.from_checkpoint(ck, f"layers.{L}.mlp_hyper_connection."),
                               MoeWeights.from_checkpoint(ck, L))  # fmt: skip


def build_qsa_layer(mesh, lw: QsaLayerWeights, B: int, stream: GrStream, qsa_t: dict, *, num_blocks: int,
                    max_blocks: int, max_pos: int, wdtype="bf8", xp_wdtype="bf8", moe_ids=None, probe=True,
                    qsa_cores: int | None = None, n_router: int = 8, tiny: bool = False,
                    l1_pool: dict | None = None, l1_extra=None, chain: int = 1) -> LayerHandle:  # fmt: skip
    """one program: the whole QSA decode layer: attn GR read -> qkv/indexer projection (fp32 out to the QSA stage's
    core 0 L1) -> QsaMk (x / out in L1) -> o feed -> out_proj -> all-reduce -> GR write -> mlp GR read -> MoE -> GR
    write. qsa_t: QsaStage.alloc tensors (paged caches, block table, positions, rope, constants) of this layer."""
    from . import qsa_ref as Q
    from .qsa_stage import XL1, QsaMk

    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    use_l1_pool(b, l1_pool, l1_extra)
    tr = b.tr
    lanes = [tuple(l) for l in DEFAULT_LANES]
    rd_a = add_gr_read(b, "attn", stream, lw.gr_attn, fidelity=PROJ_FID)
    avail = free_cores(b, [PRODUCER] + lanes)
    n = qsa_cores if qsa_cores is not None else max(0, min(64, len(avail) - n_router))
    cores = avail[:n]
    # the MoE router's cores chosen here, before QsaMk takes the reader rectangles' idle cores: the free cores after the
    # QSA's (the same cores _finish_layer took before); n >= 0 (a negative n would be avail[:n] = all but -n cores)
    rcores = avail[n : n + n_router]
    if os.environ.get("QMK_QSA_ROUTER_FIRST"):  # debug: the router on the first free cores (as GDN), QSA after them
        rcores, cores = avail[:n_router], avail[n_router : n_router + n]
    # B 32: the NG 32 glue leaves ~7 free cores; QsaMk then also takes the reader rectangles' idle cores (as GDN does;
    # the QSA owner's layer-cfg ran on 23 + 36 of them, same speed, PASS) up to QMK_QSA_MIN_CORES (23)
    # default 64 at 8 <= B <= 16 (mc64 / mc64_gate: rows bitwise, tie gate PASS, -6..-12% ms/step), 23 otherwise
    nmin = max(B, int(os.environ.get("QMK_QSA_MIN_CORES", 64 if 8 <= B <= 16 else 23)))  # QsaMk: >= 1 core per row
    # long context: more score cores when the tokens in flight (min(pool, B x max_pos)) exceed the compressed-key
    # tile-row limit on nmin cores (MAXTR per score core; B=1 on 23 cores ~688K tokens, 1M needs 64); B=1 >= 131072
    # always (faster). Default since the 1M gates (l1m_qsa64, l1m_dec1m); QMK_QSA_LONG_CORES=0 restores nmin
    if qsa_cores is None and os.environ.get("QMK_QSA_LONG_CORES", "1") == "1":
        from .qsa_stage import qsa_cores_for

        nmin = qsa_cores_for(B, min(num_blocks * 128, B * max_pos), nmin)
    if qsa_cores is None and len(cores) < nmin:
        cores = cores + b.rect_idle_cores([PRODUCER] + lanes + cores + rcores)[: nmin - len(cores)]
    # the hard minimum: QsaMk's one core per batch row (QMK_QSA_MIN_CORES is a wish: 64 = every core there is)
    need = qsa_cores if qsa_cores is not None else B
    if len(cores) < need:
        raise ValueError(f"B={B}: {len(cores)} QSA cores (free + rect idle), needs {need}")
    cores = cores[:64]
    # x split (XL1 ncores): the fp32 x [tr, 3200] over the first K QSA cores (100 tiles / K each, same address); the
    # lockstep L1 of x is 1/K (TR 32: 400 -> 20 KB per core)
    K = int(os.environ.get("QMK_QSA_XSPLIT", 0)) or (1 if tr <= 4 else 10 if tr <= 16 else 20)
    assert 100 % K == 0 and K <= len(cores), (K, len(cores))
    tpc = 100 // K
    if os.environ.get("QMK_VERBOSE", "1") != "0":
        print(f"[qsa layer] B={B} TR={tr}: {len(cores)} QSA cores, x split K={K}, router cores {len(rcores)}",
              flush=True)  # fmt: skip
    xbuf = b.l1_sharded(cores[:K], [tr, Q.XW // K], "fp32", tile_rows=tr)
    obuf = b.l1_sharded([PRODUCER], [tr, 1024], "bf16", tile_rows=tr)
    o_in = OutL1(cores[:K], xbuf, "qsa_x", dests=[(k * tpc, (k + 1) * tpc, False) for k in range(K)])
    h.x_split = K
    h.mv_in = b.add(Matvec("qkv_proj", lw.w_in, rd_a.xfeed, wdtype=wdtype, out_dtype="fp32", out=o_in,
                           fidelity=PROJ_FID))  # fmt: skip
    h.qsa = b.add(QsaMk("qsa", lw.norms, num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos, cores=cores,
                        x=XL1(cores[0], xbuf, tr, sem_key="qsa_x", target=lambda: o_in.targets[cores[0]], ncores=K),
                        out=XL1(PRODUCER, obuf, tr, sem_key="qsa_out"), tensors=qsa_t,
                        kc_pages=int(os.environ["QMK_QSA_KC"]) if os.environ.get("QMK_QSA_KC") else None,
                        chain=chain))  # fmt: skip
    xo = b.add(XFeed("o", PRODUCER, 1024, buf=obuf, in_key="qsa_out", in_target=h.qsa.out_target))
    h.xbuf, h.obuf = xbuf, obuf
    _finish_layer(b, h, lw, stream, rd_a, xo, wdtype=wdtype, xp_wdtype=xp_wdtype, moe_ids=moe_ids, n_router=n_router,
                  router_cores=rcores)  # fmt: skip
    return h
