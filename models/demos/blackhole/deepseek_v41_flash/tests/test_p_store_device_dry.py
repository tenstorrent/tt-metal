# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU dry run of tests/test_p_store_device.py::test_p_store: the device test's OWN function body (loaded fresh per arm from the
file, never edited), run on the CPU suite's fake ttnn, so its control flow is exercised before a device window is spent on it
(g1_ring NameError, g1_switch double bind, g1_rb2 UnboundLocalError, g1_switch2 'set_broadcast first').

What is real: the device test's body and helpers (``_D``, ``_run``, ``_dev``, ``_fp8_dev_bytes``, ``_slab_bytes``), rel7's
PagedPStore / KVCache / BlockKeyCache / KeyCache / KVView / KeyView / RingCarryLoader / SwitchHalos (tt/p_store.py, tt/p_views.py),
P's store_api / settings / resume, rel7's PagedKVPool host side (page allocators, phys_rows, ring_base), p_store.TraceGuard.
What is fake: ttnn (tests/test_p_store_cpu.FakeTTNN + the ops the body adds: trace capture / replay with an allocation tracker,
to_torch / get_device_tensors), the device kernels (the CPU suite's fakes), P's model (``DryModel``: a chunk publishes its latents /
keys to the store as P's compressor does, reads the store's views where P's attention / indexer do, keeps P's window ring and
snapshot bookkeeping, refuses a chunk whose window carry is not kept, freezes the settings at load like HOST_GLUE), P's CCL.

Two modes per arm: PSTORE_MODE=mock (the device test's G0m path: run B only) and PSTORE_MODE=device (every block: run A, the
rebuild warm-up arm, the ST-3 ring loads, the views, the rebuild at bind, the latency reps). In device mode the data are zeros, so
the body's data gates are meaningless and its final ``assert ok, res`` fails by construction: that one assertion is accepted, any
other exception is a control-flow failure. Data comparisons are not the point here (tests/test_p_store_cpu.py checks the data).

A copy of the device test can be checked before a run: PSTORE_DRY_SRC=<path to a candidate test_p_store_device.py>.

    cd models/demos/blackhole/deepseek_v41_flash/tests && PYTHONPATH=<tree> pytest --noconftest -q test_p_store_device_dry.py
"""

import importlib.util
import json
import os
import sys
import traceback
import types

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests import test_p_store_cpu as C

fk = C.fk  # (the CPU suite's fake-ttnn fixture: its fake kernels, store_api's active store reset)

_SRC_FILE = os.environ.get("PSTORE_DRY_SRC") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "test_p_store_device.py"
)
_PTT = "models.demos.deepseek_v41_flash_d_p.tt"
_ATT = _PTT + ".attention"
_SRC = {2: 2, 8: 2, 14: 2, 20: 1}  # P's KV source layers -> compression ratio (= p_store.SRC_RATIO)
_ENV_PREFIXES = ("PSTORE_", "PONE_", "DS41_", "P7_")


# ==================================================================================================== fake ttnn: what the body adds
class _DV:
    """One chip's tensor of a fake mesh tensor (ttnn.get_device_tensors), chip-linear r x cols + c."""

    def __init__(self, t, key):
        self.t, self.key = t, key

    @property
    def shape(self):
        return self.t.shape


class DryTTNN(C.FakeTTNN):
    """FakeTTNN plus the ops test_p_store's body calls. Rows 512 wide are carried as 8 values (as the CPU suite's fakes do), so
    ``from_torch`` of a 512-wide tensor keeps its first 8 columns and ``to_torch`` of such a tensor reads back zeros of the logical
    shape (the bytes are not compared here). The trace tracker: a buffer allocated after a capture ended and still alive is unsafe
    for that trace (TT_METAL_TRACE_ALLOC_TRACKING's query, p_store.TraceGuard); ``execute_trace`` refuses while one is alive.
    """

    class FabricConfig:
        FABRIC_1D_RING, FABRIC_2D_TORUS_XY = "fabric_1d_ring", "fabric_2d_torus_xy"

    noise = None  # (a torch.Generator: to_torch of a row tensor reads random values instead of zeros)

    def from_torch(self, x, dtype=None, layout=None, mesh_mapper=None, device=None, memory_config=None):
        t = super().from_torch(x, dtype, layout, mesh_mapper, device, memory_config)
        if dtype not in (self.uint32, self.int32) and int(t.shape[-1]) == 512:
            t.d = {k: v[..., :8].contiguous() for k, v in t.d.items()}
        return t

    def _like(self, t, fn):
        C._need(t)
        return self._dev(t.shape, {k: fn(k, v) for k, v in t.d.items()}, t.dtype, t.layout)

    def add(self, a, b, **kw):
        return self._like(a, lambda k, v: v + (b.d[k] if isinstance(b, C._T) else b))

    def multiply(self, a, b, **kw):
        return self._like(a, lambda k, v: v * (b.d[k] if isinstance(b, C._T) else b))

    def exp(self, a, **kw):
        return self._like(a, lambda k, v: v.exp())

    def clone(self, t, memory_config=None, **kw):
        return self._like(t, lambda k, v: v.clone())

    def synchronize_device(self, md, *a, **kw):
        self.calls.append(("sync",))

    # ---- trace capture / replay + the allocation tracker
    def begin_trace_capture(self, md, cq_id=0):
        tid = len(self._marks) + 1
        self._marks[tid] = None
        self._starts = getattr(self, "_starts", {})
        self._starts[tid] = C._Buf.n
        return tid

    def end_trace_capture(self, md, tid, cq_id=0):
        assert self._marks.get(tid, 0) is None, f"end_trace_capture({tid}) without its begin"
        self._marks[tid] = C._Buf.n

    def unsafe(self, tid):
        """buffers made after the capture and alive at a replay, when the capture FREED a buffer it made (an intermediate whose address a
        later buffer may take); a capture that keeps every buffer it made (store's rebuild traces, lever 1) leaves nothing to overwrite
        """
        mark = self._marks[tid]
        assert mark is not None, f"trace {tid} still capturing"
        start = getattr(self, "_starts", {}).get(tid, 0)
        if all(
            uid in self.live for uid in range(start + 1, mark + 1)
        ):  # (membership tests only: no iteration of the live dict)
            return {}
        live = list(
            self.live.items()
        )  # (a snapshot: test_p_store_rebuild_load's load thread replays while the main thread allocates)
        return {uid: f"{t.dtype} {list(t.shape)}" for uid, t in live if uid > mark and t.buf.alive}

    def release_trace(self, md, tid):
        assert self._marks.get(tid) is not None, f"release_trace({tid}): not a finished capture"
        self.calls.append(("release", tid))

    def execute_trace(self, md, tid, cq_id=0, blocking=False):
        bad = self.unsafe(tid)
        if bad:
            raise RuntimeError(f"dry tracker: replay of trace {tid} refused, {len(bad)} unsafe buffer(s) alive: {bad}")
        self.calls.append(("replay", tid))

    # ---- host read-back
    def get_device_tensors(self, t):
        C._need(t)
        assert not t.host, "get_device_tensors of a host tensor"
        return [_DV(t, (r, c)) for r in range(C.ROWS) for c in range(C.COLS)]

    def to_torch(self, x, **kw):
        if isinstance(x, _DV):
            C._need(x.t)
            v, shape = x.t.d[x.key], [int(s) for s in x.t.shape]
        else:
            assert x.host, "to_torch of a mesh tensor: read its device tensors (ttnn.get_device_tensors)"
            v, shape = next(iter(x.d.values())), [int(s) for s in x.shape]
        n = 1
        for s in shape:
            n *= s
        if v.numel() == n:
            return v.reshape(shape).float().clone()
        if (
            self.noise is not None
        ):  # (device-noisy: every such read differs, so the body's mismatch / diagnosis branches run)
            return torch.randn(shape, generator=self.noise)
        return torch.zeros(shape)


# ==================================================================================================== P's CCL / rel7's pool (fakes)
def _all_gather(dk):
    """P's tt/ccl.all_gather(t, dim, axis, out=None): axis 0 = the mesh rows (SP), 1 = the columns (TP); every chip gets the
    blocks in mesh order; ``out``: written in place and returned (RingCarryLoader's persistent output)."""

    def all_gather(t, dim, axis, out=None, **kw):
        C._need(t)
        shape = [int(s) for s in t.shape]
        dim = int(dim) % len(shape)
        d = {}
        for r, c in t.d:
            keys = [(rr, c) for rr in range(C.ROWS)] if int(axis) == 0 else [(r, cc) for cc in range(C.COLS)]
            d[(r, c)] = torch.cat([t.d[k].reshape(*shape[:-1], t.d[k].shape[-1]) for k in keys], dim=dim)
        shape[dim] *= C.ROWS if int(axis) == 0 else C.COLS
        if out is None:
            return dk._dev(shape, d, t.dtype, t.layout)
        C._need(out)
        assert [int(s) for s in out.shape] == shape and out.dtype == t.dtype, (out.shape, shape, out.dtype, t.dtype)
        for k in out.d:
            out.d[k].copy_(d[k].reshape(out.d[k].shape))
        return out

    return all_gather


def _paged_kv_pool(dk):
    """rel7's PagedKVPool(md, U, num_pages, n_ring_layers, max_ctx, ring_rows, dtype): its real host side (test_p_store_cpu._pool)
    over a fake pool tensor."""

    def PagedKVPool(md, users_per_row, num_pages, n_ring_layers, max_ctx, ring_rows=128, dtype=None, scratch_rows=0):
        p = C._pool(
            int(users_per_row),
            int(num_pages),
            ring_rows=int(ring_rows),
            n_ring_layers=int(n_ring_layers),
            max_ctx=int(max_ctx),
        )
        p.dtype = dtype
        p.pool = dk._dev([1, 1, p.total_rows, 512], {k: torch.zeros(p.total_rows, 8) for k in dk._keys()}, dtype, "rm")
        return p

    return PagedKVPool


def _paged_gather_rows(dk):
    """rel7's paged_gather_rows(pool, row_ids, out=None): out[i] = bf16(pool[row_ids[i]]), SKIP ids leave the row; ``out`` (bf16
    [1, 1, N, 512]) allocated when None. -> out."""

    def paged_gather_rows(pool, row_ids, out=None, n_cores=16):
        C._need(pool, row_ids)
        n = int(row_ids.shape[-1])
        if out is None:
            out = dk.allocate_tensor_on_device(
                [1, 1, n, 512], dk.bfloat16, dk.ROW_MAJOR_LAYOUT, dk.md, dk.DRAM_MEMORY_CONFIG
            )
        C._need(out)
        assert out.dtype == dk.bfloat16 and int(out.shape[-2]) == n, (out.dtype, out.shape, n)
        for k in out.d:
            idv = row_ids.d[k].reshape(-1).long()
            m = idv != -1
            O, P = out.d[k].reshape(-1, out.d[k].shape[-1]), pool.d[k].reshape(-1, pool.d[k].shape[-1])
            O[torch.arange(n)[m]] = P[idv[m]]
        dk.calls.append(("paged_gather_rows", n))
        return out

    return paged_gather_rows


# ==================================================================================================== P's model (stand-in)
def _dealloc(t):
    """P's ccl.dealloc as P's caches call it: through tt.attention (the device test's carry spy patches it there)."""
    sys.modules[_ATT].dealloc(t)


def _span(start, end):
    """TtWindowCache._ring_span: the positions a write [start, end) leaves in the ring, [max(start, b - 192), b), b = ceil32(end)"""
    b = -(-int(end) // 32) * 32
    return max(int(start), b - 192), b


class _Ring:
    """P's WindowRing: [1, 1, 192, 512] bf16 a chip, position p at row p % 192; pos / vend / own a 32-row block."""

    BLOCKS = 6

    def __init__(self, tt):
        self.tt = tt
        self.t = tt.zeros([1, 1, 192, 512], dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT, device=tt.md)
        self.reset()

    def reset(self):
        self.pos, self.vend, self.own = [None] * self.BLOCKS, [0] * self.BLOCKS, [None] * self.BLOCKS
        self.end = self.writer = None

    def holds(self, p0, p1):
        for p in range(p0, p1, 32):
            j = (p // 32) % self.BLOCKS
            if self.pos[j] != p or self.vend[j] < min(p + 32, p1):
                return False
        return True

    def host_rows(self):
        return [self.tt.to_torch(t).reshape(192, 512) for t in self.tt.get_device_tensors(self.t)]


class DryWin:
    """P's TtWindowCache (WINDOW_KV_KEEP=snapshot128) as far as the device test and store_api touch it: the ring and its
    bookkeeping, the served snapshot (snap / snap_cap / snap_missing), carry / carry_ready / load_host / load_ring_device (with
    their 32-alignment asserts), _ring_natural, _gather_all, the zero carry, the TRACE_SAFE keep buffer."""

    WIDTH = 512

    def __init__(self, tt, layer, keep_buf):
        self.tt = self.fk = tt
        self.L = layer
        self.keep = "snapshot128"
        self.geo = types.SimpleNamespace(tp=C.COLS, sp=C.ROWS)
        self.tables = types.SimpleNamespace(zero_carry=C._rep(tt, torch.zeros(128, 8), [1, 1, 128, 512]))
        self.ring = _Ring(tt)
        self.snap = C._Slab(C._rep(tt, torch.zeros(128, 8), [1, 1, 128, 512]), 0, 0, 1)
        self.snap_cap = self.snap_missing = None
        self._tail = self._pending = None
        self._keep_buf = (
            tt.zeros([1, 1, 128, 512], dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT, device=tt.md)
            if keep_buf
            else None
        )
        self.history, self.origin, self.cut = False, None, None

    _gather_all = C._FakeWin._gather_all

    def _snapshot_cap(self, end):
        return sys.modules[_ATT].snapshot_cap(int(end))

    def write(self, lo, hi, rows_per_chip):
        """A chunk [lo, hi) wrote its window rows (P's layer): the ring's last blocks (owner = the chip holding the rows), then
        the served snapshot at snapshot_cap(hi)."""
        ring = self.ring
        a, b = _span(lo, hi)
        for q in range(a, b, 32):
            j = (q // 32) % ring.BLOCKS
            ring.pos[j], ring.vend[j], ring.own[j] = q, max(q, min(q + 32, hi)), (q - lo) // rows_per_chip
        ring.end, ring.writer, self.history = int(hi), self, True
        cap = self._snapshot_cap(hi)
        x = cap
        while x > max(0, cap - 128) and ring.holds(x - 32, x):
            x -= 32
        self.snap_missing = (max(0, cap - 128), x) if x > max(0, cap - 128) else None
        self.snap_cap = cap

    def carry_ready(self, start):
        if start <= 0:
            return True
        return bool(self.history and self.ring.holds(start - min(128, start), start))

    def carry(self, start):
        n = min(128, int(start))
        if n == 0:
            return self.tables.zero_carry
        if self._pending is not None and self._pending[0] == start:
            t, self._pending = self._pending[1], None
            return t
        if not self.ring.holds(start - n, start):
            raise ValueError(
                f"layer {self.L}: the window carry [{start - n}, {start}) is not kept (ring {self.ring.pos})"
            )
        return C._rep(self.tt, torch.zeros(128, 8), [1, 1, 128, 512])

    def _free_pending(self):
        if self._pending is not None:
            t = self._pending[1]
            if t is not self.tables.zero_carry and t.is_allocated():
                _dealloc(t)
            self._pending = None

    def _load_book(self, p0, end):
        ring = self.ring
        self._tail = None
        self._free_pending()
        self.origin = None
        a, b = _span(p0, end)
        ring.reset()
        for q in range(a, b, 32):
            j = (q // 32) % ring.BLOCKS
            ring.pos[j], ring.vend[j] = q, min(q + 32, end)

    def load_host(self, rows, p0):
        assert p0 % 32 == 0, p0  # (TtWindowCache.load_host)
        n = int(rows.shape[0])
        self._load_book(p0, p0 + n)
        host = torch.zeros(192, self.WIDTH)
        for q in range(*_span(p0, p0 + n), 32):
            m = max(0, min(32, p0 + n - q))
            host[q % 192 : q % 192 + m] = rows[q - p0 : q - p0 + m].float()
        tt = self.tt
        up = tt.from_torch(
            host.view(1, 1, 192, self.WIDTH),
            dtype=tt.bfloat16,
            layout=tt.ROW_MAJOR_LAYOUT,
            device=tt.md,
            mesh_mapper=tt.ReplicateTensorToMesh(tt.md),
        )
        C._need(self.ring.t)
        for k in self.ring.t.d:
            self.ring.t.d[k].copy_(up.d[k].reshape(self.ring.t.d[k].shape))
        _dealloc(up)
        self.ring.end, self.ring.writer, self.history = p0 + n, self, True

    def load_ring_device(self, h, write):
        assert self.ring is not None, "load_ring_device: the window cache keeps no ring (WINDOW_KV_KEEP=full)"
        h = int(h)
        assert h % 32 == 0, h  # (TtWindowCache.load_ring_device)
        self._load_book(max(0, h - 128), h)
        write(self.ring.t)
        self.ring.end, self.ring.writer, self.history = h, self, True

    def _ring_natural(self, p0, p1):
        out = torch.zeros(max(0, p1 - p0), self.WIDTH, dtype=torch.bfloat16)
        ring = self.ring
        if p1 <= p0 or not self.history:
            return out
        shards = ring.host_rows()
        for j in range(ring.BLOCKS):
            q = ring.pos[j]
            if q is None:
                continue
            lo, hi = max(q, p0), min(ring.vend[j], p1)
            if lo < hi:
                src = shards[ring.own[j] or 0]
                out[lo - p0 : hi - p0] = src[q % 192 + lo - q : q % 192 + hi - q]
        return out

    def free(self):
        self._free_pending()
        for t in (self.ring.t, self.tables.zero_carry, self.snap.tensor, self._keep_buf):
            if t is not None and t.is_allocated():
                _dealloc(t)


def _compress_caches(L):
    """P's TtCompressCaches as _slab_bytes reads them: ckv.to_host(n) bf16 rows, index_k (fp8 served rows). Under pone Z1
    (store_api.p_slabs_off() at the state's build) slab-less as P's: ``off`` and every slab read raises."""
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    r = _SRC[L]
    if store_api.p_slabs_off():

        def gone(n):
            raise AssertionError("pone Z1 (PONE_P_SLABS_OFF): P's slab is not kept")

        ckv = types.SimpleNamespace(off=True, to_host=gone)
        ik = types.SimpleNamespace(off=True, fp8=True, served_bytes=gone, to_host=gone)
        return types.SimpleNamespace(ckv=ckv, index_k=ik, ratio=r)
    ckv = types.SimpleNamespace(off=False, to_host=lambda n: torch.zeros(-(-int(n) // r), 512, dtype=torch.bfloat16))
    ik = types.SimpleNamespace(
        off=False,
        fp8=True,
        served_bytes=lambda n: torch.zeros(-(-int(n) // r), 192, dtype=torch.uint8),
        to_host=lambda n: torch.zeros(-(-int(n) // r), 128),
    )
    return types.SimpleNamespace(ckv=ckv, index_k=ik, ratio=r)


class DryState:
    """P's DS41DeviceState: window caches of every layer, compressed caches of the KV sources, the host id history; the newest
    state is the model's active one (``model.state``), freeing it clears that."""

    def __init__(self, model, max_seq):
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        self.model, self.max_seq = model, int(max_seq)
        keep_buf = settings.get("TRACE_SAFE") == "on"  # (pone D5: the keep buffers exist from the state's build)
        self.window = {L: DryWin(model.tt, L, keep_buf) for L in model.layers}
        self.compress = {L: _compress_caches(L) for L in model.layers if L in _SRC}
        self.history, self.tokens, self.engram_where, self.tail = None, None, "host", {}
        self.freed = False
        model.state = self

    def note_tokens(self, tokens, start, end):
        if self.history is None:
            self.history = torch.zeros(self.max_seq, dtype=torch.int64)
        self.history[start:end] = tokens.reshape(-1)[: end - start].long()
        self.engram_where = "host"

    def free(self):
        for c in self.window.values():
            c.free()
        self.window, self.compress, self.freed = {}, {}, True
        if self.model.state is self:
            self.model.state = None


class _H:
    """P's DevH block boundary (its ``streams``: [1, 1, rows a chip, w] a chip)."""

    __slots__ = ("streams",)

    def __init__(self, streams):
        self.streams = streams


class DryModel:
    """P's TtDS41Model(mesh, model_path, layers, max_seq=, chunk=, weight_cache=) as test_p_store drives it. A KV source layer's
    chunk publishes its latents [1, 1, S / r, 512] and keys [1, 1, S / r, 128] to the installed store under STORE=paged (P's
    compressor, store_api.publish) and reads the store's views where P does (HISTORY_SRC=view: store_api.kv_view;
    INDEX_K_SOURCE=store: store_api.key_block_view). begin_chunk runs P's window policy on the ACTIVE state (DECODER_SKIP=off:
    a chunk whose carry is not kept is refused); a layer refuses a carry its window does not hold. ``foreign``: layer calls whose
    state is not the one begin_chunk ran for (P's engram tail / window policy / prefetches then used another state or none);
    STRICT_STATE raises on them."""

    STRICT_STATE = False

    def __init__(self, mesh, model_path, layers, max_seq, chunk, weight_cache=None, **kw):
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        self.tt = sys.modules["ttnn"]
        self.mesh, self.layers = mesh, sorted(int(L) for L in layers)
        self.max_seq, self.chunk = int(max_seq), int(chunk)
        assert self.chunk % (C.ROWS * C.COLS * 32) == 0, f"chunk {self.chunk}: rows a chip must be a multiple of 32"
        self.m = self.chunk // (C.ROWS * C.COLS)
        self.state, self._begun = None, None
        self.foreign, self.chunks, self.syncs = [], [], 0
        self._engram_dev = (
            {}
        )  # (P's per-chunk engram rows: the dry layers have none; PSTORE_TRACED_LAT keeps / clears it)
        if (
            settings.get("HOST_GLUE") == "on"
        ):  # (P.21: P's load freezes the switches; a setenv needs settings.refresh())
            settings.snapshot()

    def new_state(self, max_seq, **kw):
        return DryState(self, max_seq)

    ENGRAM = 14  # (P's engram layer in the G1 layer set: begin_chunk leaves its rows, the layer takes them once)

    def wait_engram(self):
        pass

    def take_engram_rows(self, layer):
        t = self._engram_dev.pop(int(layer), None)
        assert t is not None, f"layer {layer}: no engram rows for this chunk (begin_chunk(tokens, start) first)"
        return t

    def begin_chunk(self, tokens, start, last=None, **kw):
        assert tokens is not None and tokens.numel() == self.chunk, (
            None if tokens is None else tokens.numel(),
            self.chunk,
        )
        start = int(start)
        st = self.state
        if st is not None:  # (TtDS41Model._window_policy, DECODER_SKIP=off)
            for c in st.window.values():
                if not c.history:
                    c.origin = start
                c.cut = None
                if start > 0 and not c.carry_ready(start):
                    if c.history and not (c.origin is not None and start <= c.origin):
                        raise ValueError(
                            f"WINDOW_KV_KEEP=snapshot128, DECODER_SKIP=off: the chunk at {start} needs the window rows "
                            f"[{max(0, start - 128)}, {start}) of layer {c.L}, which are not kept (ring {c.ring.pos})"
                        )
                    c.cut = start
        self._begun = (start, st)
        self.chunks.append((start, None if st is None else id(st)))
        if self.ENGRAM in self.layers:  # (the chunk's engram rows of its engram layer, P's _engram_dev)
            old = self._engram_dev.pop(self.ENGRAM, None)
            if old is not None and old.is_allocated():
                _dealloc(old)
            tt = self.tt
            self._engram_dev[self.ENGRAM] = tt._dev(
                [1, 1, self.m, 16], {k: torch.zeros(1, 1, self.m, 16) for k in tt._keys()}, tt.bfloat16, "rm"
            )

    def embed(self, tokens, start=0):
        assert self._begun is not None and self._begun[0] == int(start), (
            "embed before begin_chunk",
            self._begun,
            start,
        )
        return self._h()

    def _h(self):
        tt = self.tt
        return _H(
            tt._dev([1, 1, self.m, 16], {k: torch.zeros(1, 1, self.m, 16) for k in tt._keys()}, tt.bfloat16, "tile")
        )

    def layer(self, i, h, start, state, end=None):
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        tt = self.tt
        i, start = int(i), int(start)
        end = start + self.chunk if end is None else int(end)
        assert i in self.layers, (i, self.layers)
        assert isinstance(h, _H) and h.streams.is_allocated(), "layer input freed"
        assert self._begun is not None and self._begun[0] == start, ("layer before begin_chunk", self._begun, start)
        assert not getattr(state, "freed", False), "layer on a freed state"
        if state is not self._begun[1]:
            self.foreign.append((i, start, None if self._begun[1] is None else "another state"))
            if self.STRICT_STATE:
                raise AssertionError(
                    f"layer {i} chunk at {start}: begin_chunk ran on "
                    f"{'no active state (model.state is None)' if self._begun[1] is None else 'another state'}, not on the "
                    "state passed to layer() (its engram tail / window policy / prefetches are not this state's)"
                )
        wc = state.window[i]
        if start > 0 and wc.cut != start and not wc.carry_ready(start):
            raise ValueError(
                f"layer {i}: the chunk at {start} reads the window carry [{start - 128}, {start}), not kept"
            )
        if i in _SRC:
            r = _SRC[i]
            if store_api.mode() == "paged":  # (P's compressor: the chunk's rows to the store, then freed)
                lat = C._rep(tt, C._lat_rows(i, start, end, self.chunk, r), [1, 1, self.chunk // r, 512])
                key = C._rep(tt, C._key_rows(i, start, end, self.chunk, r), [1, 1, self.chunk // r, 128])
                assert store_api.publish(("latents", i), lat, start, end)
                assert store_api.publish(("keys", i), key, start, end)
                tt.deallocate(lat)
                tt.deallocate(key)
            if store_api.view_on():  # (sparse_attention._from_view)
                v = store_api.kv_view(("latents", i))
                C._need(v)
                assert v.dtype == tt.fp8_e4m3, v.dtype
            if store_api.key_block_on():  # (indexer._keys)
                C._need(store_api.key_block_view(("keys", i)))
        if i == self.ENGRAM:  # (P's engram block takes the chunk's rows, once a chunk run)
            _dealloc(self.take_engram_rows(i))
        wc.write(start, end, self.m)
        return self._h()

    def free(self, h):
        assert isinstance(h, _H) and h.streams.is_allocated(), "free of a freed block boundary"
        _dealloc(h.streams)

    def sync(self):
        self.syncs += 1

    def end_chunk(self, state=None):
        st = state if state is not None else self.state
        if st is not None:
            for c in st.window.values():
                c._free_pending()
                c._tail = None


# ==================================================================================================== the harness
def _module(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    monkeypatch.setitem(sys.modules, name, m)
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        monkeypatch.setattr(sys.modules[parent], child, m, raising=False)
    return m


@pytest.fixture
def dk(fk, monkeypatch):
    """The CPU suite's fake ttnn upgraded to DryTTNN, rel7's kernels and P's modules faked; the settings thawed at the end."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    fk.__class__ = DryTTNN
    fk._marks = {}
    C._stub_p_window(fk, monkeypatch)  # (P's attention WINDOW / RING / snapshot_cap, page_copy, cores; ttnn.bringup)
    sys.modules[_ATT].dealloc = fk.deallocate
    C._fake_views(fk, monkeypatch)  # (p_views.gather_raw incl. 1088-B tile pages)
    monkeypatch.setattr(PS, "copy_offs", C._fake_copy_offs(fk))
    monkeypatch.setattr(PS, "copy_multi", C._fake_copy_multi(fk))  # (the batched ring / switch loads)
    monkeypatch.setattr(PS, "copy_runs", C._fake_copy_runs(fk))  # (the packed view rebuild)
    po = sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.paged_ops"]
    po.PagedKVPool = _paged_kv_pool(fk)
    po.paged_gather_rows = _paged_gather_rows(fk)
    ag = _all_gather(fk)
    _module(monkeypatch, _PTT + ".ccl", all_gather=ag, dealloc=fk.deallocate, _KEEP=set(), _PINNED=set())
    _module(monkeypatch, _PTT + ".common", SP_AXIS=0, TP_AXIS=1)
    _module(monkeypatch, _PTT + ".compressor", fp8_rows_decode=lambda zc: torch.zeros(int(zc.shape[0]), 128))
    _module(monkeypatch, _PTT + ".model", TtDS41Model=DryModel)
    _module(monkeypatch, _PTT + ".experts", expert_cache_dir=lambda spec: "/dry/experts")
    _module(monkeypatch, _PTT + ".runners.adapter", model_path=lambda: "/dry/model", bringup_spec=lambda: "dry-spec")
    # (p_store.TraceGuard reads the tracker's C++ query directly)
    _module(monkeypatch, "ttnn._ttnn")
    _module(monkeypatch, "ttnn._ttnn.operations")
    _module(
        monkeypatch,
        "ttnn._ttnn.operations.trace",
        get_unsafe_tracked_ids=lambda md, tid: fk.unsafe(tid),
        trace_allocation_tracking_enabled=lambda: True,
    )
    yield fk
    settings.thaw()


def _load(monkeypatch, tag):
    """test_p_store_device.py loaded fresh (its module constants read from the environment now), its import-time device params
    stubbed."""
    _module(monkeypatch, "models.demos.common.bringup.testing.harness", spec=lambda: "dry-spec")
    _module(monkeypatch, "models.demos.deepseek_v41_flash_d_p.bringup.hooks", device_params=lambda spec: {})
    spec = importlib.util.spec_from_file_location(f"_pstore_device_dry_{tag}", _SRC_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_arm(dk, monkeypatch, tmp_path, env, mode, tag):
    """test_p_store's body under ``env`` + PSTORE_MODE=``mode`` (device-noisy: PSTORE_MODE=device, the 512-wide reads random). ->
    (module, its JSON result, the DryModel, the gate note). Device modes: the final ``assert ok, res`` (data gates on fake data) is
    the one accepted failure."""
    if mode == "device-noisy":
        dk.noise, mode = torch.Generator().manual_seed(1234), "device"
    for k in list(os.environ):
        if k.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(k)
    for k, v in dict(env, PSTORE_MODE=mode, PSTORE_OUT=str(tmp_path)).items():
        monkeypatch.setenv(k, str(v))
    mod = _load(monkeypatch, tag)
    # (PSTORE_CROPE: the Z5 row check runs P's real CompressRope / SharedCompressRope on device tables; its body is G0's
    # test_p_crope_rel7_cpu (values) + test_shared_compress_rope_rows_map_to_positions (the page copy); here only its call and gate)
    monkeypatch.setattr(
        mod, "_crope_rows_equal", lambda *a, **k: {"1": dict(equal=True, starts=[0]), "2": dict(equal=True, starts=[0])}
    )
    models = []

    def build(*a, **k):
        models.append(DryModel(*a, **k))
        return models[-1]

    monkeypatch.setattr(sys.modules[_PTT + ".model"], "TtDS41Model", build)
    try:
        mod.test_p_store(dk.md, {}, monkeypatch)
        gate = None
    except AssertionError as e:
        last = traceback.extract_tb(e.__traceback__)[-1]
        if mode == "mock" or last.name != "test_p_store" or (last.line or "").strip() != "assert ok, res":
            raise
        gate = "data gate failed on zeros (expected in the dry run)"
    with open(os.path.join(str(tmp_path), f"pstore_{mod.ID}.json")) as f:
        res = json.load(f)
    assert len(models) == 1, len(models)
    return mod, res, models[0], gate


_VK = dict(PSTORE_VIEW="1", PSTORE_KEYBLOCK="1")
_RS = dict(PSTORE_RINGLOAD="1", PONE_STORE_SWITCH_HALO="1", PONE_STORE_IDS_DATA="1")
ARMS = [
    pytest.param({}, id="baseline"),
    pytest.param(_VK, id="view-kblock"),
    pytest.param(dict(_VK, PSTORE_REBUILD="1"), id="view-kblock-rebuild"),
    pytest.param(dict(_VK, PSTORE_REBUILD="1", **_RS), id="view-kblock-rebuild-ringload-switch-ids"),
    pytest.param(dict(_VK, **_RS), id="view-kblock-ringload-switch-ids"),  # (g1_switch2: RINGLOAD without REBUILD)
    pytest.param(dict(PSTORE_TRACE="1"), id="trace"),
    pytest.param(dict(PSTORE_NTOK="12837"), id="ntok12837"),
    # (PONE_STORE_CARRY_BATCH: store_api.final_carries + one put_carries; the G1 arm with ST-3 / switch, and under the trace gate)
    pytest.param(dict(_VK, PONE_STORE_CARRY_BATCH="1", **_RS), id="view-kblock-ringload-switch-ids-cbatch"),
    pytest.param(dict(PSTORE_TRACE="1", PONE_STORE_CARRY_BATCH="1"), id="trace-cbatch"),
    pytest.param(dict(PSTORE_NTOK="12837", PONE_STORE_CARRY_BATCH="1"), id="ntok12837-cbatch"),
    # (PONE_STORE_LOAD_BATCH: the ST-3 ring / switch loads as load_all sets; all layers a set, and 2 a set)
    pytest.param(
        dict(_VK, PONE_STORE_CARRY_BATCH="1", PONE_STORE_LOAD_BATCH="1", **_RS),
        id="view-kblock-ringload-switch-ids-cbatch-lbatch",
    ),
    pytest.param(
        dict(_VK, PONE_STORE_CARRY_BATCH="1", PONE_STORE_LOAD_BATCH="1", PSTORE_LOAD_NL="2", **_RS),
        id="view-kblock-ringload-switch-ids-cbatch-lbatch2",
    ),
    # (PONE_STORE_REBUILD_BATCH: the packed KV rebuild at bind + its timings; PSTORE_TRACED_LAT: one chunk traced slab vs paged)
    pytest.param(dict(_VK, PSTORE_REBUILD="1", PONE_STORE_REBUILD_BATCH="1"), id="view-kblock-rebuild-rbatch"),
    # (lever 1, coordinator 12-04: the rebuild at bind as replays of captured pieces (+ step 0's sel tables))
    pytest.param(
        dict(
            _VK,
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PONE_STORE_REBUILD_SEL="1",
            PONE_STORE_REBUILD_TRACE="1",
        ),
        id="view-kblock-rebuild-rbatch-trace",
    ),
    # (lever 3, coordinator 12-04 'option 1': the traced key pieces select before the SP gather)
    pytest.param(
        dict(
            _VK,
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PONE_STORE_REBUILD_SEL="1",
            PONE_STORE_REBUILD_TRACE="1",
            PONE_STORE_REBUILD_KEYS_LOCALSEL="1",
        ),
        id="view-kblock-rebuild-rbatch-trace-loc",
    ),
    # (the served boot's order, coordinator 12-04 g4e trackgate: the rebuild pieces warmed early, captured after P's programs)
    pytest.param(
        dict(
            _VK,
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PONE_STORE_REBUILD_SEL="1",
            PONE_STORE_REBUILD_TRACE="1",
            PSTORE_RTRACE_LATE="1",
            **_RS,
        ),
        id="view-kblock-rebuild-rbatch-trace-late",
    ),
    # (step 0, coordinator 12-04: rebuild_all's sel tables precomputed at warm_rebuild_all)
    pytest.param(
        dict(_VK, PSTORE_REBUILD="1", PONE_STORE_REBUILD_BATCH="1", PONE_STORE_REBUILD_SEL="1"),
        id="view-kblock-rebuild-rbatch-sel",
    ),
    pytest.param(dict(PSTORE_TRACED_LAT="1"), id="traced-lat"),
    pytest.param(
        dict(_VK, PSTORE_REBUILD="1", PONE_STORE_REBUILD_BATCH="1", PSTORE_TRACED_LAT="1", PONE_STORE_IDS_DATA="1"),
        id="view-kblock-rebuild-rbatch-traced-ids",
    ),
    # (g1_rb_batch1: the composition's store flags + the rebuild batch + the traced number)
    pytest.param(
        dict(
            _VK,
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PSTORE_TRACED_LAT="1",
            PONE_STORE_CARRY_BATCH="1",
            PONE_STORE_LOAD_BATCH="1",
            **_RS,
        ),
        id="all-rbatch-traced",
    ),
    # (pone Z1: run B's and the paged reps' P states slab-less; refs from the published rows)
    pytest.param(dict(_VK, PONE_P_SLABS_OFF="1", PONE_STORE_IDS_DATA="1"), id="view-kblock-slabsoff"),
    pytest.param(
        dict(_VK, PONE_P_SLABS_OFF="1", PSTORE_REBUILD="1", PONE_STORE_REBUILD_BATCH="1", **_RS), id="all-slabsoff"
    ),
    # (pone Z5 on device: the compressed rope rows check (stubbed body, see _run_arm))
    pytest.param(dict(_VK, PONE_P_SLABS_OFF="1", PSTORE_CROPE="1"), id="view-kblock-slabsoff-crope"),
    # (g1_z15: the composition's store flags + Z1 + Z5)
    pytest.param(
        dict(
            _VK,
            PONE_P_SLABS_OFF="1",
            PSTORE_CROPE="1",
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PONE_STORE_CARRY_BATCH="1",
            PONE_STORE_LOAD_BATCH="1",
            **_RS,
        ),
        id="g1z15-slabsoff",
    ),
    # (the 1024 lane: P at chunk 1024 + a second (5120-grid) BlockKeyCache attached last, every bind size=1024; the g1z15 flags; the G1 env)
    pytest.param(
        dict(
            _VK,
            PSTORE_CHUNK="1024",
            PSTORE_NTOK="12800",  # (the G1's exact env (chain_st45b ARM1): g1_persize 01:20Z failed a KeyView build at the default
            PSTORE_MAXSEQ="20480",  # MAXSEQ 14336 (n 6400 -> nb 8192 > the slab's 928 a column) that n 2560 never reached)
            PSTORE_PERSIZE="1",
            PONE_P_SLABS_OFF="1",
            PSTORE_REBUILD="1",
            PONE_STORE_REBUILD_BATCH="1",
            PONE_STORE_CARRY_BATCH="1",
            PONE_STORE_LOAD_BATCH="1",
            **_RS,
        ),
        id="persize1024",
    ),
    # (g1_traced2: the traced number on the composition's read path (views, block keys, ids as data, batched carries))
    pytest.param(
        dict(_VK, PONE_STORE_IDS_DATA="1", PONE_STORE_CARRY_BATCH="1", PSTORE_TRACED_LAT="1"),
        id="view-kblock-ids-cbatch-traced",
    ),
]


@pytest.mark.parametrize("mode", ["mock", "device", "device-noisy"])
@pytest.mark.parametrize("env", ARMS)
def test_p_store_dry(dk, monkeypatch, tmp_path, env, mode):
    tag = "-".join(f"{k}{v}" for k, v in sorted(env.items())) or "baseline"
    mod, res, model, gate = _run_arm(dk, monkeypatch, tmp_path, env, mode, f"{mode}-{tag}")
    nch = len(mod._chunks())
    srcs = [L for L in (2, 8, 14, 20) if L in mod.LAYERS]
    st = res["store"]  # (run B's finish: every chunk published, every layer's final carry put)
    assert st["chunks"] == nch and st["latent_writes"] == st["key_writes"] == len(srcs) * nch, st
    assert st["carries"] == len(mod.LAYERS), st
    assert model.syncs >= 1 and model.chunks
    ringload = mod.RINGLOAD and mode != "mock"
    # (layer calls on a state begin_chunk did not run for: none (the ST-3 chunk at h sets model.state first, 12-03 fix))
    assert not model.foreign, (ringload, model.foreign)
    if mod.CBATCH:
        assert st.get("carry_batches") == 1 and res["carry_orders"] and len(res["carry_orders"]) == len(mod.LAYERS), st
        assert res["carry_all_mib_per_chip"] > 0 and "carry_host_ms" in res
    if mod.SWITCH:
        assert res["switch_halo_mib_per_chip"] > 0
    if mod.TRACE:
        tr = res["trace"]
        # (a check after every chunk and after the carries; a replay after each of those)
        assert tr["tracker_checks"] == nch + 1 and tr["replays"] + len(tr["replay_errors"]) == nch + 1, tr
        assert sorted(res["probe_new_program"]) == ["first", "second"]
        # (the per-layer carry diag; CBATCH: one final_carries, no per-layer diag, the guard's "carries" check covers it)
        assert len(res["carry_diag"]) == (0 if mod.CBATCH else len(mod.LAYERS)) and res["stand_in_outputs_alive"]
    if mod.PERSIZE:  # (the other grid's cache attached last; run B's bind(size=CHUNK) picked CHUNK's)
        ps = res["persize"]
        assert ps["grids"] == sorted({mod.CHUNK, mod.OTHER}) and ps["active_after_attach"] == mod.OTHER, ps
        assert ps["active_after_run_b"] == mod.CHUNK, ps
    if mode == "mock":
        assert gate is None and "latency_ms_per_chunk_pipelined" not in res
        return
    for k in (
        "p_out_b_vs_a",
        "pad_writes",
        "latents",
        "keys",
        "rings_bit_equal_cols",
        "views",
        "latency_ms_per_chunk_pipelined",
    ):
        assert k in res, k
    assert sorted(res["latency_ms_per_chunk_pipelined"]["reps"]) == ["paged", "slab"]
    if mod.CBATCH:
        assert sorted(res["carry_batch_timing_ms"]) == ["batch", "per_layer"]
    if mod.KBLOCK:
        assert "key_block_equal_slab" in res
    if mod.REBUILD:
        assert "rebuild_equal" in res and "run_a_after_warm_vs_before" in res
        assert "host_ms_rebuild_kv" in res["rebuild_stats"], res["rebuild_stats"]
        if mod.RBATCH:
            assert sorted(res["rebuild_timing_ms"]) == ["keys_batch", "keys_per_owner", "kv_batch", "kv_per_source"]
            assert res["rebuild_stats"]["rebuild_kv_pieces"] >= 1 and any(c[0] == "copy_runs" for c in dk.calls)
            assert res["rebuild_stats"]["rebuild_key_pieces"] >= 1
        if mod.RTRACE:  # (lever 1: the captured pieces' persistent bytes; the rebuild ran as replays)
            tm = res["rebuild_trace_mib_per_chip"]
            assert tm["kv"] > 0 and tm["keys"] > 0 and any(c[0] == "replay" for c in dk.calls), (tm, dk.calls[-5:])
            if (
                mod.RTRACE_LATE
            ):  # (late captures: every piece captured once after P's programs; the ring-load bind before ran eagerly)
                lt = res["rebuild_trace_late"]
                assert lt["captures"] >= 2 and lt["again"] == 0 and lt["eager_pieces_before"] >= 1, lt
    if mod.CROPE:
        assert sorted(res["crope_rows_equal"]) == ["1", "2"]
    if mod.PERSIZE:
        assert res["persize"]["other_untouched"] is True, res["persize"]
    if mod.SLABS_OFF:
        assert res.get("slabs_off_caches", "").endswith(f"/{len(srcs)}") and "state_alloc_mib_per_bank" in res, res.get(
            "slabs_off_caches"
        )
    if mod.TRACED_LAT:
        tl = res["traced_chunk_ms"]
        assert sorted(tl) == ["paged", "slab"] and "traced_store_overhead_pct" in res, tl
        assert all(len(v["reps"]["traced"]) == 6 for v in tl.values())
    if mod.RINGLOAD:
        for k in ("ring_load", "ring_load_exact_rows", "chunk_at_h_bit_equal", "ring_load_ms"):
            assert k in res, k
        assert ("switch_back_eq_cold" in res) == bool(mod.SWITCH)
        if mod.LBATCH:
            assert sorted(res["ring_load_timing_ms"]) == ["batch", "per_layer"] and res["load_batch_mib_per_chip"] > 0
            # (apc's carry_restored batched: one ContiguousRows load of every layer, when the batch holds them all)
            assert ("ring_load_contiguous_rows" in res) == (
                (mod.LOAD_NL or len(mod.LAYERS)) >= len(mod.LAYERS)
            ), res.keys()
            nl = mod.LOAD_NL or len(mod.LAYERS)
            assert ("copy_multi", nl, 128) in dk.calls
        # (the chunk at h of each of the two states ran through every layer)
        assert sum(1 for s, _ in model.chunks if s == mod.NTOK) == 2


# ==================================================================================================== control-flow findings
_SMALL = dict(PSTORE_CHUNK="1024")  # (the same flow at a small size: 2.5 chunks of 1024, n = 2560)


def test_p_store_dry_chunk_at_h_state(dk, monkeypatch, tmp_path):
    """(was a strict xfail at 9bb990f18f3) the ST-3 chunk at h runs on the state seed_history / note_tokens filled: model.state = stt
    before model.begin_chunk(ids, h), as adapter.py does before each chunk"""
    monkeypatch.setattr(DryModel, "STRICT_STATE", True)
    _run_arm(dk, monkeypatch, tmp_path, dict(_SMALL, PSTORE_RINGLOAD="1"), "device", "state")


def test_p_store_dry_ringload_unaligned_n(dk, monkeypatch, tmp_path):
    """(was a strict xfail at 9bb990f18f3) PSTORE_RINGLOAD=1 with an n that is not a multiple of 512 fails when the module loads
    (collection: before the device opens), not after run B"""
    with pytest.raises(AssertionError, match="PSTORE_RINGLOAD=1 needs PSTORE_NTOK % 512 == 0"):
        _run_arm(
            dk, monkeypatch, tmp_path, dict(_SMALL, PSTORE_RINGLOAD="1", PSTORE_NTOK="2597"), "device", "unaligned"
        )


# ==================================================================================================== production: bind at h > 0
def _production(dk, monkeypatch, gathers):
    """The server's case (an APC hit / user switch binds the store at h > 0, rebuilding every attached view): rel7's store with
    KVCache, BlockKeyCache and KeyCache attached (gathers set + warm_rebuild when ``gathers``), a cold request (bind at 0, chunks,
    put_carry, finish), then the same user bound at h (a multiple of 512, < n) and one chunk at h."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    ag = _all_gather(dk)
    U, b, S, n = 2, 5, 1024, 3 * 1024 + 640
    d = C._dmodel(dk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    st.warm()
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, 8192)
    kc = PV.KeyCache(st, lambda t, dim, axis: ag(t, dim, axis))
    for v in (kvc, kb, kc):
        v.warm()
    if gathers:
        kvc.set_broadcast(lambda t: ag(t, 2, 0))
        kb.set_gathers(lambda t: ag(t, 2, 1), lambda t: ag(t, 2, 0))
        kvc.warm_rebuild()
        kb.warm_rebuild()
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    st.attach_key_cache(kc)
    store_api.install(st)

    def chunk(lo, hi):
        st.chunk(lo, hi, S)
        for L, r in _SRC.items():
            for kind, rows, w in (
                ("latents", C._lat_rows(L, lo, hi, S, r), 512),
                ("keys", C._key_rows(L, lo, hi, S, r), 128),
            ):
                t = C._rep(dk, rows, [1, 1, S // r, w])
                assert store_api.publish((kind, L), t, lo, hi)
                dk.deallocate(t)

    st.bind(b, None, 0, n)
    for lo in range(0, n, S):
        chunk(lo, min(lo + S, n))
    for L in (0, 2, 20):
        c = C._rep(dk, torch.zeros(128, 8), [1, 1, 128, 512])
        st.put_carry(L, c, n)
        dk.deallocate(c)
    cold = st.finish()
    assert cold["latent_writes"] == cold["key_writes"] == 4 * 4 and cold["carries"] == 3, cold
    want = {L: kvc.view(L).d[(0, 0)].reshape(-1, 8).clone() for L in _SRC}
    for L in _SRC:
        for k in kvc.view(L).d:
            kvc.view(L).d[k].fill_(C.SENT)
    h = 2048
    return st, chunk, want, (b, h, S), (kvc, kb, kc)


def test_production_bind_at_h_rebuilds_views(dk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    st, chunk, want, (b, h, S), views = _production(dk, monkeypatch, gathers=True)
    live = set(dk.live)
    st.bind(b, None, h, h + S)  # (the resume: rebuild_views before P's first chunk)
    assert st.stats.get("rebuilds") == 1 and set(dk.live) == live
    for L, r in _SRC.items():  # (the KV view of [0, h / r) rebuilt from the pool on every chip)
        for k, v in views[0].view(L).d.items():
            assert torch.equal(v.reshape(-1, 8)[: h // r], want[L][: h // r]), (L, k)
    chunk(h, h + S)
    out = st.finish()
    assert out["latent_writes"] == out["key_writes"] == 4 and out["chunks"] == 1 and st.binding is None, out
    for v in views:
        v.free()
    st.free()
    assert PS.SRC_RATIO == _SRC


def test_production_bind_at_h_without_gathers_refused(dk, monkeypatch):
    st, _chunk, _want, (b, h, S), views = _production(dk, monkeypatch, gathers=False)
    with pytest.raises(AssertionError, match="set_broadcast"):
        st.bind(b, None, h, h + S)
    # (12-03 fix: a failed rebuild unbinds the request (PagedPStore.bind finishes it), so the next bind works)
    assert st.binding is None
    for v in views:
        v.free()
    st.free()


# ==================================================================================================== the rebuild timing test (coordinator 12-04)
@pytest.mark.parametrize("trace", ["0", "1", "loc", "late"])
def test_p_store_rebuild_time_dry(dk, monkeypatch, tmp_path, trace):
    """test_p_store_rebuild_time (P not loaded) runs through on the fake device: every h, both kinds' rebuild_all (reps), the bind at h,
    both op-timer passes (host; a sync around every op), its JSON; the wrapped ops are unwrapped afterwards"""
    for k in list(os.environ):
        if k.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(k)
    env = dict(
        PSTORE_MODE="device", PSTORE_OUT=str(tmp_path), PSTORE_RB_HS="2048,4096", PSTORE_CHUNK="1024", PSTORE_REPS="3"
    )
    env["PONE_STORE_REBUILD_SEL"] = "1"  # (step 0: the G1 timing runs with it)
    env["PONE_STORE_REBUILD_TRACE"] = "1" if trace in ("loc", "late") else trace
    env["PONE_STORE_REBUILD_KEYS_LOCALSEL"] = "1" if trace == "loc" else "0"  # (lever 3)
    env["PSTORE_RTRACE_LATE"] = "1" if trace == "late" else "0"  # (the served boot's late captures)
    late = trace == "late"
    trace = env["PONE_STORE_REBUILD_TRACE"]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    mod = _load(monkeypatch, "rbtime")
    ccl = sys.modules[_PTT + ".ccl"]
    monkeypatch.setattr(ccl, "configure", lambda: None, raising=False)
    monkeypatch.setattr(ccl, "setup", lambda md: None, raising=False)
    mod.test_p_store_rebuild_time(dk.md, {}, monkeypatch)
    assert dk.typecast.__name__ != "call" and dk.reshape.__name__ != "call"  # (the op timers' wrappers are gone)
    with open(os.path.join(str(tmp_path), f"pstore_rbtime_{mod.R_}x{mod.C_}_1024.json")) as f:
        res = json.load(f)
    assert sorted(res["by_h"]) == ["2048", "4096"], res["by_h"].keys()
    for h, r in res["by_h"].items():
        assert r["bind_ms"]["synced"] >= r["bind_ms"]["host"] and r["bind_stats"]["rebuild_h"] == int(h), r
        for kind in ("kv", "keys"):
            x = r[kind]
            assert x["pieces"] >= 1 and x["synced"] >= x["host"] >= 0 and len(x["reps"]) == 3, x
            assert sorted(x["ops_host_ms"]) == sorted(x["ops_sync_each_ms"]), x
            if trace == "1":  # (lever 1: a piece = its table uploads + one replay; no eager op)
                assert x["ops_host_ms"]["execute_trace"][0] == x["pieces"] and "gather_raw" not in x["ops_host_ms"], x
            else:
                assert "gather_raw" in x["ops_host_ms"], x
        if trace == "0":
            assert "ag_sp_kv" in r["kv"]["ops_host_ms"] and "copy_multi" in r["keys"]["ops_host_ms"], r
    assert ("trace_mib_per_chip" in res) == (trace == "1"), res.keys()
    assert ("rebuild_trace_late_captures" in res) == late, res.keys()


# ==================================================================================================== the rebuild under load (coordinator 12-04 ~07:10Z)
def test_p_store_rebuild_load_dry(dk, monkeypatch, tmp_path):
    """test_p_store_rebuild_load runs through on the fake device: the decode-like load thread (a captured add chain + a token read-back),
    every arm (eager / traced / traced_loc) at every h, idle and loaded; its JSON: the eager arm's pieces ran eagerly (no replay of a
    rebuild trace), the traced arms' pieces replayed; the main-thread call timers saw the load thread's calls not at all
    """
    for k in list(os.environ):
        if k.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(k)
    env = dict(
        PSTORE_MODE="device",
        PSTORE_OUT=str(tmp_path),
        PSTORE_RB_HS="2048,4096",
        PSTORE_CHUNK="1024",
        PSTORE_REPS="1",
        PSTORE_LOAD_PERIOD_MS="5",
        PSTORE_LOAD_OPS="4",
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    mod = _load(monkeypatch, "rbload")
    ccl = sys.modules[_PTT + ".ccl"]
    monkeypatch.setattr(ccl, "configure", lambda: None, raising=False)
    monkeypatch.setattr(ccl, "setup", lambda md: None, raising=False)
    mod.test_p_store_rebuild_load(dk.md, {}, monkeypatch)
    with open(os.path.join(str(tmp_path), f"pstore_rbload_{mod.R_}x{mod.C_}_1024.json")) as f:
        res = json.load(f)
    assert sorted(res["arms"]) == ["eager", "traced", "traced_loc"], res["arms"].keys()
    assert res["load"]["replays_a_step"] >= 1
    for arm, ra in res["arms"].items():
        assert sorted(ra) == sorted(f"{h}/{m}" for h in (2048, 4096) for m in ("idle", "load")), ra.keys()
        for key, rows in ra.items():
            (r,) = rows
            assert r["pieces"] >= 2 and r["host_ms"] >= 0, (arm, key, r)
            calls = r["calls"]
            if arm == "eager":  # (eager pieces: their programs, no rebuild replay on the main thread)
                assert "execute_trace" not in calls and "gather_raw" in calls, (arm, key, calls)
            else:  # (a piece = its table h2d + one replay; nothing eager)
                assert calls["execute_trace"][0] == r["pieces"] and "gather_raw" not in calls, (arm, key, calls)
                assert r["eager_pieces"] == 0, (arm, key, r)
            if key.endswith("/idle"):
                assert r["load_steps"] == 0, (arm, key, r)
