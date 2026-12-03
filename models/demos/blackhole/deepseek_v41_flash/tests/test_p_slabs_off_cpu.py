# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Z1 (PONE_P_SLABS_OFF=1, store_api.p_slabs_off): P keeps no slot slab of its compressed KV / index keys when it reads its history
from the store's view (HISTORY_SRC=view) and its keys from the store (INDEX_K_SOURCE=store) of a paged store. CPU only (G0): P's own
modules imported against a mock ttnn (nothing runs on a device), restored afterwards.

  the allocation guard   a slab-less TtServedRows allocates nothing (no ttnn allocation, no engine slab, no decoded-key / history
                         buffer), its write only publishes, every freed member raises on use (_Freed)
  release                a cache built on slabs (wire's Phase B: P compiles on them, then switches) releases them all; k_served stays
  no reader left         every reader of the freed members in P's tt/ (an AST scan) is either unreachable on the view / store path
                         (a branch returns before it, or it runs only for a cache that is not slab-less) or reads a member the
                         slab-less cache sets to None: the scan must find EXACTLY the reviewed set (a new reader fails here)
  the guards it relies on  history_sources() empty (no history buffer, no prefetch), prefetch_index_keys skips slab-less caches,
                         the indexer's keys and sparse attention's history come from the store first (order checked in the source)
"""

from __future__ import annotations

import ast
import importlib.abc
import importlib.util
import os
import sys
import types
from unittest import mock

import pytest
import torch  # noqa: F401  (imported before the fixture's module snapshot: a C extension is never re-imported)

TORCH_VERSION = torch.__version__  # (torch stays imported across the fixture's module swaps)
PTT = "models.demos.deepseek_v41_flash_d_p.tt"
PDIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "deepseek_v41_flash_d_p", "tt")


class _MockTTNN(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """ttnn and every ttnn.* module as MagicMocks (P's modules import; nothing here may reach a device)"""

    def find_spec(self, name, path, target=None):
        if name == "ttnn" or name.startswith("ttnn."):
            return importlib.util.spec_from_loader(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name)
        m.__path__ = []
        m.__spec__ = spec
        m.__name__ = spec.name
        return m

    def exec_module(self, module):
        pass


@pytest.fixture
def P(monkeypatch):
    """P's compressor / model / store_api under a mock ttnn; sys.modules restored after the test"""
    saved = dict(sys.modules)
    for k in [k for k in sys.modules if k == "ttnn" or k.startswith("ttnn.") or k.startswith(PTT)]:
        del sys.modules[k]
    finder = _MockTTNN()
    sys.meta_path.insert(0, finder)
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import compressor, store_api
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        monkeypatch.setenv("DS41_STORE", "paged")
        monkeypatch.setenv("DS41_HISTORY_SRC", "view")
        monkeypatch.setenv("DS41_INDEX_K_SOURCE", "store")
        monkeypatch.setenv("DS41_STATIC_TABLES", "off")
        monkeypatch.setenv("PONE_P_SLABS_OFF", "1")
        settings.refresh()
        yield types.SimpleNamespace(C=compressor, S=store_api, settings=settings, ttnn=sys.modules["ttnn"])
    finally:
        sys.meta_path.remove(finder)
        ours = lambda k: k == "ttnn" or k.startswith("ttnn.") or k.startswith(PTT)  # noqa: E731
        for k in [k for k in sys.modules if ours(k)]:
            del sys.modules[k]
        sys.modules.update({k: v for k, v in saved.items() if ours(k)})


def _tables(sp=4, tp=8, chunk=5120):
    w = chunk // sp
    geo = types.SimpleNamespace(sp=sp, tp=tp, n=sp * tp, chunk=chunk, w=w, stripe=w // tp)
    return types.SimpleNamespace(
        geo=geo, scalars=mock.MagicMock(name="scalars"), srv_row=mock.MagicMock(name="srv_row")
    )


def test_p_slabs_off_needs_every_condition(P, monkeypatch):
    """PONE_P_SLABS_OFF=1 counts only with a paged store, HISTORY_SRC=view, INDEX_K_SOURCE=store and STATIC_TABLES=off"""
    assert P.S.p_slabs_off()
    for k, v in (
        ("PONE_P_SLABS_OFF", "0"),
        ("DS41_STORE", "slab"),
        ("DS41_HISTORY_SRC", "slab"),
        ("DS41_INDEX_K_SOURCE", "served"),
        ("DS41_STATIC_TABLES", "on"),
    ):
        old = os.environ[k]
        monkeypatch.setenv(k, v)
        P.settings.refresh()
        assert not P.S.p_slabs_off(), k
        monkeypatch.setenv(k, old)
        P.settings.refresh()
    assert P.S.p_slabs_off()


@pytest.mark.parametrize("kind", ["ckv", "index_k"])
def test_slabless_cache_allocates_nothing_and_only_publishes(P, monkeypatch, kind):
    """the allocation guard: a TtServedRows built under p_slabs_off() makes no ttnn allocation, takes no engine slab / decoded-key /
    history buffer; write() publishes the chunk's natural rows to the store and bumps the version, nothing else; every freed member
    raises on use; free() is a no-op"""
    C = P.C
    boom = mock.MagicMock(side_effect=AssertionError("allocation in slab-less mode"))
    monkeypatch.setattr(C, "alloc_served", boom)
    monkeypatch.setattr(C, "_alloc_zeroed", boom, raising=False)
    monkeypatch.setattr(C.index_keys, "acquire", boom)
    monkeypatch.setattr(C.history_gather, "acquire", boom)
    monkeypatch.setattr(C, "AttnTable", boom)
    tt = P.ttnn
    tt.reset_mock()
    tab = _tables()
    if kind == "ckv":
        c = C.TtServedRows(tt.mesh, tab, 1044480, 512, 2, dedup=True, slab=None, attn_table=True)
    else:
        c = C.TtServedRows(
            tt.mesh, tab, 1044480, C.FP8_VALUES, 1, dedup=False, slab=None, fp8=True, mirrors=[None, None], layer=20
        )
    assert c.off and c.mirrors == [] and c.k8 is None and c.table is None and not c.history_gathered
    assert boom.call_count == 0
    allocs = [n for n, _a, _k in tt.mock_calls if any(w in n for w in ("allocate", "from_torch", "zeros", "to_device"))]
    assert not allocs, allocs
    assert c.crows > 0 and c.rows > 0  # (the geometry the indexer's capacity reads stays)
    for member in ("slab",) + (("served",) if kind == "index_k" else ()):
        with pytest.raises(AssertionError, match="is not kept"):
            getattr(getattr(c, member), "rows")
        with pytest.raises(AssertionError, match="is not kept"):
            bool(getattr(c, member))
    with pytest.raises(AssertionError, match="is not kept"):
        c.to_host(5120)
    c.hold_history(True, 2)  # (no history buffer: a no-op)
    assert boom.call_count == 0
    c.free()
    pub = []
    monkeypatch.setattr(P.S, "publish", lambda role, rows, lo, hi: pub.append((role, rows, lo, hi)) or True)
    c.store_role = ("latents" if kind == "ckv" else "keys", 2)
    rows = object()
    tab.srv_row.reset_mock()
    c.write(rows, 5120, 10240)
    assert pub == [(c.store_role, rows, 5120, 10240)] and c.version == 1
    assert tab.srv_row.call_count == 0
    with pytest.raises(AssertionError, match="write_local"):
        c.write_local(rows, 0, 5120)
    c.store_role = None
    with pytest.raises(AssertionError, match="must publish"):
        c.write(rows, 0, 5120)


def test_release_slab_and_engine_tensors(P, monkeypatch):
    """wire's Phase B order (P built and compiled on its slabs, then switched): release_p_slabs releases every non-shared cache's slabs
    (own tensors freed, the history / decoded-key buffers given back, k_served kept for the indexer) and frees the engine's
    compress_kv / index_k tensors, never 0_window_kv; a second call does nothing more"""
    C, S = P.C, P.S
    rel = []
    monkeypatch.setattr(C.index_keys, "release", lambda cache: rel.append(("keys", id(cache))))

    def fake_cache(fp8):
        c = C.TtServedRows.__new__(C.TtServedRows)
        c.off, c.fp8, c.k_served = False, fp8, fp8
        c.table = None
        c.history_gathered = False
        c.slab = mock.MagicMock(name="slab")
        c.served = mock.MagicMock(name="served") if fp8 else None
        c.mirrors = [mock.MagicMock(name="mirror")] if fp8 else []
        c.k8 = None
        return c

    def comp():
        return types.SimpleNamespace(ckv=fake_cache(False), index_k=fake_cache(True))

    st = types.SimpleNamespace(compress={2: comp(), 20: comp()}, shared_compress=())
    tail = types.SimpleNamespace(compress={20: st.compress[20]}, shared_compress=(20,))
    olds = {i: (c.ckv.slab, c.index_k.slab, c.index_k.served, c.index_k.mirrors[0]) for i, c in st.compress.items()}

    def t():
        x = mock.MagicMock()
        x.is_allocated.return_value = True
        return x

    by = {n: t() for n in ("0_window_kv", "1_compress_kv_r2", "2_index_k_r2", "3_compress_kv_r1", "4_index_k_r1")}
    kv = types.SimpleNamespace(by_config=by)
    P.ttnn.deallocate.reset_mock()
    out = S.release_p_slabs([st, tail], kv)
    assert out == dict(caches=4, engine_tensors=4), out
    freed = [c.args[0] for c in P.ttnn.deallocate.call_args_list]
    assert by["0_window_kv"] not in freed and all(by[n] in freed for n in by if n != "0_window_kv")
    for i, c in st.compress.items():
        for cache in (c.ckv, c.index_k):
            assert cache.off and cache.mirrors == [] and cache.k8 is None
            with pytest.raises(AssertionError, match="is not kept"):
                cache.slab.rows
        assert c.index_k.k_served  # (the indexer keeps the store's keys)
        for old in olds[i]:
            old.free.assert_called_once()
    assert sorted(x[0] for x in rel) == ["keys", "keys"]
    for x in by.values():
        x.is_allocated.return_value = False
    assert S.release_p_slabs([st], kv) == dict(caches=0, engine_tensors=0)
    monkeypatch.setenv("PONE_P_SLABS_OFF", "0")
    with pytest.raises(AssertionError, match="PONE_P_SLABS_OFF=1"):
        S.release_p_slabs([st], kv)


def test_model_guards_history_and_key_prefetch(P, monkeypatch):
    """the model's own readers: history_sources() is empty (no history buffer held, no history prefetch) and prefetch_index_keys skips a
    slab-less cache (its decoded-key buffer is gone; the indexer scores the store's keys)"""
    from models.demos.deepseek_v41_flash_d_p.tt import model as M

    cfg = types.SimpleNamespace(kv_source_of=lambda i: i, ratio=lambda i: 2)
    fake = types.SimpleNamespace(cfg=cfg, layers=[2, 8], _decoder_set=frozenset(), skip_mode="off")
    assert M.TtDS41Model.history_sources(fake) == set()
    monkeypatch.setenv("PONE_P_SLABS_OFF", "0")
    assert M.TtDS41Model.history_sources(fake) == {2, 8}
    monkeypatch.setenv("PONE_P_SLABS_OFF", "1")
    calls = []
    monkeypatch.setattr(M.index_keys, "prefetch", lambda cache, start: calls.append(cache))
    off = types.SimpleNamespace(k_served=True, off=True)
    on = types.SimpleNamespace(k_served=True, off=False)
    st = types.SimpleNamespace(compress={2: types.SimpleNamespace(index_k=off), 8: types.SimpleNamespace(index_k=on)})
    fake2 = types.SimpleNamespace(_kpf_start=5120, state=st, tail_of=None, index_sources=lambda: {2, 8})
    M.TtDS41Model.prefetch_index_keys(fake2)
    assert calls == [on]


# ---- no reader left: every read of a freed member in P's tt/ (AST), reviewed
FREED = {"slab", "served", "mirrors", "k8", "table", "history_rows", "history_key", "_history_tails", "_pos", "_slot"}
NAMES = ("self", "cache", "c", "ckv_cache", "ckv", "src", "target")
FILES = ("compressor.py", "indexer.py", "sparse_attention.py", "history_gather.py", "index_keys.py", "model.py")
# (file, function) -> why it cannot touch a slab-less cache's freed member on the view / store path
REVIEWED = {
    # reads a member the slab-less cache sets to None
    ("compressor.py", "TtCompressor.write"): "cache.table is None",
    ("compressor.py", "TtCompressor._write_from"): "cache.table is None",
    ("compressor.py", "TtCompressor._write_packed"): "only when cache.table.bfp4 (table None: never)",
    ("indexer.py", "TtIndexer.scores"): "cache.k8 is None",
    # TtServedRows internals: reached only from write's slab path (write returns first when off), to_host / load_host / served_bytes
    # (raise when off: tests / load_prefix only), free / release_slab (return first when off), hold_history (history_gathered False),
    # __init__ (returns before its allocations when off)
    ("compressor.py", "TtServedRows.__init__"): "slab-less: returns before",
    ("compressor.py", "TtServedRows._k8_free"): "write's slab path",
    ("compressor.py", "TtServedRows._k8_rows"): "write's slab path",
    ("compressor.py", "TtServedRows._owner_shards"): "to_host / served_bytes: raise when off",
    ("compressor.py", "TtServedRows._put"): "write's slab path, load_host",
    ("compressor.py", "TtServedRows._put8"): "write's slab path",
    ("compressor.py", "TtServedRows._put_into"): "write's slab path",
    ("compressor.py", "TtServedRows._region"): "write's slab path",
    ("compressor.py", "TtServedRows.free"): "returns first when off",
    ("compressor.py", "TtServedRows.hold_history"): "history_gathered False when off",
    ("compressor.py", "TtServedRows.load_host"): "raises when off (load_prefix / tests)",
    ("compressor.py", "TtServedRows.release_slab"): "returns first when off",
    ("compressor.py", "TtServedRows.served_bytes"): "raises when off (tests)",
    ("compressor.py", "TtServedRows.write"): "its slab path (returns first when off: publish only)",
    # behind a branch that returns first on the view / store path
    ("indexer.py", "TtIndexer._keys"): "INDEX_K_SOURCE=store returns the store's keys first",
    ("sparse_attention.py", "TtSparseAttention._compressed"): "__call__ returns _from_view first (HISTORY_SRC=view)",
    ("sparse_attention.py", "TtSparseAttention._static"): "STATIC_TABLES=on only (p_slabs_off needs off)",
    ("index_keys.py", "_decode"): "prefetch: skipped for slab-less caches; keys(): after the store branch",
    # history_gather: only from _compressed / prefetch_history / hold_history (all off on this path)
    ("history_gather.py", "_axes_rows"): "history gather",
    ("history_gather.py", "_full"): "history gather",
    ("history_gather.py", "_key"): "history gather",
    ("history_gather.py", "_pack"): "history gather",
    ("history_gather.py", "_pack_rows"): "history gather",
    ("history_gather.py", "_tail"): "history gather",
    ("history_gather.py", "gather"): "history gather",
    ("history_gather.py", "gather_axes"): "history gather",
    ("history_gather.py", "pack_own"): "history gather",
    ("history_gather.py", "prefetch"): "history gather (history_sources() empty)",
}


def _readers():
    hits = set()
    for fn in FILES:
        tree = ast.parse(open(os.path.join(PDIR, fn)).read())

        def walk(node, stack):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    walk(ch, stack + [ch.name])
                    continue
                if isinstance(ch, ast.Attribute) and ch.attr in FREED:
                    v = ch.value
                    if (isinstance(v, ast.Attribute) and v.attr in ("ckv", "index_k")) or (
                        isinstance(v, ast.Name) and v.id in NAMES
                    ):
                        hits.add((fn, ".".join(stack)))
                walk(ch, stack)

        walk(tree, [])
    return hits


def test_no_reader_of_freed_slabs_left_on_the_view_path():
    """every reader of a freed member in P's tt/ is reviewed (REVIEWED says why it cannot run on a slab-less cache on the view / store
    path): a new reader fails here until it is reviewed; and the branch orders REVIEWED relies on hold in the source"""
    found = {(f, q) for f, q in _readers() if not q.startswith(("WindowRing", "TtWindowCache", "WindowTables"))}
    found = {x for x in found if x[0] != "model.py" or "compress" in x[1].lower()}
    assert found - set(REVIEWED) == set(), sorted(found - set(REVIEWED))
    assert set(REVIEWED) - found == set(), sorted(set(REVIEWED) - found)  # (the list stays exact)

    def body(fn, qual):
        tree = ast.parse(open(os.path.join(PDIR, fn)).read())
        cls, name = qual.split(".")
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and n.name == cls:
                for m in n.body:
                    if isinstance(m, ast.FunctionDef) and m.name == name:
                        return ast.get_source_segment(open(os.path.join(PDIR, fn)).read(), m)
        raise AssertionError(qual)

    sa = body("sparse_attention.py", "TtSparseAttention.__call__")
    assert sa.index("store_api.view_on()") < sa.index("self._compressed(")
    kx = body("indexer.py", "TtIndexer._keys")
    assert kx.index("store_api.key_block_on()") < kx.index("index_keys.keys(") < kx.index("cache.slab")
    wr = body("compressor.py", "TtServedRows.write")
    assert wr.index("if self.off:") < wr.index("self._put(")
    fr = body("compressor.py", "TtServedRows.free")
    assert fr.index("if self.off:") < fr.index("self.slab")
    ini = body("compressor.py", "TtServedRows.__init__")
    assert ini.index("if self.off:") < ini.index("index_keys.acquire") < ini.index("alloc_served")
