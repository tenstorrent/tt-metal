# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX slice 3a on the MOCK device (no kernel executes): the REAL ``QsaPrefill.steps`` of a cold prefill (dense chunk, sparse chunk, partial last page) on a real layer's weights, every ttnn call recorded (op name,
tensor shapes / dtypes / layouts, scalar and keyword arguments, a hash of every host tensor uploaded).

* ``test_flag_off_trace_equals_the_base_golden``: with ``chain.pidx is None`` the recorded call sequence is IDENTICAL to the one of the base commit (the slice-1a commit 7703f0daad6, before any 3a change), for a static-KV
  chain and a paged-KV chain: flag off is byte-identical at the op level (same ops, same shapes, same arguments, same order).  The golden is recorded WITH THIS FILE in the base tree:

      git archive 7703f0daad6 models | tar -x -C /tmp/idx_base      # copy this file into /tmp/idx_base/.../tests/ and run, in that tree on the built runtime:
      <python> models/demos/blackhole/qwen4_35b_a3b/tests/test_qsa_prefill_idx_trace_mock_device.py --dump tests/idx_3a_prefill_ops.golden.json

* ``test_flag_on_*``: with the paged index pool (``chain.idx`` = ``PagedIdx.alloc_pool``) the same chunks run through the real op validation of ``paged_fill_cache`` (INT32 page table), ``qsa_q4.idx_page_gather`` (G1),
  ``indexer_score_dsa`` over the ``[1,1,kvl,128]`` staging slab with ``cache_batch_idx=None`` (the [?] shape rule of PAGED_IDX_INTERFACE.md, at validation level), and ``topk_large_indices`` through the seam
  ``paged_idx.topk``; the page tables the prefill uploaded are exactly ``chunk_tables`` / ``stage_tables`` of the lane; none of the static idx ops runs.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_qsa_prefill_idx_trace_mock_device.py
"""

import hashlib
import inspect
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

GOLDEN = Path(__file__).with_name(
    "idx_3a_prefill_ops.golden.json"
)  # the composite path, recorded at the slice-1a commit 7703f0daad6
GOLDEN_ROWS = Path(__file__).with_name(
    "idx_3a_rows_ops.golden.json"
)  # the P4 rows path, recorded at the commit under the 3a rows wiring (P4 rows base on top of 3a part 1)
H, CTX, USER = 4, 4224, 1  # 4 pool users, 33 pages per lane (ctx 4224 = max_model_len 4096 + the 128-row decode window)
PLAN = [
    1024,
    2048,
    1000,
]  # dense chunk | sparse chunk (kvl 768) | sparse partial last page (kvl 1024); every start a multiple of 128
SCENARIOS = ("static_kv", "paged_kv")  # flag off
ROWS_SCENARIOS = ("static_kv_rows", "paged_kv_rows")  # flag off, ``QsaPrefill(rows=True)``


class Rec:
    def __init__(self):
        self.calls = []


def summ(v):
    """A stable JSON-able summary of one call argument."""
    if isinstance(v, ttnn.Tensor):
        return ["T", list(v.shape), str(v.dtype), str(v.layout)]
    if isinstance(v, torch.Tensor):
        h = hashlib.sha1(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
        return ["t", list(v.shape), str(v.dtype), h]
    if isinstance(v, np.ndarray):
        return ["n", list(v.shape), str(v.dtype), hashlib.sha1(v.tobytes()).hexdigest()[:12]]
    if isinstance(v, (list, tuple)):
        return [type(v).__name__, [summ(x) for x in v]]
    if isinstance(v, dict):
        return {str(k): summ(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    r = repr(v)
    return type(v).__name__ if "0x" in r or len(r) > 80 else r


class NS:
    """A recording proxy of a module / namespace: callables are wrapped, namespaces proxied, classes / constants passed through."""

    def __init__(self, obj, name, rec):
        self.__dict__.update(_obj=obj, _name=name, _rec=rec)

    def __getattr__(self, k):
        v = getattr(self._obj, k)
        full = f"{self._name}.{k}"
        if isinstance(v, types.ModuleType):
            return NS(v, full, self._rec)
        if callable(v) and not inspect.isclass(v):
            return wrap(v, full, self._rec)
        return v


def wrap(fn, name, rec):
    def f(*a, **kw):
        rec.calls.append([name, [summ(x) for x in a], {k: summ(x) for k, x in sorted(kw.items())}])
        return fn(*a, **kw)

    return f


def install(monkeypatch, rec):
    """Record every ttnn call of ``qsa_prefill`` / ``qsa_stock._rope`` / the seam ``paged_idx.topk`` and the G1 gather."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx

    proxy = NS(ttnn, "ttnn", rec)
    monkeypatch.setattr(qpf, "ttnn", proxy)
    monkeypatch.setattr(qsa_stock, "ttnn", proxy)
    monkeypatch.setattr(paged_idx, "ttnn", proxy)
    monkeypatch.setattr(qsa_q4, "idx_page_gather", wrap(qsa_q4.idx_page_gather, "qsa_q4.idx_page_gather", rec))
    monkeypatch.setattr(paged_idx, "topk", wrap(paged_idx.topk, "paged_idx.topk", rec))


@pytest.fixture(scope="module")
def world():
    os.chdir(Path(__file__).resolve().parents[5])
    try:
        w, cfg = qd.load_weights(3)
    except Exception as e:  # noqa: BLE001  (no checkpoint on this box)
        pytest.skip(f"no checkpoint: {e}")
    geom = cfg.per_chip(4).qsa
    ws = w.chip_shard(geom, 0)
    cos, sin = qd.rope_table_cfg(ws.dims, CTX + 8)
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield SimpleNs(ws=ws, cos=cos, sin=sin, dev=dev, hidden=ws.dims.hidden_size)
    ttnn.close_mesh_device(dev)


class SimpleNs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def build(world, scenario, pidx_on=False):
    """-> (prefill, paged_kv | None, pidx | None) on a fresh chain."""
    pk = pidx = None
    rowmap = None
    rows = scenario.endswith("_rows")
    scenario = scenario.removesuffix("_rows")
    if scenario != "static_kv":
        pk = PagedKV(H, H, CTX, shuffle_seeds=(3, 4))
        for lane in range(2 * H):
            pk.reserve(lane, 4100)
        rowmap = pk.rowmaps[0]
    shape = QsaShape.from_dims(world.ws.dims, users=H, ctx=CTX, rowmap=rowmap)
    chain = QsaChipStock(world.dev, world.ws, shape, 0)
    if pidx_on:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx

        pidx = paged_idx.PagedIdx(pk)
        chain.idx, chain.idx_flat, chain.pidx = (
            pidx.alloc_pool(world.dev),
            None,
            pidx,
        )  # what ``QsaChipStock(pidx=)`` / ``attach`` do (slice 2)
    pre = qpf.QsaPrefill(
        world.dev, chain, world.ws, world.cos, world.sin, sparse=True, expand="repeat", glue="nlp", rows=rows
    )
    if pk is not None:
        pre.rowmaps, pre.rm = pk.rowmaps, pk.rowmaps[0]
    return pre, pk, pidx


def run_plan(world, pre, plan=PLAN, user=USER):
    p0 = 0
    g = torch.Generator().manual_seed(1)
    for t in plan:
        xd = pre.upload(torch.randn(t, world.hidden, generator=g).bfloat16(), p0)
        for _, fn in pre.steps(xd, user, p0, t):
            fn()
        od = pre.t.pop("out")
        pre._free(*list(pre.t))
        ttnn.synchronize_device(world.dev)
        ttnn.deallocate(od)
        ttnn.deallocate(xd)
        p0 += t
    pre.free_prepared()


def trace(world, monkeypatch, scenario, pidx_on=False):
    pre, pk, pidx = build(world, scenario, pidx_on)
    rec = Rec()
    with monkeypatch.context() as m:
        install(m, rec)
        run_plan(world, pre)
    return rec.calls, pre, pk, pidx


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_flag_off_trace_equals_the_base_golden(world, monkeypatch, scenario):
    if not GOLDEN.exists():
        pytest.skip("no golden (recorded in the base tree with --dump)")
    calls, *_ = trace(world, monkeypatch, scenario)
    want = json.loads(GOLDEN.read_text())[scenario]
    assert len(calls) == len(want), (len(calls), len(want))
    for i, (g, w_) in enumerate(zip(json.loads(json.dumps(calls)), want)):
        assert g == w_, (i, g, w_)


def stage_frees(on, off, gathers):
    """deallocate calls of the staging slabs: those of a gather's stage signature that the flag-off trace does not make."""
    sigs = {json.dumps(g[1][2]) for g in gathers}

    def count(calls):
        return Counter(json.dumps(c[1][0]) for c in calls if c[0] == "ttnn.deallocate" and json.dumps(c[1][0]) in sigs)

    return sum((count(on) - count(off)).values())


@pytest.mark.parametrize("scenario", ROWS_SCENARIOS)
def test_flag_off_rows_trace_equals_the_golden(world, monkeypatch, scenario):
    if not GOLDEN_ROWS.exists():
        pytest.skip("no rows golden (recorded below the rows wiring with --dump-rows)")
    calls, *_ = trace(world, monkeypatch, scenario)
    want = json.loads(GOLDEN_ROWS.read_text())[scenario]
    assert len(calls) == len(want), (len(calls), len(want))
    for i, (g, w_) in enumerate(zip(json.loads(json.dumps(calls)), want)):
        assert g == w_, (i, g, w_)


def names(calls):
    return [c[0] for c in calls]


def test_flag_on_runs_the_paged_ops_through_op_validation(world, monkeypatch):
    calls, pre, pk, pidx = trace(world, monkeypatch, "paged_kv", pidx_on=True)
    n = names(calls)
    # per chunk: one paged_fill_cache (the chunk blocks), per SPARSE chunk one gather + one score with no slot + one seam top-k
    assert n.count("ttnn.experimental.paged_fill_cache") == len(PLAN)
    assert n.count("qsa_q4.idx_page_gather") == 2 and n.count("paged_idx.topk") == 2
    assert n.count("ttnn.experimental.topk_large_indices") == 2  # the seam calls the stock op
    assert n.count("ttnn.experimental.indexer_score_dsa") == 2
    # none of the static idx writes / reads: no update_padded_kv_cache of the idx cache (only the ring's, which stays per-user)
    assert n.count("ttnn.experimental.deepseek_prefill.update_padded_kv_cache") == len(
        PLAN
    )  # the ring of each chunk only
    # the score ran over the staging slab: [1,1,kvl,128] key, cache_batch_idx None, kv_len = kvl
    scores = [c for c in calls if c[0] == "ttnn.experimental.indexer_score_dsa"]
    for c, kvl in zip(scores, (768, 1024)):
        assert c[1][1] == ["T", [1, 1, kvl, 128], "DataType.BFLOAT16", "Layout.TILE"], c[1][1]
        assert c[2]["cache_batch_idx"] is None and c[2]["kv_len"] == kvl
    seam = [c for c in calls if c[0] == "paged_idx.topk"]
    assert [c[2]["valid_length"] for c in seam] == [768, 1024] and all(c[1][1] == 512 for c in seam)
    gathers = [c for c in calls if c[0] == "qsa_q4.idx_page_gather"]
    off, *_ = trace(world, monkeypatch, "paged_kv")
    assert stage_frees(calls, off, gathers) == len(gathers) == 2  # every staging slab is freed (once)


def test_flag_on_rows_path_scores_over_one_stage_per_chunk(world, monkeypatch):
    calls, pre, pk, pidx = trace(world, monkeypatch, "paged_kv_rows", pidx_on=True)
    n = names(calls)
    scores = [c for c in calls if c[0] == "ttnn.experimental.indexer_score_dsa"]
    gathers = [c for c in calls if c[0] == "qsa_q4.idx_page_gather"]
    seam = [c for c in calls if c[0] == "paged_idx.topk"]
    assert n.count("ttnn.experimental.paged_fill_cache") == len(PLAN)  # index_state is the same function
    assert (
        len(gathers) == 2 and len(scores) >= 2 and len(seam) == len(scores)
    )  # ONE gather per sparse chunk, one score + one seam top-k per sub-block
    assert n.count("ttnn.experimental.topk_large_indices") == len(seam)  # the seam calls the stock op
    assert all(c[2]["cache_batch_idx"] is None for c in scores)
    assert all(c[1][1][1][:2] == [1, 1] and c[1][1][1][3] == 128 for c in scores)  # the key is a [1,1,W,128] stage
    kv = [c[2]["kv_len"] for c in scores]
    assert all(k <= c[1][1][1][2] for k, c in zip(kv, scores))  # every sub-block's kv_len fits the chunk's slab
    assert all(c[2]["valid_length"] == k for c, k in zip(seam, kv))
    assert "ttnn.experimental.deepseek_prefill.update_padded_kv_cache" in n  # the ring stays per-user
    off, *_ = trace(world, monkeypatch, "paged_kv_rows")
    assert stage_frees(calls, off, gathers) == len(gathers)  # every staging slab is freed (once)


def uploads(calls, dtype):
    return [c[1][0] for c in calls if c[0] == "ttnn.from_torch" and c[1] and c[1][0][0] == "t" and dtype in c[1][0][2]]


def test_flag_on_uploaded_tables_are_the_lanes_page_tables(world, monkeypatch):
    calls, pre, pk, pidx = trace(world, monkeypatch, "paged_kv", pidx_on=True)

    def h(t):
        return summ(t)[3]

    want_chunks = []
    p0 = 0
    for t in PLAN:
        want_chunks.append(h(pidx.chunk_tables(0, USER, p0, t // 4, [0])[0]))
        p0 += t
    got_chunks = [x[3] for x in uploads(calls, "int32")]
    assert all(w in got_chunks for w in want_chunks)
    want_stage = [h(pidx.stage_tables(0, USER, kvl, [0])[0]) for kvl in (768, 1024)]
    got_stage = [x[3] for x in uploads(calls, "uint32")]
    assert all(w in got_stage for w in want_stage)


def test_flag_on_chain_pool_is_the_page_pool(world, monkeypatch):
    calls, pre, pk, pidx = trace(world, monkeypatch, "paged_kv", pidx_on=True)
    assert tuple(pre.chain.idx.shape) == (pk.n_pages, 1, 32, 128) and pre.chain.idx_flat is None
    fills = [c for c in calls if c[0] == "ttnn.experimental.paged_fill_cache"]
    assert all(c[1][0] == ["T", [pk.n_pages, 1, 32, 128], "DataType.BFLOAT16", "Layout.TILE"] for c in fills)
    assert [c[1][1][1][2] for c in fills] == [
        256,
        512,
        256,
    ]  # the blk rows of the three chunks: 256 / 512 / 250 blocks, padded to whole pages


def dump(path, scenarios=SCENARIOS):
    """Record the flag-off golden (run in the BASE tree) into ``path`` (stdout carries the runtime's log lines)."""
    ttnn_mod = ttnn
    out = {}
    os.chdir(Path(__file__).resolve().parents[5])
    w, cfg = qd.load_weights(3)
    ws = w.chip_shard(cfg.per_chip(4).qsa, 0)
    world_ = SimpleNs(
        ws=ws,
        cos=qd.rope_table_cfg(ws.dims, CTX + 8)[0],
        sin=qd.rope_table_cfg(ws.dims, CTX + 8)[1],
        dev=ttnn_mod.open_mesh_device(ttnn_mod.MeshShape(1, 1)),
        hidden=ws.dims.hidden_size,
    )
    mp = pytest.MonkeyPatch()
    for sc in scenarios:
        calls, *_ = trace(world_, mp, sc)
        out[sc] = json.loads(json.dumps(calls))
    ttnn_mod.close_mesh_device(world_.dev)
    Path(path).write_text(json.dumps(out, indent=0, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("--dump", "--dump-rows"):
        sys.exit("usage: --dump | --dump-rows <golden.json> (record in the base tree), or run under pytest")
    dump(sys.argv[2], SCENARIOS if sys.argv[1] == "--dump" else ROWS_SCENARIOS)
