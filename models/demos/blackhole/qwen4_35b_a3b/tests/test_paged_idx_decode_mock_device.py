# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QWEN4_PAGED_IDX decode wiring (slice 1b) on the MOCK device: the real ``QsaChipStock`` chain (layer 3 weights, MTP k=1 lanes, FAST chain) builds with and without the paged index and runs its
steps through op validation (no kernel EXECUTES on a mock device: values are the host reference, the silicon / ttsim gates are the rungs of slice 2).

* flag off: the op sequence of ``steps()`` (names, input shapes, keyword names) is the one the base tree (P1 + P3h + idx-w2, 5047efbdc06) records: ``idx_chain_off_ops.golden.json`` was recorded on that tree and
  is compared bit for bit here;
* flag on: the pool is the chain's ``idx`` (``[pages, 1, 32, 128]``, no flat slab), the writer gets ``tile_ids``, S1 + the pad replace ``indexer_score_dsa`` + ``segment_rows``, nothing writes the host inside the round
  body (a host write between begin / end trace capture is fatal), the table refreshes in place only when ``PagedKV.version`` moved.

Run through the built tree's runtime (stock-op JIT): ``$CLAUDE_JOB_DIR/tmp/runwire_mock.sh tests/test_paged_idx_decode_mock_device.py`` (p1/run_mock_built.sh with TB = this tree).
"""

import contextlib
import inspect
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable, PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

GOLDEN = Path(__file__).with_name("idx_chain_off_ops.golden.json")
NOISE = (
    "get_device_tensors",
    "to_torch",
    "deallocate",
)  # index_tail4 reads the position row at DESCRIPTOR BUILD (first call per program key only; one temp freed): program-cache dependent; frees are bookkeeping
CTX, U, RPU = 4224, 4, 2


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


@pytest.fixture(scope="module")
def weights():
    w, cfg = qd.load_weights(3)
    return w.chip_shard(cfg.per_chip(4).qsa, 0), cfg


def record(fn):
    """Run ``fn`` with every ``ttnn.<op>`` / ``qsa_q4.<op>`` the chain source calls wrapped: [[name, input shapes, sorted keyword names]]."""
    src = inspect.getsource(qs)
    calls, patches = [], []

    def wrap(orig, name):
        def w(*a, **k):
            shapes = [list(x.shape) for x in a if hasattr(x, "shape") and not isinstance(x, (np.ndarray, torch.Tensor))]
            calls.append([name, shapes, sorted(k)])
            return orig(*a, **k)

        return w

    for n in sorted(set(re.findall(r"ttnn\.((?:experimental\.)?\w+)\(", src))):
        if n.split(".")[-1][:1].isupper():
            continue
        obj, attr = (ttnn.experimental, n.split(".", 1)[1]) if n.startswith("experimental.") else (ttnn, n)
        orig = getattr(obj, attr, None)
        if callable(orig):
            patches.append(mock.patch.object(obj, attr, wrap(orig, n)))
    for n in sorted(set(re.findall(r"qsa_q4\.(\w+)\(", src))):
        orig = getattr(qsa_q4, n, None)
        if callable(orig):
            patches.append(mock.patch.object(qsa_q4, n, wrap(orig, "qsa_q4." + n)))
    for p in patches:
        p.start()
    try:
        fn()
    finally:
        for p in patches:
            p.stop()
    return calls


class Rig:
    def __init__(self, mesh, weights, paged_idx: bool, layers: int = 1, ksplit: bool = False, users: int = U):
        ws, cfg = weights
        self.mesh = mesh
        self.users = users  # users per chip: 4 = the B = 8 window (8 lanes), 2 = the B = 4 shape (4 lanes)
        self.pk = PagedKV(h=users, pool_users=users, ctx=CTX, shuffle_seeds=(1, 2))
        for lane in range(users):
            self.pk.reserve(lane, 1000 + 300 * lane)
        self.px = pi.PagedIdx(self.pk, layers=layers) if paged_idx else None
        self.shape = QsaShape.from_dims(
            ws.dims, users=users, ctx=CTX, rowmap=self.pk.rowmaps[0], pad_to=2112 if ksplit else 0
        )  # K-split: the sparse row is BODY + TAIL = 2112 wide (ksplit.split_tables)
        self.chain = QsaChipStock(
            mesh, ws, self.shape, 0, wdtype="bf8", sdpa_chunk=32, fused=True, mask_out=False, kv_mode="row",
            rows_per_user=RPU, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True, ksplit=ksplit,
            **({} if self.px is None else dict(pidx=self.px)),
        )  # fmt: skip
        width = self.shape.block_rows if self.px is None else pi.s1_width(self.shape.block_rows)
        BlockMapTable(mesh, self.pk, 0, RPU, width)
        self.pk.attach(self.chain)
        if self.px is not None:
            self.tab = pi.IdxTable(mesh, self.px, 0, RPU, self.shape.block_rows)
            self.px.attach(self.chain)
        cos, sin = qd.rope_table(cfg, CTX)
        self.si = qs.StepInputs(self.shape, 0, cos.float(), sin.float(), users, RPU)

    def feed(self, lp):
        host = self.si.host_lanes(lp)
        if self.px is not None:
            host.update(host_feed.LaneTables(self.si, host_feed.PIDX_NAMES)(lp))
        self.chain.set_inputs(host)
        self.chain.set_hidden(torch.randn(32, 2048))

    def run(self):
        calls = record(lambda: [fn() for _, fn in self.chain.steps()])
        return [c for c in calls if c[0] not in NOISE]


LP = [1000 + 7 * i for i in range(U * RPU)]


def test_flag_off_op_sequence_is_the_base_tree_golden(mesh, weights):
    rig = Rig(mesh, weights, paged_idx=False)
    assert rig.chain.pidx is None and rig.chain.idx_flat is not None
    rig.feed(LP)
    assert rig.run() == json.loads(GOLDEN.read_text())


def test_paged_idx_chain_builds_and_runs_through_op_validation(mesh, weights):
    rig = Rig(mesh, weights, paged_idx=True)
    ch, px = rig.chain, rig.px
    assert ch.pidx is px and ch.idx_flat is None and px.pools == [ch.idx]
    assert tuple(ch.idx.shape) == (rig.pk.n_pages, 1, 32, 128) and ch.idx.layout == ttnn.TILE_LAYOUT
    assert px.table is rig.tab and px.chains == [ch] and rig.tab.width == pi.table_width(rig.shape.block_rows)
    rig.feed(LP)
    for name in ("it_tile", "valid_rows", "bound"):
        assert name in ch.inp
    calls = rig.run()
    names = [c[0] for c in calls]
    off = [c[0] for c in json.loads(GOLDEN.read_text())]
    assert "qsa_q4.index_score_paged" in names and "pad" in names
    assert "qsa_q4.segment_rows" not in names and "experimental.indexer_score_dsa" not in names
    assert names.count("qsa_q4.index_tail4") == off.count("qsa_q4.index_tail4") == 2
    tails = [c for c in calls if c[0] == "qsa_q4.index_tail4"]
    assert all("tile_ids" in c[2] for c in tails)  # every index program writes through the host-fed page ids
    (s1,) = [c for c in calls if c[0] == "qsa_q4.index_score_paged"]
    w = pi.s1_width(rig.shape.block_rows)
    assert s1[2] == ["lanes", "row0", "segments"] and [4, 32, 128] == s1[1][0][1:]  # iqr [1, heads, 32, 128]
    assert [rig.pk.n_pages, 1, 32, 128] in s1[1] and [U * RPU, 1] in s1[1] and [U * RPU, 1, 1, w] in s1[1]
    assert names.count("experimental.topk_large_indices") == 1  # the seam still ends in the stock op
    # nothing else of the chain changed: the ops outside the index path are the base tree's, in the same order
    skip = {"qsa_q4.index_score_paged", "pad", "reshape", "qsa_q4.segment_rows", "experimental.indexer_score_dsa"}
    assert [n for n in names if n not in skip] == [n for n in off if n not in skip]


def test_the_top_k_goes_through_the_seam_with_the_padded_rows(mesh, weights):
    rig = Rig(mesh, weights, paged_idx=True)
    rig.feed(LP)
    seen = []
    real = pi.topk

    def spy(sc, k, **kw):
        seen.append((tuple(sc.shape), k, kw))
        return real(sc, k, **kw)

    with mock.patch.object(pi, "topk", spy):
        rig.run()
    assert seen == [
        ((1, 1, 32, pi.s1_width(rig.shape.block_rows)), rig.shape.topk, {})
    ]  # all 32 rows (dead rows padded), no valid_length in decode


def test_attach_refuses_a_chain_whose_pool_is_not_ours(mesh, weights):
    rig = Rig(mesh, weights, paged_idx=True)
    fake = SimpleNamespace(idx=object())
    with expect(RuntimeError, "not a pool of this PagedIdx"):
        rig.px.attach(fake)
    with expect(RuntimeError, "wiring is fixed"):
        rig.px.freeze()  # one chain of one layer attached: freeze works ...
        rig.px.attach(rig.chain)  # ... and nothing may attach afterwards


def test_no_host_io_inside_the_round_body(mesh, weights):
    """A host write OR read between begin_trace_capture / end_trace_capture is fatal: after one warm-up round (programs built, as the model's first eager round) the steps must not touch the host at all
    (the feeds and the table refresh happen before the round)."""
    rig = Rig(mesh, weights, paged_idx=True)
    rig.feed(LP)
    rig.run()  # warm-up (eager): the descriptor builds of the fused programs happen here
    rig.chain.free_all()
    rig.feed(LP)
    seen = []
    host_io = ("from_torch", "to_device", "copy_host_to_device_tensor", "to_torch", "from_device")

    def guard(name):
        real = getattr(ttnn, name)

        def f(*a, **k):
            if name != "from_torch" or k.get("device") is not None:
                seen.append(name)
            return real(*a, **k)

        return f

    with contextlib.ExitStack() as st:
        for name in host_io:
            st.enter_context(mock.patch.object(ttnn, name, guard(name)))
        rig.run()
    assert seen == [], seen


def test_persistent_paged_idx_tensors_keep_their_addresses_across_rounds(mesh, weights):
    """A trace replays the buffer ADDRESSES it captured: the pool, the shared S1 score buffer, the S1 table and every per-step feed (it_tile / valid_rows / bound included) must be the same buffers in every
    round, also after a page moved (table refresh) and a different lane mix was fed."""
    rig = Rig(mesh, weights, paged_idx=True)

    def addrs():
        feeds = {n: rig.chain.inp[n].buffer_address() for n in sorted(rig.chain.inp)}
        assert {"it_tile", "valid_rows", "bound"} <= set(feeds), sorted(feeds)
        return dict(
            pool=rig.chain.idx.buffer_address(),
            score=rig.px._score[1].buffer_address(),
            table=rig.tab.table.buffer_address(),
            **feeds,
        )

    rig.feed(LP)
    rig.run()
    first = addrs()
    rig.chain.free_all()
    rig.pk.release(1)
    rig.pk.reserve(1, 1900)  # the lane moves to new pages: the table is rewritten in place
    assert rig.px.refresh() is True
    rig.feed([600 + 11 * i for i in range(U * RPU)])  # a different mix (lane 0 reserved 1000 tokens)
    rig.run()
    assert addrs() == first


def test_table_refreshes_in_place_only_when_a_page_moved(mesh, weights):
    rig = Rig(mesh, weights, paged_idx=True)
    tab, pk = rig.tab, rig.pk
    assert tab.uploads == 1 and tab.seen == pk.version
    assert rig.px.refresh() is False and tab.uploads == 1  # nothing moved: no upload
    addr = tab.table.buffer_address()
    pk.release(3)
    pk.reserve(3, 700)  # new pages for the lane (version moves)
    assert rig.px.refresh() is True and tab.uploads == 2 and tab.seen == pk.version
    assert rig.px.refresh() is False and tab.uploads == 2
    assert tab.table.buffer_address() == addr  # in place: constant address (trace safe)
    host = tab.host_table(0)
    assert host.dtype == torch.uint32 and tuple(host.shape) == (1, 1, 32, tab.width)
    assert (host[0, 0, 0, : len(rig.px.lane_pages(0, 0))].numpy().astype(np.int64) == rig.px.lane_pages(0, 0)).all()


def test_build_refusals(mesh, weights):
    ws, _ = weights
    pk = PagedKV(h=U, pool_users=U, ctx=CTX)
    px = pi.PagedIdx(pk, layers=1)
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=CTX, rowmap=pk.rowmaps[0])
    base = dict(
        wdtype="bf8", sdpa_chunk=32, fused=True, mask_out=False, kv_mode="row", rows_per_user=RPU, idx_tail=True,
        sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True, pidx=px,
    )  # fmt: skip
    for drop in ("seg_mask", "mt_live"):
        with expect(ValueError, "FAST chain"):
            QsaChipStock(mesh, ws, shape, 0, **{**base, drop: False})
    with expect(ValueError, "FAST chain"):  # one row per user: the rows_per_user guard does not fire first
        QsaChipStock(mesh, ws, shape, 0, **{**base, "idx_tail": False, "rows_per_user": 1})
    with expect(ValueError, "TAILFUSE"):
        QsaChipStock(mesh, ws, shape, 0, **base, tail_fuse=True)
    with expect(ValueError, "row0 = 0"):  # f_s1_sel pads lane l to tile row l
        QsaChipStock(mesh, ws, shape, 16, **base)
    static = QsaShape.from_dims(ws.dims, users=U, ctx=CTX)  # a static slab pool: no paged pages to address
    with expect(ValueError, "FAST chain"):
        QsaChipStock(mesh, ws, static, 0, **base)


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


@pytest.mark.parametrize(
    "users", [U, 2]
)  # 4 users x 2 rows = 8 lanes (the B = 8 window), 2 users = 4 lanes (the B = 4 shape, where K-split is a default)
def test_paged_idx_under_ksplit_builds_and_runs_through_op_validation(mesh, weights, users):
    """B = 4 turns K-split (+ the K2a stream) on by default (``model.STACK_LEVERS``).  The index path has no K-split argument (``index_tail4`` / S1 / the pad / the seam never see the 544-wide KV rows); the K-split
    chain consumes the top-k ids as a free VIEW ``[32, 512] -> [32 k, 512 / k]`` (``selection_row_ks``), which needs the seam's output to be the stock ``[1,1,32,512]`` uint32 row-major tensor.  Every step of the paged-index K-split
    chain runs through the real op validation; the K-split ops (main tail, selection, post attention) are the same calls as the static K-split chain's.
    """
    static = Rig(mesh, weights, paged_idx=False, ksplit=True, users=users)
    assert (
        static.chain.ks is not None
        and static.chain.kv_cols == 544
        and static.chain.ks.k == 8
        and static.chain.ks.rows == 8 * users * RPU
    )
    static.feed(LP[: users * RPU])
    off = [c[0] for c in static.run()]
    rig = Rig(mesh, weights, paged_idx=True, ksplit=True, users=users)
    assert rig.chain.ks is not None and rig.chain.pidx is rig.px and rig.chain.idx_flat is None
    rig.feed(LP[: users * RPU])
    calls = rig.run()
    names = [c[0] for c in calls]
    assert (
        "qsa_q4.index_score_paged" in names and "qsa_q4.selection_row_ks" in off and "qsa_q4.selection_row_ks" in names
    )
    assert "qsa_q4.post_attention_ks" in names and "qsa_q4.main_tail_live" in names
    (sel,) = [c for c in calls if c[0] == "qsa_q4.selection_row_ks"]
    assert sel[1][0] == [1, 1, 32, 512]  # the seam's ids tensor, the shape the K-split view expects
    skip = {"qsa_q4.index_score_paged", "pad", "reshape", "qsa_q4.segment_rows", "experimental.indexer_score_dsa"}
    assert [n for n in names if n not in skip] == [
        n for n in off if n not in skip
    ]  # nothing else of the K-split chain changed


KS_GOLDEN = Path(__file__).with_name("idx_chain_off_ksplit_ops.golden.json")


@pytest.mark.parametrize("users", [U, 2])
def test_flag_off_ksplit_op_sequence_is_the_base_tree_golden(mesh, weights, users):
    """Flag off + K-split on (the B = 4 default): the static chain's op sequence is the one the base tree (5047efbdc06) records (``KS_GOLDEN``, recorded there for 4 and 2 users per chip)."""
    rig = Rig(mesh, weights, paged_idx=False, ksplit=True, users=users)
    assert rig.chain.pidx is None and rig.chain.ks is not None
    rig.feed(LP[: users * RPU])
    assert rig.run() == json.loads(KS_GOLDEN.read_text())[f"u{users}"]
