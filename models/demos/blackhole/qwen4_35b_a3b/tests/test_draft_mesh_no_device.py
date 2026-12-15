# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the host logic of K-E phase 3 (``ttnn/draft/place.py``, ``mesh.py``, the new seams of ``lockstep.py``); the device path is ``tests/mesh_drafter_sim.py`` on ttsim (tp 4 view ranks == ``LockstepDrafter`` bit for bit, tp 1 SPMD on the
1 x 1 mesh) and the G-E4 window on the real 1 x 4 mesh: ``PerRank`` ops, ``stack_ranks`` (per-rank / replicated fields), the vectorised candidate merge against the python rule it replaced (ties included), the codebook row
ownership, ``run_lockstep``'s ``reduce`` seam, ``TraceStage`` (warm / capture / replay / identity check / failing capture), the SPMD top-k read and the per-device index staging of ``MeshDrafter``."""

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import lockstep as LS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import mesh as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import PerRank, Single, ViewRank, cat, stack_ranks
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

torch.set_num_threads(1)
CFG = DraftConfig(
    hidden=128,
    layers=2,
    nh=16,
    nkv=2,
    hd=8,
    inter=192,
    window=64,
    theta=1.0e4,
    block=8,
    mask_id=500,
    taps=(3, 5, 7, 9, 11),
    conv_k=2,
    conv_gs=16,
    rank=16,
    topk=4,
    vocab=512,
    mult=1.0,
)


# ------------------------------------------------------------------------------------------------------------------------------ PerRank
def test_perrank_ops_apply_to_every_part():
    parts = [torch.arange(24.0).reshape(4, 6) + 100 * r for r in range(3)]
    p = PerRank(parts)
    f = lambda t: t[:, 1:5].t().contiguous().reshape(2, 8).unsqueeze(0).permute(0, 2, 1).to(torch.bfloat16)
    got = f(p)
    assert isinstance(got, PerRank) and len(got) == 3 and got.dtype == torch.bfloat16 and got.dim() == 3
    for r in range(3):
        assert torch.equal(got.parts[r], f(parts[r]))


def test_cat_mixes_perrank_and_plain():
    a, z = PerRank([torch.ones(2, 3), 2 * torch.ones(2, 3)]), torch.zeros(1, 3)
    c = cat([a, z])
    assert (
        [tuple(x.shape) for x in c.parts] == [(3, 3), (3, 3)]
        and float(c.parts[1][0, 0]) == 2.0
        and float(c.parts[1][2, 0]) == 0.0
    )
    assert torch.equal(cat([z, z], 0), torch.zeros(2, 3))  # no PerRank: plain torch.cat


def test_stack_ranks_per_rank_vs_replicated(tmp_path):
    d = synth_draft(tmp_path, CFG, seed=3)
    raw = load_raw(d)
    shards = [shard_weights(raw, CFG, 4, r) for r in range(4)]
    st = stack_ranks(shards)
    assert st.shards == [s.shard for s in shards] and st.shard is shards[0].shard
    # replicated: the rank-0 tensor itself; per rank: PerRank holding each rank's own tensor
    for name in ("fc", "hidden_norm", "norm", "sel_proj"):
        assert getattr(st, name) is getattr(shards[0], name)
    for name in ("pred_cb", "succ_cb", "w_kv_all"):
        v = getattr(st, name)
        assert isinstance(v, PerRank)
        assert all(torch.equal(v.parts[r], getattr(shards[r], name)) for r in range(4))
    for i, ls in enumerate(st.layers):
        for name in ("in_ln", "post_ln", "q_norm", "k_norm", "a_kp", "m_kp", "a_base", "m_base"):
            assert getattr(ls, name) is getattr(shards[0].layers[i], name)
        for name in ("w_qkv", "w_o", "w_gu", "w_down"):
            v = getattr(ls, name)
            assert isinstance(v, PerRank) and all(
                torch.equal(v.parts[r], getattr(shards[r].layers[i], name)) for r in range(4)
            )
    # tp 1: nothing differs: no PerRank at all
    one = stack_ranks([shards[0]])
    assert not isinstance(one.pred_cb, PerRank) and one.layers[0].w_qkv is shards[0].layers[0].w_qkv


def test_places():
    x = PerRank([torch.zeros(1), torch.ones(1)])
    assert ViewRank(None, 1).part(x).item() == 1.0 and ViewRank(None, 1).part(torch.zeros(2)).shape == (2,)
    try:
        Single(None).part(x)
    except ValueError as e:
        assert "PerRank" in str(e)
    else:
        raise AssertionError("a PerRank tensor on a single-rank placement must raise")


# ------------------------------------------------------------------------------------------------------------------------------ merge / ownership
def _python_merge(vals, ids, topk):  # the rule ``selector_lockstep`` ran before the vectorised merge
    n = vals.shape[0]
    cand, val = torch.zeros(n, topk, dtype=torch.int64), torch.zeros(n, topk)
    for row in range(n):
        order = sorted(range(vals.shape[1]), key=lambda j: (-float(vals[row, j]), int(ids[row, j])))[:topk]
        cand[row], val[row] = ids[row, order], vals[row, order]
    return cand, val


def test_merge_is_value_desc_then_id_asc_with_heavy_ties():
    g = torch.Generator().manual_seed(0)
    tp, tk, n = 4, 16, 28
    levels = torch.tensor([20.0, 19.875, 19.75, 19.5, 18.0, 16.0, -0.0, 0.0, -3.0])
    vals = levels[torch.randint(0, len(levels), (n, tp * tk), generator=g)]  # plenty of exact ties, +-0 included
    ids = torch.stack([torch.randperm(tp * 62080, generator=g)[: tp * tk] for _ in range(n)])
    cand, val = LS.merge_candidates(vals, ids, tk)
    want_c, want_v = _python_merge(vals, ids, tk)
    assert torch.equal(cand, want_c) and torch.equal(val, want_v)
    assert cand.dtype == torch.int64 and tuple(cand.shape) == (n, tk)


def test_local_ids_every_id_has_exactly_one_owner():
    tp, per = 4, 128
    ids = torch.tensor([[0, 127, 128, 255, 256, 511, 300, 5]])
    loc = torch.stack([LS.local_ids(ids, d * per, per) for d in range(tp)])  # [tp, 1, 8]
    owned = loc != per  # the zero row index = per
    assert (owned.sum(0) == 1).all()
    assert torch.equal((loc * owned).sum(0) + torch.arange(tp).view(tp, 1, 1).mul(owned).sum(0) * per, ids)
    assert loc.min() >= 0 and loc.max() <= per


def test_pred_ids_shift():
    B, k, tk = 2, 3, 4
    cand = torch.arange(B * k * tk).reshape(B * k, tk)
    p = LS.pred_ids(np.array([7, 9]), cand, B, k, tk).reshape(B, k, tk)
    assert (p[:, 0] == torch.tensor([[7] * tk, [9] * tk])).all()
    assert torch.equal(p[:, 1:], cand.view(B, k, tk)[:, :-1])


# ------------------------------------------------------------------------------------------------------------------------------ run_lockstep reduce seam
def test_run_lockstep_reduce_is_called_per_yield_and_reduced_value_is_sent():
    class Rank:
        def __init__(self, v):
            self.v = v

        def block_steps(self, ids, T):
            a = yield self.v
            b = yield a + 1
            return ("done", self.v, a, b)

    seen = []

    def reduce(parts):
        seen.append(list(parts))
        return sum(parts)

    out = LS.run_lockstep([Rank(1), Rank(2), Rank(4)], None, None, reduce)
    assert seen == [[1, 2, 4], [8, 8, 8]] and out == ("done", 1, 7, 24)


# ------------------------------------------------------------------------------------------------------------------------------ TraceStage
class FakeTrace:
    def __init__(self, fail=False):
        self.log, self.fail = [], fail

    def install(self, monkeypatch):
        monkeypatch.setattr(ttnn, "begin_trace_capture", self._begin)
        monkeypatch.setattr(ttnn, "end_trace_capture", lambda dev, tid, cq_id=0: self.log.append(("end", tid)))
        monkeypatch.setattr(
            ttnn, "execute_trace", lambda dev, tid, cq_id=0, blocking=False: self.log.append(("run", tid))
        )
        monkeypatch.setattr(ttnn, "release_trace", lambda dev, tid: self.log.append(("release", tid)))

    def _begin(self, dev, cq_id=0):
        if self.fail:
            raise RuntimeError("TT_THROW: Not supported for slow dispatch\nmore")
        self.log.append(("begin", 7))
        return 7


def test_trace_stage_warm_capture_replay(monkeypatch):
    ft = FakeTrace()
    ft.install(monkeypatch)
    calls = []
    st = M.TraceStage(None, lambda a, k: calls.append((a, k)) or ("out", len(calls)), trace=True, warm=2)
    t = object()
    r = [st(t, 7), st(t, 7), st(t, 7), st(t, 7), st(t, 7)]
    assert [c[1] for c in calls] == [7, 7, 7]  # 2 warm eager + the capture; the replays do not run the python body
    assert r[:2] == [("out", 1), ("out", 2)] and r[2] == r[3] == r[4] == (
        "out",
        3,
    )  # the captured outputs are returned by every replay
    assert [e[0] for e in ft.log] == ["begin", "end", "run", "run", "run"]  # the capturing call also executes
    try:
        st(object(), 7)
    except RuntimeError as e:
        assert "persistent" in str(e)
    else:
        raise AssertionError("a different tensor after the capture must raise")
    st.release()
    assert ft.log[-1] == ("release", 7)


def test_trace_stage_failing_capture_falls_back_to_eager_and_reports(monkeypatch):
    ft = FakeTrace(fail=True)
    ft.install(monkeypatch)
    n = []
    st = M.TraceStage(None, lambda: n.append(1) or len(n), trace=True, warm=1)
    assert [st(), st(), st(), st()] == [
        1,
        2,
        3,
        4,
    ]  # the failed capture re-runs the body eagerly, later calls stay eager
    assert st.error.startswith("RuntimeError: TT_THROW") and "\n" not in st.error and not ft.log
    off = M.TraceStage(None, lambda: 0, trace=False)
    off(), off(), off()
    assert off.tid is None and off.error is None


def test_trace_stage_allocation_tracker_report_is_a_diagnostic_not_a_stop(monkeypatch):
    """TT_METAL_TRACE_ALLOC_TRACKING=1 makes ``execute_trace`` raise while a buffer allocated after a capture is alive: the stage records the report, replays anyway, and re-raises anything else."""
    ft = FakeTrace()
    ft.install(monkeypatch)
    mode = []

    def guarded(dev, tid, cq_id=0, blocking=False):
        if mode:
            raise RuntimeError(mode[0])
        ft.log.append(("run", tid))

    monkeypatch.setattr(ttnn, "execute_trace", guarded)
    monkeypatch.setattr(
        ttnn,
        "_ttnn_execute_trace",
        lambda dev, tid, cq_id=0, blocking=False: ft.log.append(("raw", tid)),
        raising=False,
    )
    st = M.TraceStage(None, lambda: "out", trace=True, warm=0)
    st()  # the capture (+ its replay)
    mode.append("Found 1 device buffer(s) still alive before trace replay. Buffer 5 [op: matmul]")
    assert st() == "out" and st() == "out"
    assert st.unsafe_n == 2 and len(st.unsafe) == 2 and ft.log[-2:] == [("raw", 7), ("raw", 7)]
    mode[0] = "something else"
    try:
        st()
    except RuntimeError as e:
        assert "something else" in str(e)
    else:
        raise AssertionError("another RuntimeError must not be swallowed")


def test_traced_stage_a_returns_persistent_topk_and_no_hidden(monkeypatch):
    d, place = _drafter(True)
    d.trace, d.keep_hidden, d.B = True, False, 4
    d.ks, d.rows = (7,), {7: "rows"}
    d.tkv, d.tki = {7: ["pv"]}, {7: ["pi"]}
    r0 = d.ranks[0]
    r0.head, r0.mm = "head", lambda a, b: "logits"
    r0.select_rows = lambda hid, k, out=None: out
    d._block = lambda taps: "hid"
    monkeypatch.setattr(ttnn, "topk", lambda x, **kw: ("v_tmp", "i_tmp"))
    monkeypatch.setattr(ttnn, "copy", lambda a, b: b)  # the in-trace copy returns the persistent destination
    hid, outs = d._stage_a(None, 7)
    assert hid is None and outs == [("pv", "pi")]
    d.trace, d.keep_hidden = False, True  # eager: the fresh tensors and the hidden
    assert d._stage_a(None, 7) == ("hid", [("v_tmp", "i_tmp")])


# ------------------------------------------------------------------------------------------------------------------------------ MeshDrafter host parts
def _drafter(spmd, tp=4, B=4, n_dev=4):
    place = SimpleNamespace(n=n_dev if spmd else 1)
    r = SimpleNamespace(place=place)
    ranks = [r] if spmd else [SimpleNamespace(place=SimpleNamespace(n=1)) for _ in range(tp)]
    d = M.MeshDrafter.__new__(M.MeshDrafter)
    d.spmd, d.tp, d.B, d.ranks, d.cfg = spmd, tp, B, ranks, CFG
    d.per = CFG.vocab // tp
    return d, place


def test_read_topk_spmd_is_rank_major_with_global_ids():
    d, place = _drafter(True)
    tk, n = CFG.topk, 6
    v = [torch.full((1, 1, n, tk), float(r)) + torch.arange(tk) for r in range(4)]
    i = [torch.arange(tk).expand(1, 1, n, tk) + 10 * r for r in range(4)]
    place.read_ranks = lambda t, dim: torch.cat(t, dim)  # t = the per-device list stands in for the mesh tensor
    vals, ids = d._read_topk([(v, i)], n)
    assert tuple(vals.shape) == (n, 4 * tk) == tuple(ids.shape)
    for r in range(4):
        assert torch.equal(vals[:, r * tk : (r + 1) * tk], v[r].reshape(n, tk))
        assert torch.equal(ids[:, r * tk : (r + 1) * tk], i[r].reshape(n, tk) + r * d.per)


def test_stage_host_feeds_cand_vals_and_per_device_indices(monkeypatch):
    d, _ = _drafter(True)
    B, k, tk = 4, 3, CFG.topk
    fed, copies = [], []
    r0 = d.ranks[0]
    r0.place.feed = lambda t, parts, dt, ly: fed.append((t, [p.clone() for p in parts]))
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda h, t: copies.append(t))
    d.cand, d.vals, d.pidx, d.sidx = {k: "cand"}, {k: "vals"}, {k: ["pidx"]}, {k: ["sidx"]}
    g = torch.Generator().manual_seed(1)
    cand = torch.randint(0, CFG.vocab, (B * k, tk), generator=g)
    x = np.array([3, 5, 7, 9])
    d._stage_host(k, x, cand, torch.randn(B * k, tk))
    assert copies == ["cand", "vals"]
    (tp_, pp), (ts_, ss) = fed
    assert (tp_, ts_) == ("pidx", "sidx") and len(pp) == len(ss) == 4
    pred = LS.pred_ids(x, cand, B, k, tk)
    for dev in range(4):  # device d answers exactly the ids it owns, the zero row (index per) for the rest
        owned = (pred // d.per) == dev
        assert torch.equal(pp[dev] == d.per, ~owned) and torch.equal(
            pp[dev][owned], (pred % d.per)[owned].to(torch.int32)
        )
        owned_s = (cand // d.per) == dev
        assert torch.equal(ss[dev] == d.per, ~owned_s)


def test_ccl_reduce(monkeypatch):
    assert M.ccl_reduce(1)(["x"]) == "x"
    calls = []
    monkeypatch.setattr(ttnn, "all_reduce", lambda t, **kw: calls.append((t, kw)) or "red")
    assert M.ccl_reduce(4)(["p"]) == "red"
    t, kw = calls[0]
    assert (
        t == "p"
        and kw["cluster_axis"] == 1
        and kw["topology"] == ttnn.Topology.Ring
        and kw["memory_config"] == ttnn.DRAM_MEMORY_CONFIG
    )
    M.ccl_reduce(4, num_links=2)(["q"])
    assert calls[1][1]["num_links"] == 2


def test_load_ring_rewrites_the_existing_ring_in_place():
    """G-E4 traced 17:31Z: a second ``load_ring`` (the next lane group) rebound ``ringK`` / ``ringV`` to new tensors while the captured traces kept the old addresses (group 1 proposals_equal 0.00): it must write in place."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DraftTT

    class Dev:  # a stand-in device tensor: the shape it was allocated with
        shape = (4, 1, 8, 16)

    class Place:
        def __init__(self):
            self.refilled, self.put_ = [], []

        def refill(self, t, x, dtype, layout):
            self.refilled.append((t, tuple(x.shape)))

        def put(self, x, dtype, layout):
            self.put_.append(1)
            return Dev()

    d = DraftTT.__new__(DraftTT)
    d.place, d.cfg = Place(), SimpleNamespace(layers=2)
    d.ringK, d.ringV = [Dev(), Dev()], [Dev(), Dev()]
    old = list(d.ringK) + list(d.ringV)
    ring = SimpleNamespace(K=torch.zeros(2, 4, 8, 1, 16), V=torch.zeros(2, 4, 8, 1, 16))
    d.load_ring(ring)
    assert (
        d.ringK + d.ringV == old and len(d.place.refilled) == 4 and not d.place.put_
    )  # same objects, written in place
    d.load_ring([ring, ring])  # the SPMD rank: a list of per-device host rings -> PerRank parts
    assert d.ringK + d.ringV == old and len(d.place.refilled) == 8
    big = SimpleNamespace(K=torch.zeros(2, 4, 16, 1, 16), V=torch.zeros(2, 4, 16, 1, 16))
    d.load_ring(big)  # another shape: a new tensor (nothing can have captured a ring that does not fit)
    assert len(d.place.put_) == 4 and d.ringK[0] is not old[0]
