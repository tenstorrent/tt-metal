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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import Mesh, PerRank, Single, ViewRank, cat, stack_ranks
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


# ------------------------------------------------------------------------------------------------------------------------------ trackernotes (D-738: the v3 smoke_trace failure)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import trackernotes as TN  # noqa: E402

_MP = "/home/ttuser/ssinghal/wt/qwen4_wide_g2b/models/demos/blackhole/qwen4_35b_a3b"
# the tracker's REAL report of the g2 v3 smoke_trace cell (dfl_kh/g2/g2v3_1215_1837Z_smoke_trace.log): 3 buffers, all the verify model's
_V3_REPORT = open(os.path.join(os.path.dirname(__file__), "host_stubs", "tracker_report_g2v3_smoke_trace.txt")).read()


def test_trackernotes_parse_names_the_three_v3_buffers():
    bs = TN.parse(_V3_REPORT)
    assert [b["id"] for b in bs] == [90478, 90660, 90700] and {b["owner"] for b in bs} == {"model"}
    assert [b["site"] for b in bs] == [
        "model.py:483 candidate_gather",
        "hc_program.py:235 allocate",
        "model.py:483 candidate_gather",
    ]
    assert [b["refs"][0].split(" Shape")[0] for b in bs] == [
        "self._cand",
        "self.R_head",
        "self._traces[('B', 8, None)][1]",
    ]
    assert not any(
        TN.hazard("model", b) for b in bs
    )  # the model's own buffers under the model's own trace: known, not a stop
    assert not any(
        TN.hazard("draft", b) for b in bs
    )  # ... and the model's by-design holders even under a drafter replay


def test_trackernotes_hazard_classes():
    drafter_buf = dict(id=1, op="o", owner="draft", site="mesh.py:1 f", refs=["self.rows Shape([1])"])
    loop_buf = dict(drafter_buf, owner="loop")
    model_other = dict(drafter_buf, owner="model", refs=["self.kv_new Shape([1])"])
    assert TN.hazard("model", drafter_buf) and TN.hazard("draft", drafter_buf) and TN.hazard("model", loop_buf)
    assert not TN.hazard("model", model_other)  # a model allocation under a model replay: pre-existing (K-H)
    assert TN.hazard(
        "draft", model_other
    )  # a model buffer alive under a DRAFTER replay that is not a by-design holder: the drafter's replay may overwrite it
    assert TN.hazard("draft", dict(model_other, refs=[]))  # unproven (no referrer found) = hazard
    assert TN.hazard("model", dict(drafter_buf, owner="unknown"))


def test_trackernotes_install_counts_and_never_raises():
    class T:
        calls = []
        text = _V3_REPORT

        @classmethod
        def verify_before_replay(cls, mesh, tid):
            cls.calls.append(tid)
            if live.get(tid):
                raise RuntimeError(cls.text)

    live = {}
    notes = TN.TrackerNotes()
    assert TN.install(notes, T=T, ids_of=lambda m, t: live.get(t, {})) is True
    assert TN.install(notes, T=T, ids_of=lambda m, t: {}) is False  # once
    T.verify_before_replay(None, 5)  # clean replay
    live[5] = {90478: "x", 90660: "y", 90700: "z"}
    for _ in range(3):
        T.verify_before_replay(
            None, 5
        )  # a model trace (not registered): flagged 3 times, the full report only the first time
    assert T.calls == [5, 5] and notes.flagged == {"draft": 0, "model": 3} and notes.hazard_replays == 0
    assert len(notes.known()) == 3 and "self._cand" in notes.known()[0] and "x3" in notes.known()[0]
    notes.mine.add(8)  # a drafter trace: the same buffers are the model's by-design holders: still not a hazard
    live[8] = {90478: "x"}
    T.verify_before_replay(None, 8)
    assert notes.flagged["draft"] == 1 and notes.hazard_replays == 0
    live[8] = {
        90478: "x",
        99: "w",
    }  # a new live set: the full report again, now with a buffer allocated by the drafter's code
    T.text = _V3_REPORT.replace(f"{_MP}/ttnn/model.py", f"{_MP}/ttnn/draft/mesh.py")
    T.verify_before_replay(None, 8)
    s = notes.summary()
    assert (
        s["hazard_replays"] == 1
        and s["hazards"][0].startswith("draft-replay x1: draft ")
        and "mesh.py:" in s["hazards"][0]
    )
    T.text = "RuntimeError of another kind"
    live[9] = {1: "q"}
    try:
        T.verify_before_replay(None, 9)
    except RuntimeError as e:
        assert "another kind" in str(e)
    else:
        raise AssertionError("a RuntimeError that is not the tracker's report must propagate")


def test_trace_stage_registers_its_trace_with_the_notes_and_replays_plainly(monkeypatch):
    ft = FakeTrace()
    ft.install(monkeypatch)
    TN.NOTES.mine.clear()
    st = M.TraceStage(None, lambda: "out", trace=True, warm=0)
    st()
    assert 7 in TN.NOTES.mine and [e[0] for e in ft.log] == ["begin", "end", "run"]
    st.release()
    assert 7 not in TN.NOTES.mine


def test_mesh_read_ranks_each_by_default_and_one_composer_read_opt_in(monkeypatch):
    """D-738 (2a): ``QWEN4_DRAFT_READ=mesh`` reads the per-chip top-16 with ONE composer read; the default stays the per-device reads. Same values either way."""
    shards = [torch.arange(28 * 16, dtype=torch.float32).reshape(1, 1, 28, 16) + 1000 * d for d in range(4)]
    calls = []
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: list(range(4)))
    monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda dev, dim: ("composer", dim))

    def to_torch(t, mesh_composer=None):
        calls.append(mesh_composer)
        return torch.cat(shards, 0) if mesh_composer else shards[t]

    monkeypatch.setattr(ttnn, "to_torch", to_torch)
    pl = Mesh.__new__(Mesh)
    pl.dev, pl.n = "mesh", 4
    t = SimpleNamespace(shape=(1, 1, 28, 16))
    want = torch.cat(shards, 3)
    monkeypatch.delenv("QWEN4_DRAFT_READ", raising=False)
    assert torch.equal(pl.read_ranks(t, 3), want) and calls == [None] * 4  # default: one read per device
    calls.clear()
    monkeypatch.setenv("QWEN4_DRAFT_READ", "mesh")
    assert torch.equal(pl.read_ranks(t, 3), want) and calls == [("composer", 0)]  # opt-in: one composer read


# ------------------------------------------------------------------------------------------------------------------------------ devmerge (D-738 2b): the key math in torch
def _two_step_merge(vals, gids, topk=16):
    """The device merge's math in numpy: (1) the candidates in ascending GLOBAL id order, (2) a STABLE top-k by value (equal values keep their positions): the host rule (value desc, id asc)."""
    by_id = np.argsort(gids, axis=-1, kind="stable")
    v, g = np.take_along_axis(vals, by_id, 1), np.take_along_axis(gids, by_id, 1)
    pos = np.argsort(-v, axis=-1, kind="stable")[:, :topk]
    return np.take_along_axis(g, pos, 1), np.take_along_axis(v, pos, 1)


def test_device_merge_two_steps_are_the_host_merge_rule_with_real_vocab_ids():
    rng = np.random.default_rng(3)
    per, tp, n = 62080, 4, 28  # the real shard: global ids up to 248319 (18 bits)
    big = 0
    for kind in ("normal", "ties", "neg", "mixed", "alltie"):
        local = np.stack([rng.choice(per, size=16, replace=False) for _ in range(n * tp)]).reshape(n, tp, 16)
        gid = (local + (np.arange(tp) * per)[None, :, None]).reshape(n, 64)
        if kind == "normal":
            v = rng.standard_normal((n, 64)) * 3
        elif kind == "ties":
            v = rng.choice([-1.5, 0.5, 2.25, 7.0], size=(n, 64))
        elif kind == "neg":
            v = -np.abs(rng.standard_normal((n, 64))) * 10 - 0.01
        elif kind == "mixed":
            v = (
                rng.choice([-1, 1], size=(n, 64))
                * np.abs(rng.standard_normal((n, 64)))
                * rng.choice([1e-3, 1.0, 50.0], size=(n, 64))
            )
        else:
            v = np.where(np.arange(n)[:, None] % 2 == 0, 3.0, -3.0) + 0 * gid
        v = torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float().numpy()
        perm = rng.permuted(np.tile(np.arange(16), (n * tp, 1)), axis=1).reshape(
            n, tp, 16
        )  # each chip's own order of its entries: arbitrary
        v = np.take_along_axis(v.reshape(n, tp, 16), perm, 2).reshape(n, 64)
        gid = np.take_along_axis(gid.reshape(n, tp, 16), perm, 2).reshape(n, 64)
        want_c, want_v = LS.merge_candidates(torch.from_numpy(v), torch.from_numpy(gid), 16)
        got_c, got_v = _two_step_merge(v, gid)
        assert (got_c == want_c.numpy()).all() and (got_v == want_v.numpy()).all(), kind
        big += int((got_c > 65535).sum())
    assert big > 0  # ids above the uint16 range are part of the test (the first device version saturated there)


def test_mesh_drafter_merge_arg_is_checked():
    try:
        M.MeshDrafter([], merge="bogus")
    except ValueError as e:
        assert "host | dev | check" in str(e)
    else:
        raise AssertionError("an unknown merge mode must raise")
