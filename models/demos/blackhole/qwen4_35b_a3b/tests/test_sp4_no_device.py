# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""No-device tests of the SP4 prefill schedule (``ttnn/prefill/sp4.py``) and the hand-off contract checker (``ttnn/prefill/contract.py``).

A toy numerical model stands in for the device ops: causal-cumsum "mixer" with a chunk carry (head-sliced over K devices, summed by the reduce-scatter), expert-sliced
"MoE", a per-token HC read/write, a PLE-like layer with a lag-9 dependency (the halo), a vocab-parallel head.  The SP4 pipeline (token shards, all-gather,
reduce-scatter, halo, last-row broadcast, candidate gather, chunk carries, pad rows, the ``PrefillDriver`` lifecycle on top) must reproduce the unsharded,
unchunked reference exactly (float64), for several prompt lengths and chunk sizes.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q <this file>
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.config import FULL, LINEAR
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4

H, K, V, LAYERS, PLE_AT = 8, 4, 40, 3, 1


@pytest.fixture(autouse=True)
def _float64():  # module-level set_default_dtype leaked into every other test file of the session
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class Model:
    """Shared random weights of the toy network."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g) * 0.3  # noqa: E731
        self.table = r(V, H)
        self.wm = [[r(H, H) for _ in range(K)] for _ in range(LAYERS)]  # head slice k of layer i
        self.we = [[r(H, H) for _ in range(K)] for _ in range(LAYERS)]  # expert slice k
        self.s = [r(H, H) for _ in range(LAYERS)]
        self.g_attn, self.g_mlp = r(LAYERS, 4), r(LAYERS, 4)
        self.a = r(H, H)  # PLE
        self.wv = r(H, V)  # head: column slice k = vocab shard k
        self.rows = r(V, H)  # "PLE table rows" of a token id

    def ple_rows(self, ids):
        return self.rows[ids].reshape(1, 1, -1, H)


def hc_read(R, g):
    block = (R * g.reshape(1, 4, 1, 1)).sum(1, keepdim=True)
    return block, torch.sigmoid(R.mean(-1, keepdim=True))


def hc_write(R, out, coef):
    return R + coef * out


# ---------------------------------------------------------------------------------------------------------------- reference
def reference(m: Model, ids: np.ndarray):
    """Unsharded, unchunked: returns (R_last [1,4,1,H] before the head, first token, per-layer total mixer state, PLE window)."""
    n = len(ids)
    R = m.table[ids].reshape(1, 1, n, H).repeat(1, 4, 1, 1)
    totals, win = [], None
    for i in range(LAYERS):
        if i == PLE_AT:
            gv = m.ple_rows(ids).repeat(1, 4, 1, 1) @ m.a + R
            xn = gv
            ext = torch.cat([torch.zeros(1, 4, 9, H), xn], dim=-2)
            R = R + gv + 0.5 * ext[..., :n, :]
            win = ext[..., n : n + 9, :]
        block, coef = hc_read(R, m.g_attn[i])
        y = torch.cumsum(block @ sum(m.wm[i]), dim=-2)
        totals.append(y[..., -1, :])
        R = hc_write(R, y, coef)
        block, coef = hc_read(R, m.g_mlp[i])
        R = hc_write(R, block @ sum(m.we[i]) + block @ m.s[i], coef)
    row = R[..., -1:, :]
    logits = row.sum(1) @ m.wv
    return row, int(logits.argmax()), totals, win


# ---------------------------------------------------------------------------------------------------------------- toy device views
class ToyLayer:
    kind = "gdn"

    def __init__(self, m, i, k, store):
        self.m, self.i, self.k, self.store = m, i, k, store

    def new_carry(self):
        return torch.zeros(1, 1, 1, H)

    def hc_read(self, which, R):
        return hc_read(R, (self.m.g_attn if which == "attn" else self.m.g_mlp)[self.i])

    def mixer(self, x_full, ctx, carry):
        y = torch.cumsum(x_full @ self.m.wm[self.i][self.k], dim=-2) + carry  # this head slice, all tokens
        carry.copy_(
            y[..., ctx.n_real - 1 : ctx.n_real, :]
        )  # carry = state after the last REAL token (pad rows never enter it)
        return y

    def shared(self, block):
        return block @ self.m.s[self.i]

    def routed(self, x_full, ctx):
        return x_full @ self.m.we[self.i][self.k]

    def combine(self, reduced, shared):
        return reduced + shared

    def hc_write(self, which, out, R, coef):
        return hc_write(R, out, coef)

    def hand_off(self, carry, binding, n):
        self.store[("gdn_state", self.i, self.k)] = carry.clone()
        return {"gdn_state": 1, "gdn_conv_ring": 1}


class ToyPle:
    def __init__(self, m, k, store):
        self.m, self.k, self.store = m, k, store

    def pre(self, rows, R):
        gv = rows.repeat(1, 4, 1, 1) @ self.m.a + R
        return gv, gv

    def tail(self, xn):
        return xn[..., -9:, :]

    def post(self, gv, xn, R, state):
        ext = torch.cat([state, xn], dim=-2)
        return R + gv + 0.5 * ext[..., : xn.shape[-2], :]

    def zero_state(self):
        return torch.zeros(1, 4, 9, H)

    def hand_off(self, window, binding, n):
        self.store[("ple_ring", self.k)] = window.clone()
        return {"ple_ring": 1, "ple_host_tail": 1}


class ToyOps:
    def __init__(self, m, k, store, kinds=None):
        self.m, self.k, self.store = m, k, store
        self.layer_ids = tuple(range(LAYERS))
        self.ple_layer = PLE_AT
        self.layers = [ToyLayer(m, i, k, store) for i in range(LAYERS)]
        self.ple = ToyPle(m, k, store)
        self.final_R = None
        self.token = None

    def stage(self, plan, ci):
        ids = plan.split(ci.tokens)[self.k]
        rows = plan.split(self.m.rows[ci.tokens])[self.k] * (
            np.arange(plan.m)[:, None] + self.k * plan.m < ci.chunk.n_real
        )
        return ids, torch.as_tensor(rows).reshape(1, 1, -1, H)

    def embed(self, staged):
        return self.m.table[staged[0]].reshape(1, 1, -1, H).repeat(1, 4, 1, 1)

    def ple_rows(self, staged):
        return staged[1]

    def take_row(self, R, row):
        return R[..., row : row + 1, :]

    def head(self, row, binding):
        v = V // K
        return (row.sum(1) @ self.m.wv)[..., self.k * v : (self.k + 1) * v]

    def finish_head(self, gathered, row, binding):
        self.store[("r_head_tap", self.k)] = row.clone()
        return int(gathered.argmax()), {"r_head_tap": 1, "first_token": 1}


def host_seams():
    return sp4.HostSeams(
        K,
        to_host=lambda x: x,
        to_dev=lambda x, d: x.clone(),
        cat=lambda xs: torch.cat(xs, dim=-2),
        add=lambda xs: sum(xs),
        split_rows=lambda t, k: list(t.chunk(k, dim=-2)),
        gather_candidates=lambda p: [torch.cat(p, dim=-1).clone() for _ in range(K)],
    )


def run(m, ids, chunk):
    store = {}
    views = [ToyOps(m, k, store) for k in range(K)]
    be = sp4.Sp4Backend(views, devices=K, resolve_lockstep=host_seams())
    layer_types = [LINEAR] * LAYERS
    # the checklist of the toy has no QSA layers: gdn_state / gdn_conv_ring per layer + the global items
    drv = d.PrefillDriver(be, d.SlotTable(4, 1024, 2), layer_types=layer_types, chunk=chunk, eos_token_id=0)
    res = drv.prefill_forward(ids.tolist(), "r0")
    return res, views, store


@pytest.mark.parametrize("chunk", [128, 256])
@pytest.mark.parametrize("n", [1, 5, 9, 127, 128, 129, 300, 512, 549])
def test_sp4_pipeline_equals_the_unsharded_reference(n, chunk):
    m = Model()
    ids = np.random.default_rng(n).integers(1, V, n)
    row, tok, totals, win = reference(m, ids)
    res, views, store = run(m, ids, chunk)
    assert res.first_token == tok and res.n_tokens == n
    for k in range(K):
        assert torch.allclose(store[("r_head_tap", k)], row, atol=1e-9), k
        assert torch.allclose(store[("ple_ring", k)], win, atol=1e-9), k
    for i in range(
        LAYERS
    ):  # head slices carry their own partial totals; the reduce-scatter sums them in the residual, here we check the sum of the slices
        tot = sum(store[("gdn_state", i, k)] for k in range(K)).reshape(1, 1, H)
        assert torch.allclose(tot, totals[i].reshape(1, 1, H), atol=1e-8), i
    assert res.handoff["position"] == n and res.handoff["lane_live"] is True


@pytest.mark.parametrize("buckets,chunk", [("128,512", 512), ("256,1024", 1024), ("128,256,512,1024", 256)])
@pytest.mark.parametrize("n", [1, 5, 127, 129, 300, 513, 549, 1000])
def test_sp4_pipeline_is_invariant_to_the_bucket_pad_width(monkeypatch, buckets, chunk, n):
    """D-343: with QWEN4_PF_WIDTH_BUCKETS every chunk is padded UP to a built width (a 549-token prompt runs 512 + 37 -> 128, or one 1024-row chunk: up to 28x pad rows, shards that hold NO real token): the first token,
    the head row, the PLE window and every layer's carry equal the unsharded reference, exactly as at the natural 128-aligned width.
    """
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", buckets)
    assert all(
        c.n_pad in {int(w) for w in buckets.split(",")} for c in d.plan_chunks(n, chunk)
    )  # the lever is in effect for the driver run below
    m = Model()
    ids = np.random.default_rng(n).integers(1, V, n)
    row, tok, totals, win = reference(m, ids)
    res, views, store = run(m, ids, chunk)
    assert res.first_token == tok and res.n_tokens == n
    for k in range(K):
        assert torch.allclose(store[("r_head_tap", k)], row, atol=1e-9), k
        assert torch.allclose(store[("ple_ring", k)], win, atol=1e-9), k
    for i in range(LAYERS):
        tot = sum(store[("gdn_state", i, k)] for k in range(K)).reshape(1, 1, H)
        assert torch.allclose(tot, totals[i].reshape(1, 1, H), atol=1e-8), i
    assert res.handoff["position"] == n


def test_pad_rows_never_reach_the_carry_or_the_window():
    """A prompt whose last chunk is mostly pad: the state after it equals the state of the unpadded reference (checked above for 129 / 549); here the pad content is poisoned."""
    m = Model()
    ids = np.random.default_rng(1).integers(1, V, 130)
    row, tok, totals, win = reference(m, ids)
    store = {}
    views = [ToyOps(m, k, store) for k in range(K)]
    be = sp4.Sp4Backend(views, devices=K, resolve_lockstep=host_seams())
    drv = d.PrefillDriver(
        be, d.SlotTable(4, 1024, 2), layer_types=[LINEAR] * LAYERS, chunk=128, eos_token_id=7
    )  # pad = token 7, not 0
    assert drv.prefill_forward(ids.tolist(), "r0").first_token == tok


def test_seam_counts_follow_the_schedule():
    m = Model()
    ids = np.random.default_rng(0).integers(1, V, 300)
    seen = []
    base = host_seams()

    def tap(first, seams):
        seen.append((first.kind, first.layer, first.block))
        return base(first, seams)

    store = {}
    be = sp4.Sp4Backend([ToyOps(m, k, store) for k in range(K)], devices=K, resolve_lockstep=tap)
    d.PrefillDriver(be, d.SlotTable(4, 1024, 2), layer_types=[LINEAR] * LAYERS, chunk=128).prefill_forward(
        ids.tolist(), "r0"
    )
    chunks = 3
    for kind, per_layer in (("ag", 2), ("rs", 2)):
        assert sum(1 for s in seen if s[0] == kind) == per_layer * LAYERS * chunks
    assert sum(1 for s in seen if s[0] == "halo") == chunks and sum(1 for s in seen if s[0] == "ple_window") == 1
    assert sum(1 for s in seen if s[0] in ("bcast", "candidate_gather")) == 2
    # per chunk the order is the schedule: ag, rs, ag, rs for every layer, halo before layer PLE_AT's first ag
    first = [s for s in seen[: 2 + 4 * LAYERS]]
    assert [s[0] for s in first][:4] == ["ag", "rs", "ag", "rs"] or first[0][0] == "halo"


def test_shard_plan():
    ch = d.Chunk(0, 0, 300, 384, True)
    p = sp4.ShardPlan(ch, 4)
    assert p.m == 96 and p.span(3) == (288, 384)
    assert [p.valid(i) for i in range(4)] == [96, 96, 96, 12]
    assert (p.last_owner, p.last_row) == (3, 11)
    assert [a.shape for a in p.split(np.zeros((384, 2)))] == [(96, 2)] * 4
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        sp4.ShardPlan(d.Chunk(0, 0, 100, 100, True), 4)


def test_lockstep_detects_diverging_slices():
    def g(kinds):
        for k in kinds:
            yield sp4.Seam(k, 0, "attn", 1)

    with pytest.raises(sp4.SeamMismatch):  # allow-pytest.raises: --noconftest
        sp4.drive_lockstep([g(["ag"]), g(["rs"])], lambda f, s: [0, 0])
    with pytest.raises(sp4.SeamMismatch):  # allow-pytest.raises: --noconftest
        sp4.drive_lockstep([g(["ag", "rs"]), g(["ag"])], lambda f, s: [0, 0])


# ---------------------------------------------------------------------------------------------------------------- contract checker
def _snap(scale=1.0):
    g = torch.Generator().manual_seed(1)
    return {
        "gdn_state[0]@0": torch.randn(8, 128, 128, generator=g) * scale,
        "gdn_conv_ring[0]@0": torch.randn(3, 2048, generator=g),
        "qsa_kv_rows[3]@0": torch.randn(37, 512, generator=g),
        "ple_ring@0": torch.randn(9, 4, 2048, generator=g),
        "r_head_tap@0": torch.randn(4, 2048, generator=g),
        "position": 37,
        "ple_host_tail": np.array([3, 4]),
    }


def test_contract_compare_passes_identical_and_flags_each_deviation():
    a = _snap()
    rep = ct.compare(a, _snap())
    assert ct.ok(rep) and not rep["missing"] and ct.summary(rep)["ok"]
    bad = _snap(scale=1.05)  # a 5 % gain error: PCC 1.0 but the gain window catches it
    assert not ct.ok(ct.compare(bad, a)) and not ct.compare(bad, a)["items"]["gdn_state[0]@0"]["ok"]
    b = _snap()
    b["gdn_conv_ring[0]@0"] = b["gdn_conv_ring[0]@0"].flip(0)  # a rotated ring (wrong slot phase) must fail
    assert not ct.ok(ct.compare(b, a))
    c = _snap()
    c["position"] = 38
    assert not ct.ok(ct.compare(c, a))
    miss = dict(a)
    del miss["ple_ring@0"]
    r = ct.compare(miss, a)
    assert r["missing"] == ["ple_ring@0"] and not ct.ok(r)
    nan = _snap()
    nan["r_head_tap@0"][0, 0] = float("nan")
    assert not ct.ok(ct.compare(nan, a))


def test_contract_ring_rows_are_rotation_agnostic():
    n = 10
    slots = [torch.full((1, 1, 4, 2), float(t)) for t in range(4)]  # slot s filled with s; token t sits in slot t % 4
    rows = ct.ring_rows(slots, n, 2, 4, 3)
    assert rows[:, 0].tolist() == [3.0, 0.0, 1.0]  # tokens 7, 8, 9 -> slots 3, 0, 1
    assert ct.ring_rows(slots, 2, 0, 4, 3)[0].tolist() == [0.0, 0.0]  # token -1: the zero row of a fresh sequence


def test_contract_expected_keys_cover_the_checklist():
    from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

    cfg = Qwen4Config.from_json(SNAPSHOT / "config.json")
    keys = ct.expected_keys(cfg.layer_types, range(cfg.num_hidden_layers), 4, lane=5)
    qsa = [i for i, t in enumerate(cfg.layer_types) if t == FULL]
    assert all(f"qsa_kv_rows[{i}]@{dev}" in keys for i in qsa for dev in (0, 1))  # lane 5 is pair 0: chips 0 and 1 only
    assert not any(f"qsa_kv_rows[{i}]@{dev}" in keys for i in qsa for dev in (2, 3))
    keys2 = ct.expected_keys(cfg.layer_types, range(cfg.num_hidden_layers), 4, lane=20)
    assert all(f"qsa_kv_rows[{i}]@2" in keys2 for i in qsa)
    gdn = [i for i, t in enumerate(cfg.layer_types) if t == LINEAR]
    assert sum(k.startswith("gdn_state[") for k in keys) == 4 * len(gdn)


def test_nonowner_max_abs_reads_only_the_other_pairs_slot():
    from types import SimpleNamespace as NS

    users, ctx = 16, 8
    pool = {
        d: {n: torch.zeros(users, ctx) for n in ("kv", "idx", "ring")} for d in range(4)
    }  # per device, per tensor: [users, rows]
    chain = NS(kv="kv", idx="idx", ring="ring")
    model = NS(layer_ids=[0, 3], layers=[NS(kind="gdn"), NS(kind="qsa", mix=NS(chain=chain))])
    read = lambda name, d: pool[d][name]  # noqa: E731
    assert ct.nonowner_max_abs(model, 5, read) == {
        f"{n}[3]@{d}": 0.0 for n in ("kv", "idx", "ring") for d in (2, 3)
    }  # lane 5: pair 0 owns
    pool[2]["kv"][5, 1] = 2.0  # the other pair's slot 5 was clobbered
    pool[0]["kv"][5, 1] = 9.0  # the owner's value is irrelevant
    pool[3]["idx"][4, 0] = 7.0  # a different slot of a non-owner: not this lane's business
    got = ct.nonowner_max_abs(model, 5, read)
    assert got["kv[3]@2"] == 2.0 and got["idx[3]@3"] == 0.0 and not any("@0" in k or "@1" in k for k in got)
    assert set(ct.nonowner_max_abs(model, 5, read, owners=lambda d: d == 2)) == {
        f"{n}[3]@{d}" for n in ("kv", "idx", "ring") for d in (0, 1, 3)
    }


def test_qsa_own_flags():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.sp4_dev import qsa_own_flags

    assert qsa_own_flags("0", (0, 1, 2, 3), 1) is None
    assert qsa_own_flags("auto", (0, 1, 2, 3), 1) == [0.0, 0.0, 1.0, 1.0]
    assert qsa_own_flags("auto", (0, 1, 2, 3), 0) == [1.0, 1.0, 0.0, 0.0]
    assert qsa_own_flags("auto", (0, 1), 0) is None  # one pair: every chip owns
    assert qsa_own_flags("1", (0, 1), 0) == [1.0, 1.0]
    assert qsa_own_flags("1,0", (0, 1), 0) == [1.0, 0.0]
    with pytest.raises(AssertionError):  # allow-pytest.raises: --noconftest
        qsa_own_flags("1,0,1", (0, 1), 0)


def test_backend_calls_begin_request_once_per_request():
    m, calls, store = Model(), [], {}

    class Ops(ToyOps):
        def begin_request(self, binding):
            calls.append((self.k, binding.user))

    views = [Ops(m, k, store) for k in range(K)]
    be = sp4.Sp4Backend(views, devices=K, resolve_lockstep=host_seams())
    drv = d.PrefillDriver(be, d.SlotTable(4, 1024, 2), layer_types=[LINEAR] * LAYERS, chunk=128, eos_token_id=0)
    ids = np.random.default_rng(3).integers(1, V, 200)  # two chunks: still ONE begin per request
    drv.prefill_forward(ids.tolist(), "r0", user=1)
    drv.release("r0")
    drv.prefill_forward(ids.tolist(), "r1", user=2)
    assert calls == [(k, 1) for k in range(K)] + [(k, 2) for k in range(K)]


def test_gain_skew_reports_one_sided_gains():
    rep = {
        "items": {
            f"gdn_state[{li}]@{d}": dict(gain=g)
            for (li, d), g in {(0, 0): 0.99, (0, 1): 1.02, (1, 0): 0.97, (1, 1): 0.98}.items()
        }
    }
    rep["items"]["qsa_kv_rows[3]@0"] = dict(gain=1.5)  # another kind: not counted
    sk = ct.gain_skew(rep, "gdn_state")
    assert (sk["n"], sk["below_1"], sk["above_1"]) == (4, 3, 1) and sk["worst"] == {"0": 1.02, "1": 0.97}
    assert ct.gain_skew(rep, "nothing")["n"] == 0


def test_ring40_profile_is_a_looser_tripwire_with_the_same_items():
    assert set(ct.TOLERANCES_RING40) == set(ct.TOLERANCES)
    for k, t in ct.TOLERANCES_RING40.items():  # never tighter than the 4-layer table
        assert (
            t.pcc <= ct.TOLERANCES[k].pcc
            and t.gain[0] <= ct.TOLERANCES[k].gain[0]
            and t.gain[1] >= ct.TOLERANCES[k].gain[1]
        )
    g = torch.Generator().manual_seed(0)
    b = torch.randn(8, 128, 128, generator=g)
    a = b + 0.29 * torch.randn(
        8, 128, 128, generator=g
    )  # PCC ~0.96, gain ~1: a deep-layer state of the accepted ring runs
    assert not ct.compare({"gdn_state[0]@0": a}, {"gdn_state[0]@0": b})["items"]["gdn_state[0]@0"]["ok"]
    assert ct.compare({"gdn_state[0]@0": a}, {"gdn_state[0]@0": b}, ct.PROFILES["ring40"])["items"]["gdn_state[0]@0"][
        "ok"
    ]
    assert not ct.compare({"gdn_state[0]@0": 0.8 * b}, {"gdn_state[0]@0": b}, ct.TOLERANCES_RING40)["items"][
        "gdn_state[0]@0"
    ][
        "ok"
    ]  # a 20 % scale error still trips
