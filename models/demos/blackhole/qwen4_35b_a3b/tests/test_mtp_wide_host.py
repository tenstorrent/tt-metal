# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-720): the host logic of ``ttnn/mtp_wide.py`` (the W-row round) on a FAKE device: a toy bigram language model is the "target", the fake round computes its argmax rows from the ids the model uploaded, the
fake commit advances the history by ``adv``.  Gates: ``generate_wide`` emits exactly the plain greedy ids for EVERY draft pattern (oracle / corrupted / zeros / random) at every compiled width (the
production-W=2 equivalence the G1 window repeats on silicon), positions / PLE contexts / lane tables stay consistent, the commit uses the round's width, the K-F adapter accepts the model's interface, and every refusal
(K2 off, mismatched flags, non-compile (B, W), ablation without the timing acknowledgement, the K-B1 / K-A seams) is loud.  The device ops are covered by the mock-device test + G-H1."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build, mtp_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide as kf

CTX_LEN = 2  # n-gram context tokens per lane of the fake PLE host


def lm(prev, cur):
    """The toy target: the greedy next token after the bigram (prev, cur)."""
    return int((prev * 31 + cur * 17 + 7) % 997) + 3


def greedy(prompt, n):
    prev, cur, out = (prompt[-2] if len(prompt) > 1 else 0), prompt[-1], []
    for _ in range(n):
        nxt = lm(prev, cur)
        out.append(nxt)
        prev, cur = cur, nxt
    return out


class FakeDevice:
    """Committed history + the pending round of B users; stands in for every device buffer the model feeds / reads."""

    def __init__(self, B, cfg, check_pos=True):
        self.B, self.hist, self.round_tokens, self.ids, self.lane_pos, self.y_row = (
            B,
            [[] for _ in range(B)],
            None,
            None,
            None,
            None,
        )
        self.cfg, self.check_pos = cfg, check_pos
        self.log, self.captures, self.replays = [], [], []
        self.ctx_host = np.zeros((32, CTX_LEN), dtype=np.int64)

    def reset(self):
        self.hist = [[] for _ in range(self.B)]
        self.ctx_host[:] = 0

    def run_round(self, w, flags):
        B, ids = self.B, self.ids
        if (
            self.check_pos
        ):  # the QSA lane tables the layers were fed: lane j of user u sits at the committed length + j (the K-D lane layout)
            for pair in (0, 1):
                for i, u in enumerate(I.users_of_pair(self.cfg, pair)):
                    for j in range(self.cfg.W):
                        assert self.lane_pos[I.lane_row(self.cfg, pair, i, j)] == len(self.hist[u]) + j, (pair, i, u, j)
        toks = np.stack([ids[j * B : (j + 1) * B] for j in range(w)], axis=1)  # compact row j B + u
        self.round_tokens = toks
        y = np.zeros((B, w), dtype=np.int64)
        for u in range(B):
            seq = self.hist[u] + toks[u].tolist()
            n0 = len(self.hist[u])
            for j in range(w):
                i = n0 + j
                y[u, j] = lm(seq[i - 1] if i > 0 else 0, seq[i])
        row = np.zeros(32, dtype=np.int64)
        for j in range(w):
            row[j * B : (j + 1) * B] = y[:, j]
        self.y_row = torch.from_numpy(row)

    def advance(self, adv):
        for u in range(self.B):
            self.hist[u].extend(self.round_tokens[u, : int(adv[u])].tolist())


class FakeLayer:
    def __init__(self, dev, kind, name):
        self.dev, self.kind, self.name = dev, kind, name
        self.pos_feeds, self.commits = [], []

    def set_lane_pos(self, lp, pd=None, pairs=None):
        self.pos_feeds.append((list(lp), pd, pairs))
        self.dev.lane_pos = list(lp)

    def commit_vk(self, k=None):
        self.commits.append(k)


class FakeVk:
    def __init__(self, dev, cfg, widths):
        self.dev, self.cfg, self.widths, self.pd = dev, cfg, widths, None
        self.w, self.selected, self.adv_log, self.masks = cfg.W, [], [], 0
        self.dead_rows = "off"

    def select(self, w):
        assert w in self.widths
        self.w = w
        self.selected.append(w)

    def set_adv(self, adv):
        self.adv_log.append(np.asarray(adv).tolist())
        self.dev.advance(adv)

    def derive_masks(self):
        self.masks += 1


class FakePle:
    def __init__(self, dev, W):
        self.dev, self.W, self.calls, self.committed = dev, W, [], []

    def set_taps(self, pos, w=None):
        self.calls.append(("taps", np.asarray(pos).tolist(), w))

    def set_write0(self, pos):
        self.calls.append(("write0", np.asarray(pos).tolist()))

    def set_write(self, c, pos, adv):
        self.calls.append(("write", c, np.asarray(pos).tolist(), np.asarray(adv).tolist()))

    def commit(self, w=None):
        self.committed.append(w)


class FakeDriver:
    def __init__(self):
        self.syncs, self.captures, self.replays, self.released = 0, [], [], []

    def sync(self):
        self.syncs += 1

    def capture(self, fn):
        self.captures.append(fn)
        return ("trace", len(self.captures)), None

    def replay(self, handle, blocking=False):
        self.replays.append(handle)

    def release(self, handle):
        self.released.append(handle)


class FakeParts:
    def __init__(self, dev, host, devices=1):
        self.dev, self.ple_host, self.devices, self.ple_uploads = dev, host, devices, []
        self.disagree = None
        self.read_log = []
        self.dev0_error = False

    def upload_ids(self, ids, buf):
        self.dev.ids = np.asarray(ids).astype(np.int64).copy()

    def upload_ple_rows(self, rows, buf):
        self.ple_uploads.append(buf)

    def read_tokens(self, row, cand, chip):
        self.read_log.append("read_tokens")
        return self.dev.y_row

    def read_tokens_all(self, row):
        self.read_log.append("read_all")
        a = self.dev.y_row.reshape(1, -1).repeat(self.devices, 1).clone()
        if self.disagree is not None:
            a[self.disagree, 3] += 1
        return a

    def read_all_async(self, tensors):
        self.read_log.append("async")
        return ("pending",)

    def read_all_finish(self, pending):
        assert pending == ("pending",)
        self.read_log.append("finish")
        return [self.read_tokens_all(None)]

    def read_dev0_async(self, tensors):
        self.read_log.append("async0")
        if self.dev0_error:
            raise RuntimeError("no device-0 read")
        return ("pending0",)

    def read_dev0_finish(self, pending):
        assert pending == ("pending0",)
        self.read_log.append("finish0")
        return [self.dev.y_row.clone()]


class FakeTable:
    def lookup_tokens_lanes(self, tokens, contexts):
        n, R = tokens.shape
        rows = np.zeros((n, R, 4), dtype=np.int16)
        hist = np.concatenate([contexts, tokens], axis=1)
        ctx_after = np.stack([hist[:, r : r + contexts.shape[1]] for r in range(R + 1)], axis=1)
        return rows, ctx_after


def make_model(
    B=4, W=8, widths=None, trace=False, ple=True, devices=1, check_chips=False, context=4096, check_pos=True
):
    widths = tuple(widths or (W,))
    m = MtpWideModel.__new__(MtpWideModel)
    dev = FakeDevice(B, WP.cfg_of(B, W), check_pos)
    m.dev = dev
    m.W, m.K, m.B, m.h, m.wcfg, m.widths = W, W - 1, B, (B + 1) // 2, WP.cfg_of(B, W), widths
    m.opts = SimpleNamespace(context=context, use_trace=trace, users=32)
    m.pairs = m.feed_pairs = None
    m.lane_mutation = 0
    m.check_chips, m.async_read = check_chips, True
    m.v2 = m.vk = FakeVk(dev, m.wcfg, widths)
    m.layers = [FakeLayer(dev, "gdn", "g0"), FakeLayer(dev, "qsa", "q0"), FakeLayer(dev, "gdn", "g1")]
    host = SimpleNamespace(table=FakeTable(), contexts=dev.ctx_host)
    m.parts = FakeParts(dev, host, devices)
    m.uses_ple = ple
    m.ple_rows_k = [f"ple_rows_{c}" for c in range(W)]
    m.ple_lane = FakePle(dev, W) if ple else None
    m.ids4 = m.token_row = m._cand = "buf"
    m.chip = 0
    m.paged = None
    m.taps = None
    m.committer = None
    m._cm = {}
    m._write0_pos = None
    m._pending = False
    m._pending_w = None
    m.stats = {"steps": 0, "eager": 0, "replays": 0, "captures": 0}
    m.driver = FakeDriver() if trace else None
    m._traces = {}
    m.stages = [SimpleNamespace(name=n) for n in ("A", "P", "B")]
    m.ctx_seen = []

    def run_stage(st, ctx):
        m.ctx_seen.append((st.name, ctx.gdn_phase, ctx.ple_phase))
        if st.name == "B":  # the head stage: the fake round's result
            dev.run_round(m.vk.w, None)
        return (st.name, ctx.gdn_phase), True

    m._run_stage = run_stage
    m.reset_state = lambda: (dev.reset(), setattr(m, "_pending", False))
    return m


# ---- generate_wide == plain greedy -------------------------------------------------------------------------------------------------------------------------
def prompts_of(B, P, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(5, 900, size=P).tolist() for _ in range(B)]


def oracle(ref, K, corrupt=None, rng=None):
    """Drafts = the true continuation, optionally cut at a random draft index (a wrong token from there on)."""

    def hook(r, emitted, d):
        out = np.zeros((len(ref), K), dtype=np.int64)
        for u in range(len(ref)):
            n = len(emitted[u])
            seq = ref[u][n : n + K]
            seq = seq + [1] * (K - len(seq))
            if corrupt is not None:
                cut = int(rng.integers(0, K + 1)) if corrupt == "random" else int(corrupt)
                for i in range(cut, K):
                    seq[i] = 2  # never the toy LM's output (>= 3)
            out[u] = seq
        return out

    return hook


@pytest.mark.parametrize("B,W", [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)])
@pytest.mark.parametrize("P", [1, 2, 3, 7, 8, 9, 17])
@pytest.mark.parametrize("pattern", ["zeros", "oracle", "cut3", "random"])
def test_tokens_are_the_plain_greedy_ids(B, W, P, pattern):
    m = make_model(B, W)
    prompts = prompts_of(B, P, seed=P)
    n = 21
    ref = [greedy(p, n + W + 2) for p in prompts]
    K = W - 1
    hook = {
        "zeros": None,
        "oracle": oracle(ref, K),
        "cut3": oracle(ref, K, corrupt=min(3, K)),
        "random": oracle(ref, K, corrupt="random", rng=np.random.default_rng(P * 7 + W)),
    }[pattern]
    res = m.generate_wide(prompts, n, draft_hook=hook)
    assert res.tokens == [r[:n] for r in ref]
    advs = np.array([r["adv"] for r in res.rounds])
    if pattern == "zeros":
        assert (advs == 1).all()
    if pattern == "oracle":
        assert advs[:-1].max() == W  # full accepts happen (the last round may be cut by the end of the request)
    # the device history is exactly the consumed tokens: positions advanced by adv every round
    for u in range(B):
        assert m.dev.hist[u][: len(prompts[u])] == prompts[u]


@pytest.mark.parametrize("W", [4, 8])
def test_every_advance_value_is_exercised(W):
    B, K = 4, W - 1
    m = make_model(B, W)
    prompts = prompts_of(B, 5)
    ref = [greedy(p, 400) for p in prompts]
    res = m.generate_wide(prompts, 120, draft_hook=oracle(ref, K, corrupt="random", rng=np.random.default_rng(3)))
    seen = {a for r in res.rounds for a in r["adv"]}
    assert seen == set(range(1, W + 1))
    assert res.tokens == [r[:120] for r in ref]


def test_positions_lane_tables_and_widths():
    B, W = 4, 8
    m = make_model(B, W)
    prompts = prompts_of(B, 11)
    seen = []

    def on_round(rec, ro):
        pos = np.array(rec["pos"])
        lp = m.dev.lane_pos
        cfg = WP.cfg_of(B, W)
        for pair in (0, 1):
            for i, u in enumerate(I.users_of_pair(cfg, pair)):
                for j in range(W):
                    seen.append(lp[I.lane_row(cfg, pair, i, j)] == pos[u] + j)

    res = m.generate_wide(prompts, 30, draft_hook=None, on_round=on_round)
    assert seen and all(seen)
    # every layer got every round's feed; the chain is ids -> positions -> ple -> stages in this order
    assert all(len(layer.pos_feeds) == m.stats["steps"] for layer in m.layers)
    assert all(w == W for w in m.vk.selected)
    # a commit per round at the round's width, on every layer, PLE too
    assert all(len(layer.commits) == m.stats["steps"] and set(layer.commits) == {W - 1} for layer in m.layers)
    assert m.ple_lane.committed == [W] * m.stats["steps"]
    assert m.vk.masks == m.stats["steps"]
    # the stage trace key carries the width on both keys
    assert {(g, p) for _, g, p in m.ctx_seen} == {(W, W)}
    assert res.rounds_s >= 0


def test_ple_contexts_follow_the_committed_prefix():
    B, W = 4, 6
    m = make_model(B, W)
    prompts = prompts_of(B, 9)
    ref = [greedy(p, 80) for p in prompts]
    m.generate_wide(prompts, 40, draft_hook=oracle(ref, W - 1, corrupt="random", rng=np.random.default_rng(1)))
    for u in range(B):
        assert m.dev.ctx_host[u].tolist() == m.dev.hist[u][-CTX_LEN:]


def test_ple_taps_and_writes_per_round():
    B, W = 4, 8
    m = make_model(B, W, check_pos=False)
    pos = np.array([3, 4, 5, 6])
    x, d = torch.tensor([10, 11, 12, 13]), torch.arange(B * 7).reshape(B, 7) + 100
    out = m.round_wide(x, d, pos)
    calls = m.ple_lane.calls
    assert calls[0] == ("taps", pos.tolist(), 8) and calls[1] == ("write0", pos.tolist())
    assert m.ple_lane.committed == []  # nothing committed yet
    adv = np.array([1, 3, 8, 2])
    m.commit_wide(pos, adv)
    writes = [c for c in m.ple_lane.calls if c[0] == "write"]
    assert [w[1] for w in writes] == list(range(1, 8)) and all(
        w[3] == adv.tolist() and w[2] == pos.tolist() for w in writes
    )
    assert m.ple_lane.committed == [8]
    assert out.width == 8 and out.y.shape == (B, 8) and out.ctx_after.shape == (B, 9, CTX_LEN)


def test_padded_rows_carry_row_0_in_the_ids():
    B, W = 4, 5
    m = make_model(B, W)
    m.round_wide(torch.tensor([7, 8, 9, 10]), torch.arange(B * 4).reshape(B, 4) + 50, np.zeros(B, dtype=np.int64))
    ids = m.dev.ids
    assert (ids[B * W :] == ids[0]).all() and ids.shape == (32,)
    assert ids[:B].tolist() == [7, 8, 9, 10] and ids[B : 2 * B].tolist() == [50, 54, 58, 62]  # compact row j B + u


# ---- widths in one process ---------------------------------------------------------------------------------------------------------------------------------
def test_narrow_rounds_use_a_prefix_and_their_own_commit(expect_error):
    B = 4
    m = make_model(B, 8, widths=(4, 6, 8))
    prompts = prompts_of(B, 6)
    ref = [greedy(p, 200) for p in prompts]
    for w in (4, 6, 8):
        res = m.generate_wide(
            prompts, 25, width=w, draft_hook=oracle(ref, w - 1, corrupt="random", rng=np.random.default_rng(w))
        )
        assert res.tokens == [r[:25] for r in ref]
    assert set(m.vk.selected) == {4, 6, 8}
    assert set(m.layers[0].commits) == {3, 5, 7}  # the where-chain over the roles of the round's width
    assert set(m.ple_lane.committed) == {4, 6, 8}
    with expect_error(ValueError, match="not compiled"):
        m.round_wide(
            torch.zeros(B, dtype=torch.int64),
            torch.zeros(B, 4, dtype=torch.int64),
            np.zeros(B, dtype=np.int64),
            width=5,
        )


def test_trace_keys_and_commit_traces_are_per_width():
    B = 4
    m = make_model(B, 8, widths=(4, 8), trace=True, check_pos=False)
    pos = np.zeros(B, dtype=np.int64)
    for w in (4, 8, 4, 8, 8):
        m.round_wide(torch.zeros(B, dtype=torch.int64), torch.zeros(B, w - 1, dtype=torch.int64), pos, width=w)
        m.commit_wide(pos, np.ones(B, dtype=np.int64))
    # eager + capture on the first commit of a width, a replay afterwards
    assert len(m.driver.captures) == 2 and set(m._cm) == {4, 8}
    assert (
        len(m.driver.replays) == 3 and m.driver.replays.count(m._cm[8]) == 2 and m.driver.replays.count(m._cm[4]) == 1
    )
    assert {(g, p) for _, g, p in m.ctx_seen} == {(4, 4), (8, 8)}
    handles = set(m._cm.values())
    m.close()  # releases both commit traces
    assert set(m.driver.released) == handles and not m._cm


# ---- the commit contract -----------------------------------------------------------------------------------------------------------------------------------
def test_commit_refusals(expect_error):
    B = 4
    m = make_model(B, 8)
    pos = np.zeros(B, dtype=np.int64)
    with expect_error(RuntimeError, match="no uncommitted round"):
        m.commit_wide(pos, np.ones(B, dtype=np.int64))
    m.round_wide(torch.zeros(B, dtype=torch.int64), torch.zeros(B, 7, dtype=torch.int64), pos)
    with expect_error(RuntimeError, match="not committed"):
        m.round_wide(torch.zeros(B, dtype=torch.int64), torch.zeros(B, 7, dtype=torch.int64), pos)
    for bad in ([0, 1, 1, 1], [1, 1, 1, 9], [1, 1, 1]):
        with expect_error(ValueError, match="advance index"):
            m.commit_wide(pos, bad)
    m.commit_wide(pos, [1, 2, 7, 8])
    assert m.vk.adv_log == [[1, 2, 7, 8]]
    with expect_error(RuntimeError, match="no uncommitted round"):  # a commit is not idempotent
        m.commit_wide(pos, [1, 1, 1, 1])


def test_round_input_checks(expect_error):
    B = 4
    m = make_model(B, 8, context=64)
    z = torch.zeros(B, dtype=torch.int64)
    with expect_error(ValueError, match="exceeds the context"):
        m.round_wide(z, torch.zeros(B, 7, dtype=torch.int64), np.full(B, 60))
    with expect_error(ValueError, match="all 4 users"):
        m.round_wide(z[:3], torch.zeros(B, 7, dtype=torch.int64), np.zeros(B, dtype=np.int64))
    with expect_error(ValueError, match="feed stage"):
        m.round_wide(z, torch.zeros(B, 7, dtype=torch.int64), np.zeros(B, dtype=np.int64), feed=object())


# ---- the K-F adapter interface -------------------------------------------------------------------------------------------------------------------------------
def test_split_launch_read_and_folded_commit():
    B, W = 4, 8
    m = make_model(B, W, check_chips=True, devices=4, check_pos=False)
    pos = np.array([0, 1, 2, 3])
    x, d = torch.tensor([1, 2, 3, 4]), torch.zeros(B, 7, dtype=torch.int64)
    h = m.launch_wide(x, d, pos, width=W)
    assert m.parts.read_log == ["async"]  # the D2H is queued behind the stage launches, nothing is read yet
    out = m.read_wide(h)
    assert m.parts.read_log == ["async", "finish", "read_all"] or m.parts.read_log[:2] == ["async", "finish"]
    assert out.y.shape == (B, W) and out.device_adv is None and out.drafts_by_adv is None and out.taps is None
    # the next round folds the previous commit: launch_wide(commit=(pos, adv)) commits first
    adv = np.array([2, 1, 3, 1])
    out2 = m.round_wide(x, d, pos + adv, width=W, commit=(pos, adv))
    assert m.vk.adv_log == [adv.tolist()] and out2.width == W
    m.commit_wide(pos + adv, np.ones(B, dtype=np.int64))
    assert m.vk.adv_log[-1] == [1, 1, 1, 1]


def test_chip_mismatch_is_loud(expect_error):
    B, W = 4, 4
    m = make_model(B, W, check_chips=True, devices=4)
    m.parts.disagree = 2
    with expect_error(mtp_wide.ChipMismatch, match=r"device\(s\) \[2\]"):
        m.round_wide(
            torch.zeros(B, dtype=torch.int64), torch.zeros(B, 3, dtype=torch.int64), np.zeros(B, dtype=np.int64)
        )


def _read0_rounds(m, n, log=None):
    B, W = m.B, m.W
    z, d, one = torch.zeros(B, dtype=torch.int64), torch.zeros(B, W - 1, dtype=torch.int64), np.ones(B, dtype=np.int64)
    for i in range(n):
        m.parts.read_log.clear()
        m.round_wide(z, d, one * i)
        if log is not None:
            log.append(tuple(m.parts.read_log))
        m.commit_wide(one * i, one)


def test_read0_reads_device0_between_the_full_checks(expect_error):
    """``QWEN4_V2_READ0=N``: rounds 0..2 and every N-th read all devices, the rounds in between device 0 only; the last verdict row is checked on all devices at the end."""
    m = make_model(4, 4, check_chips=True, devices=4, check_pos=False)
    m.read0 = 3
    log = []
    _read0_rounds(m, 7, log)
    full, dev0 = ("async", "finish", "read_all"), ("async0", "finish0")
    assert log == [full, full, full, full, dev0, dev0, full]  # rounds 0..2, 3 and 6 are full
    m.parts.disagree = 2  # a chip that went its own way is seen by the next full read, never by the device-0 rounds
    m.read0 = 4
    _read0_rounds(m, 1)  # round 7: dev0 (7 % 4 != 0)
    with expect_error(mtp_wide.ChipMismatch, match=r"device\(s\) \[2\]"):
        m.final_chip_check()
    m.read0 = 0
    m.final_chip_check()  # off: nothing read, nothing raised


def test_read0_default_is_8_on_the_wide_path_and_zero_switches_it_off(monkeypatch):
    monkeypatch.delenv("QWEN4_V2_READ0", raising=False)
    assert mtp_wide.wide_read0() == 8 == mtp_wide.READ0_DEFAULT
    monkeypatch.setenv("QWEN4_V2_READ0", "0")
    assert mtp_wide.wide_read0() == 0
    monkeypatch.setenv("QWEN4_V2_READ0", "4")
    assert mtp_wide.wide_read0() == 4


def test_read0_off_reads_every_device_every_round():
    m = make_model(4, 4, check_chips=True, devices=4, check_pos=False)
    assert m.read0 == 0
    log = []
    _read0_rounds(m, 5, log)
    assert set(log) == {("async", "finish", "read_all")}


def test_read0_falls_back_to_full_reads_when_the_device0_read_is_unavailable():
    m = make_model(4, 4, check_chips=True, devices=4, check_pos=False)
    m.read0, m.parts.dev0_error = 2, True
    log = []
    _read0_rounds(
        m, 5, log
    )  # round 0..2 full, round 3 (3 % 2) would be dev0: the read raises, the round is read in full for good
    assert (
        m.read0 == 0
        and log[3] == ("async0", "async", "finish", "read_all")
        and set(log[4:]) == {("async", "finish", "read_all")}
    )


def test_the_adapter_accepts_the_model_interface(monkeypatch):
    monkeypatch.delenv("QWEN4_DFL_K", raising=False)
    m = make_model(4, 8, widths=(4, 8))
    st = kf.WideState(4, 7, m, drafter=SimpleNamespace(propose=lambda *a: None))
    assert st.folds and st.split and not st.feeds  # commit_folds, split_round, no takes_feed
    assert tuple(st.widths) == (4, 8) and m.wide_widths == (4, 8)
    assert MtpWideModel.split_round and MtpWideModel.commit_folds and not MtpWideModel.takes_feed
    assert callable(m.launch_wide) and callable(m.read_wide) and callable(m.commit_wide) and callable(m.round_wide)
    assert not hasattr(m, "prefetch_candidates")


# ---- construction refusals (before any build) ----------------------------------------------------------------------------------------------------------------
def opts(mtp_k, live=4):
    return SimpleNamespace(mtp_k=mtp_k, live=live)


@pytest.fixture
def clean(monkeypatch):
    for n in (
        "QWEN4_WIDE",
        "QWEN4_DFL_K",
        "QWEN4_QSA_INDEX_K2",
        "QWEN4_QSA_ROWS8",
        "QWEN4_GDN_CHUNK",
        "QWEN4_WIDE_ABLATE",
        "QWEN4_WIDE_TIMING_ONLY",
        "QWEN4_WIDE_WIDTHS",
    ):
        monkeypatch.delenv(n, raising=False)
    return monkeypatch


def test_needs_the_flag(clean, expect_error):
    with expect_error(ValueError, match="needs QWEN4_WIDE"):
        MtpWideModel(None, None, options=opts(7))


def test_refuses_k2_off(clean, expect_error):
    clean.setenv("QWEN4_WIDE", "8")
    clean.setenv("QWEN4_QSA_INDEX_K2", "0")
    with expect_error(ValueError, match="needs QWEN4_QSA_INDEX_K2=1"):
        MtpWideModel(None, None, options=opts(7))  # K-D audit F1: refused before the build


def test_refuses_mismatched_options(clean, expect_error):
    clean.setenv("QWEN4_WIDE", "8")
    clean.setenv("QWEN4_QSA_INDEX_K2", "1")
    with expect_error(ValueError, match="mtp_k = 3 but the width flag asks W = 8"):
        MtpWideModel(None, None, options=opts(3))
    with expect_error(ValueError, match="not a compile target"):
        MtpWideModel(None, None, options=opts(7, live=8))


def test_k_a_and_k_b1_seams_are_loud(clean, expect_error):
    clean.setenv("QWEN4_WIDE", "8")
    clean.setenv("QWEN4_QSA_INDEX_K2", "1")
    clean.setenv("QWEN4_GDN_CHUNK", "1")
    with expect_error(NotImplementedError, match="K-A's chunked GDN kernel"):
        MtpWideModel(None, None, options=opts(7))
    clean.delenv("QWEN4_GDN_CHUNK")
    m = MtpWideModel.__new__(MtpWideModel)
    m.layers, m.mesh, m.W = [SimpleNamespace(kind="gdn", mix=SimpleNamespace())], object(), 8
    assert m._make_committer() is None
    clean.setenv("QWEN4_GDN_COMMIT", "1")  # the server catalog's k = 1 lever: ignored, not an error
    assert m._make_committer() is None
    clean.setenv("QWEN4_GDN_COMMIT_WIDE", "1")
    with expect_error(NotImplementedError, match="ring_stack"):
        m._make_committer()


def test_ablation_needs_the_timing_acknowledgement(clean, expect_error):
    assert mtp_wide.ablations({}) == frozenset()
    with expect_error(ValueError, match="garbage"):
        mtp_wide.ablations({"QWEN4_WIDE_ABLATE": "gdn"})
    assert mtp_wide.ablations({"QWEN4_WIDE_ABLATE": "gdn,ple", "QWEN4_WIDE_TIMING_ONLY": "1"}) == {"gdn", "ple"}
    with expect_error(ValueError, match="only"):
        mtp_wide.ablations({"QWEN4_WIDE_ABLATE": "qsa", "QWEN4_WIDE_TIMING_ONLY": "1"})


# ---- the dead-row / fold context -----------------------------------------------------------------------------------------------------------------------------
class FakeMoeLayer:
    def __init__(self, ok=True):
        self.ok, self.live = ok, []

    def set_dead_live(self, n):
        self.live.append(n)
        return self.ok


def ctx_of(B, W, widths, dead_rows="moe", fills=None):
    c = mtp_wide.WideCtx.__new__(mtp_wide.WideCtx)
    c.cfg, c.B, c.W, c.widths = WP.cfg_of(B, W), B, W, tuple(widths)
    c.cfgs = {w: WP.cfg_of(B, w) for w in c.widths}
    c.dead_rows, c.fold, c._fold_layers, c.w = dead_rows, False, [], W
    c.p_fills = fills if fills is not None else {w: f"fill{w}" for w, cf in c.cfgs.items() if cf.pad_rows}
    c.rs = SimpleNamespace(_mm=lambda p, b: ("fill", p, b))
    return c


def test_fill_follows_the_selected_width(expect_error):
    c = ctx_of(4, 8, (4, 5, 6, 8))
    block = object()
    c.select(8)
    assert c.fill_dead(block) is block and not c.fills()  # B W = 32: no padded row
    c.select(6)
    assert c.fill_dead(block) == ("fill", "fill6", block) and c.fills()
    c.select(5)
    assert c.fill_dead(block)[1] == "fill5"
    with expect_error(ValueError, match="not compiled"):
        c.select(7)


def test_fold_is_all_or_nothing_and_set_per_width(monkeypatch):
    monkeypatch.setattr(mtp_wide.moe_front_flag, "dead_fold_enabled", lambda: True)
    layers = [FakeMoeLayer(), FakeMoeLayer()]
    c = ctx_of(4, 8, (4, 6, 8))
    assert c.fold_dead(layers) is True and c.fold
    assert [l.live for l in layers] == [[32], [32]]  # the compile width first
    c.select(6)
    c.select(4)
    assert [l.live for l in layers] == [[32, 24, 16]] * 2
    block = object()
    assert c.fill_dead(block) is block  # the fold replaces the fill matmul
    layers = [
        FakeMoeLayer(),
        FakeMoeLayer(ok=False),
    ]  # one layer without the fused front: undo, keep the matmul for all
    c = ctx_of(4, 8, (4, 8))
    assert c.fold_dead(layers) is False and not c.fold and [l.live[-1] for l in layers] == [32, 32]
    monkeypatch.setattr(mtp_wide.moe_front_flag, "dead_fold_enabled", lambda: False)
    assert ctx_of(4, 8, (4, 8)).fold_dead([FakeMoeLayer()]) is False


# ---- GDN: the prefix where-chain against the frozen host model ------------------------------------------------------------------------------------------------
class T:
    def __init__(self, v):
        self.v = np.asarray(v)


def fake_where(mask, a, b, output_tensor=None):
    out = output_tensor if output_tensor is not None else T(0)
    sel = mask.v.reshape((-1,) + (1,) * (a.v.ndim - 1)) > 0  # per-lane masks [B] over [B, ...] pages
    out.v = np.where(sel, a.v, b.v)
    return out


@pytest.mark.parametrize("W,w", [(8, 8), (8, 6), (8, 4), (6, 6), (5, 5), (4, 4)])
def test_gdn_commit_vk_prefix_equals_iface_chain(monkeypatch, W, w):
    monkeypatch.setattr(ttnn, "where", fake_where)
    B, k = 4, w - 1
    rng = np.random.default_rng(W * 10 + w)
    names = I.roles(W)
    pages = {n: rng.normal(size=(B, 3)) for n in names}
    snaps = [rng.normal(size=(B, 3)) for _ in range(W - 1)]
    state = rng.normal(size=(B, 3))
    sh = L.GdnShard.__new__(L.GdnShard)
    sh.ring = tuple(T(pages[n]) for n in ("A", "B", "C", "W1"))
    sh.wk = [T(pages[f"W{j}"]) for j in range(2, W + 1)]
    sh.snaps = [T(s) for s in snaps]
    sh.state = T(state)
    sh.k = W - 1
    for adv in itertools_adv(B, w):
        sh2_ring = tuple(T(t.v.copy()) for t in sh.ring)
        sh2_wk = [T(t.v.copy()) for t in sh.wk]
        sh2 = L.GdnShard.__new__(L.GdnShard)
        sh2.ring, sh2.wk, sh2.snaps, sh2.state, sh2.k = sh2_ring, sh2_wk, sh.snaps, T(state.copy()), W - 1
        ge, eq = I.commit_flags(W, adv)["ge"], I.commit_flags(W, adv)["eq"]
        sh2.vk = SimpleNamespace(ge={m: T(v) for m, v in ge.items()}, eq={m: T(v) for m, v in eq.items()})
        assert len(sh2._seq(k)) == w + 3 and len(sh2._seq()) == W + 3
        # the device state after a w-row round is S_w; the snapshots S_1 .. S_{w-1} are the first w - 1 of the buffers
        sh2.state = T(state.copy())
        sh2.commit_vk(k=k)
        want_ring = I.chain_ring(w, {n: pages[n] for n in I.roles(w)}, adv)
        for n, t in zip(("A", "B", "C"), sh2.ring[:3]):
            assert np.array_equal(t.v, want_ring[n]), (W, w, adv.tolist(), n)
        assert np.array_equal(sh2.state.v, I.chain_state(w, snaps[: w - 1], state, adv)), (W, w, adv.tolist())


def itertools_adv(B, w):
    import itertools

    rng = np.random.default_rng(w)
    allv = (
        list(itertools.product(range(1, w + 1), repeat=B))
        if w**B <= 2000
        else [tuple(rng.integers(1, w + 1, size=B)) for _ in range(300)]
    )
    return [np.array(a) for a in allv]


def test_gdn_mixer_vk_runs_k_plus_one_steps_on_the_role_prefix(monkeypatch):
    log = []
    sh = L.GdnShard.__new__(L.GdnShard)
    names = ["A", "B", "C", "W1"] + [f"W{j}" for j in range(2, 9)]
    pages = {n: n for n in names}
    sh.ring = tuple(pages[n] for n in names[:4])
    sh.wk = [pages[n] for n in names[4:]]
    sh.snaps = [f"S{j}" for j in range(1, 8)]
    sh.state, sh.out, sh.out2, sh.out_mc, sh.out_direct, sh.k = "state", "out", None, None, False, 7
    sh.vk = SimpleNamespace(rs=SimpleNamespace(up=lambda j, p: f"up{j}", down=lambda j, o: f"down{j}"), out2="out2")
    sh.project = lambda block: "proj"
    sh._run = lambda proj, reads, write, out=None: log.append((proj, tuple(reads), write))
    sh.out_project = lambda both=None: "res"
    monkeypatch.setattr(L.gdn_wy, "enabled", lambda: False)
    monkeypatch.setattr(ttnn, "copy", lambda a, b: log.append(("copy", a, b)))
    monkeypatch.setattr(ttnn, "add", lambda a, b, memory_config=None: "sum")
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    for k in (3, 5, 7, 0):
        log.clear()
        assert sh.mixer_vk("block", k=k) == "res"
        runs = [e for e in log if e[0] != "copy"]
        assert len(runs) == k + 1
        for j, (proj, reads, write) in enumerate(runs):
            assert (
                reads == tuple(names[j : j + 3]) and write == names[j + 3]
            )  # step j reads seq[j .. j + 2], writes seq[j + 3]
        assert [e for e in log if e[0] == "copy"] == [
            ("copy", "state", f"S{j}") for j in range(1, k + 1)
        ]  # S_j = the state after row j - 1
    log.clear()
    sh.mixer_vk("block")  # the default is the built k
    assert len([e for e in log if e[0] != "copy"]) == 8


# ---- the QSA seams in model_build ----------------------------------------------------------------------------------------------------------------------------
def test_layer_build_qsa_lanes_and_gdn_k(monkeypatch, expect_error):
    calls = []
    mix_q = SimpleNamespace(
        pair=1,
        perm_in=object(),
        enable_lanes=lambda *a: calls.append(("enable_lanes", a)),
        mixer_lanes=lambda b: ("lanes", b),
    )
    lb = model_build.ConverterLayer.__new__(model_build.ConverterLayer)
    lb.kind, lb.mix, lb.hc = "qsa", mix_q, {}
    vk = SimpleNamespace(lane_perms=lambda pair, canonical=False: (pair, canonical, "ckc"), live_rows=20)
    lb.enable_vk(vk)
    assert calls == [("enable_lanes", (1, True, "ckc"))]
    assert lb.mixer_vk("blk", None) == ("lanes", "blk")
    lb.commit_vk(k=3)  # QSA has no ring to commit
    # the k = 2 / 3 VkCtx (no lane_perms) keeps its loud refusal
    with expect_error(NotImplementedError, match="rows_per_user"):
        lb.enable_vk(SimpleNamespace())
    got = []
    gdn = SimpleNamespace(
        mixer_vk=lambda b, **kw: got.append(("m", kw)) or "o",
        commit_vk=lambda **kw: got.append(("c", kw)),
        enable_vk=lambda v: None,
    )
    lg = model_build.ConverterLayer.__new__(model_build.ConverterLayer)
    lg.kind, lg.mix, lg.hc = "gdn", gdn, {}
    lg.mixer_vk("b", None)
    lg.mixer_vk("b", None, k=4)
    lg.commit_vk()
    lg.commit_vk(k=4)
    assert got == [
        ("m", {}),
        ("m", {"k": 4}),
        ("c", {}),
        ("c", {"k": 4}),
    ]  # the k = 2 / 3 path calls the shard exactly as before


# ---- the G1 runner's pieces on the fake device (tests/perf/wide/g1_run.py) -------------------------------------------------------------------------------------
def g1_run():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).parent / "perf" / "wide" / "g1_run.py"
    spec = importlib.util.spec_from_file_location("g1_run_under_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("W", [4, 5, 6, 8])
def test_g1_oracle_hook_sweeps_every_advance_and_keeps_the_greedy_ids(W):
    g1 = g1_run()
    B, K, n = 4, W - 1, 160
    m = make_model(B, W)
    prompts = prompts_of(B, 16, seed=W)
    ref = [greedy(p, n + 2 * W) for p in prompts]
    res = m.generate_wide(prompts, n, draft_hook=g1.oracle_hook(ref, B, K, vocab=1000))
    assert res.tokens == [r[:n] for r in ref]
    hist = g1.advance_histogram(res.rounds, W)
    assert len(hist) == W and all(hist), hist  # advances 1 .. W all occur
    assert g1.compare_tokens(res.tokens, ref, n)["ok"]


def stamped(m, W, n=60, hook=None):
    B = m.B
    stamps, launch = [], []
    prompts = prompts_of(B, 8)
    res = m.generate_wide(
        prompts, n, draft_hook=hook, on_round=lambda r, ro: (stamps.append(len(stamps)), launch.append(ro.wall_s))
    )
    return res, stamps, launch


def test_round_us_and_stage_us_replay_the_captured_traces(expect_error):
    B, W = 4, 8
    m = make_model(B, W, widths=(4, 8), trace=True, check_pos=False)
    m.stages = [SimpleNamespace(name=n, key=lambda ctx, n=n: (n, ctx.gdn_phase, None)) for n in ("A", "P", "B")]
    with expect_error(KeyError, "not captured"):
        m.round_us(8)
    pos = np.zeros(B, dtype=np.int64)
    for w in (4, 8):
        m.round_wide(torch.zeros(B, dtype=torch.int64), torch.zeros(B, w - 1, dtype=torch.int64), pos, width=w)
        m.commit_wide(pos, np.ones(B, dtype=np.int64))
        for st in m.stages:  # what the real ``_run_stage`` stores on its first call at this width
            m._traces[st.key(mtp_wide.StepCtx(0, w, w))] = (("stage", st.name, w), None)
    m.driver.replays.clear()
    rnd, com, rnd_min, com_min = m.round_us(8, reps=3, windows=2, with_min=True)
    assert rnd >= rnd_min >= 0 and com >= com_min >= 0
    stage_replays = [h for h in m.driver.replays if h[0] == "stage"]
    assert len(stage_replays) == 3 * 2 * 3 and {h[2] for h in stage_replays} == {
        8
    }  # reps x windows x stages, width 8 only
    assert m.driver.replays.count(m._cm[8]) == 3 * 2 and m._cm[4] not in m.driver.replays
    m.driver.replays.clear()
    per = m.stage_us(4, reps=2, windows=2)
    assert len(per) == 3 and len(m.driver.replays) == 3 * 2 * 2 and {h[2] for h in m.driver.replays} == {4}
    with expect_error(KeyError, "not captured"):
        m.round_us(6)


def test_the_in_process_reference_gate_the_narrowest_width_is_the_reference(expect_error):
    """G1 v2: the zero-draft ids of the narrowest compiled width are the reference; every wider width, with zero drafts and with the oracle-corrupted forced drafts, emits exactly those ids."""
    g1 = g1_run()
    B, n = 4, 120
    m = make_model(B, 8, widths=(4, 8))
    prompts = prompts_of(B, 16, seed=11)
    ref = m.generate_wide(prompts, n, width=4).tokens
    zero = m.generate_wide(prompts, n, width=8).tokens
    resm = m.generate_wide(prompts, n, width=8, draft_hook=g1.oracle_hook(ref, B, 7, vocab=1000))
    assert g1.compare_tokens(zero, ref, n)["ok"] and g1.compare_tokens(resm.tokens, ref, n)["ok"]
    assert all(g1.advance_histogram(resm.rounds, 8))
    bad = [list(t) for t in zero]
    bad[1][5] += 1  # one flipped id is a mismatch the gate reports at its position
    assert g1.compare_tokens(bad, ref, n)["mismatches"][0]["user"] == 1
