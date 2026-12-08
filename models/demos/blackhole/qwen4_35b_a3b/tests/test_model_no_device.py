# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL S0 (no device): ``ttnn/model.py`` structure with fake layers / parts / trace driver, state bytes, the converter-file loader.

Run (never without --noconftest: the root conftest opens every chip):
    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest models/demos/blackhole/qwen4_35b_a3b/tests/test_model_no_device.py
The loader tests use the MOCK cluster descriptor (no /dev/tenstorrent open) and the converter output ``QWEN4_WEIGHTS_ROOT`` (default
/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1); they skip when it is absent.
"""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.config import FULL, LINEAR
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG
from models.demos.blackhole.qwen4_35b_a3b.ttnn.state import StateSpec


@pytest.fixture(autouse=True)
def _restore_environ():
    """``ModelOptions.best()`` / ``apply_lever_defaults`` write ``os.environ`` (D-148): nothing may leak into the other tests of the process."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


ROOT = Path(os.environ.get("QWEN4_WEIGHTS_ROOT", "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"))
MIB = 1 << 20


# ------------------------------------------------------------------------------------------------ fakes
class Box:
    def __init__(self, v):
        self.v = v


class FakePle:
    def __init__(self, log):
        self.log = log

    def step(self, rows, R, phase):
        self.log.append(("ple", phase, rows[0]))
        return Box(R.v + 100), None


class FakeHost:
    def __init__(self, log):
        self.log, self.n = log, 0

    def step(self, tokens):
        self.n += 1
        self.log.append(("ple_host", tuple(tokens)))
        return ("rows", self.n)

    def reset(self, lane=None):
        self.log.append(("ple_host_reset",))


class FakeParts:
    def __init__(self, log, with_ple=True, devices=4):
        self.log, self.ple = log, FakePle(log) if with_ple else None
        self.ple_host = FakeHost(log) if with_ple else None
        self.ids = None
        self.devices = devices
        self.cands, self.read_cand = [], None

    def alloc_ids(self):
        return Box(None)

    def alloc_ple_rows(self):
        return ["rows", 0]

    def alloc_residual(self):
        return Box(0)

    def alloc_token_row(self):
        return Box(None)

    def upload_ids(self, tokens, buf):
        buf.v = tokens.clone()
        self.ids = tokens.clone()
        self.log.append(("upload_ids",))

    def upload_ple_rows(self, staging, buf):
        buf[:] = staging
        self.log.append(("upload_rows", staging))

    def reset_ple(self, keep):
        self.log.append(("reset_ple",))

    def residual(self, ids4):
        self.log.append(("embed",))
        return Box(0)

    def head_logits(self, R):
        self.log.append(("head", R.v))
        return ("logits", R.v)

    def tail(self, logits):
        self.log.append(("tail",))
        self.cands.append(("cand", logits[1]))
        return self.cands[-1]

    def can_resolve(self, gathered):
        return gathered[0] == "gathered"

    def resolve(self, gathered, into):
        self.log.append(("resolve", gathered[1]))
        into.v = gathered[1]

    def copy_into(self, src, dst):
        dst.v = src.v

    def read_tokens(self, token_row, cand, chip):
        self.log.append(("read",))
        self.read_cand = cand
        return (self.ids + 1) % 1000  # deterministic fake greedy token


class FakeLayer:
    def __init__(self, i, kind, log):
        self.i, self.kind, self.log = i, kind, log

    def hc_read(self, which, R):
        self.log.append(("hc_read", self.i, which))
        return ("blk", self.i, which), ("coef", self.i, which)

    def mixer(self, block, ctx):
        self.log.append(("mixer", self.i, ctx.gdn_phase, ctx.pos))
        return ("partial", self.i, "attn")

    def moe(self, block, ctx):
        self.log.append(("moe", self.i, ctx.pos))
        return ("partial", self.i, "mlp")

    def hc_write(self, which, reduced, R, coef):
        self.log.append(("hc_write", self.i, which, reduced))
        return Box(R.v + 1)

    def set_position(self, pos):
        self.log.append(("set_position", self.i, pos))

    def reset(self):
        self.log.append(("reset", self.i))


class FakeDriver:
    def __init__(self, log):
        self.log, self.n = log, 0

    def capture(self, fn):
        self.n += 1
        h = self.n
        self.log.append(("capture", h))
        return h, fn()

    def replay(self, handle, blocking=False):
        self.log.append(("replay", handle))

    def sync(self):
        pass

    def release(self, handle):
        self.log.append(("release", handle))


class RecordingHooks(M.Hooks):
    def __init__(self, log):
        self.log = log
        self.gathered = []

    def allreduce(self, partial, seam):
        self.log.append(("allreduce", seam.layer, seam.block))
        return ("reduced",) + tuple(partial[1:])

    def candidate_gather(self, cand, seam):
        self.log.append(("gather",))
        self.gathered.append(("gathered", cand[1]))
        return self.gathered[-1]


def make(split=True, trace=True, layer_ids=None, with_ple=True, log=None, **opts):
    log = [] if log is None else log
    model = M.Qwen4Model(
        None,
        CFG,
        None,
        layer_ids=layer_ids,
        layer_factory=lambda spec: FakeLayer(spec.index, "gdn" if spec.kind == LINEAR else "qsa", log),
        parts_factory=lambda build: FakeParts(log, with_ple),
        hooks=RecordingHooks(log),
        options=M.ModelOptions(split_trace=split, use_trace=trace, **opts),
        driver=FakeDriver(log),
    )
    return model, log


# ------------------------------------------------------------------------------------------------ config plumbing
def test_layer_types_order_and_counts():
    types = CFG.layer_types
    assert len(types) == CFG.num_hidden_layers == 40
    assert types.count(LINEAR) == 30 and types.count(FULL) == 10
    assert all(types[i] == FULL for i in range(3, 40, 4)) and all(
        t == LINEAR for i, t in enumerate(types) if i % 4 != 3
    )
    assert CFG.ple_layers == (1,) and CFG.mtp_layers == 1
    model, _ = make()
    assert [type(l).__name__ for l in model.layers] == ["FakeLayer"] * 40
    assert [l.kind for l in model.layers] == ["gdn" if t == LINEAR else "qsa" for t in types]
    assert M.phases(CFG, 13) == M.StepCtx(pos=13, gdn_phase=1, ple_phase=4)
    assert CFG.gdn_conv_kernel == 4 and CFG.ple_conv_state_len == 9


def test_stage_plan_and_variant_counts():
    st = M.plan_stages(CFG, range(40), split=True)
    assert [(s.name, len(s.layers), s.embed, s.ple, s.head) for s in st] == [
        ("A", 1, True, False, False),
        ("P", 0, False, True, False),
        ("B", 39, False, False, True),
    ]
    assert M.plan_stages(CFG, range(40), split=False)[0].ple
    assert make(split=True)[0].variant_count() == 4 + 9 + 4
    assert make(split=False)[0].variant_count() == 36  # lcm(4, 9)
    assert make(with_ple=False)[0].variant_count() == 4  # no PLE: one stage, ring phase only
    # QSA-only prefix has no GDN ring phase in its key
    only_qsa = M.plan_stages(CFG, [3], split=True, has_ple=True)
    assert only_qsa[0].name == "ALL" and not only_qsa[0].gdn


def test_ple_only_when_its_layer_is_built():
    model, log = make(split=True, trace=False, layer_ids=[2, 3])  # layer 1 (the PLE layer) is not built
    assert not model.uses_ple and [s.name for s in model.stages] == ["ALL"]
    model.step(torch.arange(32), 5)
    assert not any(e[0] in ("ple", "ple_host") for e in log)
    model, log = make(split=True, trace=False, layer_ids=[0, 1])
    model.step(torch.arange(32), 5)
    assert sum(e[0] == "ple_host" for e in log) == 1 and ("ple", 5, "rows") in log


def test_check_positions_lanes_must_share_phase():
    assert M.check_positions(7, 32) == 7
    assert M.check_positions([5] * 32, 32) == 5
    assert M.check_positions(None, 32, default=9) == 9
    with pytest.raises(  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        M.PhaseMisaligned
    ):
        M.check_positions([5] * 31 + [6], 32)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        M.check_positions([5] * 3, 32)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        M.phases(CFG, -1)


# ------------------------------------------------------------------------------------------------ hook wiring + step order
def test_step_hooks_and_order_fused_stage():
    model, log = make(split=False, trace=False)
    r = model.step(torch.arange(32), 0)
    seams = [e for e in log if e[0] in ("allreduce", "gather")]
    assert [e for e in seams if e[0] == "allreduce"] == [
        ("allreduce", i, b) for i in range(40) for b in ("attn", "mlp")
    ]  # 80
    assert seams[-1] == ("gather",) and sum(e[0] == "gather" for e in seams) == 1
    names = [e[0] for e in log]
    assert (
        names.index("embed")
        < names.index("hc_read")
        < names.index("head")
        < names.index("tail")
        < names.index("gather")
    )
    # PLE (fused stage): after layer 0's mlp write, before layer 1's HC read
    ple_at = names.index("ple")
    assert ("hc_write", 0, "mlp", ("reduced", 0, "mlp")) in log[:ple_at]
    assert log[ple_at + 1][:3] == ("hc_read", 1, "attn")
    # the hook's result (not the partial) reaches the HC write
    assert ("hc_write", 5, "attn", ("reduced", 5, "attn")) in log
    # residual accounting: 80 writes + the PLE 100 + resolve of it all
    assert ("resolve", 180) in log
    assert (r.tokens == (torch.arange(32) + 1) % 1000).all() and r.pos == 0 and not r.traced
    assert log.count(("upload_ids",)) == 1 and sum(e[0] == "set_position" for e in log) == 40


class FakeAbsorbLayer(FakeLayer):
    def hc_read_absorbed(self, which, R, reduced, coef_prev, inplace=False):
        self.log.append(("hc_read_absorbed", self.i, which, reduced))
        self.log.append(("inplace", self.i, which, inplace))
        return ("blk", self.i, which), ("coef", self.i, which), Box(R.v + 1)


def test_hc_absorb_defers_writes_into_the_next_read_and_is_off_by_default(monkeypatch):
    monkeypatch.delenv("QWEN4_HC_ABSORB", raising=False)
    assert not M.ModelOptions().hc_absorb
    monkeypatch.setenv("QWEN4_HC_ABSORB", "1")
    assert M.ModelOptions().hc_absorb
    base, blog = make(split=False, trace=False)
    rb = base.step(torch.arange(32), 0)
    log = []
    model = M.Qwen4Model(
        None, CFG, None,
        layer_factory=lambda spec: FakeAbsorbLayer(spec.index, "gdn" if spec.kind == LINEAR else "qsa", log),
        parts_factory=lambda build: FakeParts(log, True), hooks=RecordingHooks(log),
        options=M.ModelOptions(split_trace=False, use_trace=False, hc_absorb=True), driver=FakeDriver(log),
    )  # fmt: skip
    ra = model.step(torch.arange(32), 0)
    assert (ra.tokens == rb.tokens).all() and ("resolve", 180) in log  # the residual accounting is unchanged
    writes = [e for e in log if e[0] == "hc_write"]
    assert [(e[1], e[2]) for e in writes] == [(0, "mlp"), (39, "mlp")]  # before the PLE step and before the head
    assert sum(e[0] == "hc_read_absorbed" for e in log) == 78 and sum(e[0] == "hc_write" for e in blog) == 80
    # an absorbed read gets the hook's result of the PREVIOUS sub-block, in the original order
    names = [(e[0], e[1], e[2]) for e in log if e[0] in ("hc_read", "hc_read_absorbed", "hc_write", "allreduce", "ple")]
    assert names.index(("hc_read_absorbed", 0, "mlp")) == names.index(("allreduce", 0, "attn")) + 1
    assert ("hc_read_absorbed", 5, "attn", ("reduced", 4, "mlp")) in log
    # R' may overwrite R only in a buffer an earlier absorbed read made: not the first absorbed read of the stage, nor the first after a flushed write (the PLE step)
    flags = [e[3] for e in log if e[0] == "inplace"]
    assert flags.count(False) == 2 and flags.count(True) == 76 and flags[0] is False


class FakePackLayer(FakeLayer):
    supports_pack = True

    def mixer(self, block, ctx, pack=None):
        self.log.append(("mixer_pack", self.i, pack))
        return ("partial", self.i, "attn")

    def moe(self, block, ctx, pack=None):
        self.log.append(("moe_pack", self.i, pack))
        return ("partial", self.i, "mlp")


def test_ar_pack_hands_the_mixers_B_only_when_on_legal_and_supported(monkeypatch):
    monkeypatch.delenv("QWEN4_AR_PACK", raising=False)
    assert not M.ModelOptions().ar_pack and M.ModelOptions().pack_users() is None
    monkeypatch.setenv("QWEN4_AR_PACK", "1")
    assert M.ModelOptions(live=4).pack_users() == 4 and M.ModelOptions(live=16).pack_users() == 16
    assert (
        M.ModelOptions(live=32).pack_users() is None and M.ModelOptions(live=6).pack_users() is None
    )  # no gain at 32, B | 16
    assert M.ModelOptions(live=4, mtp_lanes=True).pack_users() is None

    def run(opts, layer_cls):
        log = []
        model = M.Qwen4Model(
            None, CFG, None,
            layer_factory=lambda spec: layer_cls(spec.index, "gdn" if spec.kind == LINEAR else "qsa", log),
            parts_factory=lambda build: FakeParts(log, True), hooks=RecordingHooks(log),
            options=opts, driver=FakeDriver(log),
        )  # fmt: skip
        model.step(torch.arange(32), 0)
        return log

    log = run(M.ModelOptions(split_trace=False, use_trace=False, live=4, ar_pack=True), FakePackLayer)
    assert [e[2] for e in log if e[0] == "mixer_pack"] == [4] * 40  # every mixer seam and every MoE seam
    assert [e[2] for e in log if e[0] == "moe_pack"] == [4] * 40
    log = run(M.ModelOptions(split_trace=False, use_trace=False, live=4, ar_pack=False), FakePackLayer)
    assert [e[2] for e in log if e[0] == "mixer_pack"] == [None] * 40
    assert [e[2] for e in log if e[0] == "moe_pack"] == [None] * 40
    log = run(
        M.ModelOptions(split_trace=False, use_trace=False, live=4, ar_pack=True), FakeLayer
    )  # a layer without pack support: untouched
    assert sum(e[0] == "mixer" for e in log) == 40


def test_split_stage_ple_feed_overlaps_stage_a():
    model, log = make(split=True, trace=True)
    toks = torch.arange(32)
    model.step(toks, 3)  # first call of every stage: eager + capture
    i_host = next(i for i, e in enumerate(log) if e[0] == "ple_host")
    i_last_a = max(
        i for i, e in enumerate(log) if e[0] in ("hc_write",) and e[1] == 0 and e[2] == "mlp"
    )  # stage A = embed + layer 0
    i_ple = next(i for i, e in enumerate(log) if e[0] == "ple")
    assert (
        i_last_a < i_host or log.index(("capture", 1)) < i_host
    )  # the host lookup starts only after stage A was launched
    assert i_host < i_ple  # ... and finishes before stage P runs
    assert tuple(log[i_host][1]) == tuple(range(32))
    assert sum(e[0] == "ple_host" for e in log) == 1  # one lookup per step


# ------------------------------------------------------------------------------------------------ traces
def test_trace_variants_capture_once_then_replay():
    model, log = make(split=True, trace=True)
    for pos in range(36):
        model.step(torch.zeros(32, dtype=torch.long), pos)
    assert model.stats["captures"] == 17 and len(model._traces) == 17
    keys = set(model._traces)
    assert {k for k in keys if k[0] == "A"} == {("A", p, None) for p in range(4)}
    assert {k for k in keys if k[0] == "P"} == {("P", None, p) for p in range(9)}
    assert {k for k in keys if k[0] == "B"} == {("B", p, None) for p in range(4)}
    n_replay = sum(e[0] == "replay" for e in log)
    for pos in range(36, 72):  # a second pass: every stage replays, nothing captured, no eager body
        before = len(log)
        r = model.step(torch.zeros(32, dtype=torch.long), pos)
        new = log[before:]
        assert r.traced and not any(e[0] in ("mixer", "capture", "embed") for e in new)
        assert [e for e in new if e[0] == "replay"] == [("replay", model._traces[k][0]) for k in r.variants]
    assert model.stats["captures"] == 17 and sum(e[0] == "replay" for e in log) - n_replay == 36 * 3
    model.close()
    assert sum(e[0] == "release" for e in log) == 17


def test_first_call_reads_the_eager_candidates_not_the_capture_output():
    # a capture only records; its output tensor is computed by the first replay, so the eager + capture call must keep the eager result
    model, _ = make(split=True, trace=True)
    zeros = torch.zeros(32, dtype=torch.long)
    model.step(zeros, 0)
    p, g = model.parts, model.hooks.gathered
    assert len(g) == 2 and p.read_cand is g[0]  # eager gather first, then the capture's
    model.step(zeros, 4)  # same ring phase: a replay writes the captured tensor, which is what the step reads now
    assert len(g) == 2 and p.read_cand is g[1]


def test_fused_trace_variants():
    model, _ = make(split=False, trace=True)
    for pos in range(72):
        model.step(torch.zeros(32, dtype=torch.long), pos)
    assert model.stats["captures"] == 36
    assert {(k[1], k[2]) for k in model._traces} == {(a, b) for a in range(4) for b in range(9)} - {
        (a, b) for a in range(4) for b in range(9) if all((p % 4, p % 9) != (a, b) for p in range(36))
    }


def test_warm_calls_delay_capture():
    model, log = make(split=True, trace=True, warm_calls=2)
    model.step(torch.zeros(32, dtype=torch.long), 0)
    assert model.stats["captures"] == 0
    for pos in (4, 8):  # same ring phase 0 again; PLE phase differs (4, 8): stages A and B warm up, P not yet
        model.step(torch.zeros(32, dtype=torch.long), pos)
    assert {k[0] for k in model._traces} == {"A", "B"}


def test_misaligned_positions_rejected():
    model, _ = make(trace=False)
    with pytest.raises(  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        M.PhaseMisaligned
    ):
        model.step(torch.zeros(32, dtype=torch.long), [0] * 31 + [1])
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        model.step(torch.zeros(31, dtype=torch.long), 0)


# ------------------------------------------------------------------------------------------------ decode loop
def test_generate_teacher_forcing_and_dead_lanes():
    model, log = make(split=True, trace=True)
    prompts = [[10, 11, 12], [20], [30, 31]]  # 3 lanes of 32, different lengths
    res = model.generate(prompts, new_tokens=4)
    # fake greedy token = fed token + 1: lane u feeds prompt[u][pos] while inside the prompt, then its own outputs
    assert res.tokens[0] == [13, 14, 15, 16]
    assert res.tokens[1] == [21, 22, 23, 24]
    assert res.tokens[2] == [32, 33, 34, 35]
    assert len(res.steps) == 3 + 4 - 1  # longest prompt + new tokens - 1
    fed = [e for e in log if e[0] == "upload_ids"]
    assert len(fed) == len(res.steps)
    assert [e[1] for e in log if e[0] == "set_position" and e[1] == 0] == [0] * len(res.steps)
    assert [s.pos for s in res.steps] == list(range(6))
    assert log.count(("reset", 0)) == 1 and ("reset_ple",) in log and ("ple_host_reset",) in log
    t = res.timings()
    assert t["steps"] == 6 and t["eager_or_capture_steps"] >= 1
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        model.generate([[1]] * 33, 1)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        model.generate([[1]], 10**6)


def test_timings_report_the_iqr_and_the_raw_walls():
    """The wall protocol (D-141) pools the per-step walls of several processes: quartiles + the raw list, in step order, replayed steps only."""
    from types import SimpleNamespace as NS

    steps = [NS(wall_s=0.5, host_s=0.4, traced=False)] + [
        NS(wall_s=(10 + i) * 1e-3, host_s=1e-3, traced=True) for i in (8, 0, 4, 2, 6, 1, 3, 5, 7)
    ]
    t = M.GenerateResult(tokens=[], steps=steps).timings()
    assert t["steady_steps"] == 9 and t["steady_median_ms"] == 14.0
    assert t["steady_q1_ms"] == 12.0 and t["steady_q3_ms"] == 16.0
    assert t["steady_walls_ms"] == [18.0, 10.0, 14.0, 12.0, 16.0, 11.0, 13.0, 15.0, 17.0]


# ------------------------------------------------------------------------------------------------ b5-hostgap levers
def test_early_positions_written_once_behind_the_previous_step():
    model, log = make(split=True, trace=True, early_positions=True)
    zeros = torch.zeros(32, dtype=torch.long)
    model.step(zeros, 0)
    i_read = log.index(("read",))
    sp = [(i, e[2]) for i, e in enumerate(log) if e[0] == "set_position" and e[1] == 0]
    assert [p for _, p in sp] == [0, 1]  # this step's inputs, then the NEXT step's inputs ...
    assert sp[0][0] < min(i for i, e in enumerate(log) if e[0] in ("embed", "capture"))
    assert sp[1][0] < i_read  # ... queued before the blocking token read, behind the step's own launches
    n = len(log)
    model.step(zeros, 1)  # position 1 is already on the device: not written again
    assert [e[2] for e in log[n:] if e[0] == "set_position" and e[1] == 0] == [2]
    model.step(zeros, 7)  # a jump (new batch / seek): the early write is stale and is redone
    assert [e[2] for e in log[n:] if e[0] == "set_position" and e[1] == 0][-2:] == [7, 8]
    off, log_off = make(split=True, trace=True)
    off.step(zeros, 0)
    assert [e[2] for e in log_off if e[0] == "set_position" and e[1] == 0] == [0]  # default: unchanged


class FakeDeviceFedParts(FakeParts):
    """device_feed parts: the token row is the embedding input; the lagged read returns a token that encodes its step."""

    def __init__(self, log, with_ple=True):
        super().__init__(log, with_ple)
        self.k = 0

    def upload_token_row(self, tokens, buf):
        buf.v = self.ids = tokens.clone()
        self.log.append(("upload_token_row", tuple(tokens.tolist())[:1]))

    def residual_from_token_row(self, token_row):
        self.log.append(("embed_row",))
        return Box(0)

    def read_tokens_async(self, token_row):
        self.k += 1
        self.log.append(("read_async", self.k))
        return self.k

    def read_tokens_finish(self, pending):
        self.log.append(("read_finish", pending))
        return torch.full((32,), 1000 + pending)


def test_decode_pipelined_launches_next_a_before_reading_the_token():
    log = []
    model = M.Qwen4Model(
        None, CFG, None,
        layer_factory=lambda spec: FakeLayer(spec.index, "gdn" if spec.kind == LINEAR else "qsa", log),
        parts_factory=lambda build: FakeDeviceFedParts(log),
        hooks=RecordingHooks(log),
        options=M.ModelOptions(device_feed=True),
        driver=FakeDriver(log),
    )  # fmt: skip
    zeros = torch.zeros(32, dtype=torch.long)
    assert not model.can_pipeline(0, 4)  # nothing captured yet
    for pos in range(36):
        model.step(zeros, pos)
    assert model.can_pipeline(36, 100)
    assert ("upload_token_row", (0,)) in log and not any(e[0] == "upload_ids" for e in log)
    stage = {entry[0]: key[0] for key, entry in model._traces.items()}
    log.clear()
    res = model.decode_pipelined(torch.full((32,), 7), 36, 4)
    assert [r.pos for r in res] == [36, 37, 38, 39] and [int(r.tokens[0]) for r in res] == [1001, 1002, 1003, 1004]
    seq = [
        ("replay", stage[e[1]]) if e[0] == "replay" else (e[0], e[1] if len(e) > 1 else None)
        for e in log
        if e[0] in ("replay", "read_async", "read_finish", "ple_host", "set_position", "upload_token_row")
        and not (e[0] == "set_position" and e[1] != 0)
    ]
    assert seq[:3] == [("upload_token_row", (7,)), ("set_position", 0), ("replay", "A")]
    # step 0: lookup of the host token 7, P, B, then token read enqueued, positions of step 1, A of step 1, and only then the wait
    assert seq[3] == ("ple_host", (7,) * 32) and seq[4:8] == [
        ("replay", "P"),
        ("replay", "B"),
        ("read_async", 1),
        ("set_position", 0),
    ]
    assert seq[8:10] == [("replay", "A"), ("read_finish", 1)]
    assert seq[10] == ("ple_host", (1001,) * 32)  # the next step's PLE lookup uses the token that was read late
    assert [e for e in seq if e[0] == "upload_token_row"] == [
        ("upload_token_row", (7,))
    ]  # later tokens never touch the host
    assert (
        sum(e == ("replay", "A") for e in seq) == 4 and sum(e == ("replay", "B") for e in seq) == 4
    )  # no A after the last step
    assert model.pos == 40
    plain, _ = make(split=True, trace=True)  # device_feed off: the pipelined path is refused
    with pytest.raises(RuntimeError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        plain.decode_pipelined(zeros, 0, 4)
    model.close()


# ------------------------------------------------------------------------------------------------ lockstep harness
class FakeSlice(FakeLayer):
    """Layer whose partial carries (slice id, layer, block): the host-sum fake adds the slice ids."""

    def __init__(self, i, kind, log, sid):
        super().__init__(i, kind, log)
        self.sid = sid

    def mixer(self, block, ctx):
        return ("partial", self.sid)

    def moe(self, block, ctx):
        return ("partial", 10 * self.sid)

    def hc_write(self, which, reduced, R, coef):
        self.log.append(("hc_write", self.sid, self.i, which, reduced))
        return Box(R.v + reduced[1])


def test_lockstep_four_slices():
    logs = [[] for _ in range(4)]
    models = []
    for k in range(4):
        parts = FakeParts(logs[k])
        parts.devices = 4
        models.append(
            M.Qwen4Model(
                None, CFG, None, chip=k, layer_ids=[0, 1, 2],
                layer_factory=lambda spec, k=k: FakeSlice(spec.index, "gdn", logs[k], k),
                parts_factory=lambda build, parts=parts: parts,
                options=M.ModelOptions(use_trace=False),
            )
        )  # fmt: skip

    def reduce(payloads, seam):
        total = sum(p[1] for p in payloads)
        return [("reduced", total) for _ in payloads]

    def gather(payloads, seam):
        return [("gathered", tuple(p[1] for p in payloads)) for _ in payloads]

    res = M.lockstep_step(models, torch.arange(32), 0, reduce=reduce, gather=gather)
    assert len(res) == 4
    # every slice got the SUM over the 4 slices for every seam: attn sum 0+1+2+3 = 6, mlp sum 10 * 6 = 60 -> per layer 66, 3 layers
    # plus the PLE injection (+100) before layer 1
    for k in range(4):
        writes = [e for e in logs[k] if e[0] == "hc_write"]
        assert [e[4] for e in writes] == [("reduced", 6), ("reduced", 60)] * 3
        assert ("ple", 0, "rows") in logs[k]
        assert [e for e in logs[k] if e[0] == "resolve"] == [("resolve", (3 * 66 + 100,) * 4)]
    with pytest.raises(  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        RuntimeError, match="diverged"
    ):
        bad = list(models)
        bad[1] = M.Qwen4Model(
            None,
            CFG,
            None,
            layer_ids=[0, 1],
            layer_factory=lambda s: FakeSlice(s.index, "gdn", [], 1),
            parts_factory=lambda b: FakeParts([]),
            options=M.ModelOptions(use_trace=False),
        )
        M.lockstep_step(bad, torch.arange(32), 0, reduce=reduce, gather=gather)


# ------------------------------------------------------------------------------------------------ state bytes (spec vs capacity run)
def test_state_spec_matches_capacity_numbers():
    s8, s32 = StateSpec.from_config(CFG, context=8192), StateSpec.from_config(CFG, context=32768)
    assert s8.gdn_layer_bytes == 32 * 8 * 128 * 128 * 4 + 4 * 32 * 2048 * 2 == 16.5 * MIB
    assert (s8.users, s8.qsa_users, s8.ctx, s32.ctx) == (32, 16, 8320, 32896)
    # b2-qsa footprint (RESULT: KV 130.0 / 514.0 MiB, index 8.4 / 32.4 MiB per layer) + raw-key ring 128 KiB + staging 1 MiB
    kv8, kv32 = s8.qsa[0].bytes / MIB, s32.qsa[0].bytes / MIB
    assert (round(kv8, 1), round(kv32, 1)) == (130.0, 514.0)
    assert round((s8.qsa[1].bytes + s8.qsa[2].bytes) / MIB, 1) == 8.4  # compressed index rows + the raw-key ring
    assert round((s32.qsa[1].bytes + s32.qsa[2].bytes) / MIB, 1) == 32.4
    assert s8.qsa_layers * s8.qsa_layer_bytes / (1 << 30) == pytest.approx(
        1.361, abs=0.01
    )  # measured on chip 3: 1.361 GiB
    assert s32.qsa_layers * s32.qsa_layer_bytes / (1 << 30) == pytest.approx(5.345, abs=0.01)  # measured: 5.345 GiB
    assert s8.ple[0].bytes * 9 / MIB == pytest.approx(4.5)
    assert s8.kv_bytes_per_user_token() == pytest.approx(1088.0, abs=1.5)


def test_per_layer_users_scale():
    s = StateSpec.from_config(CFG, users=64, context=8192)
    assert s.qsa_users == 32 and s.gdn[0].shape[0] == 64
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        StateSpec.from_config(CFG, users=33)


# ------------------------------------------------------------------------------------------------ loader on the mock device
needs_weights = pytest.mark.skipif(
    not (ROOT / "layer03" / "qsa_out" / "manifest.json").is_file(), reason="converter output absent"
)


@pytest.fixture(scope="module")
def mock_mesh():
    import ttnn

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield mesh
    ttnn.close_mesh_device(mesh)


def _alloc(mesh):
    import ttnn

    mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return mv.total_bytes_allocated_per_bank * mv.num_banks


@needs_weights
@pytest.mark.parametrize("layer, kind", [(0, "gdn"), (3, "qsa")])
def test_loader_real_converter_layer_on_mock_device(mock_mesh, layer, kind):
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit, WeightLoader

    ld = WeightLoader(mock_mesh, CFG, ROOT, chip=3)
    u = Unit(layer, ROOT)
    before = _alloc(mock_mesh)
    tensors = ld.load_unit(u)
    after = _alloc(mock_mesh)
    names = set(u.names())
    assert ({"gdn_in", "gdn_out", "gdn_conv_taps"} <= names) == (kind == "gdn")
    assert ({"qsa_qkvgi", "qsa_out"} <= names) == (kind == "qsa")
    assert {"experts_w0_w1", "experts_w2", "router", "shared_gate_up", "attn_up", "mlp_down_inject"} <= names
    for n, t in tensors.items():
        e = u.entry(n)
        shape = tuple(e["shape"])
        assert tuple(t.shape)[-len(shape) :] == shape[-4:] or tuple(t.shape) == (1,) * (4 - len(shape)) + shape, (
            n,
            t.shape,
            shape,
        )
        assert (
            str(t.dtype)
            .split(".")[-1]
            .lower()
            .startswith({"bfp8": "bfloat8", "bfp4": "bfloat4", "bf16": "bfloat16", "fp32": "float32"}[e["dtype"]])
        ), (n, t.dtype)
    disk = sum(ld.loaded.values())
    assert (
        disk <= after - before <= disk * 1.10
    )  # allocator bytes = file bytes + bank padding (4.5 % measured on chip 3)
    assert tuple(tensors["experts_w0_w1"].shape) == (8, 1, 64, 1, 2240, 128)  # EP4: 64 experts per chip, ring 8
    for t in tensors.values():
        ttnn.deallocate(t)


@needs_weights
def test_loader_replicated_tensors_identical_across_chips_and_slices_differ():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit

    u = Unit(3, ROOT)
    a, b = u.torch("router", 0), u.torch("router", 3)
    assert torch.equal(a, b)  # replicated
    c, d = u.torch("qsa_out", 0), u.torch("qsa_out", 1)
    assert c.shape == d.shape and not torch.equal(c, d)  # sharded slices differ
    assert u.entry("experts_w0_w1")["meta"]["ring"] == 8


@needs_weights
def test_unit_names_cover_converter_root():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import unit_names

    names = unit_names(CFG)
    assert (
        names[0] == "global"
        and names[1] == "layer00"
        and names[40] == "layer39"
        and names[-1] == "mtp0"
        and len(names) == 42
    )
    assert all((ROOT / n).is_dir() for n in names)


@needs_weights
def test_file_parts_host_weight_views():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit

    g = mb.mixer_host_weights(Unit("global", ROOT), 3)
    assert (
        g["norm_scale"].shape == (1, 1, 1, 8192)
        and g["down_inject"].shape == (1, 1, 8192, 256)
        and g["up"].shape == (1, 1, 256, 8192)
    )
    w = mb.ple_host_weights(CFG, Unit(1, ROOT), 3)
    assert w.key.shape == (8192, 2048) and w.value.shape == (2048, 2048) and w.conv.shape == (8192, 1, 4)
    assert w.norm_key.shape == (8192,) and abs(float(w.norm_key.mean())) < 100  # raw w (file stores 1 + w)
    q = mb.qsa_weights_from_files(CFG, Unit(3, ROOT), 3)
    assert q.dims.query_heads == 8 and q.dims.kv_heads == 1 and q.qg.shape == (4096, 2048) and q.k.shape == (256, 2048)
    assert q.index_qk.shape == (640, 2048) and q.out.shape == (2048, 2048)


def test_hc_wdtype_lever_default_on_and_validated(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb

    monkeypatch.delenv("QWEN4_HC_WDTYPE", raising=False)
    assert mb.hc_wdtype() == "bf8"  # L1 passed its gate (RESULT.md section 8): default ON
    monkeypatch.setenv("QWEN4_HC_WDTYPE", "bf16")
    assert mb.hc_wdtype() == "bf16"
    monkeypatch.setenv("QWEN4_HC_WDTYPE", "bf4")
    with pytest.raises(ValueError):  # allow-pytest.raises: only bf16 and bf8 are lever values
        mb.hc_wdtype()


def test_best_options_default_and_env_overrides(monkeypatch):
    for k in ("QWEN4_DEVICE_FEED", "QWEN4_EARLY_POSITIONS", "QWEN4_PLE_MODE"):
        monkeypatch.delenv(k, raising=False)
    o = M.ModelOptions.best()
    assert (o.device_feed, o.early_positions, o.ple_mode) == (True, True, "mmap")
    assert not M.ModelOptions().device_feed  # the class defaults stay off
    assert (
        o.ple_warm and not M.ModelOptions().ple_warm
    )  # WP7a: best() warms the PLE table (QWEN4_PLE_WARM=0 opts out), the class default is off
    monkeypatch.setenv("QWEN4_DEVICE_FEED", "0")
    monkeypatch.setenv("QWEN4_PLE_MODE", "pread")
    o = M.ModelOptions.best(context=64)
    assert (o.device_feed, o.early_positions, o.ple_mode, o.context) == (False, True, "pread", 64)
    assert M.ModelOptions.best(device_feed=True).device_feed  # a keyword beats the env


# ------------------------------------------------------------------------------------------------ B live users (WP0 batch-configurable plumbing)
def test_live_users_option_default_env_and_validation(monkeypatch):
    monkeypatch.delenv("QWEN4_B", raising=False)
    assert M.ModelOptions().live == M.ModelOptions().users == 32  # default = every lane live = today's behaviour
    monkeypatch.setenv("QWEN4_B", "4")
    assert M.ModelOptions().live == 4 and M.ModelOptions.best().live == 4
    assert M.ModelOptions(live=8).live == 8  # a keyword beats the env
    for bad in (0, 33, -1):
        with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest, no fixture
            M.ModelOptions(live=bad)


def test_generate_takes_at_most_live_prompts():
    model, _ = make(live=4)
    res = model.generate([[10], [20], [30], [40]], new_tokens=2)  # B = 4 live users, 28 dead lanes (token 0)
    assert [t[0] for t in res.tokens] == [11, 21, 31, 41]
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        model.generate([[1]] * 5, 1)


def test_qsa_live_lanes_per_pair_packing():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    live = L.QsaShard.live_lanes
    assert [(live(0, 16, b), live(1, 16, b)) for b in (32, 24, 16, 8, 4, 1)] == [
        (16, 16), (16, 8), (16, 0), (8, 0), (4, 0), (1, 0),
    ]  # fmt: skip
    for b in (4, 8, 16, 32):  # every live row is served by exactly one pair
        assert live(0, 16, b) + live(1, 16, b) == b


def _qsa_inputs(live, row0, users=16, pos=70):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs

    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, 8320)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(8320, 64, generator=g), torch.randn(8320, 64, generator=g)
    return s, qs.StepInputs(s, row0, cos, sin, live).host(pos)


def test_qsa_step_inputs_live_default_is_bit_identical_and_dead_lanes_are_zero_row():
    for row0 in (0, 16):
        s, full = _qsa_inputs(None, row0)
        _, same = _qsa_inputs(16, row0)
        assert all(torch.equal(full[k][0].float(), same[k][0].float()) for k in full)  # live = users: today's inputs
    s, part = _qsa_inputs(4, 0)  # pair 0 at B = 4: lanes 0..3 live, rows 4..31 dead
    keep = part["keep_bits"][0].reshape(32, -1)
    fill = part["fill"][0].reshape(32, -1)
    zero_row = s.ctx - 1
    assert all(
        (fill[r, 0] == zero_row) and (keep[r] == 0).all() for r in range(4, 32)
    )  # exactly like the rows outside the pair
    assert all(keep[r].any() and fill[r, 0] != zero_row for r in range(4))
    assert part["row_mask"][0].reshape(32).tolist() == [1.0] * 4 + [0.0] * 28
    _, idle = _qsa_inputs(0, 16)  # pair 1 at B = 4: no live lane at all
    fill1 = idle["fill"][0].reshape(32, -1)
    assert all(fill1[r, 0] == zero_row for r in range(32))
    assert idle["row_mask"][0].reshape(32).abs().sum() == 0
    # the per-lane pool writes of the dead in-range lanes stay in their own slots (no write into another user's region)
    rows = part["mt_row"][0].reshape(32)
    assert rows[:16].tolist() == [lane * s.ctx + 70 for lane in range(16)]


def test_state_spec_gdn_rows_follow_live_users():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.state import StateSpec

    full, b4 = StateSpec.from_config(CFG, users=32), StateSpec.from_config(CFG, users=32, live=4)
    assert full.gdn[0].shape[0] == 32 and b4.gdn[0].shape[0] == 4
    assert b4.gdn_layer_bytes < full.gdn_layer_bytes and b4.qsa_layer_bytes == full.qsa_layer_bytes
    assert b4.gdn[1].shape == (1, 1, 4, CFG.per_chip(4).gdn.qkv_width)
    assert StateSpec.from_config(CFG, users=32, live=32).total_bytes == full.total_bytes


def test_live_users_bconfig_rows_tile_and_dead_rows():
    for b, tile, dead in ((1, 4, 3), (2, 4, 2), (4, 4, 0), (8, 8, 0), (16, 16, 0), (32, 32, 0)):
        c = M.ModelOptions(live=b).bconfig
        assert (c.users, c.rows, c.rows_tile, c.dead_rows) == (b, b, tile, dead)
    assert M.ModelOptions(live=4).bconfig.stock_mm_tile == 16  # stock DRAM-sharded matmul minimum


# ------------------------------------------------------------------------------------------------ D-148: the bit-identical levers are default ON through best()
LEVERS = {name: value for name, value in M.LEVER_DEFAULTS}


def _clear_levers(monkeypatch):
    for k in (
        *LEVERS,
        *M.HC_LEVER_NAMES,
        M.V2_ABSORB_LEVER[0],
        "QWEN4_B",
        "QWEN4_MTP_K",
        "QWEN4_GDN_P3",
        "QWEN4_V2_DEAD_ROWS",
        *(n for n, _ in M.STACK_LEVERS),
        M.QSA_LL_LEVER[0],
        M.F1_LEVER[0],
        M.U1_LEVER[0],
        M.VA_LEVER[0],
        "QWEN4_VERDICT_ADVANCE_STRICT",
        "QWEN4_VERDICT_ADVANCE_CHECK",
    ):
        monkeypatch.delenv(k, raising=False)


def _readers():
    """What the model reads: the flag readers that do not need the device (gdn_step's are checked through the env: importing it here would pin the p3 preset of the whole process)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build, moe_front_flag, mtp_v2, qsa_flag
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit

    return dict(
        commit=gdn_commit.enabled(),
        tailfuse=qsa_flag.tailfuse_on(),
        gate_rows=model_build.gate_rows_on(),
        dead_fold=moe_front_flag.dead_fold_enabled(),
        read0=mtp_v2.read0_cadence(),  # D-162: 8 through best(), 0 = every round reads and compares all four devices
    )


def test_levers_are_off_for_the_raw_options_and_on_through_best(monkeypatch):
    _clear_levers(monkeypatch)
    M.ModelOptions()  # the class defaults / tests / fakes: nothing is written
    assert not any(k in os.environ for k in LEVERS) and not any(_readers().values())
    o = M.ModelOptions.best()
    assert all(os.environ[k] == v for k, v in LEVERS.items())  # the whole set, OUTLINE = 2
    assert (
        all(_readers().values()) and _readers()["read0"] == 8
    )  # D-162: device-0 reads, full identity check every 8th round
    assert o.v2_dead_rows == "moe"  # GATE_ROWS needs the default dead-row mode
    assert (
        "QWEN4_QSA_KSPLIT" not in os.environ
    )  # K-split is not bit-identical: stays off (D-274 sets it for B = 4 in the V2 ring round only)


def test_levers_env_zero_opts_out_and_overrides_win(monkeypatch):
    _clear_levers(monkeypatch)
    for k in LEVERS:
        monkeypatch.setenv(k, "0")
    M.ModelOptions.best()
    assert all(os.environ[k] == "0" for k in LEVERS) and not any(_readers().values())
    monkeypatch.setenv("QWEN4_GDN_OUTLINE", "1")  # a non-default explicit value is kept
    monkeypatch.delenv("QWEN4_QSA_TAILFUSE")
    M.apply_lever_defaults()
    assert os.environ["QWEN4_GDN_OUTLINE"] == "1" and os.environ["QWEN4_QSA_TAILFUSE"] == "1"


def test_levers_skip_what_does_not_apply(monkeypatch):
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_MTP_K", "2")  # a different round: the k = 1 levers stay unset
    M.apply_lever_defaults()
    assert all(k not in os.environ for k in M.K1_LEVERS)
    assert os.environ["QWEN4_GDN_DEPTH_IN_ITEMS"] == "1" and os.environ["QWEN4_GDN_TAPS_PACKED"] == "1"
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_GDN_P3", "0")  # packed taps need the p3 preset
    M.apply_lever_defaults()
    assert "QWEN4_GDN_TAPS_PACKED" not in os.environ and os.environ["QWEN4_GDN_COMMIT"] == "1"


def test_hc_absorb_and_r_l1_follow_the_live_batch(monkeypatch, capsys):
    """D-151: HC_ABSORB + HC_R_L1 default ON for B <= 16 only (L1 margin 136 KB / 70 KB; B = 32: 5,184 B < 8,192), and only with DEPTH_IN_ITEMS on."""
    _clear_levers(monkeypatch)
    M.ModelOptions.best()  # no live given, QWEN4_B unset: B = 32
    assert not any(k in os.environ for k in M.HC_LEVER_NAMES) and os.environ["QWEN4_GDN_DEPTH_IN_ITEMS"] == "1"
    for live in (4, 8, 16):
        _clear_levers(monkeypatch)
        o = M.ModelOptions.best(live=live)
        assert o.live == live and o.hc_absorb  # the ModelOptions field reads the env AFTER the defaults were applied
        assert all(os.environ[k] == "1" for k in M.HC_LEVER_NAMES), live
    _clear_levers(monkeypatch)
    M.ModelOptions.best(live=32)
    assert not any(k in os.environ for k in M.HC_LEVER_NAMES)
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_B", "8")  # the env batch counts like the keyword
    M.ModelOptions.best()
    assert os.environ["QWEN4_HC_R_L1"] == "1"
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "0")  # R in L1 needs the freed CBs: not without the flag
    M.ModelOptions.best(live=4)
    assert not any(k in os.environ for k in M.HC_LEVER_NAMES)
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_HC_R_L1", "0")  # an explicit 0 wins
    o = M.ModelOptions.best(live=4)
    assert os.environ["QWEN4_HC_R_L1"] == "0" and o.hc_absorb
    capsys.readouterr()
    M._PRINTED.clear()
    on = M.apply_lever_defaults(4)  # the on-set is printed at startup (once per set)
    out = capsys.readouterr().out
    assert (
        out.startswith("levers on (B=4")
        and "QWEN4_HC_ABSORB=1" in out
        and "QWEN4_HC_R_L1" not in out
        and "QWEN4_GDN_COMMIT=1" in out
    )
    M.apply_lever_defaults(4)
    assert capsys.readouterr().out == "" and "QWEN4_HC_ABSORB=1" in on


def test_lever_defaults_reach_the_model_build_after_the_modules_are_imported(monkeypatch):
    """D-226 recheck (cell M 17.29 ms = ABSORB off): the demo imports ``model_build`` BEFORE ``apply_lever_defaults`` sets the HC pair, so a lever default read at import (``R_MEM``) never arrived: the
    residual R' of the absorbed read must follow the env at call time, and no module-level constant may read a lever name.
    """
    import re

    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb

    _clear_levers(monkeypatch)  # the modules above are imported already, as in the demo
    assert mb.r_mem() is mb.DRAM
    M.apply_lever_defaults(4)
    assert mb.r_mem() is not mb.DRAM and os.environ["QWEN4_HC_R_L1"] == "1"
    monkeypatch.setenv("QWEN4_HC_R_L1", "0")  # an explicit 0 opts out
    assert mb.r_mem() is mb.DRAM
    names = {n for n, _ in (*M.LEVER_DEFAULTS, *M.HC_LEVERS, M.V2_ABSORB_LEVER, M.QSA_LL_LEVER)}
    frozen = []
    for f in Path(M.__file__).parent.rglob("*.py"):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if re.match(r"[A-Za-z_]\w*\s*(:[^=]+)?=.*(environ|getenv)", line) and any(n in line for n in names):
                frozen.append(f"{f.name}:{i}")
    assert not frozen, f"lever defaults read at import time (the demo sets them later): {frozen}"


def test_v2_absorb_default_follows_the_batch_and_k(monkeypatch, capsys):
    """D-226: ``QWEN4_V2_ABSORB=1`` is a default for 2 <= B <= 16 at k = 1 only (B = 1: no V2 round; B = 32: no HC pair), with DEPTH_IN_ITEMS on, and an explicit value wins."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    name = M.V2_ABSORB_LEVER[0]
    for live in (1, 2, 4, 8, 16, 32):
        _clear_levers(monkeypatch)
        M.ModelOptions.best(live=live)
        want = 2 <= live <= 16
        assert (os.environ.get(name) == "1") is want and mtp_v2.v2_absorb_on() is want, live
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_B", "4")  # the env batch counts like the keyword
    M.ModelOptions.best()
    assert mtp_v2.v2_absorb_on()
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_MTP_K", "2")  # the k = 2 | 3 rounds were never gated with the chain
    M.apply_lever_defaults(4)
    assert name not in os.environ
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "0")  # R in L1 needs the freed CBs (``check_absorb_fits``)
    M.apply_lever_defaults(4)
    assert name not in os.environ
    _clear_levers(monkeypatch)
    monkeypatch.setenv(name, "0")  # an explicit 0 opts out
    M.apply_lever_defaults(4)
    assert os.environ[name] == "0" and not mtp_v2.v2_absorb_on()
    _clear_levers(monkeypatch)
    M._PRINTED.clear()
    capsys.readouterr()
    M.apply_lever_defaults(4)
    assert "QWEN4_V2_ABSORB=1" in capsys.readouterr().out
    _clear_levers(monkeypatch)
    M._PRINTED.clear()
    M.apply_lever_defaults(32)
    assert "QWEN4_V2_ABSORB" not in capsys.readouterr().out


def test_live_lanes_default_is_the_v2_round_at_k1_for_2_to_16(monkeypatch, capsys):
    """D-245: ``QWEN4_QSA_LIVE_LANES=1`` is a default for the MTP V2 round only (``v2=True`` / ``best(mtp_lanes=True)`` / the demo's ``--mtp``), 2 <= B <= 16 at k = 1; plain decode, B = 1 and B = 32, k = 2 | 3 and an
    explicit value are left alone.  The flag is read at call time (``qsa_flag.live_lanes_on`` / ``QsaShard.chain_users``): the modules are imported BEFORE the defaults are applied, as in the demo.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

    name = M.QSA_LL_LEVER[0]
    for live in (1, 2, 4, 8, 16, 32):
        _clear_levers(monkeypatch)
        monkeypatch.delenv(name, raising=False)
        assert not qsa_flag.live_lanes_on()
        M.apply_lever_defaults(live, v2=True)
        want = 2 <= live <= 16
        assert (os.environ.get(name) == "1") is want and qsa_flag.live_lanes_on() is want, live
    for kw in ({}, {"mtp_lanes": False}):  # plain decode: no silicon evidence for the flag
        _clear_levers(monkeypatch)
        monkeypatch.delenv(name, raising=False)
        M.ModelOptions.best(live=4, **kw)
        assert name not in os.environ and not qsa_flag.live_lanes_on()
    _clear_levers(monkeypatch)
    monkeypatch.delenv(name, raising=False)
    M.apply_lever_defaults(4)
    assert name not in os.environ
    M.ModelOptions.best(live=4, mtp_lanes=True)  # the V2 options reach it through best()
    assert os.environ[name] == "1" and qsa_flag.live_lanes_on()
    assert (
        QsaShard.chain_users(0, 8, None, 2, qsa_flag.live_lanes_on()) == 2
    )  # B = 4: 2 users x 2 rows per pair, the pool shrinks (the +168 us)
    _clear_levers(monkeypatch)
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QWEN4_MTP_K", "2")  # the k = 2 | 3 rounds were never gated with it
    M.apply_lever_defaults(4, v2=True)
    assert name not in os.environ
    _clear_levers(monkeypatch)
    monkeypatch.setenv(name, "0")  # an explicit 0 opts out
    M.apply_lever_defaults(4, v2=True)
    assert os.environ[name] == "0" and not qsa_flag.live_lanes_on()
    _clear_levers(monkeypatch)
    monkeypatch.delenv(name, raising=False)
    M._PRINTED.clear()
    capsys.readouterr()
    M.apply_lever_defaults(4, v2=True)
    assert f"{name}=1" in capsys.readouterr().out  # the startup on-set print


def test_stack_default_is_b4_v2_ring_k1_only(monkeypatch, capsys):
    """D-274: K-split (X = 50) + the K2a stream are ON by default for B = 4 in the V2 ring round at k = 1 (the configuration the GSM8K relative gate covered) and nowhere else: B = 1 / 2 / 8 / 16 / 32, the slice mode
    (no ring), plain decode and k = 2 | 3 keep them off; an explicit value (0 included) always wins; the readers see the defaults at call time (the modules are imported before they are applied, as in the demo).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit, model_build, moe_front_flag, qsa_flag

    names = [n for n, _ in M.STACK_LEVERS]
    assert names == ["QWEN4_QSA_KSPLIT", "QWEN4_QSA_KSPLIT_X", "QWEN4_MOE_STREAM"] and M.STACK_LIVE == 4
    _clear_levers(monkeypatch)
    assert not (qsa_flag.ksplit_on() or model_build.moe_stream_on())
    M.apply_lever_defaults(4, v2=True, ring=True)
    assert [os.environ[n] for n in names] == ["1", "50", "1"]
    assert qsa_flag.ksplit_on() and ksplit.enabled() and model_build.moe_stream_on() and moe_front_flag.stream_enabled()
    assert (
        ksplit.pick_k(4) == 8 and float(os.environ[ksplit.ENV_X]) == 50.0
    )  # K = 8 from the lane table, X = 50 as gated
    assert (
        model_build.stream_rows(M.ModelOptions(live=4, mtp_lanes=True)) == 8
    )  # the stream path runs rows <= 8: B = 4 at k = 1
    for kw in (
        dict(live=1, v2=True, ring=True),
        dict(live=2, v2=True, ring=True),
        dict(
            live=8, v2=True, ring=True
        ),  # B = 8 / 16: K-split opt-in until their own relative gate, the stream is rows <= 8 only
        dict(live=16, v2=True, ring=True),
        dict(live=32, v2=True, ring=True),
        dict(live=4, v2=True, ring=False),  # slice mode: never gated
        dict(live=4, v2=False, ring=True),  # plain decode
        dict(live=4, v2=False, ring=False),
    ):
        _clear_levers(monkeypatch)
        M.apply_lever_defaults(**kw)
        assert not any(n in os.environ for n in names), kw
        assert not (qsa_flag.ksplit_on() or model_build.moe_stream_on()), kw
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_MTP_K", "2")  # the k = 2 | 3 rounds were never gated
    M.apply_lever_defaults(4, v2=True, ring=True)
    assert not any(n in os.environ for n in names)
    # the reverse switches: each flag alone, explicit values are kept (X too)
    for off, kept in (("QWEN4_QSA_KSPLIT", "QWEN4_MOE_STREAM"), ("QWEN4_MOE_STREAM", "QWEN4_QSA_KSPLIT")):
        _clear_levers(monkeypatch)
        monkeypatch.setenv(off, "0")
        M.apply_lever_defaults(4, v2=True, ring=True)
        assert os.environ[off] == "0" and os.environ[kept] == "1"
        assert qsa_flag.ksplit_on() is (off == "QWEN4_MOE_STREAM") and model_build.moe_stream_on() is (
            off == "QWEN4_QSA_KSPLIT"
        )
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_QSA_KSPLIT", "0")
    monkeypatch.setenv("QWEN4_MOE_STREAM", "0")
    monkeypatch.setenv("QWEN4_QSA_KSPLIT_X", "40")
    M.apply_lever_defaults(4, v2=True, ring=True)
    assert [os.environ[n] for n in names] == ["0", "40", "0"] and not (
        qsa_flag.ksplit_on() or model_build.moe_stream_on()
    )
    # through best(): ring_devices > 1 (the demo's ring options) reaches it, the raw V2 options (no ring) do not
    _clear_levers(monkeypatch)
    M.ModelOptions.best(live=4, mtp_lanes=True)
    assert not any(n in os.environ for n in names)
    M.ModelOptions.best(live=4, mtp_lanes=True, ring_devices=4)
    assert [os.environ[n] for n in names] == ["1", "50", "1"]
    # the startup print: the on-set, and the note with the reverse switches only where the defaults apply
    for live, ring, noted in ((4, True, True), (8, True, False), (4, False, False)):
        _clear_levers(monkeypatch)
        M._PRINTED.clear()
        capsys.readouterr()
        M.apply_lever_defaults(live, v2=True, ring=ring)
        out = capsys.readouterr().out
        assert (
            "D-274" in out
            and "QWEN4_QSA_KSPLIT=0" in out
            and "QWEN4_MOE_STREAM=0" in out
            and "QWEN4_STREAM_CACHE=0" in out
        ) is noted, (live, ring, out)
        assert ("QWEN4_QSA_KSPLIT=1" in out and "QWEN4_MOE_STREAM=1" in out and "QWEN4_QSA_KSPLIT_X=50" in out) is noted
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_QSA_KSPLIT", "0")
    M._PRINTED.clear()
    capsys.readouterr()
    M.apply_lever_defaults(
        4, v2=True, ring=True
    )  # opted out: the note still names the switches, the on-set no longer lists K-split
    out = capsys.readouterr().out
    assert "QWEN4_QSA_KSPLIT=0" in out and "QWEN4_QSA_KSPLIT=1" not in out and "QWEN4_MOE_STREAM=1" in out


def test_read0_default_on_prints_and_skips_other_k(monkeypatch, capsys):
    """D-162: ``QWEN4_V2_READ0=8`` is a default-ON k = 1 lever: in the startup on-set print, off with NAME=0, left alone for the k = 2 | 3 rounds."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    _clear_levers(monkeypatch)
    M._PRINTED.clear()
    capsys.readouterr()
    M.apply_lever_defaults(4)
    assert "QWEN4_V2_READ0=8" in capsys.readouterr().out and mtp_v2.read0_cadence() == 8
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_V2_READ0", "0")  # an explicit 0 opts out: the old every-round full check
    M.apply_lever_defaults(4)
    assert mtp_v2.read0_cadence() == 0
    _clear_levers(monkeypatch)
    monkeypatch.setenv("QWEN4_MTP_K", "2")
    M.apply_lever_defaults(4)
    assert "QWEN4_V2_READ0" not in os.environ


def test_f1_fill_unroll_default_is_b4_b8_v2_ring_k1_only(monkeypatch, capsys):
    """D-292 / D-294: F1 (``QWEN4_GDN_FILL_UNROLL``, reader-only, bit-identical) is ON by default for B = 4 and B = 8 in the V2 ring round at k = 1 (the D-292 window's PASS cells) and nowhere else: B = 16 (NOT PASS), B = 1 / 2 / 5 / 32,
    the slice mode (no ring), plain decode and k = 2 | 3 keep it off; an explicit value (0 included) always wins; the startup line shows F1 and the reason; the program builder reads the env at call time.
    """
    name = M.F1_LEVER[0]
    assert M.F1_LEVER == ("QWEN4_GDN_FILL_UNROLL", "1") and M.F1_LIVE == (4, 8)
    assert name not in [n for n, _ in M.LEVER_DEFAULTS]  # not part of the base set: opt-in elsewhere
    assert (
        'int(os.environ.get("QWEN4_GDN_FILL_UNROLL", "0"))'
        in (Path(M.__file__).parent / "fused/gdn_step/__init__.py").read_text()
    )  # call-time read (a source check: importing gdn_step pins the p3 preset)
    for live in (4, 8):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert os.environ[name] == "1" and f"{name}=1" in on, live
    for kw in (
        dict(live=16, v2=True, ring=True),  # NOT PASS (pair wall +268 us)
        dict(live=1, v2=True, ring=True),
        dict(live=2, v2=True, ring=True),
        dict(live=5, v2=True, ring=True),
        dict(live=32, v2=True, ring=True),
        dict(live=4, v2=True, ring=False),  # slice mode
        dict(live=8, v2=True, ring=False),
        dict(live=4, v2=False, ring=True),  # plain decode
        dict(live=8, v2=False, ring=True),
        dict(live=4, v2=False, ring=False),
    ):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(**kw)
        assert name not in os.environ and not any(o.startswith(name) for o in on), kw
    for live in (4, 8):
        for k in ("2", "3"):  # the k = 2 | 3 rounds were never measured
            _clear_levers(monkeypatch)
            monkeypatch.setenv("QWEN4_MTP_K", k)
            M.apply_lever_defaults(live, v2=True, ring=True)
            assert name not in os.environ, (live, k)
    for live in (4, 8):  # the reverse switch and an explicit 1 elsewhere
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "0")
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert os.environ[name] == "0" and not any(o.startswith(name) for o in on)
    for kw in (dict(live=16, v2=True, ring=True), dict(live=4, v2=False, ring=False), dict(live=32)):
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "1")
        on = M.apply_lever_defaults(**kw)
        assert os.environ[name] == "1" and f"{name}=1" in on, kw
    # through best(): the demo / server path (ModelOptions.best(ring_devices > 1, mtp_lanes))
    for live, ring_devices, want in ((4, 4, "1"), (8, 4, "1"), (16, 4, None), (4, 1, None), (4, None, None)):
        _clear_levers(monkeypatch)
        M.ModelOptions.best(live=live, mtp_lanes=True, ring_devices=ring_devices)
        assert os.environ.get(name) == want, (live, ring_devices)
    # the startup line shows F1 and the reason (once per configuration)
    _clear_levers(monkeypatch)
    capsys.readouterr()
    M._PRINTED.clear()
    M.apply_lever_defaults(8, v2=True, ring=True)
    out = capsys.readouterr().out
    assert out.startswith("levers on (B=8") and f"{name}=1" in out and "D-292/D-294" in out and f"{name}=0" in out
    M.apply_lever_defaults(8, v2=True, ring=True)
    assert capsys.readouterr().out == ""
    _clear_levers(monkeypatch)
    M.apply_lever_defaults(16, v2=True, ring=True)
    out = capsys.readouterr().out
    assert name not in out.split("[")[0] and "D-292/D-294" not in out
    _clear_levers(monkeypatch)
    monkeypatch.setenv(name, "0")
    M.apply_lever_defaults(4, v2=True, ring=True)
    out = capsys.readouterr().out
    assert name not in out.split("[")[0] and "D-292/D-294" not in out  # opted out: no F1 claim in the line


def test_u1_ple_tap_l1_default_is_b4_b8_b16_v2_ring_k1_only(monkeypatch, capsys):
    """D-310: U1 (``QWEN4_PLE_TAP_L1``, the PLE tap product in L1, placement only) is ON by default for B = 4, 8 and 16 in the V2 ring round at k = 1 (the U1 window's PASS cells at B = 4 / 16, B = 8 bracketed) and nowhere else: B = 1 / 2 / 5 / 12 / 32,
    the slice mode (no ring), plain decode and k = 2 | 3 keep DRAM; an explicit value (0 included) always wins; the startup line shows U1 and the reason; ``ModelOptions.best()`` (the demo / server path) sets it the same way.
    """
    name = M.U1_LEVER[0]
    assert M.U1_LEVER == ("QWEN4_PLE_TAP_L1", "1") and M.U1_LIVE == (4, 8, 16)
    assert name not in [n for n, _ in M.LEVER_DEFAULTS]  # not part of the base set: opt-in elsewhere
    for live in (4, 8, 16):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert os.environ[name] == "1" and f"{name}=1" in on, live
    for kw in (
        dict(live=1, v2=True, ring=True),  # B = 2 stays OFF too (D1 refused, D2 measured report-only)
        dict(live=2, v2=True, ring=True),
        dict(live=5, v2=True, ring=True),
        dict(live=12, v2=True, ring=True),
        dict(live=32, v2=True, ring=True),
        dict(live=4, v2=True, ring=False),  # slice mode
        dict(live=8, v2=True, ring=False),
        dict(live=16, v2=True, ring=False),
        dict(live=4, v2=False, ring=True),  # plain decode
        dict(live=16, v2=False, ring=True),
        dict(live=4, v2=False, ring=False),
    ):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(**kw)
        assert name not in os.environ and not any(o.startswith(name) for o in on), kw
    for live in (4, 8, 16):
        for k in ("2", "3"):  # PleLaneRingK (k >= 2) never reads the flag, and the k >= 2 rounds were never measured
            _clear_levers(monkeypatch)
            monkeypatch.setenv("QWEN4_MTP_K", k)
            M.apply_lever_defaults(live, v2=True, ring=True)
            assert name not in os.environ, (live, k)
    for live in (4, 8, 16):  # the reverse switch (an explicit 0 wins) and an explicit 1 elsewhere
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "0")
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert os.environ[name] == "0" and not any(o.startswith(name) for o in on)
    for kw in (dict(live=2, v2=True, ring=True), dict(live=4, v2=False, ring=False), dict(live=32)):
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "1")
        on = M.apply_lever_defaults(**kw)
        assert os.environ[name] == "1" and f"{name}=1" in on, kw
    # through best(): the demo / server path (ModelOptions.best(ring_devices > 1, mtp_lanes))
    for live, ring_devices, want in (
        (4, 4, "1"),
        (8, 4, "1"),
        (16, 4, "1"),
        (2, 4, None),
        (4, 1, None),
        (4, None, None),
    ):
        _clear_levers(monkeypatch)
        M.ModelOptions.best(live=live, mtp_lanes=True, ring_devices=ring_devices)
        assert os.environ.get(name) == want, (live, ring_devices)
    # F1 and U1 are independent defaults: B = 16 has U1 but not F1, B = 4 / 8 have both
    for live, f1 in ((4, True), (8, True), (16, False)):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert (f"{M.F1_LEVER[0]}=1" in on) == f1 and f"{name}=1" in on, live
    # the startup line shows U1 and the reason (once per configuration)
    for live in (4, 8, 16):
        _clear_levers(monkeypatch)
        capsys.readouterr()
        M._PRINTED.clear()
        M.apply_lever_defaults(live, v2=True, ring=True)
        out = capsys.readouterr().out
        assert (
            out.startswith(f"levers on (B={live}")
            and f"{name}=1" in out.split("[")[0]
            and "D-310" in out
            and f"{name}=0" in out
        ), out
        M.apply_lever_defaults(live, v2=True, ring=True)
        assert capsys.readouterr().out == ""
    _clear_levers(monkeypatch)
    M.apply_lever_defaults(2, v2=True, ring=True)
    out = capsys.readouterr().out
    assert name not in out.split("[")[0] and "D-310" not in out
    _clear_levers(monkeypatch)
    monkeypatch.setenv(name, "0")
    M.apply_lever_defaults(4, v2=True, ring=True)
    out = capsys.readouterr().out
    assert name not in out.split("[")[0] and "D-310" not in out  # opted out: no U1 claim in the line


def test_verdict_advance_default_is_the_va_live_v2_ring_k1_set_only(monkeypatch, capsys):
    """D-318: the device-side verdict advance (``QWEN4_VERDICT_ADVANCE`` = 2) is ON by default in the V2 ring round at k = 1 for B in ``M.VA_LIVE`` (ONE constant; every expectation below is derived from it) and nowhere else: other B,
    the slice mode (no ring), plain decode and k = 2 | 3 keep the flag unset (host path).  An explicit value (0 | 1 | 2) always wins; ``QWEN4_VERDICT_ADVANCE_STRICT`` and ``_CHECK`` are NEVER defaulted; the startup line shows the flag and the
    reason; ``ModelOptions.best()`` (the demo / server path) sets it the same way; the flag stays independent of F1 / U1.
    """
    name = M.VA_LEVER[0]
    assert (
        M.VA_LEVER == ("QWEN4_VERDICT_ADVANCE", "2")
        and isinstance(M.VA_LIVE, tuple)
        and M.VA_LIVE
        and all(isinstance(b, int) for b in M.VA_LIVE)
    )
    assert set(M.VA_LIVE) <= set(range(1, 17))  # the model refuses B outside 1..16 (va_refusals)
    assert name not in [n for n, _ in M.LEVER_DEFAULTS]  # not part of the base set
    gate = ("QWEN4_VERDICT_ADVANCE_STRICT", "QWEN4_VERDICT_ADVANCE_CHECK")
    for live in (1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 24, 32):
        for v2 in (False, True):
            for ring in (False, True):
                for k in ("1", "2", "3"):
                    _clear_levers(monkeypatch)
                    monkeypatch.setenv("QWEN4_MTP_K", k)
                    on = M.apply_lever_defaults(live, v2=v2, ring=ring)
                    want = v2 and ring and k == "1" and live in M.VA_LIVE
                    assert (os.environ.get(name) == "2") == want and (f"{name}=2" in on) == want, (live, v2, ring, k)
                    assert name not in os.environ or os.environ[name] == "2"
                    assert not any(g in os.environ for g in gate), (
                        live,
                        v2,
                        ring,
                        k,
                    )  # STRICT / CHECK are never defaulted
    for live in M.VA_LIVE:  # explicit values win, in scope and out
        for val in ("0", "1", "2"):
            _clear_levers(monkeypatch)
            monkeypatch.setenv(name, val)
            on = M.apply_lever_defaults(live, v2=True, ring=True)
            assert os.environ[name] == val and (f"{name}={val}" in on) == (val != "0"), (live, val)
    for kw in (dict(live=2, v2=True, ring=True), dict(live=4, v2=False, ring=False), dict(live=32)):
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "2")
        on = M.apply_lever_defaults(**kw)
        assert os.environ[name] == "2" and f"{name}=2" in on, kw
    # through best(): the demo / server path (ModelOptions.best(ring_devices > 1, mtp_lanes))
    ran = set()
    for live in (1, 2, 4, 8, 12, 16):
        for ring_devices, mtp_lanes in ((4, True), (1, True), (None, True), (4, False)):
            _clear_levers(monkeypatch)
            try:
                M.ModelOptions.best(live=live, mtp_lanes=mtp_lanes, ring_devices=ring_devices)
            except (ValueError, AssertionError):
                continue  # a guard of ModelOptions (e.g. B = 1 needs mtp_pair_users): not this test's subject
            ran.add((live, ring_devices, mtp_lanes))
            want = "2" if (ring_devices == 4 and mtp_lanes and live in M.VA_LIVE) else None
            assert os.environ.get(name) == want, (live, ring_devices, mtp_lanes)
    assert all((live, 4, True) in ran for live in M.VA_LIVE)  # the in-scope configurations really went through best()
    # independence from F1 / U1: the three defaults are decided separately
    for live in (4, 8, 16):
        _clear_levers(monkeypatch)
        on = M.apply_lever_defaults(live, v2=True, ring=True)
        assert (f"{name}=2" in on) == (live in M.VA_LIVE) and (f"{M.U1_LEVER[0]}=1" in on) == (live in M.U1_LIVE)
        assert (f"{M.F1_LEVER[0]}=1" in on) == (live in M.F1_LIVE)
    # the B sets are separate constants even while they hold the same B today: patching one leaves the others' decisions alone
    for live in M.VA_LIVE:
        with monkeypatch.context() as mp:
            mp.setattr(M, "U1_LIVE", ())
            _clear_levers(mp)
            on = M.apply_lever_defaults(live, v2=True, ring=True)
            assert f"{name}=2" in on and f"{M.U1_LEVER[0]}=1" not in on, live
        with monkeypatch.context() as mp:
            mp.setattr(M, "VA_LIVE", ())
            _clear_levers(mp)
            on = M.apply_lever_defaults(live, v2=True, ring=True)
            assert f"{name}=2" not in on and (f"{M.U1_LEVER[0]}=1" in on) == (live in M.U1_LIVE), live
    # the startup line shows the flag and the reason (once per configuration), and no claim when the env opts out / is out of scope
    for live in M.VA_LIVE:
        _clear_levers(monkeypatch)
        capsys.readouterr()
        M._PRINTED.clear()
        M.apply_lever_defaults(live, v2=True, ring=True)
        out = capsys.readouterr().out
        assert (
            out.startswith(f"levers on (B={live}")
            and f"{name}=2" in out.split("[")[0]
            and "D-318" in out
            and f"{name}=0" in out
            and "STRICT" in out
        ), out
        assert " / ".join(str(b) for b in M.VA_LIVE) in out  # the note names the B set of the constant
        M.apply_lever_defaults(live, v2=True, ring=True)
        assert capsys.readouterr().out == ""
        _clear_levers(monkeypatch)
        monkeypatch.setenv(name, "0")
        M.apply_lever_defaults(live, v2=True, ring=True)
        out = capsys.readouterr().out
        assert name not in out.split("[")[0] and "D-318" not in out  # opted out: no claim in the line
    out_of_scope = next(b for b in (2, 3, 5, 6, 7, 9, 12, 16, 32) if b not in M.VA_LIVE)
    _clear_levers(monkeypatch)
    M.apply_lever_defaults(out_of_scope, v2=True, ring=True)
    out = capsys.readouterr().out
    assert name not in out.split("[")[0] and "D-318" not in out
