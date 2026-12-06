# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-162 host checks (no device): ``QWEN4_HC_ABSORB`` in the MTP V2 round (``ttnn/hc_chain.py``, ``MtpV2Model._stage_body``).

Fake layers do real arithmetic (read: block / coef of R, write: R' = R + coef * reduced); the absorbed read computes the same R' inside the read.  The V2 stage body is driven with absorb off and on:
every block handed to a mixer, the head residual and the stage output must be equal, a write is a separate program only at the flush (PLE / stage end / head), and an in-place read happens only
on a residual the chain itself produced.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=<tests dir> tests/test_hc_chain_no_device.py
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Seam, Stage


class FakeLayer:
    def __init__(self, i, log, ledger):
        self.i, self.log, self.ledger = (
            i,
            log,
            ledger,
        )  # ledger["last"] = the buffer the previous absorbed read of the running chain returned
        self.w = {"attn": 1.0 + 0.1 * i, "mlp": 0.5 + 0.05 * i}

    def _read(self, which, R):
        return R * self.w[which], R.mean(dim=(1, 2, 3), keepdim=True) * 0.25 + self.w[which]

    def _new(self, R, reduced, coef):
        return R + coef * reduced

    def hc_read(self, which, R):
        self.log.append(("read", self.i, which))
        return self._read(which, R)

    def hc_write(self, which, reduced, R, coef):
        self.log.append(("write", self.i, which))
        return self._new(R, reduced, coef)

    def hc_read_absorbed(self, which, R, reduced, coef_prev, inplace=False):
        self.log.append(("read_absorbed", self.i, which, inplace))
        Rn = self._new(R, reduced, coef_prev)
        if inplace:
            assert (
                self.ledger["last"] is R
            ), "in-place read on a buffer that is not the previous absorbed output of this chain"
            R.copy_(Rn)
            Rn = R
        self.ledger["bufs"].append(Rn)
        self.ledger["last"] = Rn  # a reference, not an id: a freed buffer's id can be reused, the object cannot
        return (*self._read(which, Rn), Rn)

    def mixer_v2(self, block, lc):
        self.log.append(("mixer", self.i, block.clone()))
        return block * 0.5 + 1.0

    def moe(self, block, lc):
        self.log.append(("moe", self.i, block.clone()))
        return block * 0.25 - 1.0


@pytest.fixture(autouse=True)
def _v2_absorb_on(monkeypatch):
    monkeypatch.setenv("QWEN4_V2_ABSORB", "1")


def _model(absorb, ids=(0, 1, 2), ple_layers=()):
    log, ledger = [], {"last": None, "bufs": []}  # bufs: every buffer an absorbed read returned (the chain's own)
    m = object.__new__(mtp_v2.MtpV2Model)
    layers = [FakeLayer(i, log, ledger) for i in ids]
    m.__dict__.update(
        opts=SimpleNamespace(hc_absorb=absorb),
        v2_absorb=mtp_v2.v2_absorb_on(),  # snapshot at construction (audit-2 F6)
        ledger=ledger,
        layers=layers,
        layer_ids=list(ids),
        cfg=SimpleNamespace(ple_layers=set(ple_layers)),
        v2=SimpleNamespace(dead_rows="off"),
        expert_log=None,
        R_buf=torch.zeros(1, 4, 32, 8, dtype=torch.float64),
        ids4=None,
        token_row=None,
        _override=None,
        parts=SimpleNamespace(
            residual=lambda ids4: torch.arange(4 * 32 * 8, dtype=torch.float64).reshape(1, 4, 32, 8) / 1000.0,
            copy_into=lambda R, buf: buf.copy_(R),
            head_logits=lambda R: R * 3.0,
            tail=lambda logits: logits,
            can_resolve=lambda g: True,
            resolve=lambda g, into=None: None,
        ),
        draft=SimpleNamespace(body=lambda R, *a, **k: iter(())),
    )
    m._ple = lambda R: (log.append(("ple",)), R * 1.01 + 0.5)[1]  # reads R, so a pending write must have been flushed
    return m, log


def _run(m, st):
    m.ledger["last"] = None  # one stage body = one chain
    gen = m._stage_body(st, SimpleNamespace(pos=0))
    try:
        seam = next(gen)
        while True:
            assert isinstance(seam, Seam) and seam.kind in ("allreduce", "candidate_gather")
            seam = gen.send(seam.payload)  # the all-reduce / gather of one chip: the payload itself
    except StopIteration:
        pass


STAGES = {
    "A": Stage("A", (0, 1, 2), True, False, False, False),
    "B": Stage("B", (0, 1, 2), False, False, True, False),
    "ALL_ple": Stage("ALL", (0, 1, 2), True, True, True, False),
}


@pytest.mark.parametrize("name", list(STAGES))
def test_absorb_on_is_equal_to_off_and_removes_the_writes(name):
    st = STAGES[name]
    out = {}
    for absorb in (False, True):
        m, log = _model(absorb, ple_layers=(1,))
        m.R_buf.copy_(torch.randn(1, 4, 32, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
        _run(m, st)
        out[absorb] = (m.R_buf.clone(), getattr(m, "R_head", None), [e for e in log if e[0] in ("mixer", "moe")], log)
    (r0, h0, blocks0, log0), (r1, h1, blocks1, log1) = out[False], out[True]
    assert len(blocks0) == len(blocks1) == 6
    for a, b in zip(blocks0, blocks1):  # every mixer / moe input is the same bit for bit
        assert a[:2] == b[:2] and torch.equal(a[2], b[2])
    if st.head:
        assert torch.equal(h0, h1)
    else:
        assert torch.equal(r0, r1)
    writes = lambda log: sum(e[0] == "write" for e in log)  # noqa: E731
    absorbed = lambda log: sum(e[0] == "read_absorbed" for e in log)  # noqa: E731
    assert (
        writes(log0) == 6 and sum(e[0] == "read" for e in log0) == 6 and absorbed(log0) == 0
    )  # 6 sub-blocks: a read and a write each
    flushes = 1 + (name == "ALL_ple")  # the stage end (and the PLE injection before layer 1)
    assert (
        writes(log1) == flushes and absorbed(log1) == 6 - flushes
    )  # every write is a flush or rides on the next read: programs 12 -> 6 + flushes
    assert sum(e[0] == "read" for e in log1) == flushes  # a chain starts with a plain read (stage start, after the PLE)


def test_a_pending_write_is_flushed_before_the_ple_and_in_place_reads_follow_the_chain():
    m, log = _model(True, ple_layers=(1,))
    _run(m, STAGES["ALL_ple"])
    kinds = [e[0] for e in log if e[0] in ("write", "ple", "read", "read_absorbed")]
    k = kinds.index("ple")
    assert (
        kinds[k - 1] == "write" and kinds[k + 1] == "read"
    )  # flush -> ple -> the next read cannot absorb (nothing pending)
    assert kinds[-1] == "write"  # the stage end flush
    inplace = [e[3] for e in log if e[0] == "read_absorbed"]
    assert inplace[0] is False and any(
        inplace
    )  # the first absorbed read of a chain allocates R'; the following ones overwrite it (R in L1)


def test_off_is_todays_calls_in_todays_order():
    m, log = _model(False)
    _run(m, STAGES["A"])
    assert [e[0] for e in log if e[0] != "mixer" and e[0] != "moe"] == ["read", "write"] * 6


def test_chain_without_pending_flush_is_the_identity():
    c = HcChain(True)
    R = torch.ones(3)
    assert c.flush(R) is R


def test_dead_row_fill_sees_the_same_block_with_absorb(monkeypatch):
    """``v2_dead_rows="moe"``: the MoE input is ``fill_dead(block)`` (rows >= 2B copy row 0); the block comes out of the absorbed read here, and the filled block is equal either way."""

    def fill(block):
        out = block.clone()
        out[:, :, 8:] = out[:, :, :1]
        return out

    monkeypatch.setattr(mtp_v2.ttnn, "deallocate", lambda t, force=True: None)  # the body frees the filled copy
    seen = {}
    for absorb in (False, True):
        m, log = _model(absorb)
        m.v2 = SimpleNamespace(dead_rows="moe", fill_dead=fill)
        m.R_buf.copy_(torch.randn(1, 4, 32, 8, generator=torch.Generator().manual_seed(2), dtype=torch.float64))
        _run(m, STAGES["A"])
        seen[absorb] = [e[2] for e in log if e[0] == "moe"]
    assert len(seen[True]) == 3 and all(torch.equal(a, b) for a, b in zip(seen[False], seen[True]))


def test_v2_absorb_is_off_without_its_flag(monkeypatch):
    """QWEN4_HC_ABSORB alone (the best() default for B <= 16) leaves the V2 round on today's calls until QWEN4_V2_ABSORB=1."""
    monkeypatch.delenv("QWEN4_V2_ABSORB")
    m, log = _model(True)
    _run(m, STAGES["A"])
    assert [e[0] for e in log if e[0] not in ("mixer", "moe")] == ["read", "write"] * 6 and not mtp_v2.v2_absorb_on()


# ------------------------------------------------------------------------------------------------ audit-2 F4 / F5: the strict sweep
def _snap(lst, t):
    lst.append((t, t.clone()))
    return t


def _instrument(m):
    """Record (tensor, value at the call) of the embed output, every PLE input / output, every head / draft input."""
    snaps = {k: [] for k in ("embed", "ple_in", "ple_out", "head", "draft")}
    residual, ple, head_logits = m.parts.residual, m._ple, m.parts.head_logits
    m.parts.residual = lambda ids4: _snap(snaps["embed"], residual(ids4))
    m._ple = lambda R: _snap(snaps["ple_out"], ple(_snap(snaps["ple_in"], R)))
    m.parts.head_logits = lambda R: head_logits(_snap(snaps["head"], R))
    m.draft = SimpleNamespace(body=lambda R, *a, **k: (_snap(snaps["draft"], R), iter(()))[1])
    return snaps


def _is_chain_buf(m, t):
    return any(t is b for b in m.ledger["bufs"])


def _sweep_one(st, ids, ple_layers):
    runs = {}
    for absorb in (False, True):
        m, log = _model(absorb, ids=ids, ple_layers=ple_layers)
        snaps = _instrument(m)
        m.R_buf.copy_(torch.randn(1, 4, 32, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
        rbuf0 = m.R_buf.clone()
        _run(m, st)
        runs[absorb] = (m, log, snaps, rbuf0)
    (m0, log0, s0, _), (m1, log1, s1, rbuf0) = runs[False], runs[True]
    if st.head:  # the head stage's input is R_buf: nothing may write it in place
        assert torch.equal(m1.R_buf, rbuf0), "R_buf mutated by an in-place read in a head stage"
    for key in (
        "embed",
        "ple_out",
        "head",
        "draft",
    ):  # nothing the chain did not produce is overwritten, nothing a consumer holds changes after the call
        for t, snap in s1[key]:
            assert torch.equal(t, snap), f"{key}: the tensor changed after it was handed over"
    for t, _ in s1["ple_in"] + s1["head"] + s1["draft"]:  # the flushed (DRAM) residual, never the chain's own L1 buffer
        assert not _is_chain_buf(m1, t), "a consumer got the chain's own buffer"
    if st.head:
        assert torch.equal(s0["head"][0][1], s1["head"][0][1]) and torch.equal(s0["draft"][0][1], s1["draft"][0][1])
    else:
        assert torch.equal(m0.R_buf, m1.R_buf)
    b0, b1 = ([e for e in log if e[0] in ("mixer", "moe")] for log in (log0, log1))
    assert len(b0) == len(b1) and all(torch.equal(a[2], b[2]) for a, b in zip(b0, b1))


def _sweep_configs():
    out = []
    for ids in ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)):
        out += [
            (Stage("A", ids, True, False, False, False), ids, ()),
            (Stage("B", ids, False, False, True, False), ids, ()),
        ]
        out.append((Stage("ALL", ids, True, False, True, False), ids, ()))
        out += [(Stage("ALL", ids, True, True, True, False), ids, (k,)) for k in range(len(ids))]
    out.append((Stage("P", (), False, True, False, False), (), (0,)))
    return out


SWEEP = _sweep_configs()


def _sweep():
    for st, ids, ple in SWEEP:
        _sweep_one(st, ids, set(ple))


@pytest.mark.parametrize(
    "cfg", SWEEP, ids=[f"{s.name}-{'.'.join(map(str, i))}-ple{''.join(map(str, p))}" for s, i, p in SWEEP]
)
def test_strict_chain_sweep_every_stage_shape(cfg):
    """Audit 2 (``strict_chain_check.py``): over every stage shape the absorbed chain equals the plain one bit for bit, an in-place read hits the previous absorbed output of the SAME chain, and the
    embed output, every PLE output, ``R_buf`` of a head stage and every head / draft input are never overwritten."""
    st, ids, ple = cfg
    _sweep_one(st, ids, set(ple))


class _AlwaysInplace(HcChain):  # mutant: in place on any residual (embed output, PLE output, R_buf)
    def read(self, layer, which, R):
        if self.pend is None:
            block, coef = layer.hc_read(which, R)
            return block, coef, R
        out = layer.hc_read_absorbed(which, R, self.pend[2], self.pend[3], inplace=True)
        self.pend, self.priv = None, out[2]
        return out


class _PlainReadMarksPrivate(HcChain):  # mutant: a plain read marks the residual it returns as the chain's own
    def read(self, layer, which, R):
        out = super().read(layer, which, R)
        self.priv = out[2]
        return out


@pytest.mark.parametrize("mutant", [_AlwaysInplace, _PlainReadMarksPrivate])
def test_strict_chain_sweep_catches_privacy_mutants(monkeypatch, mutant, expect_error):
    monkeypatch.setattr(mtp_v2, "HcChain", mutant)
    with expect_error(AssertionError):
        _sweep()


@pytest.mark.parametrize("mutant", [None, _AlwaysInplace, _PlainReadMarksPrivate])
def test_the_plain_decode_body_runs_the_same_chain(monkeypatch, mutant, expect_error):
    """Audit 2 F4: ``Qwen4Model._stage_body`` and the V2 body share ONE ``HcChain`` (no second copy of the privacy rule): a broken chain breaks the plain body too."""
    from models.demos.blackhole.qwen4_35b_a3b.tests import test_model_no_device as T
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

    assert M.HcChain is HcChain is mtp_v2.HcChain
    if mutant is not None:
        monkeypatch.setattr(M, "HcChain", mutant)
    log = []
    model = M.Qwen4Model(
        None, T.CFG, None,
        layer_factory=lambda spec: T.FakeAbsorbLayer(spec.index, "gdn" if spec.kind == T.LINEAR else "qsa", log),
        parts_factory=lambda build: T.FakeParts(log, True), hooks=T.RecordingHooks(log),
        options=M.ModelOptions(split_trace=False, use_trace=False, hc_absorb=True), driver=T.FakeDriver(log),
    )  # fmt: skip
    model.step(torch.arange(32), 0)
    flags = [e[3] for e in log if e[0] == "inplace"]
    ok = flags.count(False) == 2 and flags.count(True) == 76 and flags[0] is False
    assert ok == (mutant is None)


# ------------------------------------------------------------------------------------------------ audit-2 F1 / F6
def _r_l1(monkeypatch, r_l1, depth):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build

    monkeypatch.setattr(model_build, "R_MEM", ttnn.L1_MEMORY_CONFIG if r_l1 else model_build.DRAM)
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "1" if depth else "0")


def test_v2_absorb_with_r_in_l1_needs_depth_in_items(monkeypatch, expect_error):
    """F1: 2,112 B spare above the GDN step CBs in the V2 round without DEPTH, one R' is 6,144 B: refused at build, not by a static-CB clash in the first GDN step."""
    _r_l1(monkeypatch, True, False)
    with expect_error(ValueError, match="QWEN4_GDN_DEPTH_IN_ITEMS=1"):
        mtp_v2.check_absorb_fits(True)
    _r_l1(monkeypatch, True, True)
    mtp_v2.check_absorb_fits(True)  # fits (133,184 B spare)
    _r_l1(monkeypatch, False, False)
    mtp_v2.check_absorb_fits(True)  # R' in DRAM: no L1 need
    _r_l1(monkeypatch, True, False)
    mtp_v2.check_absorb_fits(False)  # the chain is off (no absorbed reads): R_MEM is inert in the V2 round


def test_v2_init_refuses_before_the_build_and_snapshots_the_flag(monkeypatch, expect_error):
    """F1 at the top of ``MtpV2Model.__init__`` (before the 30 s build) with the options of a V2 lane round; F6: the flag is read ONCE per build."""
    _r_l1(monkeypatch, True, False)
    monkeypatch.setenv("QWEN4_V2_ABSORB", "1")
    opts = SimpleNamespace(mtp_lanes=True, v2_dead_rows="moe", live=4, hc_absorb=True)
    with expect_error(ValueError, match="QWEN4_GDN_DEPTH_IN_ITEMS=1"):
        mtp_v2.MtpV2Model(
            options=opts
        )  # raises before Qwen4Model.__init__ is reached (it would fail on the missing args)
    monkeypatch.setenv("QWEN4_V2_ABSORB", "0")
    opts.hc_absorb = False
    with expect_error(TypeError):  # past the guards: the base constructor is reached (no weights / mesh here)
        mtp_v2.MtpV2Model(options=opts)


def test_the_stage_body_follows_the_construction_time_snapshot_not_the_env(monkeypatch):
    """F6: an env flip after the model was built changes neither the eager pass nor the capture of a stage."""
    m, log = _model(True)  # built with QWEN4_V2_ABSORB=1 (the autouse fixture)
    monkeypatch.setenv("QWEN4_V2_ABSORB", "0")
    _run(m, STAGES["A"])
    assert sum(e[0] == "read_absorbed" for e in log) == 5 and sum(e[0] == "write" for e in log) == 1
    monkeypatch.setenv("QWEN4_V2_ABSORB", "1")
    m, log = _model(True)
    m.v2_absorb = False  # the snapshot says off: the env says on
    _run(m, STAGES["A"])
    assert sum(e[0] == "read_absorbed" for e in log) == 0
