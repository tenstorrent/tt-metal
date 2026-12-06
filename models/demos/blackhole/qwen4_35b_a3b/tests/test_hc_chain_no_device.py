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

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Seam, Stage


class FakeLayer:
    def __init__(self, i, log, produced):
        self.i, self.log, self.produced = i, log, produced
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
            assert id(R) in self.produced, "in-place read on a residual the chain did not produce"
            R.copy_(Rn)
            Rn = R
        self.produced.add(id(Rn))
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
    log, produced = [], set()
    m = object.__new__(mtp_v2.MtpV2Model)
    layers = [FakeLayer(i, log, produced) for i in ids]
    m.__dict__.update(
        opts=SimpleNamespace(hc_absorb=absorb),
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
