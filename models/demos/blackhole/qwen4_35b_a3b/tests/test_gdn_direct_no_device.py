# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn P-A CPU tests (``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd>/blackhole_P150.yaml python -m pytest --noconftest``):
``QWEN4_GDN_DIRECT`` removes exactly the layout-glue programs of ``GdnShard.mixer`` and nothing else; default 0 = the old chain.  The device is faked:
a recorder replaces ``ttnn.to_memory_config`` / ``reshape`` / ``deallocate`` and ``gdn_step.run``; the programs are counted by name.
"""

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_direct as gd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

HC, PROJ, OUT = gd.HC, gd.PROJ, gd.OUT


class MC:
    def __init__(self, tag, sharded):
        self.tag, self.sharded = tag, sharded

    def __eq__(self, o):
        return isinstance(o, MC) and o.tag == self.tag

    def is_sharded(self):
        return self.sharded


ACT_IN, ACT_OUT, L1_, DRAM_ = MC("act_in", True), MC("act_out", True), MC("l1", False), MC("dram", False)


class T:
    def __init__(self, shape, mc):
        self.shape, self.mc = shape, mc

    def memory_config(self):
        return self.mc


class Lin:
    def __init__(self, act_mc, rec, name):
        self.act_mc, self.rec, self.name = act_mc, rec, name

    def shard(self, x):
        self.rec.append(f"shard_{self.name}")
        return T(x.shape, self.act_mc)

    def __call__(self, xs):
        assert xs.mc == self.act_mc, "the matmul input must be in its activation shard"
        self.rec.append(self.name)
        return T(xs.shape[:-1] + (3136 if self.name == "w_in" else 2048,), MC("sharded_out", True))


@pytest.fixture
def shard(monkeypatch):
    rec = []

    def to_mc(x, mc):
        rec.append("to_memory_config_" + mc.tag)
        return T(x.shape, mc)

    monkeypatch.setattr(L.ttnn, "to_memory_config", to_mc)
    monkeypatch.setattr(L.ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(L.ttnn, "reshape", lambda x, shape, padded: (rec.append("reshape"), T(tuple(shape), x.mc))[1])
    monkeypatch.setattr(L.ttnn, "Shape", lambda s: tuple(s))
    monkeypatch.setattr(L, "L1", L1_)
    monkeypatch.setattr(L.gdn_p3, "enabled", lambda: False)
    runs = []

    def run(proj, hist, write, taps, constants, norm, state, out, **kw):
        rec.append("gdn_step")
        runs.append((proj, out, kw))

    monkeypatch.setattr(L.gs, "run", run)

    def make(direct, rows):
        s = object.__new__(L.GdnShard)
        s.rows, s.direct, s.proj_direct, s.out_direct = rows, direct, False, False
        s.w_in, s.w_out = Lin(ACT_IN, rec, "w_in"), Lin(ACT_OUT, rec, "w_out")
        s.ring = [T((1,), L1_) for _ in range(4)]
        s.taps = s.constants = s.norm = s.state = None
        s.out, s.out_d = T((1, 1, 32, 1024), L1_), T((1, 1, 32, 1024), ACT_OUT)
        return s

    return make, rec, runs


def programs(rec):
    return [r for r in rec if r != "reshape"]  # reshape is a zero-copy view, not a program


def block(mc):
    return T((1, 1, 32, 2048), mc)


def test_flag_default_is_off_and_bad_values_raise(monkeypatch):
    monkeypatch.delenv(gd.ENV, raising=False)
    assert gd.flags() == 0
    monkeypatch.setenv(gd.ENV, "7")
    assert gd.flags() == 7
    monkeypatch.setenv(gd.ENV, "8")
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        gd.flags()


def test_default_chain_is_unchanged(shard):
    make, rec, runs = shard
    make(0, 32).mixer(block(DRAM_), 0)
    assert rec == [
        "shard_w_in", "w_in", "to_memory_config_l1", "gdn_step",
        "to_memory_config_act_out", "w_out", "to_memory_config_l1",
    ]  # fmt: skip
    assert runs[0][2] == {} and runs[0][1] is not None


SHARD, PROJ_L1, GATED_ACT, PARTIAL_L1 = (
    "shard_w_in",
    "to_memory_config_l1",
    "to_memory_config_act_out",
    "to_memory_config_l1",
)


@pytest.mark.parametrize(
    "direct, expected",
    [
        (HC, ["w_in", "to_memory_config_l1", "gdn_step", GATED_ACT, "w_out", "to_memory_config_l1"]),
        (PROJ, [SHARD, "w_in", "gdn_step", GATED_ACT, "w_out", "to_memory_config_l1"]),
        (OUT, [SHARD, "w_in", "to_memory_config_l1", "gdn_step", "w_out", "to_memory_config_l1"]),
        (HC | PROJ | OUT, ["w_in", "gdn_step", "w_out", "to_memory_config_l1"]),  # 3 programs fewer per layer
    ],
)
def test_each_flag_removes_exactly_its_glue_program(shard, direct, expected):
    make, rec, runs = shard
    s = make(direct, 32)
    s.mixer(block(ACT_IN if direct & HC else DRAM_), 0)
    assert programs(rec) == expected
    if direct & OUT:
        assert runs[0][1] is s.out_d  # gdn_step writes the SHARED scratch, not the per-layer out


def test_sharded_projection_with_fewer_live_rows_passes_rows_not_a_reshape(shard):
    make, rec, runs = shard
    make(PROJ, 4).mixer(block(DRAM_), 0)
    assert "reshape" not in rec and runs[0][2] == {"rows": 4}
    rec.clear()
    runs.clear()
    make(0, 4).mixer(block(DRAM_), 0)  # interleaved projection: the old zero-copy reshape view, no rows keyword
    assert "reshape" in rec and runs[0][2] == {}


def test_mtp_mixers_keep_the_interleaved_projection(shard):
    """``project`` (used by mixer_rows2 / mixer_v2) never returns the sharded output unless the shard was built with the old ``proj_direct`` flag, and takes
    a block that is already in the activation shard (HC) as is."""
    make, rec, runs = shard
    s = make(PROJ | OUT, 4)
    out = s.project(block(ACT_IN))
    assert out.mc == L1_ and rec == ["w_in", "to_memory_config_l1"]
