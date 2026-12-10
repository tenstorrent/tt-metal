# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""BoardEngine's open path with the DFly2 drafter (BoardEngine.open / on_mesh -> _built; WP8 review), host only: the
model's build is a stand-in that records its arguments; no mesh, no device.

  test_open_refuses_the_mechanical_configuration   dfly2= with the preview backbone (HY4_HF_MODEL = Hy4-preview): the
        drafter's stamp is of the mechanical configuration and serving refuses it before anything is built
  test_open_takes_the_hy4_configuration            dfly2= with the Hy4 backbone (HY4_HF_MODEL = the drafter's own
        checkpoint): the stamp is the 'hy4' configuration, accepted; the build gets dfly=True, the drafter,
        attach_drafter (the step head), shard_tables, pool_frames "auto"; block_max reaches the engine
  test_open_mechanical_when_asked                  dfly2_mechanical=True (the lead's board tests): the preview backbone
        is accepted
  test_open_refuses_the_longer_ring                HY4_RING_EXTRA set: refused (the drafter's L1 budget holds on the
        default ring, spec 3.4 R6 decision 1)

Needs HY4_DFLY_SHARD (shard 245 of Hy4) and the two checkpoints' config.json (HY4_DF8O_HY4, HY4_DF8O_PREVIEW).
"""

import os
from types import SimpleNamespace

import pytest

from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine

HY4 = os.environ.get("HY4_DF8O_HY4") or "generated/hy4_preview/models/Hy4"
PREVIEW = os.environ.get("HY4_DF8O_PREVIEW") or "generated/hy4_preview/models/Hy4-preview"
have = pytest.mark.skipif(
    not (
        os.path.isfile(os.environ.get("HY4_DFLY_SHARD", ""))
        and os.path.isfile(os.path.join(HY4, "config.json"))
        and os.path.isfile(os.path.join(PREVIEW, "config.json"))
    ),
    reason="set HY4_DFLY_SHARD, HY4_DF8O_HY4, and HY4_DF8O_PREVIEW (Hy4 / Hy4-preview config.json)",
)


class Built:
    """The build's stand-in: records its arguments and returns a model shell with what BoardEngine reads."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        drafter = kwargs.get("drafter")
        if drafter is not None:  # (the attached drafter as PrefillDecodeModel leaves it: D-in built, per pass)
            drafter.d_in, drafter.per_pass = object(), True
        dm = SimpleNamespace(drafter=drafter, sync_before_read=False, spin=None)
        return SimpleNamespace(
            pooled=True, rows=8, prefill_chunk=2048, prefill_grid=2048, pool_frames=16, bench_frames=2,
            max_positions=16384, walk=True, dm=dm, _pass_clock=None,
        )  # fmt: skip


@have
def test_open_refuses_the_mechanical_configuration(monkeypatch):
    monkeypatch.delenv("HY4_RING_EXTRA", raising=False)
    monkeypatch.setenv("HY4_HF_MODEL", PREVIEW)
    build = Built()
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        AssertionError, match="'hy4' configuration only"
    ):  # allow-pytest.raises: a host assertion, no device
        BoardEngine._built(build, dict(dfly2="bf16", block_max=6))
    assert build.kwargs is None, "refused before the build"


@have
def test_open_takes_the_hy4_configuration(monkeypatch):
    monkeypatch.delenv("HY4_RING_EXTRA", raising=False)
    from models.experimental.hy4_preview.fused.dfly2 import section as SE

    monkeypatch.setenv("HY4_HF_MODEL", HY4)
    build = Built()
    eng = BoardEngine._built(build, dict(dfly2="bfp8", block_max=6, layers=78))
    kw = build.kwargs
    assert kw["dfly"] is True and isinstance(kw["drafter"], SE.Drafter) and kw["attach_drafter"] == "bfp8"
    assert kw["shard_tables"] is True and kw["pool_frames"] == "auto" and kw["layers"] == 78
    assert not ({"dfly2", "dfly2_mechanical", "block_max"} & set(kw)), kw
    assert kw["drafter"]._want()["configuration"] == "hy4"
    assert eng.drafts_on_device and eng.block_max == 6 and eng.validity is not None


@have
def test_open_mechanical_when_asked(monkeypatch):
    monkeypatch.delenv("HY4_RING_EXTRA", raising=False)
    monkeypatch.setenv("HY4_HF_MODEL", PREVIEW)
    build = Built()
    eng = BoardEngine._built(build, dict(dfly2="bf16", dfly2_mechanical=True))
    assert build.kwargs["attach_drafter"] == "bf16" and build.kwargs["drafter"]._want()["configuration"] == "mechanical"
    assert eng.drafts_on_device and eng.block_max is None


@have
def test_open_refuses_the_longer_ring(monkeypatch):
    """R6 decision 1: the drafter's L1 budget was checked on the default ring only; HY4_RING_EXTRA is refused."""
    monkeypatch.setenv("HY4_HF_MODEL", HY4)
    monkeypatch.setenv("HY4_RING_EXTRA", "16384")
    build = Built()
    with pytest.raises(AssertionError, match="default ring only"):  # allow-pytest.raises: a host assertion, no device
        BoardEngine._built(build, dict(dfly2="bf16"))
    assert build.kwargs is None
