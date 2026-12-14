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

PLUGIN = "models.experimental.hy4_preview.fused.serve._plugin"
HY4_PARTITIONS = {
    1: [7],
    2: [4, 4],
    3: [3, 3, 2],
    4: [2, 2, 2, 2],
    5: [2, 2, 2, 1, 1],
    6: [2, 2, 1, 1, 1, 1],
    7: [1] * 7,
    8: [1] * 8,
}
HY4_S4_GAINS = (0.729, 0.516, 0.362, 0.270, 0.205, 0.175)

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


def test_pass_cost_measured_plane_reaches_engine():
    """pass_base_ms and pass_row_ms reach BoardEngine.pass_cost, are stripped before the model build, and must be
    given together or neither."""
    build = Built()
    eng = BoardEngine._built(build, dict(pass_base_ms=27.2, pass_row_ms=0.5, layers=78))
    assert build.kwargs["layers"] == 78 and not ({"pass_base_ms", "pass_row_ms"} & set(build.kwargs))
    for rows in range(1, 9):
        assert eng.pass_cost(rows) == pytest.approx((27.2 + 0.5 * rows) / 1e3)

    direct = BoardEngine(build(), pass_base_ms=25.2, pass_row_ms=0.501)
    assert direct.pass_cost(8) == pytest.approx((25.2 + 0.501 * 8) / 1e3)

    for bad in (
        dict(pass_base_ms=27.2),
        dict(pass_row_ms=0.5),
        dict(pass_base_ms=0.0, pass_row_ms=0.5),
        dict(pass_base_ms=27.2, pass_row_ms=-0.1),
    ):
        b = Built()
        with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
            BoardEngine._built(b, bad)
        assert b.kwargs is None, f"refused before the build for {bad}"
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        BoardEngine(build(), pass_base_ms=27.2)


def test_pass_cost_default_matches_preview_calibration_and_deal_rows():
    """Without pass_base_ms / pass_row_ms, BoardEngine.pass_cost keeps the calibrated preview curve and deal_rows
    produces identical partitions for the preview form."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)
    from models.experimental.hy4_preview.fused.serve.config import ACCEPT_HIST, ServeConfig, gains
    from models.experimental.hy4_preview.fused.serve.policy import block_weights, deal_rows

    build = Built()
    eng = BoardEngine._built(build, dict(layers=78))
    ref = ServeConfig(rows=8, pass_rows=True)
    for rows in range(1, 9):
        assert eng.pass_cost(rows) == pytest.approx(ref.decode_cost(rows))

    g = gains(ACCEPT_HIST["prefilled"], 3)
    for k in range(1, 9):
        assert deal_rows(k, 8, 4, g, eng.pass_cost) == deal_rows(k, 8, 4, g, ref.decode_cost)
        w = block_weights("short", [100 + 200 * i for i in range(k)], [0] * k)
        assert deal_rows(k, 8, 4, g, eng.pass_cost, weights=w) == deal_rows(k, 8, 4, g, ref.decode_cost, weights=w)


def test_deal_rows_with_hy4_measured_plane():
    """BoardEngine.pass_cost with Hy4's serving-loop plane (27.2 + 0.5 ms/row) and section price (3.1 ms, step 0)
    deals the optimal partitions for k = 1..6 and 1 x 7, 1 x 8 at k = 7, 8."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)
    from models.experimental.hy4_preview.fused.serve.policy import deal_rows

    eng = BoardEngine._built(Built(), dict(pass_base_ms=27.2, pass_row_ms=0.5))
    for k, expected in HY4_PARTITIONS.items():
        assert deal_rows(k, 8, 7, HY4_S4_GAINS, eng.pass_cost, draft_s=0.0031, step_s=0.0) == expected


def test_deal_rows_with_hy4_s4_histogram():
    """Same check using the plugin's named ACCEPT_HIST['hy4_s4'] and ServeConfig's dfly_d0_s / dfly_step_s."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)
    from models.experimental.hy4_preview.fused.serve.config import ACCEPT_HIST, ServeConfig, gains
    from models.experimental.hy4_preview.fused.serve.policy import deal_rows

    if "hy4_s4" not in ACCEPT_HIST:
        pytest.skip("ACCEPT_HIST['hy4_s4'] is not in the installed vllm_tt_plugin yet")

    cfg = ServeConfig(dfly2=True, block_max=7, accept="hy4_s4", dfly_d0_s=0.0031, dfly_step_s=0.0)
    eng = BoardEngine._built(Built(), dict(pass_base_ms=27.2, pass_row_ms=0.5))
    g = gains(cfg.hist(), 6)
    draft_s, step_s = cfg.dfly_d0_s + cfg.dfly_step_s, cfg.dfly_step_s
    for k, expected in HY4_PARTITIONS.items():
        assert deal_rows(k, 8, 7, g, eng.pass_cost, draft_s=draft_s, step_s=step_s) == expected
