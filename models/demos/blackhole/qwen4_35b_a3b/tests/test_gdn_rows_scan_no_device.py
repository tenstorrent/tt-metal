# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only gates for the default-off TP4 Qwen4 GDN row scan.

No device is opened.  The repeated oracle uses a separate rolling-window serial
model, compares every output byte, exercises patterned/random commits through
the frozen dfl interface, and chains consecutive rounds.  Kernel JIT is a
separate mock-device test (tests/perf/gdn/rows_scan_mock_compile.py).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3, gdn_wy
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_rows_scan as scan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs


@pytest.fixture(autouse=True)
def _one_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def _bytes(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _same_bytes(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype
    assert _bytes(got) == _bytes(want)


def _inputs(B, R, seed):
    g = torch.Generator().manual_seed(seed)
    rand = lambda shape, scale=0.2: (torch.randn(*shape, generator=g) * scale).bfloat16()  # noqa: E731
    return {
        "projected": rand((32, gs.PROJECTION_WIDTH)),
        "history": [rand((B, gs.QKV_WIDTH)) for _ in range(3)],
        "taps": [rand((gs.QKV_WIDTH,), 0.1) for _ in range(4)],
        "dt_bias": torch.randn(gs.HEADS, generator=g) * 0.1,
        "neg_exp_A": -torch.rand(gs.HEADS, generator=g) * 0.5,
        "norm": rand((gs.HEAD_DIM,), 0.5),
        "state": (torch.randn(B, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=g) * 0.05).float(),
    }


def _rolling_serial(inputs, B, R):
    """Independent stock-mixer oracle: a three-role rolling window per user."""

    projected = inputs["projected"]
    current = inputs["state"].clone()
    snaps = [torch.empty_like(current) for _ in range(R - 1)]
    writes = []
    for j in range(R):
        raw = torch.zeros(32, gs.QKV_WIDTH, dtype=torch.bfloat16)
        raw[:B] = projected[j * B : (j + 1) * B, : gs.QKV_WIDTH]
        writes.append(raw)
    gated = torch.zeros(32, gs.VALUE_WIDTH, dtype=torch.bfloat16)
    for lane in range(B):
        window = [h[lane : lane + 1].clone() for h in inputs["history"]]
        for j in range(R):
            carrier = j * B + lane
            new_state, row_gated, *_ = gs.reference_step(
                projected[carrier : carrier + 1],
                window,
                inputs["taps"],
                inputs["dt_bias"],
                inputs["neg_exp_A"],
                inputs["norm"],
                current[lane : lane + 1],
            )
            current[lane : lane + 1] = new_state
            gated[carrier] = row_gated[0]
            if j < R - 1:
                snaps[j][lane : lane + 1] = new_state
            window = [window[1], window[2], projected[carrier : carrier + 1, : gs.QKV_WIDTH]]
    return scan.RoundResult(final=current, snaps=snaps, writes=writes, gated=gated)


def _fused(inputs, B, R):
    return scan.reference_round(
        inputs["projected"],
        inputs["history"],
        inputs["taps"],
        inputs["dt_bias"],
        inputs["neg_exp_A"],
        inputs["norm"],
        inputs["state"],
        lanes=B,
        rows=R,
    )


def _assert_round(got, want, B, R):
    _same_bytes(got.final, want.final)
    assert len(got.snaps) == len(want.snaps) == R - 1
    for j, (g, w) in enumerate(zip(got.snaps, want.snaps), 1):
        assert _bytes(g) == _bytes(w), f"snapshot S{j} differs"
    assert len(got.writes) == len(want.writes) == R
    for j, (g, w) in enumerate(zip(got.writes, want.writes), 1):
        assert _bytes(g) == _bytes(w), f"raw role W{j} differs"
        assert not torch.any(g[B:]), f"W{j} dead rows B..31 are not exact zero"
    _same_bytes(got.gated, want.gated)


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
@pytest.mark.parametrize("seed", (11, 29, 47))
def test_repeated_serial_oracle_every_output_byte(B, R, seed):
    inputs = _inputs(B, R, seed)
    _assert_round(_fused(inputs, B, R), _rolling_serial(inputs, B, R), B, R)


def _advance_patterns(B, R):
    patterns = [
        np.ones(B, dtype=np.int64),
        np.full(B, R, dtype=np.int64),
        np.arange(B, dtype=np.int64) % R + 1,
        R - np.arange(B, dtype=np.int64) % R,
        (3 * np.arange(B, dtype=np.int64) + 1) % R + 1,
    ]
    rng = np.random.default_rng(1000 + 10 * B + R)
    return patterns + [rng.integers(1, R + 1, size=B, dtype=np.int64) for _ in range(11)]


def _check_commit(result, history, advances, B, R):
    """Compare the helper to the frozen interface's independent where-chain."""

    names = I.roles(R)
    tensors = [*history, *[w[:B] for w in result.writes]]
    seq = {name: t.contiguous().view(torch.uint16).numpy() for name, t in zip(names, tensors)}
    ring = I.chain_ring(R, seq, advances)
    state = I.chain_state(R, [s.numpy() for s in result.snaps], result.final.numpy(), advances)
    new_history, committed = scan.commit_host(result, history, advances)
    for i, name in enumerate(("A", "B", "C")):
        assert np.array_equal(new_history[i].contiguous().view(torch.uint16).numpy(), ring[name])
    _same_bytes(committed, torch.from_numpy(state))
    return new_history, committed


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
def test_patterned_and_random_advances(B, R):
    inputs = _inputs(B, R, 71)
    result = _fused(inputs, B, R)
    for advances in _advance_patterns(B, R):
        _check_commit(result, inputs["history"], advances, B, R)
    with pytest.raises(ValueError, match="advance"):
        scan.commit_host(result, inputs["history"], [0] * B)
    with pytest.raises(ValueError, match="advance"):
        scan.commit_host(result, inputs["history"], [R + 1] * B)


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
def test_two_consecutive_rounds_with_rollback(B, R):
    first_inputs = _inputs(B, R, 101)
    first = _fused(first_inputs, B, R)
    _assert_round(first, _rolling_serial(first_inputs, B, R), B, R)
    uncommitted = (_bytes(first.final), [_bytes(s) for s in first.snaps])
    advances = np.array([1 + (3 * lane) % R for lane in range(B)], dtype=np.int64)
    history, state = _check_commit(first, first_inputs["history"], advances, B, R)
    assert uncommitted == (_bytes(first.final), [_bytes(s) for s in first.snaps])  # rollback does not overwrite SR/Sj

    second_inputs = _inputs(B, R, 103)
    second_inputs["history"], second_inputs["state"] = history, state
    second = _fused(second_inputs, B, R)
    _assert_round(second, _rolling_serial(second_inputs, B, R), B, R)
    _check_commit(second, history, np.full(B, R, dtype=np.int64), B, R)


def test_flag_and_geometry_admission(monkeypatch):
    monkeypatch.delenv(scan.ENV, raising=False)
    assert not scan.enabled()
    monkeypatch.setenv(scan.ENV, "0")
    assert not scan.enabled()
    monkeypatch.setenv(scan.ENV, "1")
    assert scan.enabled()
    monkeypatch.setenv(scan.ENV, "2")
    with pytest.raises(ValueError, match="0 or 1"):
        scan.enabled()
    for B, R in ((4, 7), (8, 8), (16, 2), (4, 4), (8, 3)):
        with pytest.raises(ValueError, match="admits only"):
            scan.check_rows(B, R)


def test_prebuild_admission_checks_every_compiled_width():
    on = {scan.ENV: "1", "QWEN4_WIDE_WIDTHS": "8"}
    mtp_wide._check_rows_scan_widths(4, 8, on)
    on["QWEN4_WIDE_WIDTHS"] = "4,8"
    with pytest.raises(ValueError, match=r"admits only.*\(4, 4\)"):
        mtp_wide._check_rows_scan_widths(4, 8, on)
    mtp_wide._check_rows_scan_widths(4, 8, {scan.ENV: "0", "QWEN4_WIDE_WIDTHS": "4,8"})


@pytest.mark.parametrize("R,expected,margin", ((8, 757760, 1856), (4, 749568, 10048)))
def test_static_cb_layout_and_l1_budget(R, expected, margin):
    table = scan.cb_table(R)
    indices = [index for index, _, _ in table]
    pages = dict((i, p) for i, _, p in table)
    assert len(table) == 28 and len(set(indices)) == len(indices)
    assert scan.CB_SDEC not in indices and scan.CB_SNEW not in indices  # one explicitly aliased allocation
    assert scan.CB_OUTS not in indices and scan.CB_SNEWC not in indices
    assert pages[10] == 1  # in-place norm scratch is popped before its output is reserved
    assert pages[18] == pages[19] == 1
    assert scan.state_update_bytes() == 65536 and scan.state_handoff_bytes() == 131072
    assert scan.l1_bytes(R) == expected
    assert scan.MODEL_L1_BUDGET == scan.SERVING_L1_BUFFER_START - scan.CB_REGION_START == 759616
    assert scan.MODEL_L1_BUDGET - expected == margin
    assert scan.CB_REGION_START + expected + margin == scan.SERVING_L1_BUFFER_START


def test_disabled_explicit_launch_refuses_before_touching_tensors(monkeypatch):
    monkeypatch.setenv(scan.ENV, "0")
    with pytest.raises(RuntimeError, match=scan.ENV):
        scan.run(None, [], [], [], None, None, None, [], None, lanes=4, rows=8)


class N:
    def __init__(self, name="n", **kw):
        self.name = name
        self.__dict__.update(kw)


class Proj:
    shape = padded_shape = (1, 1, 32, 3136)
    dtype = ttnn.bfloat16
    layout = ttnn.TILE_LAYOUT


def test_tensor_admission_rejects_non_tile_projection_and_bad_roles(monkeypatch):
    monkeypatch.setenv(scan.ENV, "1")
    p = Proj()
    p.layout = ttnn.ROW_MAJOR_LAYOUT
    with pytest.raises(ValueError, match="padded TILE"):
        scan.run(p, [], [], [], None, None, None, [], None, lanes=4, rows=8)
    bad_role = N(
        shape=(1, 1, 4, 2048),
        padded_shape=(1, 1, 32, 2048),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
    )
    with pytest.raises(ValueError, match="role 0"):
        scan.run(
            Proj(),
            [bad_role, bad_role, bad_role],
            [N() for _ in range(8)],
            [],
            None,
            None,
            None,
            [],
            None,
            lanes=4,
            rows=8,
        )


def test_auxiliary_layout_admission():
    tap = lambda: N(shape=(1, 1, 1, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)  # noqa: E731
    const = N(shape=(1, 16, 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    norm = N(shape=(1, 1, 1, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    scan._check_auxiliary([tap() for _ in range(4)], const, norm)
    bad = tap()
    bad.shape = (1, 1, 1, 1024)
    with pytest.raises(ValueError, match="tap 2"):
        scan._check_auxiliary([tap(), tap(), bad, tap()], const, norm)


def _shard(B, R):
    g = L.GdnShard.__new__(L.GdnShard)
    g.rows, g.k = B, R - 1
    g.ring = [N("a"), N("b"), N("c"), N("w1")]
    g.wk = [N(f"w{j}") for j in range(2, R + 1)]
    g.state, g.snap, g.out = N("state"), N("S1"), N("out")
    g.snaps = [g.snap] + [N(f"S{j}") for j in range(2, R)]
    g.taps, g.constants, g.norm = [N(f"tap{i}") for i in range(4)], N("const"), N("norm")
    g.vk = SimpleNamespace(ge={m: N(f"ge{m}") for m in range(2, R + 1)}, eq={m: N(f"eq{m}") for m in range(1, R)})
    g.project = lambda block: Proj()
    g.out_project = lambda *a, **kw: ("result", a, kw)
    return g


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
@pytest.mark.parametrize("entry", ("mixer_vk", "mixer_wy"))
def test_opt_in_dispatch_uses_existing_role_snapshot_objects(monkeypatch, B, R, entry):
    monkeypatch.setenv(scan.ENV, "1")
    monkeypatch.setenv(gdn_wy.ENV, "0")
    monkeypatch.setenv(gdn_p3.ENV, "1")
    monkeypatch.delenv(gs.ROWBASE_ENV, raising=False)
    launches, other = [], []
    monkeypatch.setattr(scan, "run", lambda *a, **kw: launches.append((a, kw)))
    monkeypatch.setattr(ttnn, "reshape", lambda p, shape, padded: ("view", p))
    monkeypatch.setattr(ttnn, "deallocate", lambda p: other.append(("deallocate", p)))
    g = _shard(B, R)
    if entry == "mixer_vk":
        result = g.mixer_vk(object())
    else:
        result = g.mixer_wy(object(), R)
    assert result[0] == "result" and len(other) == 1
    (args, kw) = launches[0]
    assert args[0][0] == "view"
    assert all(a is b for a, b in zip(args[1], g.ring[:3]))
    expected_writes = [g.ring[3], *g.wk]
    assert len(args[2]) == R and all(a is b for a, b in zip(args[2], expected_writes))
    assert args[3] == g.taps and args[4] is g.constants and args[5] is g.norm
    assert args[6] is g.state and len(args[7]) == R - 1 and all(a is b for a, b in zip(args[7], g.snaps))
    assert args[8] is g.out and kw == {"lanes": B, "rows": R}
    assert "gdn_rows_scan" not in L.GdnShard.commit_vk.__doc__


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
def test_conflicting_flags_and_bad_geometry_are_loud(monkeypatch, B, R):
    g = _shard(B, R)
    monkeypatch.setenv(scan.ENV, "1")
    monkeypatch.setenv(gdn_wy.ENV, "1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        g.mixer_rows_scan(object(), R)
    monkeypatch.setenv(gdn_wy.ENV, "0")
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    with pytest.raises(ValueError, match="ROWBASE"):
        g.mixer_rows_scan(object(), R)
    monkeypatch.delenv(gs.ROWBASE_ENV, raising=False)
    monkeypatch.setenv(gdn_p3.ENV, "0")
    with pytest.raises(ValueError, match="P3"):
        g.mixer_rows_scan(object(), R)
    monkeypatch.setenv(gdn_p3.ENV, "1")
    with pytest.raises(ValueError, match="admits only"):
        g.mixer_rows_scan(object(), R + 1)


@pytest.mark.parametrize("B,R", scan.GEOMETRIES)
def test_flag_off_takes_the_stock_serial_mixer(monkeypatch, B, R):
    monkeypatch.setenv(scan.ENV, "0")
    monkeypatch.setenv(gdn_wy.ENV, "0")
    g = _shard(B, R)
    trace = []

    class RS:
        def up(self, j, p):
            trace.append(("up", j, p))
            return N(f"up{j}")

        def down(self, j, p):
            trace.append(("down", j, p))
            return N(f"down{j}")

    g.vk.rs = RS()
    g.out2, g.out_mc, g.out_direct = N("out2"), None, True
    g._run = lambda *a, **kw: trace.append(("run", a, kw))
    monkeypatch.setattr(ttnn, "copy", lambda a, b: trace.append(("copy", a, b)))
    monkeypatch.setattr(ttnn, "add", lambda a, b, **kw: N(f"add{len(trace)}"))
    monkeypatch.setattr(ttnn, "deallocate", lambda p: trace.append(("deallocate", p)))
    monkeypatch.setattr(g, "mixer_rows_scan", lambda *a: (_ for _ in ()).throw(AssertionError("scan ran while off")))
    result = g.mixer_vk(object())
    runs = [e for e in trace if e[0] == "run"]
    assert len(runs) == R and len([e for e in trace if e[0] == "copy"]) == R - 1
    assert len([e for e in trace if e[0] == "up"]) == len([e for e in trace if e[0] == "down"]) == R - 1
    assert runs[0][1][1] == g.ring[:3] and runs[0][1][2] is g.ring[3]
    assert runs[-1][1][2] is g.wk[-1] and result[0] == "result"


def test_chunk_spec_reroutes_only_under_the_new_flag(monkeypatch):
    calls = []
    layer = SimpleNamespace(
        mixer_chunk=lambda *a: calls.append(("chunk", a)),
        mixer_vk=lambda *a, **kw: calls.append(("vk", a, kw)),
    )
    monkeypatch.setenv("QWEN4_WIDE_GDN", "chunk")
    monkeypatch.setenv(scan.ENV, "0")
    mtp_wide.WideMixers.gdn(layer, object(), object(), 7)
    monkeypatch.setenv(scan.ENV, "1")
    mtp_wide.WideMixers.gdn(layer, object(), object(), 7)
    assert calls[0][0] == "chunk" and calls[1][0] == "vk" and calls[1][2] == {"k": 7}
    monkeypatch.setenv("QWEN4_GDN_COMMIT_WIDE", "1")
    m = mtp_wide.MtpWideModel.__new__(mtp_wide.MtpWideModel)
    assert m._make_committer() is None  # unchanged commit_vk consumes the scan's roles/snapshots
    m.committer = object()
    assert m.commit_live is False
