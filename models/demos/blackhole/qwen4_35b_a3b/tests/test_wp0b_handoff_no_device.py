# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP0b (SP4 prefill on an ``MtpV2Model`` build), CPU only: the V2 forms of the decode-state hand-off and of the contract extraction.

The device ops of the hand-off functions are replaced by a torch-backed ``ttnn`` stand-in (same slicing / broadcasting / in-place copy semantics for the few ops used), so the
slot arithmetic is checked for real: GDN conv ring (time-keyed ``t % 4`` for the plain model, role-keyed ``ring[0..2]`` for V2), PLE ring (9 slot tensors vs ONE ``[9,4,32,2048]``
tensor), and ``contract.snapshot(v2=True)`` on a fake V2 model (users per pair B / 2, pool slots as allocated, roles, ``ple_lane.ring``, position = n).
"""

from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as GD
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple as plem
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev


def fake_ttnn():
    sl = lambda t, a, b, **kw: t[tuple(slice(x, y) for x, y in zip(a, b))].clone()  # noqa: E731
    return NS(
        slice=lambda t, a, b, memory_config=None: sl(t, a, b if len(b) == len(a) else tuple(b) + t.shape[len(b) :]),
        to_layout=lambda t, layout, memory_config=None: t,
        from_torch=lambda t, **kw: t.clone().float(),
        multiply=lambda a, b, memory_config=None: a * b,
        add=lambda a, b, memory_config=None: a + b,
        copy=lambda src, dst: dst.copy_(src),
        concat=lambda ts, dim=0, memory_config=None: torch.cat(ts, dim=dim),
        reshape=lambda t, shape: t.reshape(shape),
        deallocate=lambda t: None,
        TILE_LAYOUT="tile",
        bfloat16="bf16",
    )


def test_ple_ring_handoff_writes_lane_rows_into_the_stacked_ring(monkeypatch):
    monkeypatch.setattr(plem, "ttnn", fake_ttnn())
    N, lane, other = 20, 3, 5
    ring = torch.randn(9, 4, 32, plem.HIDDEN)
    tail = torch.randn(1, 4, 9, plem.HIDDEN)
    ref = ring.clone()
    plem.handoff_lane_ring(ring, tail, lane, N, mesh=None)
    for s in range(9):
        ref[(N - 9 + s) % 9, :, lane] = tail[0, :, s]  # x_{N-9+s} lives in slot (N-9+s) mod 9, lane row only
    assert torch.equal(ring, ref)
    assert not torch.equal(
        ring[:, :, other], torch.zeros_like(ring[:, :, other])
    )  # other lanes untouched (kept their random rows)


def test_ple_ring_handoff_equals_the_nine_slot_form(monkeypatch):
    monkeypatch.setattr(plem, "ttnn", fake_ttnn())
    ring = torch.randn(9, 4, 32, plem.HIDDEN)
    slots = [ring[s : s + 1].clone() for s in range(9)]
    tail = torch.randn(1, 4, 9, plem.HIDDEN)
    plem.handoff_lane(slots, tail, 7, 33, mesh=None)
    plem.handoff_lane_ring(ring, tail, 7, 33, mesh=None)
    assert torch.equal(ring, torch.cat(slots, 0))


@pytest.mark.parametrize("v2", [False, True])
def test_gdn_hand_off_conv_ring_slots_time_keyed_vs_role_keyed(monkeypatch, v2):
    monkeypatch.setattr(sp4_dev, "ttnn", fake_ttnn())
    rows, W = 8, GD.QKV_WIDTH
    written = []
    gp = NS(write_lane=lambda *a: written.append(a))
    carry = NS(state="cs", history=torch.randn(1, 3, W))
    ring = [torch.randn(1, 1, rows, W) for _ in range(4)]
    before = [r.clone() for r in ring]
    shard = NS(rows=rows, state="st", ring=ring, **({"v2": object()} if v2 else {}))
    lane, pos = 2, 10  # tokens 7, 8, 9: slots 3, 0, 1 time-keyed
    sp4_dev.gdn_hand_off(gp, carry, shard, lane, pos, mesh=None)
    assert written and written[0][3] == lane
    want = [0, 1, 2] if v2 else [(pos - 3 + j) % 4 for j in range(3)]
    for j, slot in enumerate(want):
        exp = before[slot].clone()
        exp[0, 0, lane] = carry.history[0, j]
        assert torch.equal(ring[slot], exp), (v2, j, slot)
    untouched = set(range(4)) - set(want)
    assert all(torch.equal(ring[i], before[i]) for i in untouched)


def fake_v2_model(B=8, n=24, pool=8, ctx=40, w=6):
    """Two chips per pair x 2 pairs; user u of pair p in pool slot u % h; every pool slot filled with its own index + 10 * device."""
    h = B // 2
    per_dev = {d: {} for d in range(4)}
    gdn = NS(
        state="state",
        ring=["r0", "r1", "r2", "r3"],
    )
    chain = NS(kv="kv", idx="idx", ring="qring")
    for d in range(4):
        per_dev[d]["state"] = torch.zeros(8, 32, 128, 128) + d  # p3 head-major: [8, rows, 128, 128]
        for r in range(4):
            per_dev[d][f"r{r}"] = torch.full(
                (1, 1, 32, 3), 100.0 * r + d
            )  # role r row (lane-independent value r*100 + d)
        slot = torch.arange(pool, dtype=torch.float32).reshape(1, pool, 1, 1) + 10 * d
        per_dev[d]["kv"] = slot.expand(1, pool, ctx, w).contiguous()
        per_dev[d]["idx"] = slot.reshape(pool, 1, 1, 1).expand(pool, 1, ctx // 4, 3).contiguous()
        per_dev[d]["qring"] = slot.expand(1, pool, 32, 3).contiguous()
    per_dev_ple = torch.stack([torch.full((4, 32, 2048), float(s)) for s in range(9)])  # ring9[s] = slot s
    ple_lane = NS(ring="ple_ring9")
    for d in range(4):
        per_dev[d]["ple_ring9"] = per_dev_ple + 1000 * d
    layers = [
        NS(kind="gdn", mix=gdn),
        NS(kind="qsa", mix=NS(chain=chain)),
    ]
    model = NS(
        layer_ids=[0, 3], layers=layers, parts=NS(ple=None, ple_host=NS(contexts=torch.arange(64).reshape(32, 2).numpy())),
        ple_lane=ple_lane, R_head=None, pos=0,
    )  # fmt: skip
    return model, per_dev, h, pool


def test_snapshot_v2_uses_users_per_pair_pool_slots_roles_and_the_lane_ring(monkeypatch):
    model, per_dev, h, pool = fake_v2_model()
    read = lambda t, d: per_dev[d][t]  # noqa: E731
    n = 24
    for lane, pair in ((1, 0), (5, 1)):  # B = 8: users 0..3 pair 0, 4..7 pair 1, local slot = lane % 4
        s = ct.snapshot(model, lane, n, read, devices=4, qusers=h, p3=True, v2=True, pool_users=pool)
        slot = lane % h
        for d in range(4):
            assert (f"qsa_kv_rows[3]@{d}" in s) == (d // 2 == pair)  # only this pair's chips hold the user's pool
            if d // 2 == pair:
                assert torch.all(s[f"qsa_kv_rows[3]@{d}"] == slot + 10 * d) and s[f"qsa_kv_rows[3]@{d}"].shape[0] == n
                assert torch.all(s[f"qsa_index_keys[3]@{d}"] == slot + 10 * d)
                assert torch.all(s[f"qsa_index_ring[3]@{d}"] == slot + 10 * d)
            assert [float(r[0]) for r in s[f"gdn_conv_ring[0]@{d}"]] == [
                d,
                100.0 + d,
                200.0 + d,
            ]  # roles 0..2 = tokens n-3..n-1
            assert s[f"gdn_state[0]@{d}"].shape == (8, 128, 128) and torch.all(s[f"gdn_state[0]@{d}"] == d)
            ple = s[f"ple_ring@{d}"]  # rows for tokens n-9 .. n-1 = slots (t mod 9) of the lane ring
            assert [float(r[0, 0]) - 1000 * d for r in ple] == [float((t) % 9) for t in range(n - 9, n)]
        assert s["position"] == n  # the V2 model keeps no position counter
    s0 = ct.snapshot(
        model, 1, n, read, devices=4, qusers=h, p3=True, v2=True
    )  # pool_users None -> qusers: the wrong geometry is visible
    assert not torch.all(s0["qsa_kv_rows[3]@0"] == 1)


def test_nonowner_max_abs_pool_users(monkeypatch):
    model, per_dev, h, pool = fake_v2_model()
    read = lambda t, d: per_dev[d][t]  # noqa: E731
    got = ct.nonowner_max_abs(
        model, 5, read, devices=4, qusers=h, pool_users=pool
    )  # lane 5 = pair 1: chips 0, 1 are non-owners
    assert set(got) == {f"{n}[3]@{d}" for n in ("kv", "idx", "ring") for d in (0, 1)}
    assert got["kv[3]@0"] == 1.0 and got["kv[3]@1"] == 11.0  # their slot 1 holds 1 + 10 d
    assert ct.qsa_pool_users(model, read) == pool
