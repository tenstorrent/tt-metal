# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of DSV41_OVL_SHMOE (tt/ovl_shmoe.py; no device): the router-only program, the guest cores (one per bank, off every core
moe_compute uses), the guest CB ids (clear of moe_compute's c_0 / c_1 / c_20), the hand-over to moe_compute and the switch gates."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_bank_place_cpu import A, FakeMesh
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_shared_cpu import FakeGate
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
from models.demos.blackhole.deepseek_v41_flash.tt import ovl_shmoe as SHM
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS


class FakeSk:
    w01, w2 = "w01", "w2"

    def __init__(self, md):
        self.md, self.calls = md, []

    def _program(self, cores, h, MT, out, wait=None, rect=None, cb_ids=None):
        self.calls.append(dict(cores=[(c.x, c.y) for c in cores], h=h, MT=MT, out=out, rect=rect, cb_ids=cb_ids))
        return ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])


@pytest.fixture
def seen(monkeypatch):
    log = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: log.append((io, prog)))
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **k: "out")
    monkeypatch.setattr(BP, "front_cores", lambda md: [ttnn.CoreCoord(x, y) for x, y in A])
    monkeypatch.setenv("DSV41_DENSE_PLACE", "0")
    BP._CHIPS.clear()
    SHM._PENDING.clear()
    SHM._CORES.clear()
    return log


def test_router_only_program(seen):
    md = FakeMesh(lambda r, c: A)
    sk = FakeSk(md)
    part, routs = RS.run(FakeGate(), sk, "h", 8, shared=False)
    assert part is None and routs == ("w", "i")
    assert len(seen) == 1 and seen[0][0] == ["x"] and sk.calls == []  # the router's io only; no SkinnyShared program
    part, routs = RS.run(FakeGate(), sk, "h", 8)
    assert part == "out" and len(sk.calls) == 1  # default: unchanged merged program


def test_cb_ids():
    assert len(SHM.CB_IDS) == 19 and len(set(SHM.CB_IDS)) == 19
    assert not {0, 1, 20} & set(SHM.CB_IDS) and max(SHM.CB_IDS) <= 31


def test_pick_cores_one_per_bank_off_used():
    # a moe-like layout: ring around both bank columns, tilize / combine in the east
    used = {(x, y) for x in (0, 1, 2, 6, 7, 8) for y in range(10)} | {(x, y) for x in (9, 10, 11) for y in range(6, 10)}
    cores = SHM.pick_cores(list(A), used, (12, 10))
    assert len(cores) == 8 and len(set(cores)) == 8 and not set(cores) & used
    # each guest core is the free core nearest to its bank's reader core
    for (bx, by), (cx, cy) in zip(A, cores):
        d = abs(cx - bx) + abs(cy - by)
        free = [(x, y) for y in range(10) for x in range(12) if (x, y) not in used]
        assert d <= min(abs(x - bx) + abs(y - by) for x, y in free) + 2


def test_arm_hands_the_guest_to_moe_compute(seen, monkeypatch):
    md = FakeMesh(lambda r, c: A)

    class G:
        x, y = 12, 10

    md.compute_with_storage_grid_size = lambda: G()
    got = {}

    class Bind:
        def set_moe_compute_guest(self, prog):
            got["prog"] = prog

    monkeypatch.setattr(SHM, "binding", lambda: Bind())
    monkeypatch.setattr(SHM, "used_cores", lambda md, cfg, w2: {(x, y) for x in (0, 1, 6, 7, 8) for y in range(10)})
    sk = FakeSk(md)
    assert SHM.arm(md, None, None) is None and "prog" not in got  # nothing posted: no guest
    SHM.post(md, sk, "h", 8, "part")
    assert SHM.arm(md, None, None) == "part" and isinstance(got["prog"], ttnn.ProgramDescriptor)
    c = sk.calls[-1]
    assert c["rect"] is False and c["cb_ids"] == SHM.CB_IDS and c["MT"] == 1 and c["h"] == "h" and c["out"] == "part"
    assert len(c["cores"]) == 8 and not set(c["cores"]) & {(x, y) for x in (0, 1, 6, 7, 8) for y in range(10)}
    assert SHM.take(md) is None  # taken once


def test_enabled_gates(monkeypatch):
    monkeypatch.setattr(SHM, "binding", lambda: object())
    for k, v in (("DSV41_OVL_SHMOE", "1"), ("DSV41_ROUTER_SHARED", "1"), ("DSV41_SKINNY_SHARED", "1")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("DSV41_OVL_SHMOE_MAXT", raising=False)
    assert SHM.enabled(8) and not SHM.enabled(12)
    monkeypatch.setenv("DSV41_OVL_SHMOE", "0")
    assert not SHM.enabled(8)
    monkeypatch.setenv("DSV41_OVL_SHMOE", "1")
    monkeypatch.setattr(SHM, "binding", lambda: None)
    assert not SHM.enabled(8)  # libraries without the guest binding: the stock merged program
