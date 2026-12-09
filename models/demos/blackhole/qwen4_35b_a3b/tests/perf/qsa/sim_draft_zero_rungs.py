# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A12 (D-551) draft-chain zero, single-chip functional rungs for the ttsim simulator (the stock ops of P1's chunk writer on a zero source, real kernels, bit-exact).  ONE chip stands for device 0 of the 1x4 mesh (lane pair 0 owns
devices 0, 1; lane pair 1 owns 2, 3): a pair-0 lane is the owner case, a pair-1 lane the non-owner case on that device (SPMD over four devices is not simulable).

  Z1 owner      plain 512-wide pool, every byte pre-poisoned (bf16 0xA5A5): after ``zero_lane`` the lane's new pages + its draft scratch page read back 0x0000 and EVERY other row is bit-identical (guard rows: page 0, page 1,
                the other lanes' pages, the other draft pages, the pages right before / after each zeroed page)
  Z2 non-owner  the same call on a device whose flag says the lane belongs to the other pair: the pool is bit-identical
  Z3 ksplit     544-wide K-split pool: the zeroed rows are the COLD row [V = 0 | ones = 1.0 | K = 0]
  Z4 shared     a prefix page shared with another lane (table surgery as a prefix-cache attach) keeps its bytes
  Z5 chunks     CHUNK overridden to 512 rows: full chunks + the overlapping final chunk on the real gather / blend / slice_write kernels
  Z6 nan        INFORMATIONAL (never fails): stale NaN rows on an owner device; the blend is ``new * own + old * keep``, so 0 * NaN is NaN: the count of NaN rows that survive is printed (expected: all of them)
Mock cluster (``--smoke``): ops are validated, no kernel executes, no value is checked.  Refuses to run on anything but the simulator or a mock cluster.

Run (sim): cd /home/ttuser/ssinghal/main/tt-metal && bin/sim.sh run a12 -t 1500 -- bash -c 'SIM=$TT_METAL_SIMULATOR; . b5-model/p0/p0_tree_env_v1.sh <A12 tree> <built tree>; export TT_METAL_SIMULATOR=$SIM; cd <A12 tree> && python <this file> [Z1 ...]'
(see tests/perf/qsa/sim_paged_rungs.py: the env script unsets the simulator variable, so it is re-exported; cwd = the tree whose build is in use).  Exit code 0 = every selected rung passed.
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dzm  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, draft_page  # noqa: E402

SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
MOCK = int(bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")) and not SIM)
H = POOL_USERS = 2
CTX = 2048 + 128
CHIPS = (0, 1, 2, 3)
POISON, NAN = 0xA5A5, 0x7FC1  # bf16 bit patterns: a finite junk value, a quiet NaN
DRAM = ttnn.DRAM_MEMORY_CONFIG
state = {"smoke": False}


def summary(rung, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"rung={rung}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def from_bits(a):
    return torch.from_numpy(a.astype(np.uint16).view(np.int16)).view(torch.bfloat16)


class SimIO:
    """``MeshIO``'s surface the zero uses, for ONE chip holding device 0's share of every per-device flag row."""

    def __init__(self, mesh):
        self.mesh, self.chips, self._const = mesh, CHIPS, {}

    def scalar_row(self, values, key=None, width=2048):
        k = (key if key is not None else tuple(values), width)
        if k not in self._const:
            v = float(values[0])  # device 0's share of the per-device row
            self._const[k] = ttnn.from_torch(
                torch.full((1, 1, 1, width), v).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )
        return self._const[k]


class Rig:
    def __init__(self, mesh, wd, hd=256):
        self.mesh, self.wd, self.hd = mesh, wd, hd
        self.pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=CTX, shuffle_seeds=(3, 4))
        self.rows = self.pg.n_pages * PAGE
        self.init = np.full((self.rows, wd), POISON, dtype=np.uint16)
        s = SimpleNamespace(rm=self.pg.rowmaps[0], head_dim=hd, ctx=CTX)
        self.chain = SimpleNamespace(kv=None, kv_cols=wd, s=s)
        trunk = SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=SimpleNamespace(kv_cols=wd, s=s)))
        draft = SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=self.chain))
        self.dz = dzm.DraftZero(
            SimpleNamespace(layers=[trunk], draft=SimpleNamespace(layer=draft), paged=self.pg), SimIO(mesh)
        )
        self.upload()

    def upload(self):
        """The pool tensor = ``self.init`` (edit it, then call this again to re-poison)."""
        self.pool = self.chain.kv = ttnn.from_torch(
            from_bits(self.init).reshape(1, 1, self.rows, self.wd),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
        )

    def read(self):
        return bits(ttnn.to_torch(self.pool).reshape(self.rows, self.wd))

    def cold(self):
        row = np.zeros(self.wd, dtype=np.uint16)
        if self.wd != 2 * self.hd:
            row[self.hd : ksp.K_COL] = 0x3F80  # bf16 1.0
        return row


def pages_rows(pages):
    return np.concatenate([p * PAGE + np.arange(PAGE) for p in pages]) if len(pages) else np.zeros(0, dtype=np.int64)


def check(rig, want_rows, owner, before=None):
    """-> (rows == cold [owner] / untouched [non-owner], every other row untouched, number of bad rows, number of changed rows outside)."""
    before = rig.init if before is None else before
    got = rig.read()
    mask = np.zeros(rig.rows, bool)
    mask[want_rows] = True
    cold = rig.cold()
    inside = int(((got[mask] != (cold if owner else before[mask])).any(axis=1)).sum())
    outside = int(((got[~mask] != before[~mask]).any(axis=1)).sum())
    return inside == 0 and outside == 0, inside, outside


def run_zero(rig, lane, tokens):
    new = rig.pg.reserve(lane, tokens)
    pair, user = rig.pg.where(lane)
    rig.dz.warm()
    rig.dz.zero_lane(lane, new)
    return new, user


def z1(mesh, wd=512, rung="Z1", owner=True):
    rig = Rig(mesh, wd)
    lane = 0 if owner else 2  # pair 0 owns device 0; pair 1's lane is the non-owner case on it
    for other in (1, 3):  # other lanes hold pages
        rig.pg.reserve(other, 300)
    new, user = run_zero(rig, lane, 700)
    rows = np.concatenate([pages_rows(new), pages_rows([draft_page(user)])])
    if state["smoke"]:
        return summary(rung, True, smoke=1, pages=len(new))
    ok, inside, outside = check(rig, rows, owner)
    return summary(
        rung, ok, width=wd, owner=int(owner), new_pages=len(new), rows_bad=inside, rows_changed_outside=outside
    )


def z2(mesh):
    return z1(mesh, 512, "Z2", owner=False)


def z3(mesh):
    return z1(mesh, ksp.KV_WIDTH, "Z3", owner=True)


def z4(mesh):
    rig = Rig(mesh, 512)
    rig.pg.reserve(0, 300)
    pool = rig.pg.pools[0]
    shared = [int(p) for p in pool.table[0, :2]]
    pool.table[1, :2], pool.mapped[1] = shared, 2
    new, user = run_zero(rig, 1, 900)
    rows = np.concatenate([pages_rows(new), pages_rows([draft_page(1)])])
    if state["smoke"]:
        return summary("Z4", True, smoke=1)
    ok, inside, outside = check(rig, rows, True)
    shared_ok = bool((rig.read()[pages_rows(shared)] == POISON).all())
    return summary(
        "Z4",
        ok and shared_ok,
        new_pages=len(new),
        shared_untouched=int(shared_ok),
        rows_bad=inside,
        rows_changed_outside=outside,
    )


def z5(mesh):
    old = dzm.CHUNK
    dzm.CHUNK = 512
    try:
        rig = Rig(mesh, 512)
        rig.pg.reserve(1, 300)
        new, user = run_zero(rig, 0, 1800)  # 15 pages: 3 full 4-page chunks + a final overlapping chunk
        rows = np.concatenate([pages_rows(new), pages_rows([draft_page(0)])])
        if state["smoke"]:
            return summary("Z5", True, smoke=1)
        ok, inside, outside = check(rig, rows, True)
        return summary("Z5", ok, chunk=512, new_pages=len(new), rows_bad=inside, rows_changed_outside=outside)
    finally:
        dzm.CHUNK = old


def z6(mesh):
    rig = Rig(mesh, 512)
    new = rig.pg.reserve(0, 700)
    nan_rows = pages_rows(new)
    rig.init[nan_rows] = NAN
    rig.upload()
    rig.dz.warm()
    rig.dz.zero_lane(0, new)
    if state["smoke"]:
        return summary("Z6", True, smoke=1)
    got = rig.read()[nan_rows]
    nan_left = int(((got & 0x7FFF) > 0x7F80).any(axis=1).sum())
    return summary(
        "Z6",
        True,
        informational=1,
        nan_rows=len(nan_rows),
        nan_rows_surviving=nan_left,
        zeroed_rows=int((got == 0).all(axis=1).sum()),
    )


RUNGS = {"Z1": z1, "Z2": z2, "Z3": z3, "Z4": z4, "Z5": z5, "Z6": z6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rungs", nargs="*", default=list(RUNGS))
    ap.add_argument("--smoke", action="store_true", help="mock cluster: ops validated, no value checked")
    a = ap.parse_args()
    if not SIM and not (MOCK and a.smoke):
        print(
            "refusing to run: this needs the simulator (bin/sim.sh run ...) or --smoke on a mock cluster, never a real chip"
        )
        return 2
    state["smoke"] = a.smoke
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        for name in a.rungs:
            try:
                ok &= RUNGS[name](mesh)
            except Exception as e:  # noqa: BLE001 (a sim error is a finding)
                ok = False
                summary(name, False, error=repr(e)[:400])
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"SUMMARY sim={SIM} done ok={int(ok)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
