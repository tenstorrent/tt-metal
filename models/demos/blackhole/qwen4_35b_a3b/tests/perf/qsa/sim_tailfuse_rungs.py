# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-116 item (c) tail fusion rungs (single chip OR the ttsim simulator: ``bin/sim.sh run b2-qsa -- python sim_tailfuse_rungs.py``; kernels EXECUTE, a hang is a timeout).

``qsa_q4.tails_fused`` (index_tail4 + main_tail_live + kv_row_stage in ONE program, disjoint core rows) against the two SEPARATE programs on the same inputs, BIT-FOR-BIT:
the index query, the raw-key ring, the compressed index cache, the sparse query buffer and the KV pool rows (every element, so a stray write of either body shows).  Per-lane
positions 100 + lane + lane // 2 (every residue mod 4: some lanes complete a block, so the compressed-cache path runs); random bf16 inputs.  One ``SUMMARY`` line per case.
Cases: plain 4 / 8 / 16 lanes (users = lanes), MTP row-0 / row-1 programs (lanes 2u / 2u + 1, user_of u), key-less ``lanes=()`` (fix S draft pass), K-split main_tail (k 8).
``--mutant``: a deliberately BROKEN merged launch (D-116: "swap the two row ranges"): ``overlap`` = the index body on the main_tail body's rows; ``swap_resources`` = the core ranges
of the two bodies' CBs / semaphores exchanged.  Expected: DETECTED (the build raises, the outputs differ, or the sim hangs = timeout of the driver); ``detected=0`` is a finding.
"""

import argparse
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256
O_QG, O_K, O_V = 640 // 32, (640 + 4096) // 32, (640 + 4096 + 256) // 32
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
POOL_ROWS = 32 * 512 + 64


def summary(case, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"case={case}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


def host_inputs(lanes, users, ks_k, seed):
    """Random host tensors of one case (identical for the separate and the merged run)."""
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(32, 32, generator=g) * 6.2
    tab = lambda f: torch.cat([f(ang)] * 2, -1).reshape(1, 1, 32, 64).bfloat16()  # noqa: E731
    return dict(
        y=torch.randn(1, 1, 32, Y_WIDTH, generator=g).bfloat16(),
        g128=(torch.rand(1, 1, 1, 128, generator=g) + 0.5).bfloat16(),
        g256=(torch.rand(1, 1, 1, 256, generator=g) + 0.5).bfloat16(),
        cos=tab(torch.cos),
        sin=tab(torch.sin),
        bcos=tab(lambda a: torch.cos(a + 1.0)),
        bsin=tab(lambda a: torch.sin(a + 1.0)),
        ring=torch.randn(1, max(users, 1), 32, 128, generator=g).bfloat16(),
        cache=torch.randn(max(users, 1), 1, 64, 128, generator=g).bfloat16(),
        pos=u32t(100 + torch.arange(32) + torch.arange(32) // 2).reshape(
            1, 1, 1, 32
        ),  # every residue mod 4 among the even and among the odd lanes
        rows=u32t(torch.arange(32) * 512 + 37).reshape(1, 1, 1, 32),
        width=ksp.KV_WIDTH if ks_k else 512,
        sq_rows=ksp.KSplit(ks_k, lanes).rows if ks_k else 32,
    )


def launch(mesh, h, lanes, index_lanes, user_of, query, ks_k, fused, mutant=None):
    """One chain step on fresh state buffers; returns the host copies of everything the two programs write."""
    ks = ksp.KSplit(ks_k, lanes) if ks_k else None
    t = lambda x, lay=TILE, dt=BF: up(mesh, x, dt, lay)  # noqa: E731
    y, ring, cache = t(h["y"]), t(h["ring"]), t(h["cache"])
    sq = t(torch.zeros(1, 32, h["sq_rows"], h["width"]).bfloat16(), RM)
    pool = t(torch.zeros(1, 1, POOL_ROWS, h["width"]).bfloat16(), RM)
    pos = SimpleNamespace(kv_block_start=t(h["pos"], RM, U32), kv_row_hit=t(torch.zeros(1, 32, 32, 1).bfloat16()))
    stage = qsa_q4.kv_row_stage(y, t(h["rows"], RM, U32), pool, lanes=range(lanes), v_first=O_V, ks=ks is not None)
    cos, sin = t(h["cos"]), t(h["sin"])
    index_args = (y, pos, t(h["g128"]), t(h["g128"]), cos, sin, t(h["bcos"]), t(h["bsin"]), ring, cache)
    index_kw = dict(lanes=index_lanes, user_of=user_of, heads=4, index_q_first=0, index_k_first=16, query=query)
    main_args = (y, y, y, t(h["g256"]), t(h["g256"]), cos, sin, sq)
    main_kw = dict(live=(0, lanes), kv_stage=stage, qg_first=O_QG, k_first=O_K, v_first=O_V, ks=ks)
    if fused:
        out, _ = qsa_q4.tails_fused(index_args, index_kw, main_args, main_kw, _mutant=mutant)
    else:
        out = qsa_q4.index_tail4(*index_args, **index_kw)
        qsa_q4.main_tail_live(*main_args, **main_kw)
    res = dict(ring=ring, cache=cache, sq=sq, pool=pool)
    if query:  # a query-less program's output is a dummy
        res["iq"] = out
    return {k: ttnn.to_torch(v).float().contiguous() for k, v in res.items()}


def bits(x):
    return x.to(torch.bfloat16).view(torch.int16)


CASES = {  # name: (lanes, users, mtp row (None = plain lanes), keyless, ks_k)
    "plain4": (4, 4, None, False, 0),
    "plain8": (8, 8, None, False, 0),
    "plain16": (16, 16, None, False, 0),
    "mtp_row0": (8, 4, 0, False, 0),
    "mtp_row1": (8, 4, 1, False, 0),
    "keyless": (8, 0, None, True, 0),
    "ks4_k8": (4, 4, None, False, 8),
}


def run_case(mesh, name, mutant=None, seed=7):
    lanes, users, row, keyless, ks_k = CASES[name]
    h = host_inputs(lanes, users, ks_k, seed)
    if keyless:
        index_lanes, user_of, query = (), None, True
    elif row is None:
        index_lanes, user_of, query = list(range(users)), None, True
    else:
        index_lanes, user_of, query = [2 * u + row for u in range(users)], list(range(users)), row == 0
    a = launch(mesh, h, lanes, index_lanes, user_of, query, ks_k, fused=False)
    live_pool = a["pool"].reshape(POOL_ROWS, -1)[h["rows"].reshape(-1)[:lanes].long()]
    sane = (
        bool((live_pool != 0).any())
        and bool((a["sq"] != 0).any())
        and all(bool(torch.isfinite(v).all()) for v in a.values())
    )
    if not keyless:  # the lanes of the index program that complete a block (position = 3 mod 4) write a compressed row
        sane &= not torch.equal(bits(a["cache"]), bits(h["cache"].float()))
    try:
        b = launch(mesh, h, lanes, index_lanes, user_of, query, ks_k, fused=True, mutant=mutant)
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken variant IS the detection)
        return summary(
            f"{name}_{mutant or 'fused'}",
            mutant is not None,
            detected=int(mutant is not None),
            raised=type(e).__name__,
            msg=str(e).splitlines()[0][:160] if str(e) else "",
        )
    bad = {k: int((bits(a[k]) != bits(b[k])).sum()) for k in a}
    equal = not any(bad.values())
    if mutant is not None:
        return summary(f"{name}_{mutant}", not equal, detected=int(not equal), mismatching_elements=bad)
    return summary(
        f"{name}_fused",
        equal and sane,
        bit_equal=int(equal),
        separate_outputs_nontrivial=int(sane),
        mismatching_elements=bad,
    )


def supervised(name, mutant, seed, hang_after):
    """A mutant case in a forked child (the simulator holds the GIL and ignores SIGTERM while a broken program hangs): SIGKILL after ``hang_after`` s = hang = DETECTED."""
    pid = os.fork()
    if pid == 0:  # child: opens its own device, exits with the case verdict
        status = 1
        try:
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
            try:
                status = 0 if run_case(mesh, name, mutant, seed) else 1
            finally:
                ttnn.close_mesh_device(mesh)
        finally:
            os._exit(status)
    deadline = time.time() + hang_after
    while time.time() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status) == 0
        time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return summary(f"{name}_{mutant}", True, detected=1, hang=1, after_s=hang_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--mutant", default=None, choices=("overlap", "swap_resources"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--hang-after",
        type=float,
        default=120.0,
        help="--mutant: seconds after which a hung case counts as DETECTED (killed)",
    )
    a = ap.parse_args()
    ok = True
    if a.mutant:
        for name in a.cases.split(","):
            ok &= supervised(name, a.mutant, a.seed, a.hang_after)
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            for name in a.cases.split(","):
                ok &= run_case(mesh, name, None, a.seed)
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
