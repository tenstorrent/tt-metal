# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage C / K1 rungs (single chip OR the ttsim simulator: ``bin/sim.sh run b2-qsa -- python sim_k1_rungs.py``; kernels EXECUTE, a hang is a timeout).

K1 = ONE ``qsa_q4.index_tail4`` program for all rows of a user (``rows_per_user`` = r lanes per core pair, one shared ring, the reader does not re-read the ring from
DRAM for lane k > 0) against the r SEQUENTIAL row programs of the shipped chain (row 0 with the index query, then rows 1 .. r - 1 query-less), BIT-FOR-BIT on the same
inputs: the index query, the raw-key ring and the compressed index cache (every element, so a stray write shows).  Row r of user u = tile row ``r_pu * u + r`` with
position ``p0(u) + r``, ``p0(u) = 100 + 8 u + (phase + u) % 4``: every user sits on another residue mod 4 and ``--phase`` rotates them, so every block phase (row 0 completes
a block = the block-edge case, row 1 opens the next; no completion; ...) and the compressed-cache tile-row edge (P // 4 = 31 -> 32) run in every case set.  Random bf16 inputs.
Cases: lanes 2 / 4 / 8 / 16 / 32 (users 1 / 2 / 4 / 8 / 16, rows per user 2) x phase 0 .. 3, rows per user 3 / 4 (2 users) x phase 0 .. 3, and the MERGED launch
(``tails_fused``: K1 + main_tail_live) at 4 / 8 lanes x phase 0 .. 3 additionally compares the sparse query and the KV pool rows against index programs run separately.
``--mutant``: a deliberately BROKEN K1; expected DETECTED (the outputs differ, a build error, or a hang = timeout of the forked case; ``detected=0`` is a finding):
``reread`` = the reader re-reads the ring from DRAM for every lane (the ring write of lane k - 1 may not have landed: the race K1 removes);
``swap_rows`` = the key rows of a user are processed in the WRONG order (the key columns, positions and block tables of its tile rows swapped before the launch).
The mutated kernels are written to a scratch dir (never into the repo).
``--variant SPEC`` (``k1_variants.py``): K1 with a timing perturbation (``dly_*``: expect EQUAL), a structural mutant or a timing mutant (the removed-barrier class: ttsim cannot see it, silicon may);
``--repeat N``: N K1 launches per case, each compared with the one K0 reference (a timing race needs hundreds on silicon).  The silicon smoke is ``k1_silicon_smoke.py`` (this rung + ``sim_k1_extra.py`` + variants in ONE process).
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
if not os.environ.get(
    "TT_METAL_SIMULATOR"
):  # on a chip: graceful stop; on the sim a Python handler cannot run during a hang (SIM.md D-95)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256
O_QG, O_K, O_V = 640 // 32, (640 + 4096) // 32, (640 + 4096 + 256) // 32
KEY_COL = 512  # first column of the raw index key in the projection
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
POOL_ROWS = 32 * 512 + 64
KDIR = REPO / "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/qsa_q4/kernels"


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


def bits(x):
    return x.to(torch.bfloat16).view(torch.int16)


def positions(users, rpu, phase):
    """Position of every tile row: user u row r = tile row rpu * u + r at p0(u) + r; the other rows 7."""
    pos = torch.full((32,), 7, dtype=torch.int64)
    for u in range(users):
        for r in range(rpu):
            pos[rpu * u + r] = 100 + 8 * u + (phase + u) % 4 + r
    return pos


def host_inputs(users, rpu, phase, seed):
    """Random host tensors of one case (identical for every launch of the case)."""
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
        ring=torch.randn(1, users, 32, 128, generator=g).bfloat16(),
        cache=torch.randn(users, 1, 64, 128, generator=g).bfloat16(),
        pos=positions(users, rpu, phase),
        rows=u32t(torch.arange(32) * 512 + 37).reshape(1, 1, 1, 32),
    )


def swap_rows(h, users, rpu):
    """The WRONG row order: for every user the key columns of the projection, the position and the block tables of tile rows (rpu * u, rpu * u + 1) swapped
    (the query columns stay: the index query does not depend on the order)."""
    h = dict(h)
    perm = torch.arange(32)
    for u in range(users):
        perm[rpu * u], perm[rpu * u + 1] = rpu * u + 1, rpu * u
    y = h["y"].clone()
    y[..., KEY_COL : KEY_COL + 128] = h["y"][..., perm, KEY_COL : KEY_COL + 128]
    h["y"] = y
    h["pos"] = h["pos"][perm]
    for k in ("bcos", "bsin"):
        h[k] = h[k][:, :, perm, :]
    return h


def launch(mesh, h, users, rpu, k1, merged=False):
    """One index pass on fresh state buffers: K1 = one program, else the rpu row programs; ``merged`` = through ``tails_fused`` (K1 / the first row program + main_tail_live).
    Returns the host copies of everything the pass writes."""
    t = lambda x, lay=TILE, dt=BF: up(mesh, x, dt, lay)  # noqa: E731
    lanes_n = rpu * users
    y, ring, cache = t(h["y"]), t(h["ring"]), t(h["cache"])
    pos = SimpleNamespace(
        kv_block_start=t(u32t(h["pos"]).reshape(1, 1, 1, 32), RM, U32),
        kv_row_hit=t(torch.zeros(1, 32, 32, 1).bfloat16()),
    )
    cos, sin = t(h["cos"]), t(h["sin"])
    args = (y, pos, t(h["g128"]), t(h["g128"]), cos, sin, t(h["bcos"]), t(h["bsin"]), ring, cache)
    kw = dict(heads=4, index_q_first=0, index_k_first=16)
    res = {}
    main = None
    if merged:
        sq = t(torch.zeros(1, 32, 32, 512).bfloat16(), RM)
        pool = t(torch.zeros(1, 1, POOL_ROWS, 512).bfloat16(), RM)
        stage = qsa_q4.kv_row_stage(y, t(h["rows"], RM, U32), pool, lanes=range(lanes_n), v_first=O_V, ks=False)
        main = (
            (y, y, y, t(h["g256"]), t(h["g256"]), cos, sin, sq),
            dict(live=(0, lanes_n), kv_stage=stage, qg_first=O_QG, k_first=O_K, v_first=O_V),
        )
        res.update(sq=sq, pool=pool)

    def run(lanes, query, rows_per_user):
        nonlocal main
        ikw = dict(kw, lanes=lanes, user_of=list(range(users)), query=query, rows_per_user=rows_per_user)
        if main is not None:  # main_tail joins the first index program only
            out, _ = qsa_q4.tails_fused(args, ikw, *main)
            main = None
            return out
        return qsa_q4.index_tail4(*args, **ikw)

    if k1:
        res["iq"] = run([rpu * u for u in range(users)], True, rpu)
    else:
        for row in range(rpu):
            out = run([rpu * u + row for u in range(users)], row == 0, 1)
            if row == 0:
                res["iq"] = out
    if main is not None:
        raise AssertionError("tails_fused was not used")
    res.update(ring=ring, cache=cache)
    return {k: ttnn.to_torch(v).float().contiguous() for k, v in res.items()}


def cases():
    out = {}
    for phase in range(4):
        for users in (1, 2, 4, 8, 16):
            out[f"l{2 * users}_p{phase}"] = (users, 2, phase, False)
        for rpu in (3, 4):
            out[f"r{rpu}u2_p{phase}"] = (2, rpu, phase, False)
        for users in (2, 4):
            out[f"merged_l{2 * users}_p{phase}"] = (users, 2, phase, True)
    return out


CASES = cases()


def run_case(mesh, name, mutant=None, seed=7, repeat=1, variant=None, expect=None):
    """One case: the K0 reference (the r row programs, clean kernels) once, then K1 ``repeat`` times (a timing race needs hundreds of launches on silicon), each compared
    element for element.  ``mutant``: ``swap_rows`` (data) or ``reread`` (= variant ``reread``); ``variant``: a ``k1_variants`` spec installed for the K1 launches only.
    ``expect``: ``equal`` (default without a variant), ``detected`` (default with a mutant / variant: some launch differs, raises or hangs), ``info`` (a timing mutant: record, always ok).
    """
    users, rpu, phase, merged = CASES[name]
    h = host_inputs(users, rpu, phase, seed)
    a = launch(mesh, h, users, rpu, k1=False, merged=merged)
    sane = all(bool(torch.isfinite(v).all()) for v in a.values()) and not torch.equal(
        bits(a["cache"]), bits(h["cache"].float())
    )
    if merged:
        sane &= bool((a["sq"] != 0).any())
    hb = swap_rows(h, users, rpu) if mutant == "swap_rows" else h
    variant = "reread" if mutant == "reread" else variant
    label = mutant or variant
    expect = expect or ("detected" if label else "equal")
    restore = k1v.apply(variant) if variant else (lambda: None)
    worst = {k: 0 for k in a}
    bad_launches = 0
    try:
        for _ in range(repeat):
            b = launch(mesh, hb, users, rpu, k1=True, merged=merged)
            bad = {k: int((bits(a[k]) != bits(b[k])).sum()) for k in a}
            bad_launches += int(any(bad.values()))
            worst = {k: max(worst[k], bad[k]) for k in a}
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken variant IS the detection)
        return summary(
            f"{name}_{label or 'k1'}",
            expect != "equal",
            detected=1,
            expect=expect,
            raised=type(e).__name__,
            msg=str(e).splitlines()[0][:160] if str(e) else "",
        )
    finally:
        restore()
    equal = bad_launches == 0
    edge = int(any((int(h["pos"][rpu * u + r]) + 1) % 4 == 0 for u in range(users) for r in range(rpu - 1)))
    if label:
        return summary(
            f"{name}_{label}",
            {"detected": not equal, "info": True, "equal": equal}[expect],
            detected=int(not equal),
            expect=expect,
            repeat=repeat,
            bad_launches=bad_launches,
            block_edge=edge,
            mismatching_elements=worst,
        )
    return summary(
        f"{name}_k1",
        equal and sane,
        bit_equal=int(equal),
        separate_outputs_nontrivial=int(sane),
        repeat=repeat,
        bad_launches=bad_launches,
        block_edge=edge,
        mismatching_elements=worst,
    )


def supervised(name, mutant, seed, hang_after, repeat=1, variant=None, expect=None):
    """A mutant case in a forked child (the simulator holds the GIL and ignores SIGTERM while a broken program hangs): SIGKILL after ``hang_after`` s = hang = DETECTED.
    The child is a sim-only process (strace-guarded by sim.sh); never use this with a real chip open."""
    pid = os.fork()
    if pid == 0:  # child: opens its own device, exits with the case verdict
        status = 1
        try:
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
            try:
                status = 0 if run_case(mesh, name, mutant, seed, repeat, variant, expect) else 1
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
    return summary(f"{name}_{mutant or variant}", expect != "equal", detected=1, hang=1, after_s=hang_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES), help="comma list of case names (default: all)")
    ap.add_argument("--mutant", default=None, choices=("reread", "swap_rows"))
    ap.add_argument(
        "--variant", default=None, help="a k1_variants spec (timing perturbation / structural or timing mutant)"
    )
    ap.add_argument("--expect", default=None, choices=("equal", "detected", "info"))
    ap.add_argument("--repeat", type=int, default=1, help="K1 launches per case, each compared with the K0 reference")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--hang-after",
        type=float,
        default=120.0,
        help="--mutant / --variant that is not expected EQUAL: seconds after which a hung case counts as DETECTED (killed; ttsim only)",
    )
    a = ap.parse_args()
    names = a.cases.split(",")
    ok = True
    caught = 0
    label = a.mutant or a.variant
    expect = a.expect or ("detected" if label else "equal")
    if label and expect != "equal":
        for name in names:
            caught += int(supervised(name, a.mutant, a.seed, a.hang_after, a.repeat, a.variant, expect))
        print(f"MUTANT {label} detected_in={caught}/{len(names)} cases", flush=True)
        ok = (
            caught > 0 or expect == "info"
        )  # a broken variant must break SOME case (at the block edge); one it does not reach is not a failure
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            for name in names:
                ok &= run_case(mesh, name, a.mutant, a.seed, a.repeat, a.variant, expect)
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
