# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX rungs (ttsim ONLY via ``bin/sim.sh run c-idx -- python sim_idx_rungs.py``; kernels EXECUTE, a hang is a timeout; a dry run refuses without the simulator env).

R1 = the PAGED decode index writers (``index_tail4(..., tile_ids=)``, kernels built with ``IDX_PAGED``) against the shipped per-user slab path (K1, ``rows_per_user`` 2), BIT-FOR-BIT:
the index query, the raw-key ring, and for every live user the two cache tiles read back THROUGH the page table of a pool of random pages.  The pool holds the slab's initial rows at the mapped
pages and random bytes elsewhere, so a stray write (wrong page, wrong row, a neighbouring tile) shows.  Positions cross the 128-token page edge (100 + 8 u + ..: tile row 0 -> 1).
Cases ``u{users}_p{phase}_{perm|ident|idle}``: users 1 / 2 / 4 / 8 / 16 x phase 0 .. 3; ``perm`` = permuted pages (ids >= 1), ``ident`` = the slab layout (page 1 + 2u + t), ``idle`` = users 1 and 3
redirected to the scratch page 0: their own pages must stay untouched and the scratch page must have received the rows.
``--mutant``: a BROKEN paged writer; expected DETECTED (outputs differ, a build error or a hang = timeout of the forked case): ``ignore_tile`` = the writers keep the slab arithmetic (an identity
layout hides it: only ``perm`` / ``idle`` cases can see it), ``lane_plus_one`` = ``tiles[lane + 1]``, ``row_not_block`` = in-tile row ``(P) & 31`` instead of ``(P >> 2) & 31``.
Mutated kernels go to a scratch dir (never into the repo).  ``--negative``: wrapper validation errors (bad dtype / shape) are raised.
"""

import argparse
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if not os.environ.get("TT_METAL_SIMULATOR"):
    sys.exit("sim_idx_rungs.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- python ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)  # SIM.md D-95: no Python handler under the simulator

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import sim_k1_rungs as k1  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

RPU = 2
MUTANTS = {
    "ignore_tile": (
        "const uint32_t tile_row = tiles[lane];",
        "const uint32_t tile_row = ring_user * lane_tile_rows + (row >> 5);",
    ),
    "lane_plus_one": ("const uint32_t tile_row = tiles[lane];", "const uint32_t tile_row = tiles[lane + 1];"),
    "row_not_block": None,  # in-tile row = P & 31 (see ``mutate``)
}


def cases():
    out = {}
    for phase in range(4):
        for users in (1, 2, 4, 8, 16):
            out[f"u{users}_p{phase}_perm"] = (users, phase, "perm")
        out[f"u4_p{phase}_ident"] = (4, phase, "ident")
        out[f"u4_p{phase}_idle"] = (4, phase, "idle")
        out[f"u8_p{phase}_idle"] = (8, phase, "idle")
    return out


CASES = cases()


def mutate(label):
    """Install the broken writers; returns the restore function."""
    saved = dict(qsa_q4.INDEX_TAIL)
    scratch = tempfile.mkdtemp(prefix="idx_mut_")
    for key in ("writer_norm", "writer_rope"):
        orig = Path(REPO) / saved[key]
        text = orig.read_text()
        if label == "row_not_block":
            assert text.count("row & 31") == 1, key
            text = text.replace("row & 31", "(positions[lane]) & 31")
        else:
            old, new = MUTANTS[label]
            assert text.count(old) == 1, (key, old)
            text = text.replace(old, new)
        path = Path(scratch) / f"{key}_{label}.cpp"
        path.write_text(k1v._absolutize(text, orig.parent))
        qsa_q4.INDEX_TAIL[key] = str(path)

    def restore():
        qsa_q4.INDEX_TAIL.update(saved)

    return restore


def run_case(mesh, name, mutant=None, seed=7):
    users, phase, kind = CASES[name]
    h = k1.host_inputs(users, RPU, phase, seed)
    ref = k1.launch(mesh, h, users, RPU, k1=True)  # the slab path: iq, ring, cache
    g = torch.Generator().manual_seed(seed + 1)
    pages = 1 + 2 * users + 5
    init = torch.randn(pages, 1, 32, 128, generator=g).bfloat16()
    ids = torch.arange(1, 1 + 2 * users) if kind == "ident" else torch.randperm(pages - 1, generator=g)[: 2 * users] + 1
    tbl = ids.reshape(users, 2)
    for u in range(users):
        for t in range(2):
            init[tbl[u, t], 0] = h["cache"][u, 0, 32 * t : 32 * t + 32]
    idle = {1, 3} if kind == "idle" else set()
    tiles = torch.zeros(32, dtype=torch.int64)  # lanes outside the users: scratch
    for u in range(users):
        for r in range(RPU):
            lane = RPU * u + r
            tiles[lane] = 0 if u in idle else int(tbl[u, int(h["pos"][lane]) >> 7])
    t = lambda x, lay=k1.TILE, dt=k1.BF: k1.up(mesh, x, dt, lay)  # noqa: E731
    pool = t(init)
    pos = type("P", (), {})()
    pos.kv_block_start = t(k1.u32t(h["pos"]).reshape(1, 1, 1, 32), k1.RM, k1.U32)
    pos.kv_row_hit = t(torch.zeros(1, 32, 32, 1).bfloat16())
    ring = t(h["ring"])
    args = (
        t(h["y"]),
        pos,
        t(h["g128"]),
        t(h["g128"]),
        t(h["cos"]),
        t(h["sin"]),
        t(h["bcos"]),
        t(h["bsin"]),
        ring,
        pool,
    )
    restore = mutate(mutant) if mutant else (lambda: None)
    try:
        iq = qsa_q4.index_tail4(
            *args,
            heads=4,
            index_q_first=0,
            index_k_first=16,
            lanes=[RPU * u for u in range(users)],
            user_of=list(range(users)),
            query=True,
            rows_per_user=RPU,
            tile_ids=t(k1.u32t(tiles).reshape(1, 1, 1, 32), k1.RM, k1.U32),
        )
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken writer IS the detection)
        return k1.summary(
            f"{name}_{mutant or 'paged'}",
            bool(mutant),
            detected=1,
            raised=type(e).__name__,
            msg=str(e).splitlines()[0][:160],
        )
    finally:
        restore()
    got = {"iq": ttnn.to_torch(iq).float(), "ring": ttnn.to_torch(ring).float(), "pool": ttnn.to_torch(pool).float()}
    bad = {k: int((k1.bits(got[k]) != k1.bits(ref[k])).sum()) for k in ("iq", "ring")}
    bad["cache"] = 0
    touched = set(range(pages)) - {0} - {int(p) for p in tbl.reshape(-1)}
    for u in range(users):  # every mapped tile: live users == the slab result, idle users == untouched
        want = init[tbl[u], 0].reshape(64, 128).float() if u in idle else ref["cache"][u, 0]
        bad["cache"] += int((k1.bits(got["pool"][tbl[u], 0].reshape(64, 128)) != k1.bits(want)).sum())
    bad["other_pages"] = int((k1.bits(got["pool"][sorted(touched)]) != k1.bits(init[sorted(touched)].float())).sum())
    scratch_changed = int((k1.bits(got["pool"][0]) != k1.bits(init[0].float())).any())
    ok_scratch = scratch_changed if idle else 1
    equal = not any(bad.values()) and ok_scratch
    if mutant:
        return k1.summary(f"{name}_{mutant}", not equal, detected=int(not equal), mismatching=bad)
    return k1.summary(name, equal, bit_equal=int(equal), mismatching=bad, scratch_written=scratch_changed)


def negative(mesh):
    t = lambda x, lay, dt: k1.up(mesh, x, dt, lay)  # noqa: E731
    h = k1.host_inputs(2, RPU, 0, 7)
    pool = t(torch.zeros(8, 1, 32, 128).bfloat16(), k1.TILE, k1.BF)
    pos = type("P", (), {})()
    pos.kv_block_start = t(k1.u32t(h["pos"]).reshape(1, 1, 1, 32), k1.RM, k1.U32)
    pos.kv_row_hit = t(torch.zeros(1, 32, 32, 1).bfloat16(), k1.TILE, k1.BF)
    args = (
        t(h["y"], k1.TILE, k1.BF),
        pos,
        *(t(h[n], k1.TILE, k1.BF) for n in ("g128", "g128", "cos", "sin", "bcos", "bsin")),
        t(h["ring"], k1.TILE, k1.BF),
        pool,
    )
    kw = dict(heads=4, index_q_first=0, index_k_first=16, lanes=[0, 2], user_of=[0, 1], query=True, rows_per_user=RPU)
    bad = {
        "dtype": t(torch.zeros(1, 1, 1, 32).bfloat16(), k1.RM, k1.BF),
        "shape": t(k1.u32t(torch.zeros(1, 1, 1, 16)), k1.RM, k1.U32),
    }
    ok = True
    for label, tid in bad.items():
        try:
            qsa_q4.index_tail4(*args, tile_ids=tid, **kw)
            ok = False
            print(f"negative {label}: NOT raised")
        except ValueError as e:
            print(f"negative {label}: raised ({str(e)[:70]})")
    return k1.summary("negative", ok)


def supervised(name, mutant, seed, hang_after):
    pid = os.fork()
    if pid == 0:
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
    return k1.summary(f"{name}_{mutant}", True, detected=1, hang=1, after_s=hang_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--mutant", default=None, choices=sorted(MUTANTS))
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hang-after", type=float, default=120.0)
    a = ap.parse_args()
    names = a.cases.split(",")
    if a.mutant:
        caught = sum(int(supervised(n, a.mutant, a.seed, a.hang_after)) for n in names)
        print(f"MUTANT {a.mutant} detected_in={caught}/{len(names)} cases", flush=True)
        ok = caught > 0
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            ok = negative(mesh) if a.negative else all([run_case(mesh, n, None, a.seed) for n in names])
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
