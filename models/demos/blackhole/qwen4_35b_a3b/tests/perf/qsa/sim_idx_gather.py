# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX R3 (ttsim ONLY: ``bin/sim.sh run c-idx -- python sim_idx_gather.py``): ``qsa_q4.idx_page_gather`` (G1, the prefill staging gather of the paged index pool) against the host rule
``out[j] = pool[table[j]]`` (``idx_pool.gather_stage``), bit for bit, every output page, with a pool of random pages and a permuted table.
Cases ``n{pages}``: 1 / 5 / 16 / 17 / 33 / 64 output pages (the 16-entry group edges); ``padded`` = 11 mapped pages + scratch padding (tail pages = page 0); ``garbage`` = entries 1000 and 0xFFFFFFFF
inside the table (read as page 0, no out-of-bounds read, no hang).
``--mutant``: a BROKEN kernel (scratch dir, never the repo); expected DETECTED: ``drop_last_page``, ``wrong_tile`` (tile c ^ 1 of the page), ``ignore_table`` (page j copies page j), ``no_clamp``
(garbage entries are read as they are: only the ``garbage`` case can see it).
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
    sys.exit("sim_idx_gather.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- python ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

TILE, BF, U32, RM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
POOL = 80
CASES = {f"n{n}": n for n in (1, 5, 16, 17, 33, 64)} | {"padded": 20, "garbage": 20}
MUTANTS = {
    "drop_last_page": ("if (j >= n_pages) {", "if (j + 1 >= n_pages) {"),
    "wrong_tile": (
        "{.page_id = phys * head_tiles + c, .offset_bytes = 0}",
        "{.page_id = phys * head_tiles + (c ^ 1), .offset_bytes = 0}",
    ),
    "ignore_table": ("uint32_t phys = entries[i];", "uint32_t phys = j;"),
    "no_clamp": ("if (phys >= pool_pages) {", "if (false) {"),
}


def mutate(label):
    saved = qsa_q4.IDX_PAGE_GATHER
    orig = Path(REPO) / saved
    old, new = MUTANTS[label]
    text = orig.read_text()
    assert text.count(old) == 1, (label, old)
    path = Path(tempfile.mkdtemp(prefix="idx_gmut_")) / f"idx_page_gather_{label}.cpp"
    path.write_text(k1v._absolutize(text.replace(old, new), orig.parent))
    qsa_q4.IDX_PAGE_GATHER = str(path)

    def restore():
        qsa_q4.IDX_PAGE_GATHER = saved

    return restore


def run_case(mesh, name, mutant=None, seed=5):
    n = CASES[name]
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(POOL, 1, 32, 128, generator=g).bfloat16()
    ids = torch.randperm(POOL - 1, generator=g)[:n] + 1  # logical page j -> physical page (never the scratch page 0)
    width = -(-n // 16) * 16
    table = torch.zeros(width, dtype=torch.int64)
    table[:n] = ids
    if name == "padded":
        table[11:] = 0
    if name == "garbage":
        table[3], table[7] = 1000, 0xFFFFFFFF
    want = torch.empty(n, 32, 128, dtype=torch.bfloat16)
    for j in range(n):
        p = int(table[j])
        want[j] = pool0[p if p < POOL else 0, 0]
    t = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, memory_config=DRAM)  # noqa: E731
    pool = t(pool0, BF, TILE)
    tab = t(table.to(torch.uint32).reshape(1, 1, 1, width), U32, RM)
    out = t(torch.zeros(1, 1, 32 * n, 128).bfloat16(), BF, TILE)
    restore = mutate(mutant) if mutant else (lambda: None)
    try:
        qsa_q4.idx_page_gather(pool, tab, out)
        got = ttnn.to_torch(out).reshape(n, 32, 128)
    except Exception as e:  # noqa: BLE001  (a build / launch error of a broken kernel IS the detection)
        return summary(
            f"{name}_{mutant or 'g1'}",
            bool(mutant),
            detected=1,
            raised=type(e).__name__,
            msg=str(e).splitlines()[0][:160],
        )
    finally:
        restore()
    bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    if mutant:
        return summary(f"{name}_{mutant}", bad > 0, detected=int(bad > 0), mismatching_elements=bad)
    return summary(name, bad == 0, bit_equal=int(bad == 0), mismatching_elements=bad)


def summary(case, ok, **kw):
    print(
        "SUMMARY " + " ".join([f"sim=1 case={case} ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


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
    return summary(f"{name}_{mutant}", True, detected=1, hang=1, after_s=hang_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--mutant", default=None, choices=sorted(MUTANTS))
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--hang-after", type=float, default=90.0)
    a = ap.parse_args()
    names = a.cases.split(",")
    if a.mutant:
        caught = sum(int(supervised(n, a.mutant, a.seed, a.hang_after)) for n in names)
        print(f"MUTANT {a.mutant} detected_in={caught}/{len(names)} cases", flush=True)
        ok = caught > 0
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
        try:
            ok = all([run_case(mesh, n, None, a.seed) for n in names])
        finally:
            ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
