# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1 extra cases (single chip OR ttsim: ``bin/sim.sh run b2-qsa -- python sim_k1_extra.py``), adapted from the independent auditor's ``extra_cases.py``
(``audits/qsa_one_index_audit.md`` F4): K1 vs the K0 row programs, bit for bit on index query, ring and compressed cache, for what the main rung does not reach:
  * slot collisions / non-consecutive positions (equal, +4, decreasing, +2, r = 3 repeat, r = 4 all in one slot, block-edge equal),
  * special bf16 values in the ring and the raw key (-0, subnormals, +-inf, qNaN / sNaN, max): P6 (N(N(x)) = N(x)) is vacuous with random normals,
  * 3 back-to-back index passes on the SAME ring / cache / semaphores with advancing positions,
  * rpu = 1 on the K1 kernels vs the PRE-K1 kernels (``git show 8d6de77ac25:``) on identical host arguments.
``run(mesh, repeat)`` is used by ``k1_silicon_smoke.py`` (one process, one device open); every case emits one ``SUMMARY`` line through ``sim_k1_rungs.summary``."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import sim_k1_rungs as k1r
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

PRE_K1 = "8d6de77ac25"  # the last commit before the K1 kernel edit
KD = k1r.KDIR
QPATH = "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/qsa_q4/kernels"
SPEC = torch.tensor(
    [
        0x8000,
        0x0000,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x7F80,
        0xFF80,
        0x7FC0,
        0xFFC0,
        0x7F81,
        0x7F7F,
        0xFF7F,
        0x3F80,
        0xBF80,
    ],
    dtype=torch.int32,
).to(torch.int16)
NEGZERO_SUBNORMAL = torch.tensor([0x8000, 0x0001, 0x8001, 0x807F, 0x0000], dtype=torch.int32).to(torch.int16)


def sprinkle(t, frac, g, values=SPEC):
    flat = t.reshape(-1).clone().view(torch.int16)
    idx = torch.randperm(flat.numel(), generator=g)[: int(flat.numel() * frac)]
    flat[idx] = values[torch.randint(0, len(values), (len(idx),), generator=g)]
    return flat.view(torch.bfloat16).reshape(t.shape)


def diff(a, b):
    return {k: int((k1r.bits(a[k]) != k1r.bits(b[k])).sum()) for k in a}


def old_kernels():
    """The three pre-K1 kernels (``git show``) in a scratch dir, quoted includes made absolute."""
    scratch = Path(tempfile.mkdtemp(prefix="k1_old_"))
    res = {}
    for n in ("index_tail_reader_norm", "index_tail_writer_norm", "index_tail_writer_rope"):
        text = subprocess.run(
            ["git", "show", f"{PRE_K1}:{QPATH}/{n}.cpp"], capture_output=True, text=True, check=True, cwd=k1r.REPO
        ).stdout
        text = text.replace(
            '"../../qsa_block/kernels/index_tail_cbs.h"', f'"{KD.parent.parent / "qsa_block/kernels/index_tail_cbs.h"}"'
        ).replace('"positions_u32.h"', f'"{KD / "positions_u32.h"}"')
        (scratch / f"{n}.cpp").write_text(text)
        res[n] = str(scratch / f"{n}.cpp")
    return res


def launch_b2b(mesh, h, users, rpu, k1, rounds=3):
    t = lambda x, lay=k1r.TILE, dt=k1r.BF: k1r.up(mesh, x, dt, lay)  # noqa: E731
    y, ring, cache = t(h["y"]), t(h["ring"]), t(h["cache"])
    cos, sin = t(h["cos"]), t(h["sin"])
    iqs = []
    for rd in range(rounds):
        pos = SimpleNamespace(
            kv_block_start=t(k1r.u32t(h["pos"] + rd * rpu).reshape(1, 1, 1, 32), k1r.RM, k1r.U32),
            kv_row_hit=t(torch.zeros(1, 32, 32, 1).bfloat16()),
        )
        args = (y, pos, t(h["g128"]), t(h["g128"]), cos, sin, t(h["bcos"]), t(h["bsin"]), ring, cache)
        kw = dict(heads=4, index_q_first=0, index_k_first=16, user_of=list(range(users)))
        if k1:
            iqs.append(
                qsa_q4.index_tail4(*args, lanes=[rpu * u for u in range(users)], query=True, rows_per_user=rpu, **kw)
            )
        else:
            for row in range(rpu):
                o = qsa_q4.index_tail4(
                    *args, lanes=[rpu * u + row for u in range(users)], query=row == 0, rows_per_user=1, **kw
                )
                if row == 0:
                    iqs.append(o)
    res = dict(ring=ring, cache=cache)
    res.update({f"iq{i}": v for i, v in enumerate(iqs)})
    return {k: ttnn.to_torch(v).float().contiguous() for k, v in res.items()}


def run_rpu1(mesh, users, phase, lanes):
    h = k1r.host_inputs(users, 2, phase, 7)  # rows 2u are the keys
    t = lambda x, lay=k1r.TILE, dt=k1r.BF: k1r.up(mesh, x, dt, lay)  # noqa: E731
    y, ring, cache = t(h["y"]), t(h["ring"]), t(h["cache"])
    pos = SimpleNamespace(
        kv_block_start=t(k1r.u32t(h["pos"]).reshape(1, 1, 1, 32), k1r.RM, k1r.U32),
        kv_row_hit=t(torch.zeros(1, 32, 32, 1).bfloat16()),
    )
    args = (y, pos, t(h["g128"]), t(h["g128"]), t(h["cos"]), t(h["sin"]), t(h["bcos"]), t(h["bsin"]), ring, cache)
    iq = qsa_q4.index_tail4(
        *args, lanes=lanes, user_of=list(range(users)), heads=4, index_q_first=0, index_k_first=16, rows_per_user=1
    )
    return {k: ttnn.to_torch(v).float().contiguous() for k, v in dict(iq=iq, ring=ring, cache=cache).items()}


def run(mesh, repeat=1):
    """All extra cases; returns [(name, ok)]."""
    out = []

    def rec(name, ok, **kw):
        out.append((name, bool(k1r.summary(f"extra_{name}", ok, repeat=repeat, **kw))))

    def run_pair(name, h, users, rpu, **kw):
        a = k1r.launch(mesh, h, users, rpu, k1=False)
        worst, bad_launches = {k: 0 for k in a}, 0
        for _ in range(repeat):
            d = diff(a, k1r.launch(mesh, h, users, rpu, k1=True))
            bad_launches += int(any(d.values()))
            worst = {k: max(worst[k], d[k]) for k in a}
        rec(name, bad_launches == 0, bad_launches=bad_launches, mismatching_elements=worst, **kw)

    for users, rpu, label, f in [  # C1 slot collisions / non-consecutive positions
        (4, 2, "eq", lambda p0, r: p0),
        (4, 2, "plus4", lambda p0, r: p0 + 4 * r),
        (4, 2, "back", lambda p0, r: p0 + 1 - r),
        (2, 2, "plus2", lambda p0, r: p0 + 2 * r),
        (2, 3, "r3_rep", lambda p0, r: p0 + (r // 2)),
        (2, 4, "r4_allsame", lambda p0, r: p0 + 4 * r),
        (4, 2, "blockedge_eq", lambda p0, r: p0 | 3),
    ]:
        h = k1r.host_inputs(users, rpu, 1, 7)
        pos = h["pos"].clone()
        for u in range(users):
            p0 = int(pos[rpu * u])
            for r in range(rpu):
                pos[rpu * u + r] = f(p0, r)
        h["pos"] = pos
        run_pair(f"collide_{label}_u{users}r{rpu}", h, users, rpu)

    for users, rpu, frac in [(4, 2, 0.15), (2, 3, 0.15), (2, 4, 0.30), (8, 2, 0.05)]:  # C2 special values
        g = torch.Generator().manual_seed(11 + users + rpu)
        h = k1r.host_inputs(users, rpu, 2, 7)
        y = h["y"].clone()
        key = slice(k1r.KEY_COL, k1r.KEY_COL + 128)
        y[..., key] = sprinkle(y[..., key], frac, g)
        h["y"], h["ring"] = y, sprinkle(h["ring"], frac, g)
        run_pair(f"special_u{users}r{rpu}_f{frac}", h, users, rpu)
    for users, rpu in [(4, 2), (2, 4)]:  # only -0 / subnormals (finite): the pooled rows stay informative
        g = torch.Generator().manual_seed(5)
        h = k1r.host_inputs(users, rpu, 3, 7)
        y = h["y"].clone()
        key = slice(k1r.KEY_COL, k1r.KEY_COL + 128)
        y[..., key] = sprinkle(y[..., key], 0.4, g, NEGZERO_SUBNORMAL)
        h["y"], h["ring"] = y, sprinkle(h["ring"], 0.4, g, NEGZERO_SUBNORMAL)
        a = k1r.launch(mesh, h, users, rpu, k1=False)
        run_pair(
            f"negzero_subnormal_u{users}r{rpu}",
            h,
            users,
            rpu,
            finite=int(all(bool(torch.isfinite(v).all()) for v in a.values())),
        )

    for users, rpu in [(4, 2), (2, 3), (8, 2)]:  # C3 back-to-back passes on the same state
        h = k1r.host_inputs(users, rpu, 1, 7)
        a = launch_b2b(mesh, h, users, rpu, False)
        worst, bad_launches = {k: 0 for k in a}, 0
        for _ in range(repeat):
            d = diff(a, launch_b2b(mesh, h, users, rpu, True))
            bad_launches += int(any(d.values()))
            worst = {k: max(worst[k], d[k]) for k in a}
        rec(f"back2back3_u{users}r{rpu}", bad_launches == 0, bad_launches=bad_launches, mismatching_elements=worst)

    new_src = dict(
        qsa_q4.INDEX_TAIL
    )  # C4 rpu = 1: K1 kernels vs the pre-K1 kernels (lanes 2u: the old lane - cache_base with arg = user gives user)
    old = old_kernels()
    olds = dict(
        reader_norm=old["index_tail_reader_norm"],
        writer_norm=old["index_tail_writer_norm"],
        writer_rope=old["index_tail_writer_rope"],
    )
    try:
        for users in (1, 2, 4, 8, 16):
            for phase in (0, 3):
                lanes = [2 * u for u in range(users)]
                qsa_q4.INDEX_TAIL.update(olds)
                a = run_rpu1(mesh, users, phase, lanes)
                qsa_q4.INDEX_TAIL.update(new_src)
                worst, bad_launches = {k: 0 for k in a}, 0
                for _ in range(repeat):
                    d = diff(a, run_rpu1(mesh, users, phase, lanes))
                    bad_launches += int(any(d.values()))
                    worst = {k: max(worst[k], d[k]) for k in a}
                rec(
                    f"rpu1_old_vs_new_u{users}_p{phase}",
                    bad_launches == 0,
                    bad_launches=bad_launches,
                    mismatching_elements=worst,
                )
    finally:
        qsa_q4.INDEX_TAIL.update(new_src)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        res = run(mesh, a.repeat)
    finally:
        ttnn.close_mesh_device(mesh)
    ok = all(v for _, v in res)
    print("EXTRA_RESULT", "PASS" if ok else "FAIL", f"{sum(v for _, v in res)}/{len(res)}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
