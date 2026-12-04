# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Standalone test + timing of the qmk fabric all-reduce stage (tt/mk/fabric_ar.py) on the QB2 1x4 mesh.

Per B: random partials per chip and per iteration (DRAM history: every iteration reads its own partial and records its
result), checked against torch ((p0 + p1) + (p2 + p3)) in fp32 -> bf16, bitwise identical across chips:
  1. one launch of N back-to-back all-reduces;
  2. repeated launches alternating two data sets (A, B, A, ...);
  3. a trace of [launch A, launch B] replayed R times without host sync;
  4. persistent counters = total iterations;
then timing: one launch of NT all-reduces (no history), per-core timestamps.
usage (via tools/devjob.sh): python tests/test_mk_fabric_ar.py [--bs 1,8,32] [--iters 1000] [--lanes 1] [--topo torus]
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh, set_mesh_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bs", default="1,8,32")
ap.add_argument("--iters", type=int, default=1000)
ap.add_argument("--launches", type=int, default=6)
ap.add_argument("--replays", type=int, default=20)
ap.add_argument("--lanes", type=int, default=2)
ap.add_argument("--nbuf", type=int, default=0)
ap.add_argument("--red", type=int, default=2)
ap.add_argument("--topo", default="torus")
ap.add_argument("--time-iters", type=int, default=2000)
ap.add_argument("--skip-correct", action="store_true")
ap.add_argument("--json", default="")
ap.add_argument("--mhz", type=float, default=1350.0)
args = ap.parse_args()
set_mesh_env(args.topo)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import fabric_ar as far  # noqa: E402


def aiclk_mhz():
    try:
        out = subprocess.run(["tt-smi", "-s", "--snapshot_no_tty"], capture_output=True, text=True, timeout=60).stdout
        d = json.loads(out[out.index("{") :])
        return [float(dev["telemetry"]["aiclk"]) for dev in d["device_info"]]
    except Exception as e:  # noqa: BLE001
        print("aiclk read failed", e)
        return None


def gen_inputs(n, b, seed):
    g = torch.Generator().manual_seed(seed)
    # partials of a realistic spread (some large, some tiny), bf16-representable
    x = torch.randn(n, 4, b, 2048, generator=g) * torch.exp(torch.randn(n, 4, b, 1, generator=g))
    return x.bfloat16().float()


def check(name, ar, got, xs):
    """got [4 chips, iters, B, 2048]; xs [iters, 4, B, 2048]"""
    rha, rne = far.reference(xs.transpose(0, 1))  # chips first -> [iters, B, 2048]
    same = all(torch.equal(got[c].view(torch.int32), got[0].view(torch.int32)) for c in range(1, 4))
    mism_rha = int((got[0] != rha).sum())
    mism_rne = int((got[0] != rne).sum())
    ok = same and mism_rne == 0
    n = got[0].numel()
    print(f"  {name}: chips bitwise identical={same}  mismatches vs torch fp32 sum -> bf16 (RNE) {mism_rne}/{n} "
          f"(vs round-half-away {mism_rha})  -> {'PASS' if ok else 'FAIL'}")  # fmt: skip
    if not ok:
        bad = (got[0] != rne).nonzero()[:5].tolist()
        print("   first bad", bad, [float(got[0][tuple(i)]) for i in bad], [float(rne[tuple(i)]) for i in bad])
        for c in range(4):
            d = (got[c] != rne).reshape(got.shape[1], -1).any(-1).nonzero().flatten()[:10].tolist()
            print(f"   chip {c} bad iterations {d}")
    return ok, dict(same=same, mism_rha=mism_rha, mism_rne=mism_rne, n=n)


def run_b(mesh, b, mhz, res):
    nbuf = args.nbuf or None
    lanes = [(0, 0), (1, 0)][: args.lanes]
    ar = far.StandaloneAllReduce(mesh, b, lanes=lanes, nbuf=nbuf, topology=args.topo, red=args.red)
    print(
        f"B={b}: red={ar.red} lanes={ar.lanes} PT={ar.pt} pages/lane nbuf={ar.nbuf} V={ar.v} B/tile pkt_tiles={ar.pkt_tiles}"
    )
    r = res.setdefault(str(b), {})
    x = ar.output()
    y = ar.output()
    total = 0
    all_ok = True
    if not args.skip_correct:
        n = args.iters
        # 1. one launch, n iterations
        xs = gen_inputs(n, b, 1000 + b)
        xh, yh = ar.hist_from_torch(xs), ar.hist_from_torch(torch.zeros_like(xs))
        t = time.perf_counter()
        ar(x, y, iters=n, xh=xh, yh=yh)
        ttnn.synchronize_device(mesh)
        print(f"  launch of {n} (with DRAM history) {1e3 * (time.perf_counter() - t):.1f} ms")
        total += n
        ok, r["one_launch"] = check(f"1 launch x {n} iters", ar, ar.hist_to_torch(yh), xs)
        all_ok &= ok
        for t_ in (xh, yh):
            ttnn.deallocate(t_)
        # 2. repeated launches alternating two data sets
        m = max(1, n // 5)
        xsA, xsB = gen_inputs(m, b, 2000 + b), gen_inputs(m, b, 3000 + b)
        xhA, xhB = ar.hist_from_torch(xsA), ar.hist_from_torch(xsB)
        yhA, yhB = ar.hist_from_torch(torch.zeros_like(xsA)), ar.hist_from_torch(torch.zeros_like(xsB))
        for i in range(args.launches):
            ar(x, y, iters=m, xh=(xhA, xhB)[i % 2], yh=(yhA, yhB)[i % 2])
            total += m
        ttnn.synchronize_device(mesh)
        okA, r["launches_A"] = check(f"{args.launches} launches x {m} (A)", ar, ar.hist_to_torch(yhA), xsA)
        okB, r["launches_B"] = check(f"{args.launches} launches x {m} (B)", ar, ar.hist_to_torch(yhB), xsB)
        all_ok &= okA and okB
        # 3. trace of [A, B], replayed without host sync
        zero = torch.zeros_like(xsA)
        ar(x, y, iters=m, xh=xhA, yh=yhA)  # warm (compiled already)
        total += m
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        ar(x, y, iters=m, xh=xhA, yh=yhA)
        ar(x, y, iters=m, xh=xhB, yh=yhB)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        # zero the result histories so the replays' results are what we check
        for t_ in (yhA, yhB):
            ttnn.copy_host_to_device_tensor(ar.hist_from_torch(zero, host=True), t_)
        t = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        print(f"  {args.replays} trace replays x 2 launches x {m}: {1e3 * (time.perf_counter() - t):.1f} ms")
        total += 2 * m * args.replays
        ttnn.release_trace(mesh, tid)
        okA, r["trace_A"] = check(f"trace replays (A)", ar, ar.hist_to_torch(yhA), xsA)
        okB, r["trace_B"] = check(f"trace replays (B)", ar, ar.hist_to_torch(yhB), xsB)
        all_ok &= okA and okB
        for t_ in (xhA, xhB, yhA, yhB):
            ttnn.deallocate(t_)
    # 4. timing loop (no history): per-core timestamps
    nt = args.time_iters
    xs = gen_inputs(1, b, 7)
    x2 = ar.to_device(xs[0].unsqueeze(1))
    pit = nt // 2
    ar(x2, y, iters=nt, probe_it=pit)  # compile + warm
    ttnn.synchronize_device(mesh)
    total += nt
    lw0 = ar.lane_words()[0]
    cyc0 = (int(lw0[0, far.PROBE_B + 4]) - int(lw0[0, far.PROBE_B + 0])) & 0xFFFFFFFF
    t0_host = time.perf_counter()
    ar(x2, y, iters=3 * nt, probe_it=pit)
    ttnn.synchronize_device(mesh)
    t0_host = time.perf_counter() - t0_host
    total += 3 * nt
    lw0 = ar.lane_words()[0]
    cyc3 = (int(lw0[0, far.PROBE_B + 4]) - int(lw0[0, far.PROBE_B + 0])) & 0xFFFFFFFF
    t_host = time.perf_counter()
    ar(x2, y, iters=nt, probe_it=pit)
    ttnn.synchronize_device(mesh)
    t_host = time.perf_counter() - t_host
    slope_mhz = (cyc3 - cyc0) / (t0_host - t_host) / 1e6
    print(f"  clock (slope of 3N vs N launches): {slope_mhz:.0f} MHz")
    r["clock_slope_mhz"] = slope_mhz
    total += nt
    got = torch.stack([ttnn.to_torch(t).float().reshape(-1, 2048)[:b] for t in ttnn.get_device_tensors(y)]).unsqueeze(1)
    ok, r["timing_run"] = check("timing run result", ar, got, xs)
    all_ok &= ok
    # counters
    lw, pw = ar.lane_words(), ar.prod_words()
    gens = sorted({int(w[h, k]) for w in lw for h in range(ar.L) for k in (7, 8, 9)} | {int(w[k, far.P_GEN]) for w in pw for k in range(w.shape[0])})  # fmt: skip
    cnt_ok = gens == [total]
    print(f"  persistent counters: {gens} expected [{total}] -> {'PASS' if cnt_ok else 'FAIL'}")
    all_ok &= cnt_ok
    # timing
    per = []
    # clock calibration: lane BRISC cycles of the whole launch vs host wall time of the launch (incl. dispatch)
    cyc = (int(lw[0][0, far.PROBE_B + 4]) - int(lw[0][0, far.PROBE_B + 0])) & 0xFFFFFFFF
    cal = cyc / t_host / 1e6
    print(f"  clock calibration: {cyc} cycles in {t_host * 1e3:.2f} ms host -> >= {cal:.0f} MHz (upper bound on time)")
    r["clock_cal_mhz"] = cal
    for c in range(4):
        hz = args.mhz
        pwc, lwc = pw[c], lw[c]
        span = max(
            ((int(pwc[k, far.P_PROBE + 5]) - int(pwc[k, far.P_PROBE + 0])) & 0xFFFFFFFF) for k in range(pwc.shape[0])
        )
        us_per = span / nt / hz
        base = int(pwc[0, far.P_PROBE + 1])
        rel = lambda v: round(
            (
                ((int(v) - base) & 0xFFFFFFFF)
                if ((int(v) - base) & 0xFFFFFFFF) < (1 << 31)
                else (int(v) - base) - (1 << 32)
            )
            / hz,
            3,
        )  # noqa: E731
        ph = dict(
            prod_start=rel(pwc[0, far.P_PROBE + 1]),
            prod_written_max=max(rel(pwc[k, far.P_PROBE + 2]) for k in range(pwc.shape[0])),
            lane_own_ready=rel(lwc[0, far.PROBE_B + 1]),
            lane_sent=rel(lwc[0, far.PROBE_B + 2]),
            lane_all_arrived=rel(lwc[0, far.PROBE_N + 1]),
            lane_res_packed=rel(lwc[0, far.PROBE_N + 2]),
            lane_pushed=rel(lwc[0, far.PROBE_N + 3]),
            prod_result_seen_max=max(rel(pwc[k, far.P_PROBE + 3]) for k in range(pwc.shape[0])),
            prod_unpacked_max=max(rel(pwc[k, far.P_PROBE + 4]) for k in range(pwc.shape[0])),
        )
        per.append(us_per)
        print(f"  chip {c}: {us_per:.3f} us per all-reduce (loop of {nt}, producer span)  phases(us) {ph}")
        r[f"phases_chip{c}"] = ph
    r["us_per_ar"] = max(per)
    r["pass"] = bool(all_ok)
    print(f"B={b}: {'PASS' if all_ok else 'FAIL'}  {max(per):.3f} us per all-reduce")
    ar.release()
    for t_ in (x, y, x2):
        ttnn.deallocate(t_)
    return all_ok


def main():
    mhz = aiclk_mhz()
    print("aiclk MHz", mhz)
    mesh = open_mesh(args.topo, trace_region_size=16 << 20)
    res = {"topo": args.topo, "lanes": args.lanes, "aiclk": mhz}
    ok = True
    try:
        for b in [int(v) for v in args.bs.split(",")]:
            ok &= run_b(mesh, b, mhz, res)
    finally:
        close_mesh(mesh)
    print("RESULT", json.dumps(res))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
