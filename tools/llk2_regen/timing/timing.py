#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 regen kernel timing: device time of one op, 1.0 (A) and 2.0 (B) interleaved A B A B ..., after a reset.

Usage (inside `regen board run ... -- <this>`; build and warm the JIT cache first):
  timing.py kernel --case FILE.py:FUNC [--case ...] (--out FILE.json | --out-dir DIR) [--switch TT_LLK2]
                   [--a-env K=V ...] [--b-env K=V ...] [--repeats 5] [--iters 3] [--warmup 2] [--rounds 1]
                   [--compiler NAME|SFPI_DIR|stock] [--no-reset] [--device ID | --mesh RxC [--fabric F]]
  timing.py op     --spec SPEC.json [--a JSON] [--b JSON] (--out FILE.json | --out-dir DIR) [same timing options]
  timing.py band   --in A.json [B.json ...] --out BAND.json    (noise band from 1.0-vs-1.0 measurements)

Method (decided for the regen): the device profiler, read in process. With TT_METAL_DEVICE_PROFILER=1,
TT_METAL_PROFILER_MID_RUN_DUMP=1 and TT_METAL_PROFILER_CPP_POST_PROCESS=1, ttnn.ReadDeviceProfiler() after each op
call and ttnn.get_latest_programs_perf_data() give every program's DEVICE KERNEL DURATION [ns] (first kernel start
to last kernel end over the op's cores; the same number as the ops report's column). Unlike the tracy ops report it
needs no per-repeat process, so A and B alternate in one process on one opened device, with the 2.0 switch flipped
between them (it is stored in operation_attributes, so both programs stay cached).
- One call's time = sum of DEVICE KERNEL DURATION over the programs it launched, max over chips.
- A sample = the median over --iters calls; samples alternate A B A B ... --repeats times per side (>= 5).
- Per side: median, min, max and range % (= (max - min) / median); diff % = (median B - median A) / median A * 100,
  negative = B faster. With --rounds > 1 every round is reported, plus the pooled samples.
- --warmup calls per side first (JIT compile, program cache), not measured. `tt-smi -r` before the device opens
  unless --no-reset.
Compiler: --compiler sources tools/llk2_regen/compiler_env.sh NAME when it exists; otherwise NAME 'stock' unsets
TT_METAL_SFPI_PATH and an SFPI directory sets it, each with its own TT_METAL_CACHE
(/localdev/$USER/cache/tt-metal-timing-<name>), since the compiler is not in the JIT build key.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS / "compare"))

from cmp_common import (
    applied_env,
    close_device,
    device_info,
    env_info,
    load_case,
    load_json_arg,
    now,  # noqa: E402
    open_device,
    parse_env,
    side_config,
    side_envs,
    write_json,
)

SCHEMA = "llk2-timing/1"
PROFILER_ENV = {
    "TT_METAL_DEVICE_PROFILER": "1",
    "TT_METAL_PROFILER_MID_RUN_DUMP": "1",
    "TT_METAL_PROFILER_CPP_POST_PROCESS": "1",
    "TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES": "1",
}
DURATION_KEY = "DEVICE KERNEL DURATION [ns]"
EXTRA_KEYS = {f"DEVICE TRISC{i} KERNEL DURATION [ns]": f"trisc{i}" for i in range(3)}


def apply_compiler(name: str | None) -> dict:
    """Set the compiler env before ttnn is imported; returns what was used."""
    info = {"name": name or "inherited"}
    if name:
        script = TOOLS / "compiler_env.sh"
        if script.exists():
            out = subprocess.run(
                ["bash", "-c", f'source "{script}" "{name}" >/dev/null && env -0'], capture_output=True, check=True
            ).stdout.decode()
            new = dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)
            changed = {k: v for k, v in new.items() if os.environ.get(k) != v}
            os.environ.update(changed)
            info["via"] = str(script)
            info["env_changed"] = sorted(changed)
        else:
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip("/").split("/")[-1] if name != "stock" else "stock")
            if name == "stock":
                os.environ.pop("TT_METAL_SFPI_PATH", None)
            else:
                if not Path(name).is_dir():
                    raise SystemExit(f"--compiler {name!r}: no compiler_env.sh and not an SFPI directory")
                os.environ["TT_METAL_SFPI_PATH"] = str(Path(name).resolve())
            os.environ["TT_METAL_CACHE"] = f"/localdev/{os.environ.get('USER', 'user')}/cache/tt-metal-timing-{slug}"
            info["via"] = "fallback (compiler_env.sh not present)"
    sfpi = os.environ.get("TT_METAL_SFPI_PATH")
    info["TT_METAL_SFPI_PATH"] = sfpi
    info["TT_METAL_CACHE"] = os.environ.get("TT_METAL_CACHE")
    gxx = None
    for root in ([sfpi] if sfpi else []) + [
        f"{os.environ.get('TT_METAL_HOME', '')}/runtime/sfpi",
        "/opt/tenstorrent/sfpi",
    ]:
        cand = Path(root) / "compiler" / "bin" / "riscv-tt-elf-g++"
        if cand.exists():
            gxx = cand
            break
    if gxx:
        try:
            info["gxx"] = str(gxx)
            info["gxx_version"] = subprocess.run(
                [str(gxx), "--version"], capture_output=True, text=True, timeout=30
            ).stdout.splitlines()[0]
        except Exception as e:  # informational only
            info["gxx_version"] = f"unknown ({e})"
    return info


def board_reset(enabled: bool) -> dict:
    if not enabled:
        return {"done": False}
    if not os.environ.get("REGEN_IN_BOARD_LOCK"):
        print("timing: warning: not inside `regen board run` (REGEN_IN_BOARD_LOCK unset)", file=sys.stderr)
    t0 = time.time()
    tool = shutil.which("tt-smi")
    if not tool:
        return {"done": False, "error": "tt-smi not found"}
    r = subprocess.run([tool, "-r"], capture_output=True, text=True, timeout=300)
    return {
        "done": r.returncode == 0,
        "rc": r.returncode,
        "seconds": round(time.time() - t0, 1),
        "at": now(),
        **({"stderr": r.stderr[-500:]} if r.returncode else {}),
    }


class Profiler:
    def __init__(self, ttnn, device):
        self.ttnn, self.device = ttnn, device
        self.keys_seen: set = set()

    def read(self) -> tuple[float, int, dict]:
        """Device ns of the programs since the last read: per chip summed over programs, max over chips.
        Also the per-TRISC kernel durations (same sum; informational: where a compute change shows up)."""
        self.ttnn.synchronize_device(self.device)
        self.ttnn.ReadDeviceProfiler(self.device)
        data = self.ttnn.get_latest_programs_perf_data()
        best, nprog, extra = 0.0, 0, {}
        for chip, progs in (data or {}).items():
            tot, ex = 0.0, {}
            for p in progs:
                res = p.program_analyses_results
                self.keys_seen.update(res.keys())
                if DURATION_KEY in res:
                    tot += float(res[DURATION_KEY].duration)
                    nprog += 1
                for k, short in EXTRA_KEYS.items():
                    if k in res:
                        ex[short] = ex.get(short, 0.0) + float(res[k].duration)
            if tot >= best:
                best, extra = tot, ex
        return best, nprog, extra


def stats(xs: list[float]) -> dict:
    med = statistics.median(xs)
    return {
        "n": len(xs),
        "median_ns": med,
        "min_ns": min(xs),
        "max_ns": max(xs),
        "range_pct": (max(xs) - min(xs)) / med * 100 if med else None,
        "mean_ns": statistics.fmean(xs),
        "stdev_pct": (statistics.stdev(xs) / med * 100) if len(xs) > 1 and med else None,
    }


def diff_pct(a: dict, b: dict) -> float | None:
    return (b["median_ns"] - a["median_ns"]) / a["median_ns"] * 100 if a["median_ns"] else None


def measure(ttnn, dev, prof: Profiler, launch_a, launch_b, env_a, env_b, a) -> dict:
    """Interleaved A B A B ... measurement of two launch callables."""

    def one(launch, env, iters):
        vals, progs, extras = [], [], []
        with applied_env(env):
            for _ in range(iters):
                out = launch()
                v, n, ex = prof.read()
                try:
                    ttnn.deallocate(out)
                except Exception:
                    pass
                vals.append(v)
                progs.append(n)
                extras.append(ex)
        return statistics.median(vals), vals, progs, extras

    def trisc(extras_lists):
        keys = sorted({k for calls in extras_lists for ex in calls for k in ex})
        return {k: statistics.median([ex.get(k, 0.0) for calls in extras_lists for ex in calls]) for k in keys}

    for launch, env in ((launch_a, env_a), (launch_b, env_b)):
        one(launch, env, a.warmup)
    rounds = []
    for r in range(a.rounds):
        sa, sb, raw_a, raw_b, pa, pb, ea, eb = [], [], [], [], [], [], [], []
        for _ in range(a.repeats):
            m, v, p, e = one(launch_a, env_a, a.iters)
            sa.append(m), raw_a.append(v), pa.append(p), ea.append(e)
            m, v, p, e = one(launch_b, env_b, a.iters)
            sb.append(m), raw_b.append(v), pb.append(p), eb.append(e)
        st_a, st_b = stats(sa), stats(sb)
        rounds.append(
            {
                "round": r,
                "a": {
                    **st_a,
                    "samples_ns": sa,
                    "calls_ns": raw_a,
                    "programs_per_call": pa,
                    "trisc_median_ns": trisc(ea),
                },
                "b": {
                    **st_b,
                    "samples_ns": sb,
                    "calls_ns": raw_b,
                    "programs_per_call": pb,
                    "trisc_median_ns": trisc(eb),
                },
                "diff_pct": diff_pct(st_a, st_b),
            }
        )
    pool_a = [x for r in rounds for x in r["a"]["samples_ns"]]
    pool_b = [x for r in rounds for x in r["b"]["samples_ns"]]
    sa, sb = stats(pool_a), stats(pool_b)
    if any(p == 0 for r in rounds for side in ("a", "b") for call in r[side]["programs_per_call"] for p in call):
        raise RuntimeError(
            f"a call produced no profiled program (keys seen: {sorted(prof.keys_seen)}); is the device "
            "profiler built in and enabled?"
        )
    return {"a": sa, "b": sb, "diff_pct": diff_pct(sa, sb), "rounds": rounds}


def _summary(res: dict) -> str:
    if res.get("error"):
        return f"{res['name']}: ERROR {res['error']}"
    a, b = res["a"], res["b"]
    s = (
        f"{res['name']}: A median {a['median_ns'] / 1e3:.2f} us [{a['min_ns'] / 1e3:.2f}, {a['max_ns'] / 1e3:.2f}] | "
        f"B median {b['median_ns'] / 1e3:.2f} us [{b['min_ns'] / 1e3:.2f}, {b['max_ns'] / 1e3:.2f}] | "
        f"diff {res['diff_pct']:+.2f}%"
    )
    if len(res["rounds"]) > 1:
        s += " | rounds " + " ".join(f"{r['diff_pct']:+.2f}%" for r in res["rounds"])
    return s


def _out_path(a, name: str) -> str:
    if a.out:
        return a.out
    return str(Path(a.out_dir) / f"{name}.json")


def run_measurements(a, kind: str) -> int:
    if not a.out and not a.out_dir:
        raise SystemExit("--out or --out-dir required")
    if a.out and kind == "kernel" and len(a.case) > 1:
        raise SystemExit("several --case need --out-dir")
    if a.repeats < 5:
        print("timing: warning: fewer than 5 repeats per side", file=sys.stderr)
    compiler = apply_compiler(a.compiler)
    os.environ.update(PROFILER_ENV)
    reset = board_reset(not a.no_reset)
    import ttnn

    base = {
        "schema": SCHEMA,
        "kind": kind,
        "created_at": now(),
        "compiler": compiler,
        "reset": reset,
        "method": "device profiler in process: sum of DEVICE KERNEL DURATION [ns] over the call's programs, max "
        "over chips; sample = median over iters; A and B interleaved",
        "repeats": a.repeats,
        "iters": a.iters,
        "warmup": a.warmup,
        "order": "ABAB",
        "seed": a.seed,
        "env": env_info(),
    }
    rc = 0
    dev = None
    try:
        dev = open_device(a.device, getattr(a, "mesh", None), getattr(a, "fabric", None))
        base["device"] = {"id": a.device, **device_info(dev)}
        prof = Profiler(ttnn, dev)
        jobs = []
        if kind == "kernel":
            env_a, env_b = side_envs(a.switch, parse_env(a.a_env), parse_env(a.b_env))
            for ref in a.case:
                jobs.append((a.name if (a.name and len(a.case) == 1) else ref.rpartition(":")[2], ref, env_a, env_b))
        else:
            jobs.append((None, None, {}, {}))
        for name, ref, env_a, env_b in jobs:
            res = dict(base)
            try:
                if kind == "kernel":
                    case = load_case(ref)(dev, a.seed)
                    la = lb = case.get("launch") or case["run"]
                    res.update(name=name, case=ref, meta=case.get("meta", {}), a_env=env_a, b_env=env_b)
                else:
                    import cmp_program as P
                    from cmp_inputs import canon_dtype, generate

                    spec = load_json_arg(a.spec)
                    name = a.name or spec.get("name", "op")
                    side_a = side_config(spec, "a", load_json_arg(a.a))
                    side_b = side_config(spec, "b", load_json_arg(a.b))
                    in_specs = spec["inputs"]
                    out_dtype = canon_dtype((spec.get("output") or {}).get("dtype", "bfloat16"))
                    in_dtypes = [canon_dtype(s.get("dtype", "bfloat16")) for s in in_specs]
                    for s in (side_a, side_b):
                        s["_in_dtypes"], s["_out_dtype"] = in_dtypes, out_dtype
                    ncores = min(int(spec.get("cores") or 10**9), P.max_cores(dev))
                    fp32 = bool(side_a.get("fp32_dest_acc_en")) or bool(side_b.get("fp32_dest_acc_en"))
                    plan = P.make_plan(spec["pattern"], in_specs, out_dtype, ncores, fp32, spec.get("pattern_args"))
                    ins = [
                        P.to_device(generate(s, a.seed, i), d, dev) for i, (s, d) in enumerate(zip(in_specs, in_dtypes))
                    ]
                    root = os.environ.get("TT_METAL_HOME")
                    la = lambda: P.launch(plan, ins, side_a, out_dtype, dev, root)  # noqa: E731
                    lb = lambda: P.launch(plan, ins, side_b, out_dtype, dev, root)  # noqa: E731
                    res.update(
                        name=name,
                        spec=spec,
                        plan={"cores": plan.n_cores, "pattern": plan.pattern},
                        a_side={k: v for k, v in side_a.items() if not k.startswith("_")},
                        b_side={k: v for k, v in side_b.items() if not k.startswith("_")},
                    )
                t0 = time.time()
                res.update(measure(ttnn, dev, prof, la, lb, env_a, env_b, a))
                res["wall_s"] = round(time.time() - t0, 1)
                res["profiler_keys"] = sorted(prof.keys_seen)
                if kind == "kernel" and case.get("close"):
                    case["close"]()
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {e}"
                res["traceback"] = traceback.format_exc()
                rc = 2
            write_json(_out_path(a, res.get("name") or "op"), res)
            print(_summary(res))
            if res.get("traceback"):
                print(res["traceback"], file=sys.stderr)
    finally:
        if dev is not None:
            close_device(dev, getattr(a, "mesh", None), getattr(a, "fabric", None))
    return rc


def cmd_band(a) -> int:
    rows, vals = [], []
    for f in a.inputs:
        r = json.loads(Path(f).read_text())
        if r.get("error"):
            raise SystemExit(f"{f}: has an error")
        per_round = [x["diff_pct"] for x in r["rounds"]]
        rows.append(
            {
                "file": f,
                "name": r["name"],
                "a_median_us": r["a"]["median_ns"] / 1e3,
                "round_diff_pct": per_round,
                "pooled_diff_pct": r["diff_pct"],
                "max_abs_round_diff_pct": max(abs(x) for x in per_round),
                "max_range_pct": max(max(x["a"]["range_pct"], x["b"]["range_pct"]) for x in r["rounds"]),
                "repeats": r["repeats"],
                "rounds": len(per_round),
            }
        )
        vals += [abs(x) for x in per_round]
    band = math.ceil(max(vals) * 10) / 10
    out = {
        "schema": "llk2-noise-band/1",
        "created_at": now(),
        "noise_band_pct": band,
        "statistic": (
            "largest |diff %| between the medians of identical A and B (1.0 vs 1.0, interleaved, "
            f">= 5 repeats per side) over every round of every op ({len(vals)} values), rounded up to "
            "0.1%: a 1.0-vs-2.0 median difference must exceed this to count as a change"
        ),
        "p_values_sorted": sorted(vals),
        "ops": rows,
    }
    write_json(a.out, out)
    for r in rows:
        print(
            f"{r['name']:>12}: A median {r['a_median_us']:.1f} us, round diffs "
            + " ".join(f"{x:+.2f}%" for x in r["round_diff_pct"])
            + f", max range {r['max_range_pct']:.2f}%"
        )
    print(f"noise band: {band}% (wrote {a.out})")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--out")
        q.add_argument("--out-dir")
        q.add_argument("--name")
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--repeats", type=int, default=5, help="samples per side (default %(default)s, >= 5)")
        q.add_argument("--iters", type=int, default=3, help="calls per sample, median taken (default %(default)s)")
        q.add_argument("--warmup", type=int, default=2, help="unmeasured calls per side first")
        q.add_argument("--rounds", type=int, default=1)
        q.add_argument("--compiler", help="compiler name for compiler_env.sh, an SFPI dir, or 'stock'")
        q.add_argument("--no-reset", action="store_true", help="skip tt-smi -r before opening the device")
        q.add_argument("--device", type=int, default=0)

    q = sub.add_parser("kernel", help="a real ttnn op from a case file; A switch off, B switch on")
    common(q)
    q.add_argument("--case", action="append", required=True, help="FILE.py:FUNC (repeatable, needs --out-dir)")
    q.add_argument("--switch", default="TT_LLK2", help="env var unset for A, =1 for B ('' for none: 1.0 vs 1.0)")
    q.add_argument("--a-env", action="append")
    q.add_argument("--b-env", action="append")
    q.add_argument("--mesh")
    q.add_argument("--fabric")
    q.set_defaults(func=lambda a: run_measurements(a, "kernel"))

    q = sub.add_parser("op", help="op level: compute kernel A vs B through ttnn.generic_op (compare.py spec)")
    common(q)
    q.add_argument("--spec", required=True)
    q.add_argument("--a")
    q.add_argument("--b")
    q.set_defaults(func=lambda a: run_measurements(a, "op"))

    q = sub.add_parser("band", help="noise band from 1.0-vs-1.0 timing JSONs")
    q.add_argument("--in", dest="inputs", nargs="+", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_band)
    a = p.parse_args(argv)
    if getattr(a, "switch", None) == "":
        a.switch = None
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
