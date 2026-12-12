#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 regen compare harness: run a kernel as 1.0 (A) and as 2.0 (B) on identical inputs and compare B to A.

Usage:
  compare.py op     --spec SPEC.json --out RESULT.json [--a JSON] [--b JSON] [--seed N] [--device ID]
                    [--tol JSON | --tol-run RUN_DIR [--tol-class op|kernel|<class>]] [--rel-floor F] [--save DIR]
  compare.py kernel --case FILE.py:FUNC --out RESULT.json [--switch TT_LLK2] [--a-env K=V ...] [--b-env K=V ...]
                    [--seed N] [--device ID | --mesh RxC [--fabric FABRIC_1D]] [--tol ... as above] [--save DIR]
  compare.py selftest
Exit status: 0 pass, 1 fail, 2 error (the JSON is written in every case, with "verdict").

op: SPEC is JSON/YAML (or an inline JSON string) with keys
  name, pattern (eltwise | matmul | matmul_block | reduce_row | reduce_col), pattern_args {}, seed, cores (max cores), inputs [input specs, see
  cmp_inputs.py], output {dtype}, common {side config}, a {side config}, b {side config}, golden ("x0 - x1": torch
  expression on the quantized inputs x0..x3, informational), tolerance {...}, tolerance_class.
  Side config: kernel (path, absolute or relative to cwd / TT_METAL_HOME), defines {}, compile_args [],
  named_compile_args {}, math_fidelity (LoFi/HiFi2/HiFi3/HiFi4), fp32_dest_acc_en, math_approx_mode,
  dst_full_sync_en, bfp8_pack_precise, unpack_to_dest_mode ("Default" or {cb: "UnpackToDestFp32"}).
  A = common + a (+ --a), B = common + b (+ --b). See cmp_program.py for the compute kernel contract.
kernel: FUNC(device, seed) returns {"run": fn() -> torch tensor | list | dict of tensors, "meta": {...}, optional
  "close": fn()}. A runs with the switch unset, B with switch=1 (plus --a-env/--b-env; K= unsets), in one process.
  LLK2_SWITCH_* lines printed during each side are recorded; a miss on B is flagged.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from cmp_common import (
    applied_env,
    captured_fds,
    check_tol,
    close_device,
    device_info,
    env_info,
    load_case,  # noqa: E402
    load_json_arg,
    now,
    open_device,
    parse_env,
    resolve_tolerance,
    side_config,
    side_envs,
    write_json,
)
from cmp_inputs import canon_dtype, generate, sha256_tensor  # noqa: E402
from cmp_metrics import DEFAULT_REL_FLOOR_FRAC, compute_metrics, verdict  # noqa: E402

SCHEMA = "llk2-compare/1"


def _as_outputs(res) -> list[tuple[str, torch.Tensor]]:
    if isinstance(res, torch.Tensor):
        return [("out0", res)]
    if isinstance(res, dict):
        return [(str(k), v) for k, v in res.items()]
    return [(f"out{i}", v) for i, v in enumerate(res)]


def _compare_outputs(outs_a, outs_b, tol, rel_floor, golden=None) -> tuple[list, bool]:
    if [n for n, _ in outs_a] != [n for n, _ in outs_b]:
        raise ValueError(f"A and B returned different outputs: {[n for n, _ in outs_a]} vs {[n for n, _ in outs_b]}")
    entries, ok_all = [], True
    for (name, a), (_, b) in zip(outs_a, outs_b):
        m = compute_metrics(a, b, rel_floor)
        ok, checks = verdict(m, tol)
        e = {"name": name, "shape": list(a.shape), "verdict": "pass" if ok else "fail", "checks": checks, "metrics": m}
        if golden is not None:
            g = golden.float()
            e["golden"] = {
                side: {k: gm[k] for k in ("pcc", "max_abs", "max_rel", "rmse_over_rms")}
                for side, gm in (
                    ("a", compute_metrics(g, a.float(), rel_floor)),
                    ("b", compute_metrics(g, b.float(), rel_floor)),
                )
            }
        entries.append(e)
        ok_all &= ok
    return entries, ok_all


def _summary(res: dict) -> str:
    parts = [f"{res['name']}: {res['verdict'].upper()}"]
    for o in res.get("outputs", []):
        m = o["metrics"]
        parts.append(
            f"[{o['name']}] pcc={m.get('pcc')} max_abs={m.get('max_abs')} max_rel={m.get('max_rel')} "
            f"ulp_max={m.get('ulp_max')} nonfinite_mismatch={m.get('nonfinite_mismatch')} "
            f"bit_exact={m.get('bit_exact')}"
        )
        failed = ["%s=%s (limit %s)" % (k, c["value"], c["limit"]) for k, c in o["checks"].items() if not c["ok"]]
        if failed:
            parts.append("  failed: " + ", ".join(failed))
    return "\n".join(parts)


def cmd_op(a) -> int:
    spec = load_json_arg(a.spec)
    seed = a.seed if a.seed is not None else int(spec.get("seed", 42))
    res = {
        "schema": SCHEMA,
        "kind": "op",
        "name": spec.get("name", Path(a.spec).stem if a.spec else "op"),
        "created_at": now(),
        "seed": seed,
        "verdict": "error",
        "env": env_info(),
        "spec": spec,
    }
    dev = None
    try:
        import ttnn

        import cmp_program as P

        tol, src = resolve_tolerance(
            load_json_arg(a.tol), spec.get("tolerance"), a.tol_run, a.tol_class or spec.get("tolerance_class", "op")
        )
        res["tolerance"], res["tolerance_source"] = check_tol(tol), src
        side_a = side_config(spec, "a", load_json_arg(a.a))
        side_b = side_config(spec, "b", load_json_arg(a.b))
        in_specs = spec["inputs"]
        out_dtype = canon_dtype((spec.get("output") or {}).get("dtype", "bfloat16"))
        in_dtypes = [canon_dtype(s.get("dtype", "bfloat16")) for s in in_specs]
        for s in (side_a, side_b):
            s["_in_dtypes"], s["_out_dtype"] = in_dtypes, out_dtype
        res["a"] = {k: v for k, v in side_a.items() if not k.startswith("_")}
        res["b"] = {k: v for k, v in side_b.items() if not k.startswith("_")}

        dev = open_device(a.device)
        res["device"] = {"id": a.device, **device_info(dev)}
        ncores = min(int(spec.get("cores") or 10**9), P.max_cores(dev))
        fp32 = bool(side_a.get("fp32_dest_acc_en")) or bool(side_b.get("fp32_dest_acc_en"))
        plan = P.make_plan(spec["pattern"], in_specs, out_dtype, ncores, fp32, spec.get("pattern_args"))
        res["plan"] = {
            "pattern": plan.pattern,
            "cores": plan.n_cores,
            "steps": plan.steps,
            "compute_rt_args": plan.compute_rt,
            "named_compile_args": plan.named,
            "out_shape": plan.out_shape,
            **plan.info,
        }

        hosts = [generate(s, seed, i) for i, s in enumerate(in_specs)]
        ins = [P.to_device(h, d, dev) for h, d in zip(hosts, in_dtypes)]
        quant = [ttnn.to_torch(t) for t in ins]
        res["inputs"] = [
            {
                "index": i,
                "shape": list(s["shape"]),
                "dtype": in_dtypes[i],
                "dist": s.get("dist", "activation"),
                "params": s.get("params"),
                "special": s.get("special"),
                "role": s.get("role"),
                "seed": seed * 1000 + i,
                "sha256_device_values": sha256_tensor(q),
            }
            for i, (s, q) in enumerate(zip(in_specs, quant))
        ]
        res["output"] = {"dtype": out_dtype, "shape": plan.out_shape, "valid": str(plan.out_valid)}

        t0 = time.time()
        out_a = P.run_side(plan, ins, side_a, out_dtype, dev, os.environ.get("TT_METAL_HOME"))
        out_b = P.run_side(plan, ins, side_b, out_dtype, dev, os.environ.get("TT_METAL_HOME"))
        res["wall_s"] = round(time.time() - t0, 3)
        out_a, out_b = out_a[plan.out_valid], out_b[plan.out_valid]
        golden = None
        if spec.get("golden"):
            env = {f"x{i}": q.float() for i, q in enumerate(quant)}
            golden = eval(spec["golden"], {"torch": torch}, env)[plan.out_valid]
            res["golden_expr"] = spec["golden"]
        res["outputs"], ok = _compare_outputs([("out0", out_a)], [("out0", out_b)], tol, a.rel_floor, golden)
        res["verdict"] = "pass" if ok else "fail"
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            torch.save({"inputs": quant, "a": out_a, "b": out_b}, Path(a.save) / f"{res['name']}.pt")
    except Exception as e:  # the JSON records the error; the exit status says so
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    finally:
        if dev is not None:
            close_device(dev)
    write_json(a.out, res)
    print(_summary(res) if res["verdict"] != "error" else f"{res['name']}: ERROR {res['error']}\n{res['traceback']}")
    print(f"wrote {a.out}")
    return {"pass": 0, "fail": 1}.get(res["verdict"], 2)


def cmd_kernel(a) -> int:
    seed = a.seed if a.seed is not None else 42
    res = {
        "schema": SCHEMA,
        "kind": "kernel",
        "name": a.name or a.case.rpartition(":")[2],
        "case": a.case,
        "created_at": now(),
        "seed": seed,
        "verdict": "error",
        "env": env_info(),
    }
    dev = case = None
    try:
        env_a, env_b = side_envs(a.switch, parse_env(a.a_env), parse_env(a.b_env))
        res["a"], res["b"] = {"env": env_a}, {"env": env_b}
        fn = load_case(a.case)
        dev = open_device(a.device, a.mesh, a.fabric)
        res["device"] = {"id": a.device, "mesh": a.mesh, **device_info(dev)}
        case = fn(dev, seed)
        res["meta"] = case.get("meta", {})
        tol, src = resolve_tolerance(
            load_json_arg(a.tol), case.get("tolerance"), a.tol_run, a.tol_class or case.get("tolerance_class", "kernel")
        )
        res["tolerance"], res["tolerance_source"] = check_tol(tol), src
        outs = {}
        for side, env in (("a", env_a), ("b", env_b)):
            lines: list = []
            with applied_env(env):
                if a.clear_cache:
                    dev.clear_program_cache()
                t0 = time.time()
                if a.no_capture:
                    outs[side] = _as_outputs(case["run"]())
                else:
                    with captured_fds(lines):
                        outs[side] = _as_outputs(case["run"]())
                res[side]["wall_s"] = round(time.time() - t0, 3)
            res[side]["switch_lines"] = sorted(set(lines))
        res["outputs"], ok = _compare_outputs(outs["a"], outs["b"], tol, a.rel_floor)
        misses = [l for l in res["b"]["switch_lines"] if "LLK2_SWITCH_MISS" in l]
        notes = []
        if misses:
            notes.append(f"B printed {len(misses)} LLK2_SWITCH_MISS line(s): part of B ran 1.0 kernels")
        if all(o["metrics"]["bit_exact"] for o in res["outputs"]) and not res["b"]["switch_lines"] and a.switch:
            notes.append("B is bit-identical to A and no LLK2_SWITCH line was seen: check that the switch took effect")
        res["notes"] = notes
        res["verdict"] = "pass" if ok else "fail"
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            torch.save({"a": outs["a"], "b": outs["b"]}, Path(a.save) / f"{res['name']}.pt")
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    finally:
        if case and case.get("close"):
            case["close"]()
        if dev is not None:
            close_device(dev, a.mesh, a.fabric)
    write_json(a.out, res)
    print(_summary(res) if res["verdict"] != "error" else f"{res['name']}: ERROR {res['error']}\n{res['traceback']}")
    for n in res.get("notes", []):
        print(f"note: {n}")
    print(f"wrote {a.out}")
    return {"pass": 0, "fail": 1}.get(res["verdict"], 2)


def cmd_selftest(_a) -> int:
    import cmp_inputs
    import cmp_metrics

    cmp_metrics._selftest()
    cmp_inputs._selftest()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--out", required=True, help="result JSON path")
        q.add_argument("--seed", type=int)
        q.add_argument("--device", type=int, default=0)
        q.add_argument("--tol", help="tolerance dict as JSON (overrides everything)")
        q.add_argument("--tol-run", help="run dir whose run.yaml `tolerances` to use")
        q.add_argument("--tol-class", help="op, kernel or a class under tolerances.classes")
        q.add_argument(
            "--rel-floor",
            type=float,
            default=DEFAULT_REL_FLOOR_FRAC,
            help="max_rel denominator floor as a fraction of rms(A) (default %(default)s)",
        )
        q.add_argument("--save", help="directory to torch.save inputs/outputs into")

    q = sub.add_parser("op", help="op level: one compute kernel, A vs B, through ttnn.generic_op")
    common(q)
    q.add_argument("--spec", required=True, help="spec JSON/YAML file or inline JSON")
    q.add_argument("--a", help="JSON merged over side A's config")
    q.add_argument("--b", help="JSON merged over side B's config")
    q.set_defaults(func=cmd_op)

    q = sub.add_parser("kernel", help="kernel level: a real ttnn op, A with the switch off, B with it on")
    common(q)
    q.add_argument("--case", required=True, help="FILE.py:FUNC")
    q.add_argument("--name")
    q.add_argument("--switch", default="TT_LLK2", help="env var unset for A and =1 for B ('' for none)")
    q.add_argument("--a-env", action="append", help="K=V for side A (K= unsets); repeatable")
    q.add_argument("--b-env", action="append", help="K=V for side B (K= unsets); repeatable")
    q.add_argument("--mesh", help="open a mesh device RxC instead of a single device")
    q.add_argument("--fabric", help="ttnn.FabricConfig name to set before opening the mesh, e.g. FABRIC_1D")
    q.add_argument("--clear-cache", action="store_true", help="clear the program cache before each side")
    q.add_argument("--no-capture", action="store_true", help="do not capture fd 1/2 for LLK2_SWITCH lines")
    q.set_defaults(func=cmd_kernel)

    q = sub.add_parser("selftest", help="offline self-test of metrics and input generation")
    q.set_defaults(func=cmd_selftest)
    a = p.parse_args(argv)
    if getattr(a, "switch", None) == "":
        a.switch = None
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
