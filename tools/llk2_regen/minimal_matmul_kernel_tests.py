#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level tests of minimal_matmul 1.0 (A, TT_LLK2 unset) vs 2.0 (B, TT_LLK2=1), every case of
compare/cases/minimal_matmul.py in one process (one device open), as compare.py kernel does one case.

Usage: minimal_matmul_kernel_tests.py OUT_DIR [CASE ...] [--seed N] [--tol-class composite] [--expect-fail]
  CASE: names from `compare/cases/minimal_matmul.py list` (default: all). Writes OUT_DIR/<case>.json (schema
  llk2-compare/1, plus golden metrics of A and B against torch) and OUT_DIR/summary.txt; exit 0 when every case
  passes (with --expect-fail: when every case fails, for negative controls).
Run from the worktree (cwd = TT_METAL_HOME) with the worktree's build on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "compare"))

import torch  # noqa: E402

from cmp_common import (  # noqa: E402
    applied_env,
    captured_fds,
    check_tol,
    close_device,
    device_info,
    env_info,
    load_case,
    now,
    open_device,
    resolve_tolerance,
    side_envs,
    write_json,
)
from cmp_metrics import DEFAULT_REL_FLOOR_FRAC, TOL_KEYS, compute_metrics  # noqa: E402
from compare import _as_outputs, _compare_outputs  # noqa: E402

CASES_FILE = HERE / "compare" / "cases" / "minimal_matmul.py"
# The run whose frozen tolerances judge the cases (class composite: fused matmul epilogues, kernel level).
RUN_DIR = os.environ.get("REGEN_RUN_DIR", "/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106")


def golden(meta: dict, seed: int):
    """torch reference of the case (float32 on the bf16-quantized inputs), or None."""
    import math

    import ttnn
    from cmp_inputs import generate

    shape, (k, n) = meta["in0"], meta["weight"]
    q = (lambda t: t.to(torch.bfloat16).float()) if meta["dtypes"]["in0"] == "bf16" else (lambda t: t.float())
    x = q(generate({"shape": shape, "dist": "activation"}, seed, 0)).reshape(-1, k)
    w = generate({"shape": [k, n], "dist": "weight", "params": {"std": k**-0.5}}, seed, 1).to(torch.bfloat16).float()
    y = x @ w
    if meta["bias"]:
        y = (
            y
            + generate({"shape": [1, n], "dist": "weight", "params": {"std": 0.5}}, seed, 2).to(torch.bfloat16).float()
        )
    if meta["gelu_tanh"]:
        y = torch.nn.functional.gelu(y, approximate="tanh")
    if meta["ternary"]:
        rows = math.prod(shape[:-1])
        res = generate({"shape": [1, 1, rows, n], "dist": "activation"}, seed, 3).to(torch.bfloat16).float()
        gate = generate({"shape": meta["gate"], "dist": "activation"}, seed, 4).to(torch.bfloat16).float()
        y = res.reshape(-1, n) + meta["scalar"] * y * gate.reshape(-1, n)
    out_shape = list(shape[:-1]) + [n]
    if meta["chunks"] > 1:
        return [c.reshape(list(shape[:-1]) + [n // meta["chunks"]]) for c in y.chunk(meta["chunks"], dim=-1)]
    return y.reshape(out_shape)


def run_case(dev, name: str, seed: int, tol_class: str, out_dir: Path) -> dict:
    res = {
        "schema": "llk2-compare/1",
        "kind": "kernel",
        "name": name,
        "case": f"{CASES_FILE}:{name}",
        "created_at": now(),
        "seed": seed,
        "verdict": "error",
        "env": env_info(),
    }
    try:
        env_a, env_b = side_envs("TT_LLK2", {}, {})
        res["a"], res["b"] = {"env": env_a}, {"env": env_b}
        case = load_case(f"{CASES_FILE}:{name}")(dev, seed)
        res["meta"] = case.get("meta", {})
        tol, src = resolve_tolerance(None, case.get("tolerance"), RUN_DIR, tol_class)
        tol = {k: v for k, v in tol.items() if k in TOL_KEYS}  # drop the class's notes ("covers", "note")
        # The case's own requirements on top of the class (bit_exact: a K or L1-accumulation order bug moves outputs by
        # about 1 bf16 ulp, inside the composite tolerance).
        if case.get("tolerance_extra"):
            tol.update(case["tolerance_extra"])
            src += " + case " + ",".join(sorted(case["tolerance_extra"]))
        res["tolerance"], res["tolerance_source"] = check_tol(tol), src
        outs = {}
        for side, env in (("a", env_a), ("b", env_b)):
            lines: list = []
            with applied_env(env):
                t0 = time.time()
                with captured_fds(lines):
                    outs[side] = _as_outputs(case["run"]())
                res[side]["wall_s"] = round(time.time() - t0, 3)
            res[side]["switch_lines"] = sorted(set(lines))
        res["outputs"], ok = _compare_outputs(outs["a"], outs["b"], tol, DEFAULT_REL_FLOOR_FRAC)
        g = None if res["meta"].get("special_values") else golden(res["meta"], seed)
        if g is not None:
            gs = g if isinstance(g, list) else [g]
            for e, (_, a), (_, b), ref in zip(res["outputs"], outs["a"], outs["b"], gs):
                ref = ref.reshape(a.shape)
                e["golden"] = {
                    "a": {k: compute_metrics(ref, a.float(), DEFAULT_REL_FLOOR_FRAC)[k] for k in ("pcc", "max_rel")},
                    "b": {k: compute_metrics(ref, b.float(), DEFAULT_REL_FLOOR_FRAC)[k] for k in ("pcc", "max_rel")},
                }
        misses = [l for l in res["b"]["switch_lines"] if "LLK2_SWITCH_MISS" in l]
        res["notes"] = [f"B printed {len(misses)} LLK2_SWITCH_MISS line(s)"] if misses else []
        if not any("LLK2_SWITCH_ACTIVE" in l for l in res["b"]["switch_lines"]):
            res["notes"].append(
                "no LLK2_SWITCH_ACTIVE line on B (printed once per process: only the first case has it)"
            )
        # A traced variant must select 2.0 (no MISS); a case marked expect_miss (an untraced format) must keep 1.0.
        expect_miss = bool(res["meta"].get("expect_miss"))
        res["switch_ok"] = bool(misses) == expect_miss
        if not res["switch_ok"]:
            res["notes"].append("expected LLK2_SWITCH_MISS on B" if expect_miss else "unexpected LLK2_SWITCH_MISS on B")
        res["verdict"] = "pass" if ok and res["switch_ok"] else "fail"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    write_json(str(out_dir / f"{name}.json"), res)
    return res


def line(res: dict) -> str:
    if res["verdict"] == "error":
        return f"{res['name']}: ERROR {res.get('error')}"
    parts = []
    for o in res["outputs"]:
        m = o["metrics"]
        g = o.get("golden", {})
        parts.append(
            f"{o['name']} pcc={m['pcc']:.7f} max_abs={m['max_abs']:.3g} max_rel={m['max_rel']:.3g} "
            f"bit_exact={m['bit_exact']} nonfinite_b={m.get('nonfinite_b', m.get('nonfinite', '?'))}"
            + (f" golden_pcc a={g['a']['pcc']:.6f} b={g['b']['pcc']:.6f}" if g else "")
        )
    sw = [l.split()[0] for l in res["b"]["switch_lines"]]
    return f"{res['name']}: {res['verdict'].upper()} " + "; ".join(parts) + f" | B lines: {sorted(set(sw))}"


def main() -> int:
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("out_dir")
    p.add_argument("cases", nargs="*")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tol-class", default="composite")
    p.add_argument("--expect-fail", action="store_true")
    a = p.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(CASES_FILE.parent))
    import importlib.util

    spec = importlib.util.spec_from_file_location("mm_cases", CASES_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = a.cases or mod.CASES
    os.environ.pop("TT_LLK2", None)
    dev = open_device(0)
    info = {"device": device_info(dev), "cwd": os.getcwd(), "env": env_info(), "cases": names}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str))
    lines, n_ok = [], 0
    try:
        for name in names:
            t0 = time.time()
            res = run_case(dev, name, a.seed, a.tol_class, out_dir)
            ok = res["verdict"] == ("fail" if a.expect_fail else "pass")
            n_ok += ok
            l = f"{'OK ' if ok else 'BAD'} {line(res)} [{time.time() - t0:.1f}s]"
            print(l, flush=True)
            lines.append(l)
    finally:
        close_device(dev)
    lines.append(f"{n_ok}/{len(names)} as expected ({'fail' if a.expect_fail else 'pass'})")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print(lines[-1])
    return 0 if n_ok == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
