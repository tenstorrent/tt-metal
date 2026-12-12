#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of the llk2::reduce op: the 2.0 kernel (compare/kernels/compute/reduce_op_llk2.cpp, llk::reduce)
against its 1.0 twin (reduce_op.cpp: SDPA's reduce_block_max_row_*_runtime with the within-face seed, the norms'
reduce_tile<SUM, REDUCE_ROW>) on the same inputs, through compare.py op (pattern reduce_row, column 0 compared),
tolerance class reduce (pcc 0.99999, max_rel 0.01, nonfinite 0; bit-exact reported); plus negative controls that must
fail. Formats, fidelities and Dest modes are the traced ones (evidence/op:llk2::reduce/README.md).

Usage: reduce_cases.py specs                    # (re)write compare/specs/reduce/*.json
       reduce_cases.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt,
                                                # tensors in OUT_DIR/pt/
       reduce_cases.py cross OUT_DIR A_DIR B_DIR [CASE ...]
                                                # side A of run A_DIR against side B of run B_DIR (same inputs
                                                # checked), e.g. 1.0 built with stock against 2.0 built with Ivan
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECS = HERE / "compare" / "specs" / "reduce"
V1 = "tools/llk2_regen/compare/kernels/compute/reduce_op.cpp"
V2 = "tools/llk2_regen/compare/kernels/compute/reduce_op_llk2.cpp"
FMT = {"bfloat16": 5, "float32": 0}
TOL = {"pcc": 0.99999, "max_rel": 0.01, "nonfinite": 0}


def case(
    name,
    kind,
    dtype="bfloat16",
    scaler_dtype=None,
    fp32_dest=False,
    fidelity="HiFi2",
    wt=16,
    group=2,
    n_skip=0,
    seed=False,
    scaler=1.0,
    dist=None,
    a_over=None,
    b_over=None,
):
    """kind: "max" (SDPA running max) or "sum" (norms). a_over / b_over replace entries of one side's named args and
    defines (negative controls)."""
    scaler_dtype = scaler_dtype or dtype
    shape = [1, 2, 128, 32 * wt]
    n = 32 * (wt - n_skip)
    inputs = [
        {"shape": shape, "dtype": dtype, **(dist or {"dist": "activation"})},
        {
            "shape": [1, 1, 32, 32],
            "dtype": scaler_dtype,
            "dist": "reduce_scaler",
            "params": {"value": scaler},
            "role": "tile",
        },
    ]
    if seed:
        # SDPA's previous running max: overlaps the new row maxima so both sides of the max are taken.
        inputs.append(
            {
                "shape": shape[:-1] + [32],
                "dtype": dtype,
                "dist": "normal",
                "params": {"mean": 2.5, "std": 1.0},
                "role": "row",
            }
        )
    if kind == "max":
        g = f"x0[..., :{n}].float().amax(-1, keepdim=True)"
        if seed:
            g = f"torch.maximum({g}, x2[..., 0:1].float())"
    else:
        g = f"(x0[..., :{n}].float().sum(-1, keepdim=True) * {scaler!r})"
    named = {"group": group, "n_skip": n_skip}
    defines = {"REDUCE_MAX" if kind == "max" else "REDUCE_SUM": "1"}
    if seed:
        defines["SEED"] = "1"
    b_named = {
        **named,
        "in0_format": FMT[dtype],
        "scaler_format": FMT[scaler_dtype],
        "prev_format": FMT[dtype],
        "out_format": FMT[dtype],
    }
    b_defines = {
        **defines,
        "RUNTIME_N": "1",
        "LLK2_DEST_FP32": "1" if fp32_dest else "0",
        "LLK2_MATH_FIDELITY": {"LoFi": "0", "HiFi2": "2", "HiFi3": "3", "HiFi4": "4"}[fidelity],
    }
    a_side = {"kernel": V1, "named_compile_args": named, "defines": defines}
    b_side = {"kernel": V2, "named_compile_args": b_named, "defines": b_defines}
    for side, over in ((a_side, a_over), (b_side, b_over)):
        for key, val in (over or {}).items():
            for k, v in val.items():
                if v is None:
                    side[key].pop(k, None)
                else:
                    side[key][k] = v
    return name, {
        "name": f"reduce_op_{name}",
        "pattern": "reduce_row",
        "seed": 31,
        "cores": 2,
        "inputs": inputs,
        "output": {"dtype": dtype},
        "common": {"math_fidelity": fidelity, "fp32_dest_acc_en": fp32_dest},
        "a": a_side,
        "b": b_side,
        "golden": f"{g}.expand(*x0.shape[:-1], 32)",
        "tolerance_class": "reduce",
    }


NEG = {"dist": "uniform", "params": {"lo": -8.0, "hi": -0.5}}
CASES = dict(
    [
        # SDPA / ring SDPA running max: bf16, HiFi2, 16-bit Dest; ring Sk_chunk_t = 16, sdpa Sk_chunk_t = 8; run-time
        # row length (the last chunk); the within-face seed (previous max); all-negative scores (Dest zeros must not
        # win); fp32 Dest (both Dest modes).
        case("max_ring_bf16_d16", "max"),
        case("max_sdpa_bf16_d16", "max", wt=8),
        case("max_runtime_bf16_d16", "max", n_skip=5),
        case("max_seed_bf16_d16", "max", seed=True),
        case("max_seed_runtime_bf16_d16", "max", seed=True, n_skip=9),
        case("max_negative_bf16_d16", "max", dist=NEG),
        case("max_seed_negative_bf16_d16", "max", seed=True, dist=NEG),
        case("max_one_tile_bf16_d16", "max", n_skip=15),
        case("max_ring_bf16_d32", "max", fp32_dest=True),
        case("max_seed_runtime_bf16_d32", "max", seed=True, n_skip=3, fp32_dest=True),
        # Norm row sums: DiT rmsnorm (fp32 in, fp32 scaler, HiFi4, fp32 Dest), layernorm (fp32 in, bf16 scaler),
        # the all-bf16 16-bit Dest layernorm variant; 1/192 is not a power of two (every fidelity phase counts).
        case("sum_rms_fp32_d32", "sum", dtype="float32", fp32_dest=True, fidelity="HiFi4", wt=6, scaler=1.0 / 192),
        case(
            "sum_ln_fp32_bf16scaler_d32",
            "sum",
            dtype="float32",
            scaler_dtype="bfloat16",
            fp32_dest=True,
            fidelity="HiFi4",
            wt=8,
            scaler=1.0 / 256,
        ),
        case("sum_ln_bf16_d16", "sum", fidelity="HiFi4", wt=6, scaler=1.0 / 192),
        case("sum_ones_bf16_d32", "sum", fp32_dest=True, fidelity="HiFi4", wt=16, scaler=1.0),
        case(
            "sum_runtime_fp32_d32",
            "sum",
            dtype="float32",
            fp32_dest=True,
            fidelity="HiFi4",
            wt=8,
            n_skip=3,
            scaler=1.0 / 160,
        ),
        # Negative controls: each must fail.
        case("neg_max_vs_sum", "max", b_over={"defines": {"REDUCE_MAX": None, "REDUCE_SUM": "1"}}),
        case("neg_seed_dropped", "max", seed=True, b_over={"defines": {"SEED": None}}),
        case("neg_runtime_ignored", "max", n_skip=5, b_over={"named_compile_args": {"n_skip": 0}}),
        case(
            "neg_sum_short_row",
            "sum",
            dtype="float32",
            fp32_dest=True,
            fidelity="HiFi4",
            wt=8,
            scaler=1.0 / 256,
            b_over={"named_compile_args": {"n_skip": 1}},
        ),
    ]
)


def write_specs():
    SPECS.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {len(CASES)} specs to {SPECS}")


def _line(ok, name, extra, m):
    return (
        f"{'OK ' if ok else 'BAD'} {name} {extra} pcc={m.get('pcc')} max_abs={m.get('max_abs')} "
        f"max_rel={m.get('max_rel')} bit_exact={m.get('bit_exact')} "
        f"nonfinite={m.get('nonfinite_mismatch', m.get('nonfinite'))}"
    )


def run(out_dir: Path, names: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    root = HERE.parents[1]
    cmp = [sys.executable, str(HERE / "compare" / "compare.py"), "op"]
    lines, bad = [], 0
    for name in names or list(CASES):
        want = 1 if name.startswith("neg_") else 0
        res = out_dir / f"{name}.json"
        with open(out_dir / f"{name}.log", "w") as f:
            rc = subprocess.call(
                cmp
                + ["--spec", str(SPECS / f"{name}.json"), "--tol", json.dumps(TOL), "--out", str(res)]
                + ["--save", str(out_dir / "pt")],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=root,
                env=os.environ.copy(),
            )
        m = {}
        try:
            m = (json.loads(res.read_text()).get("outputs") or [{}])[0].get("metrics", {})
        except Exception:
            pass
        ok = rc == want
        bad += 0 if ok else 1
        line = _line(ok, name, f"rc={rc} want={want}", m)
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


def cross(out_dir: Path, a_dir: Path, b_dir: Path, names: list[str]):
    sys.path.insert(0, str(HERE / "compare"))
    import torch
    from cmp_metrics import compute_metrics, verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for name in names or [n for n in CASES if not n.startswith("neg_")]:
        pa = torch.load(a_dir / "pt" / f"reduce_op_{name}.pt")
        pb = torch.load(b_dir / "pt" / f"reduce_op_{name}.pt")
        same_in = all(torch.equal(x, y) for x, y in zip(pa["inputs"], pb["inputs"]))
        m = compute_metrics(pa["a"][..., 0:1], pb["b"][..., 0:1])
        ok, _ = verdict(m, TOL)
        ok = ok and same_in
        bad += 0 if ok else 1
        line = _line(ok, name, f"same_inputs={same_in}", m)
        print(line, flush=True)
        lines.append(line)
    (out_dir / "summary.txt").write_text(f"A: {a_dir}\nB: {b_dir}\n" + "\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        write_specs()
    elif len(sys.argv) >= 5 and sys.argv[1] == "cross":
        sys.exit(cross(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
